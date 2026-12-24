// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/compute/execution_plan.h"
#include "onnx_core/compute/raw_buffer_allocator.h"
#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/memory/simple_map.h"
#include "onnx_core/runtime/memory/simple_sequence.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/persistent_value.h"
#include "onnx_core/runtime/runtime_value.h"
#include "onnx_core/runtime/tuning/parallel_region_collector.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_light_helpers.h"
#include "onnx_proto/onnx.h"

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

/**
 * @file runtime_context.h
 * @brief Per-invocation runtime state shared across the nodes of a
 *        graph evaluated through :cpp:func:`RunNode` /
 *        :cpp:class:`RuntimeSession`.
 */

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

class ValueStore;
class DeviceArena;
class RuntimeSession;

// Forward declaration: a RuntimeContext only carries a non-owning view on the
// CPU executor leased by the session (see onnx_core/runtime/tuning/cpu_executor.h).
class CpuExecutor;

/**
 * Factory signature for global and context-local kernel registrations.
 * Called once per resolved node, it returns a fresh, session-owned kernel.
 * Preparation belongs in the factory; repeated computation belongs in
 * :cpp:func:`KernelBase::Run`. The factory attaches the original node with
 * :cpp:func:`KernelBase::set_node`; the node must outlive the session.
 * The factory must not retain the supplied RuntimeContext by reference.
 * Factories must not share mutable kernel state between independent sessions.
 */
using NodeKernelFn = std::function<std::unique_ptr<KernelBase>(
    const NodeProto &node, RuntimeContext &rt, const KernelContext &kernel_context)>;

/**
 * Associates an implementation's factory with its additional-memory estimator.
 * Construction and collection have no registry side effects. An empty estimator
 * explicitly means zero additional memory, never inheritance from another kernel.
 * Shape-only estimators must bound all supported dtypes and executor configurations,
 * or return an unknown symbolic bound; they cannot assume unavailable metadata.
 */
struct KernelRegistration {
  NodeKernelFn factory;
  shapes::ComputePeakMemoryNodeFn peak_memory;
};

/// Builds a factory retaining the matching estimator on each resolved kernel.
/// Does not mutate either registry.
NodeKernelFn MakeKernelFactory(KernelRegistration registration);

/**
 * Signature of a user-provided custom kernel callback. Registration adapts
 * callbacks to :cpp:type:`NodeKernelFn` factories, using the same session-owned
 * lifecycle. Implementations use :cpp:func:`GetInput` and :cpp:func:`SetOutput`
 * to read and publish values at prepared slots.
 *
 * Custom kernels are looked up by the canonical
 * ``"<domain>:<op_type>"`` key (the default ONNX domain — the empty
 * ``NodeProto::domain()`` — is normalised to ``"ai.onnx"``).
 */
using CustomKernelFn = std::function<void(const NodeProto &, class RuntimeContext &)>;

/**
 * Signature of a custom kernel callback that also receives the immutable
 * per-node context resolved from the owning model or function. Use this form
 * when the callback constructs another kernel or depends on the node's opset.
 */
using ContextualCustomKernelFn =
    std::function<void(const NodeProto &, class RuntimeContext &, const KernelContext &)>;

/**
 * Name-keyed map of user-provided kernel factories consulted by
 * :cpp:func:`RunNode` before the built-in
 * :cpp:func:`KernelDispatchTable`. Allows callers to extend the
 * runtime with operators implemented either in C++ or in Python (through
 * the ``RuntimeContext.register_custom_kernel`` binding) without
 * touching the static dispatch table. Keys use the same device suffix as
 * :cpp:func:`KernelDispatchTable`; a custom registration overrides any
 * built-in entry with the same key.
 */
using CustomKernelMap = std::unordered_map<std::string, NodeKernelFn>;

/**
 * Maximum number of element values captured inline by
 * :cpp:class:`RuntimeEvent`. The event always carries a fixed-size buffer
 * of ``kRuntimeEventValueLimit`` entries; for tensors with more elements
 * the buffer holds only the first ``kRuntimeEventValueLimit`` values
 * (the remainder is truncated). When the element count exceeds the
 * limit the event's ``data_type`` is also set to ``-1`` to signal the
 * truncation, and ``shape`` is left empty so the log stays bounded for
 * large activations.
 */
inline constexpr int64_t kRuntimeEventValueLimit = 8;

/**
 * Parallel regions executed while one node was dispatched.
 *
 * Collected for :cpp:enumerator:`RuntimeEventAction::kRunNode` events only.
 * Region times come from the portable ``ParallelFor`` collector; top-level
 * regions are the ones the kernel launched directly, nested regions run inside
 * another region of the same node.
 */
struct RuntimeThreadStatistics {
  /// Number of recorded parallel regions, nested regions included.
  uint32_t regions = 0;
  /// Number of nested regions run inline on their calling thread.
  uint32_t nested_inline_regions = 0;
  /// Number of regions the collector could not store.
  uint64_t dropped_regions = 0;
  /// Iterations scheduled by top-level regions.
  int64_t total_iterations = 0;
  /// Largest participant count requested by a region.
  int32_t max_requested_threads = 0;
  /// Largest participant count admitted by a region.
  int32_t max_admitted_threads = 0;
  /// Largest number of distinct threads that executed blocks of a region.
  int32_t max_observed_threads = 0;
  /// Sum of the wall-clock times of top-level regions, in nanoseconds.
  uint64_t wall_time_ns = 0;
  /// Sum of the process CPU times of top-level regions, in nanoseconds.
  /// Zero when the platform cannot measure process CPU time.
  uint64_t process_cpu_time_ns = 0;
};

/**
 * Kind of tensor slot mutation recorded in the :cpp:class:`RuntimeContext`
 * event log.
 *
 *  * ``kAdd``     — a new entry was inserted (e.g. via :cpp:func:`RuntimeContext::Set`
 *                   or :cpp:func:`RuntimeContext::Put` on a previously absent name).
 *  * ``kReplace`` — an existing entry was overwritten via
 *                   :cpp:func:`RuntimeContext::Put`.
 *  * ``kRemove``  — an entry was erased via :cpp:func:`RuntimeContext::Remove`.
 *  * ``kRunNode`` — a kernel was dispatched for a single
 *                   :cpp:class:`NodeProto`. The event records the node's
 *                   ``op_domain`` / ``op_type``, the list of ``inputs``
 *                   it consumed, and the wall-clock ``duration_ns`` of
 *                   the dispatch (start time stored in ``timestamp_ns``).
 *                   Does not mutate value slots by itself.
 *  * ``kPersistentStorage`` — reports allocation, copies or reuse of persistent-capable storage.
 */
enum class RuntimeEventAction : int32_t {
  kAdd = 0,
  kReplace = 1,
  kRemove = 2,
  kRunNode = 3,
  kPersistentStorage = 4
};

/**
 * Role of the tensor at the moment the event was recorded. Set by the
 * call site that performs the mutation; not derived from the slot
 * itself.
 *
 *  * ``kUnknown``      — origin not specified.
 *  * ``kInitializer``  — a graph initializer seeded before running a
 *                        graph's :cpp:class:`RuntimeSession`.
 *  * ``kInput``        — a graph / function / subgraph input binding, or a
 *                        value injected by the caller before running.
 *  * ``kIntermediate`` — an intermediate value produced by a node kernel.
 *  * ``kOutput``       — a subgraph / function output propagated back to
 *                        the caller's value slots.
 */
enum class RuntimeEventKind : int32_t {
  kUnknown = 0,
  kInitializer = 1,
  kInput = 2,
  kIntermediate = 3,
  kOutput = 4,
};

/**
 * Returns a short lowercase label for ``action`` (``"add"``, ``"replace"``,
 * ``"remove"``, ``"run_node"``, ``"persistent_storage"``). Useful for human-readable rendering of
 * the event log.
 */
inline constexpr const char *RuntimeEventActionName(RuntimeEventAction action) noexcept {
  switch (action) {
  case RuntimeEventAction::kAdd:
    return "add";
  case RuntimeEventAction::kReplace:
    return "replace";
  case RuntimeEventAction::kRemove:
    return "remove";
  case RuntimeEventAction::kRunNode:
    return "run_node";
  case RuntimeEventAction::kPersistentStorage:
    return "persistent_storage";
  }
  return "unknown";
}

/**
 * Returns a short lowercase label for ``kind`` (``"unknown"``,
 * ``"initializer"``, ``"input"``, ``"intermediate"``, ``"output"``).
 */
inline constexpr const char *RuntimeEventKindName(RuntimeEventKind kind) noexcept {
  switch (kind) {
  case RuntimeEventKind::kUnknown:
    return "unknown";
  case RuntimeEventKind::kInitializer:
    return "initializer";
  case RuntimeEventKind::kInput:
    return "input";
  case RuntimeEventKind::kIntermediate:
    return "intermediate";
  case RuntimeEventKind::kOutput:
    return "output";
  }
  return "unknown";
}

/**
 * Single entry of the :cpp:class:`RuntimeContext` event log.
 *
 * Each tensor slot mutation performed through
 * :cpp:func:`RuntimeContext::Set`, :cpp:func:`RuntimeContext::Put` or
 * :cpp:func:`RuntimeContext::Remove` produces one ``RuntimeEvent`` capturing
 * the action, the role (``kind``), the name of the tensor, the wall-clock
 * timestamp (nanoseconds since the Unix epoch), and a snapshot of the
 * tensor's type and shape.
 *
 * The element values are captured into a fixed-size buffer of
 * :cpp:var:`kRuntimeEventValueLimit` entries (``values`` for numeric dtypes,
 * ``string_values`` for ``DataType::STRING``); ``value_count`` records how
 * many slots are populated (``min(element_count, kRuntimeEventValueLimit)``).
 * When the tensor has more than :cpp:var:`kRuntimeEventValueLimit` elements
 * the buffer holds only the first ``kRuntimeEventValueLimit`` values
 * (the remainder is truncated), ``data_type`` is set to ``-1`` to signal
 * the truncation and ``shape`` is left empty.
 *
 * ``kRemove`` events always set ``data_type = DataType::UNDEFINED``,
 * ``value_count = 0``, leave ``shape`` empty and do not populate
 * ``values`` / ``string_values``; they only record the name, kind and
 * timestamp of the removal.
 *
 * ``kRunNode`` events describe one kernel dispatch. In addition to its
 * duration and operator identity, each event records the process-local
 * identity and effective participants of the installed CPU executor.
 */
struct RuntimeEvent {
  /// Kind of mutation recorded by this entry.
  RuntimeEventAction action = RuntimeEventAction::kAdd;
  /// Role of the tensor at the moment of the event (see
  /// :cpp:enum:`RuntimeEventKind`).
  RuntimeEventKind kind = RuntimeEventKind::kUnknown;
  /// Wall-clock timestamp of the event, in nanoseconds since the Unix
  /// epoch (``std::chrono::system_clock``).
  int64_t timestamp_ns = 0;
  /// Name under which the tensor is (or was) stored in the
  /// :cpp:class:`RuntimeContext` value slots.
  std::string name{};
  /// Element data type of the tensor at the moment of the event, encoded
  /// as a ``TensorProto::DataType`` integer value. Set to
  /// ``DataType::UNDEFINED`` for ``kRemove`` events, and to ``-1`` for
  /// ``kAdd`` / ``kReplace`` events whose tensor has more than
  /// :cpp:var:`kRuntimeEventValueLimit` elements (the values buffer is
  /// then truncated to the first ``kRuntimeEventValueLimit`` entries and
  /// ``shape`` is left empty).
  int32_t data_type = 0;
  /// Tensor shape at the moment of the event. Empty for ``kRemove``, for
  /// scalar tensors (``element_count == 1``), and for ``kAdd`` /
  /// ``kReplace`` events whose tensor exceeds
  /// :cpp:var:`kRuntimeEventValueLimit` elements (truncated payload).
  std::vector<int64_t> shape{};
  /// Number of populated entries in ``values`` / ``string_values``
  /// (``min(element_count, kRuntimeEventValueLimit)``). Zero for
  /// ``kRemove`` events.
  int32_t value_count = 0;
  /// Fixed-size buffer holding the first ``value_count`` numeric values
  /// of the tensor (coerced to ``double``). Boolean values are recorded
  /// as ``0.0`` / ``1.0``. Unused slots are zero-initialised. Always
  /// empty for ``DataType::STRING`` and ``kRemove`` events.
  std::array<double, kRuntimeEventValueLimit> values{};
  /// Fixed-size buffer holding the first ``value_count`` string values
  /// of the tensor when ``data_type`` is ``DataType::STRING``. Unused
  /// slots are empty strings.
  std::array<std::string, kRuntimeEventValueLimit> string_values{};
  /// For ``kRunNode`` events: ONNX op domain of the node that was
  /// dispatched, normalised so the default domain is reported as
  /// ``"ai.onnx"``. Empty for all other event actions.
  std::string op_domain{};
  /// For ``kRunNode`` events: ONNX ``op_type`` of the node that was
  /// dispatched. Empty for all other event actions.
  std::string op_type{};
  /// For ``kRunNode`` events: ordered list of input names consumed by
  /// the node, matching ``NodeProto::input``. Empty for all other event
  /// actions.
  std::vector<std::string> inputs{};
  /// For ``kRunNode`` events: wall-clock duration of the kernel
  /// dispatch in nanoseconds (``std::chrono::steady_clock``). Zero for
  /// all other event actions.
  int64_t duration_ns = 0;
  /// Process-local identity of the CPU executor that dispatched this node.
  /// Compatible sessions sharing one executor report the same non-zero value.
  /// Zero for events recorded outside a session executor and for non-run events.
  /// This diagnostic identifier must not be persisted as a tuning or cache key.
  uint64_t cpu_executor_instance_id = 0;
  /// Effective participants of the CPU executor that dispatched this node,
  /// including the caller. Zero when no executor was installed and for
  /// non-run events.
  uint32_t cpu_effective_threads = 0;
  /// Index of the node this event is associated with. For
  /// :cpp:enumerator:`RuntimeEventKind::kInput` values it is ``-1`` and for
  /// :cpp:enumerator:`RuntimeEventKind::kInitializer` values it is ``-2``.
  /// For intermediate / output tensors and for ``kRunNode`` events it is the
  /// position (``>= 0``) of the producing / dispatched node in its graph (or
  /// function / subgraph) node list. ``-1`` when no producing node is known.
  int64_t node_index = -1;
  /// Physical tensor device: ``-1`` for host storage, otherwise its GPU index.
  /// Device tensor events omit payload values rather than copying them to host.
  int32_t device = -1;
  /// Index of the control-flow node in the **parent** graph whose attribute
  /// subgraph produced this event. ``-1`` for events from the top-level graph.
  /// Combined with :cpp:var:`subgraph_attr_name` this uniquely identifies
  /// which operator and which attribute subgraph an event originated from.
  int64_t subgraph_node_index = -1;
  /// Attribute name of the subgraph within the control-flow node identified
  /// by :cpp:var:`subgraph_node_index`: ``"body"`` for :onnx:`Loop` /
  /// :onnx:`Scan` / :onnx:`SequenceMap`, ``"then_branch"`` or
  /// ``"else_branch"`` for :onnx:`If`. Empty for top-level-graph events.
  std::string subgraph_attr_name{};
  /// Total number of bytes held by every buffer currently alive in the
  /// :cpp:class:`RuntimeContext`'s allocator at the moment this event was
  /// recorded (:cpp:func:`RawBufferAllocator::TotalAllocatedSize`), i.e. the
  /// runtime's live memory footprint right after the action that produced the
  /// event. ``0`` when no allocator is attached to the context.
  int64_t allocated_bytes = 0;
  /// Peak value ever reached by :cpp:var:`allocated_bytes` up to the moment
  /// this event was recorded (:cpp:func:`RawBufferAllocator::PeakAllocatedSize`).
  /// ``0`` when no allocator is attached to the context.
  int64_t peak_bytes = 0;
  /// Number of storage allocations reported by this ``kPersistentStorage`` event.
  /// Storage fields describe this event only and are zero for other actions.
  uint64_t storage_allocations = 0;
  /// Requested storage capacity in bytes, not the allocator's live memory.
  uint64_t storage_allocated_bytes = 0;
  /// Bytes copied from an existing persistent prefix.
  uint64_t storage_prefix_copied_bytes = 0;
  /// Bytes copied from newly appended values; direct computation is not a copy.
  uint64_t storage_append_copied_bytes = 0;
  /// Number of storage reservations reused without allocation.
  uint64_t storage_reuse_count = 0;
  /// For ``kRunNode`` events: name of the dispatched node, empty when unnamed.
  std::string node_name{};
  /// For ``kRunNode`` events: ordered output names of the dispatched node.
  std::vector<std::string> outputs{};
  /// For ``kRunNode`` events: element type of each input when the node
  /// finished, as a ``TensorProto::DataType`` integer. ``0`` for an empty
  /// optional input, a non-tensor value, or a tensor the context does not hold.
  std::vector<int32_t> input_types{};
  /// For ``kRunNode`` events: shape of each input, empty when
  /// :cpp:var:`input_types` holds ``0``. Shapes are never truncated.
  std::vector<std::vector<int64_t>> input_shapes{};
  /// For ``kRunNode`` events: element type of each output, encoded as
  /// :cpp:var:`input_types`.
  std::vector<int32_t> output_types{};
  /// For ``kRunNode`` events: shape of each output.
  std::vector<std::vector<int64_t>> output_shapes{};
  /// For ``kRunNode`` events: total storage bytes of the tensor inputs,
  /// string payloads included.
  int64_t input_bytes = 0;
  /// For ``kRunNode`` events: total storage bytes of the tensor outputs,
  /// string payloads included.
  int64_t output_bytes = 0;
  /// For ``kRunNode`` events: :cpp:var:`allocated_bytes` when the dispatch
  /// started; ``allocated_bytes - start_allocated_bytes`` is the change in
  /// live memory caused by the node.
  int64_t start_allocated_bytes = 0;
  /// Live bytes across the arenas when the event was recorded: the device
  /// arena, or the host allocator plus the I/O arenas, which hold graph
  /// outputs and scheduled intermediates, each counted once. Unlike
  /// :cpp:var:`allocated_bytes`, it includes outputs a node writes to an I/O
  /// arena; it covers the same arenas as :cpp:var:`reserved_bytes`.
  int64_t arena_allocated_bytes = 0;
  /// For ``kRunNode`` events: :cpp:var:`arena_allocated_bytes` when the
  /// dispatch started.
  int64_t start_arena_allocated_bytes = 0;
  /// Storage capacity the arenas hold, live or retained for reuse, when the
  /// event was recorded: :cpp:func:`DeviceArena::HeldSize` for a device arena,
  /// or the sum of :cpp:func:`ExecutionArena::HeldSize` and
  /// :cpp:func:`IOArena::HeldSize` over the host allocator and the I/O arenas.
  /// Other allocators count ``0``.
  int64_t reserved_bytes = 0;
  /// For ``kRunNode`` events: parallel regions executed by the node.
  RuntimeThreadStatistics thread_statistics{};

  /// Returns a concise, human-readable one-line summary of the event: the
  /// action / kind, the tensor name (or ``op_type(inputs)`` for ``kRunNode``
  /// events), the associated node index, the wall-clock duration (for
  /// ``kRunNode`` events), the CPU executor identity when present, and the
  /// allocator's live / peak memory in bytes.
  /// Suitable for logging or rendering the event log as a table.
  std::string summary() const;
};

/**
 * Append-only log of tensor slot mutations recorded by
 * :cpp:class:`RuntimeContext`.
 */
using RuntimeEventLog = std::vector<RuntimeEvent>;

/**
 * Construction-time settings for :cpp:class:`RuntimeContext`.
 *
 * These values are fixed for the lifetime of the context, except
 * :cpp:member:`release_intermediates`, which still has a dedicated setter
 * because callers such as :cpp:class:`ReferenceEvaluator` may need to vary it
 * between runs depending on which outputs they request.
 */
struct RuntimeContextOptions {
  /// Execution allocator. When omitted, the first RuntimeSession run binds a
  /// context-owned ExecutionArena sized by its ExecutionPlan. Planless kernel
  /// execution requires an explicit allocator.
  RawBufferAllocator *allocator = nullptr;
  /// Optional allocator dedicated to values that cross the runtime boundary
  /// (declared graph outputs and owned input staging buffers), as opposed to
  /// :cpp:var:`allocator`, which backs run-local intermediates and kernel
  /// workspaces. ``nullptr`` (the default) routes every allocation through
  /// :cpp:var:`allocator`, matching the pre-existing single-allocator
  /// behaviour. See :cpp:func:`RuntimeContext::io_allocator`.
  RawBufferAllocator *io_allocator = nullptr;
  bool events_enabled = false;
  int verbose = 0;
  bool release_intermediates = false;
  /// Logical device the graph is evaluated on. CPU and undefined select the
  /// host dispatch entry. GPUs select an exact device entry or an explicitly
  /// device-agnostic kernel; unsupported operators report the device.
  symbolic::Device device = symbolic::Device::kUndefined;
  /// Non-owning CPU executor installed when the context is constructed.
  /// The caller must keep its lease alive for the context lifetime.
  CpuExecutor *cpu_executor = nullptr;
  /// Optional arena for resident tensor outputs and temporaries. Every device
  /// allocation of the context reuses its retained blocks. It must match
  /// device. No implicit host/device transfers are performed.
  std::shared_ptr<DeviceArena> device_arena = {};
  /// Allows CPU control tensors and metadata outputs alongside arena-backed
  /// GPU tensors. No implicit transfers are performed. Without an arena,
  /// CPU tensors are already allowed.
  bool allow_host_tensors = false;
  /// Retention policy applied to the execution, scheduled and I/O arenas this
  /// context creates when it binds an execution plan. ``std::nullopt`` keeps
  /// the arena default (ArenaRetention::kUnbounded). A caller-supplied
  /// ExecutionArena or IOArena ``allocator`` receives the policy too;
  /// allocators that do not support retention keep their own behaviour.
  std::optional<ArenaRetention> arena_retention = std::nullopt;
  /// Byte cap of :cpp:var:`arena_retention` for ArenaRetention::kFixed.
  size_t arena_retention_cap = 0;
  /// Retention policy of the I/O arena (created, or a caller-supplied
  /// IOArena / ExecutionArena ``io_allocator``). ``std::nullopt`` uses
  /// :cpp:var:`arena_retention`.
  std::optional<ArenaRetention> io_arena_retention = std::nullopt;
  /// Byte cap of :cpp:var:`io_arena_retention` for ArenaRetention::kFixed.
  size_t io_arena_retention_cap = 0;
};

/**
 * Per-invocation runtime state passed to :cpp:func:`RunNode` /
 * :cpp:class:`RuntimeSession`.
 *
 * Bundles together everything a chain of nodes needs to execute:
 *  * indexed value storage carrying graph inputs, initializers, intermediate
 *    values and outputs;
 *  * the :cpp:class:`KernelContext` used for standalone node and legacy
 *    graph/plan execution; model and function sessions replace its opset
 *    from their own imports for each node (accessed through
 *    :cpp:func:`kernel_ctx`).
 *
 * Grouping them in a single object keeps the dispatcher signatures
 * stable as more per-invocation state (allocators, device descriptors,
 * profiling hooks, …) is added in the future without forcing every
 * trampoline or call site to take an extra argument.
 *
 * Named accessors are for caller-facing feeds and fetches. Prepared nodes use
 * slots without resolving names again.
 *
 * A context is not thread-safe for concurrent execution. The caller must
 * serialize RunNode, RuntimeSession::Run and Generate calls using the same
 * context, even when they use different sessions or models. Concurrent requests
 * require independent contexts. Parallel kernel execution does not permit
 * concurrent invocations on one context; no context-level overlap check is provided.
 */
class RuntimeContext {
private:
  struct KernelUsageState;
  struct EventState;
  RuntimeContext(KernelContext kernel_ctx, RuntimeContextOptions options,
                 std::shared_ptr<KernelUsageState> kernel_usage,
                 std::shared_ptr<EventState> events);

public:
  RuntimeContext();
  ~RuntimeContext();
  explicit RuntimeContext(KernelContext kernel_ctx, RuntimeContextOptions options = {});
  explicit RuntimeContext(RuntimeContextOptions options);
  /// Copies execution configuration with independent values and a shared event log.
  RuntimeContext(const RuntimeContext &source, RuntimeContextOptions options);

  /// Returns whether event logging was enabled when the context was built.
  /// When disabled (the default), :cpp:func:`Set`, :cpp:func:`Put`,
  /// :cpp:func:`Remove` and :cpp:func:`RunNode` skip all event construction,
  /// clock reads, and value decoding — eliminating the profiling overhead
  /// from the hot path.
  bool events_enabled() const noexcept { return events_enabled_; }

  /// Maximum number of kernel names retained until :cpp:func:`ClearKernelUsage`.
  static constexpr size_t kKernelUsageLimit = 1024;

  /// Returns whether kernel usage recording is enabled (disabled by default).
  bool kernel_usage_enabled() const noexcept;

  /// Enables or disables kernel usage recording without clearing existing names.
  /// The flag and log are shared with child contexts and copies of this context,
  /// but not with independently constructed contexts. These diagnostic operations
  /// are thread-safe; other RuntimeContext operations still require external
  /// synchronization.
  void set_kernel_usage_enabled(bool enabled);

  /// Records a backend-selected kernel name when enabled. Keeps the first
  /// :cpp:var:`kKernelUsageLimit` names, including duplicates, and drops later
  /// entries until cleared. The disabled path does not lock or copy the name.
  void RecordKernelUsage(std::string_view name);

  /// Returns an independent snapshot of the recorded kernel names.
  std::vector<std::string> GetKernelUsage() const;

  /// Clears recorded kernel names without changing the enabled flag.
  void ClearKernelUsage();

  /// Returns the non-owning view on the CPU executor the running session
  /// leased, or ``nullptr`` when the context is used outside a session run.
  /// Kernels that need an explicit executor dispatch through it instead of a
  /// process-wide pool.
  CpuExecutor *cpu_executor() const noexcept { return cpu_executor_; }

  /// Attaches the CPU executor a session leased for its run. The context does
  /// not own the executor: the session keeps its lease alive for the whole
  /// run and detaches the view afterwards.
  void set_cpu_executor(CpuExecutor *executor) noexcept { cpu_executor_ = executor; }

  /// Returns the construction-time verbosity level used by
  /// :cpp:func:`RunNode` to emit execution progress logs while the graph is
  /// running. ``0`` disables logging.
  int verbose() const noexcept { return verbose_; }

  /// Index of the control-flow node in the parent graph currently being
  /// executed. Set before running a subgraph so that events recorded inside
  /// carry :cpp:var:`RuntimeEvent::subgraph_node_index` and
  /// :cpp:var:`RuntimeEvent::subgraph_attr_name`. ``-1`` for the top-level
  /// graph. Use :cpp:func:`set_current_subgraph` to update both the index
  /// and the attribute name atomically.
  void set_current_subgraph(int64_t node_index, const std::string &attr_name);
  int64_t current_subgraph_node_index() const noexcept { return current_subgraph_node_index_; }
  const std::string &current_subgraph_attr_name() const noexcept {
    return current_subgraph_attr_name_;
  }

  /// Index of the node currently being executed, used to tag the
  /// :cpp:var:`RuntimeEvent::node_index` of intermediate / output tensors
  /// produced during its dispatch. Set by :cpp:class:`RuntimeSession` before
  /// each node's kernel invocation and ``-1`` when no node is executing.
  void set_current_node_index(int64_t index) noexcept { current_node_index_ = index; }
  int64_t current_node_index() const noexcept { return current_node_index_; }

  static constexpr uint32_t kMissingSlot = std::numeric_limits<uint32_t>::max();
  using SlotValue = std::variant<std::monostate, Tensor, Sequence, Map, Shape, RuntimeValue>;

  template <class T> const T *Find(uint32_t slot) const noexcept {
    return slot < slots_.size() ? std::get_if<T>(&slots_[slot].value) : nullptr;
  }
  template <class T> T *Find(uint32_t slot) noexcept {
    return slot < slots_.size() ? std::get_if<T>(&slots_[slot].value) : nullptr;
  }
  template <class T> size_t Count() const noexcept {
    size_t count = 0;
    for (const auto &slot : slots_)
      count += std::holds_alternative<T>(slot.value);
    return count;
  }

  /// Extracts or restores a scoped binding without logging a tensor removal.
  SlotValue TakeSlot(uint32_t slot);
  void RestoreSlot(uint32_t slot, SlotValue value);

  /// Returns a tensor directly from its stable value slot.
  const Tensor &GetTensor(uint32_t slot) const {
    const Tensor *tensor = Find<Tensor>(slot);
    if (tensor == nullptr)
      ThrowEmptyTensorSlot(slot);
    ValidateTensorDevice(*tensor);
    return *tensor;
  }
  Tensor &GetTensor(uint32_t slot) {
    return const_cast<Tensor &>(std::as_const(*this).GetTensor(slot));
  }

  /// Publishes a tensor directly to its stable value slot.
  void Put(uint32_t slot, Tensor tensor, RuntimeEventKind kind = RuntimeEventKind::kIntermediate);

  /// Publishes ``view``, a node output sharing the buffer of a node input, without
  /// copying it into the execution allocator. The execution plan keeps that buffer
  /// alive until the last use of every name sharing it
  /// (:cpp:func:`ExecutionPlan::aliased`).
  void PutView(uint32_t slot, Tensor view);
  void PutView(const std::string &name, Tensor view);

  /** Borrows a model's validated catalogue; the declarations must outlive this context. */
  void set_struct_type_catalogue(const StructTypeCatalogue &catalogue);
  const StructTypeCatalogue &struct_type_catalogue() const noexcept {
    return struct_type_catalogue_;
  }
  void set_quantization_parameters(std::shared_ptr<const QuantizationParameterCatalogue> value) {
    quantization_parameters_ = std::move(value);
  }
  const std::shared_ptr<const QuantizationParameterCatalogue> &quantization_parameters() const {
    return quantization_parameters_;
  }

  /** Selects whole graph outputs whose storage will be moved to an external owner. */
  void set_retained_outputs(const std::unordered_set<std::string> &names);
  bool retains_output(const std::string &name) const noexcept;
  bool retains_output(uint32_t slot) const noexcept {
    return slot < slots_.size() && slots_[slot].retained;
  }

  /// Kernel construction context (opset + allocator).
  KernelContext &kernel_ctx() noexcept { return kernel_ctx_; }
  const KernelContext &kernel_ctx() const noexcept { return kernel_ctx_; }
  /// Returns the allocator kernels should currently use to acquire and
  /// release :cpp:struct:`RawBuffer` instances — the *active* allocator. It
  /// equals :cpp:func:`execution_allocator` except while
  /// :cpp:class:`RuntimeSession` temporarily routes a node's declared graph
  /// outputs to :cpp:func:`io_allocator` (see :cpp:func:`SetActiveAllocator`).
  /// Before a session is bound this may be ``nullptr`` when no allocator was
  /// supplied at construction. RuntimeSession installs the fixed-capacity
  /// arena derived from its ExecutionPlan before resolving any kernel.
  /// Otherwise the caller retains ownership, and its allocator must outlive
  /// this context. Propagated into
  /// :cpp:var:`KernelContext::allocator` so kernels built via
  /// ``rt.kernel_ctx()`` route their result storage through it.
  RawBufferAllocator *allocator() noexcept { return active_allocator_; }
  const RawBufferAllocator *allocator() const noexcept { return active_allocator_; }

  /// Returns the execution allocator, regardless of which allocator
  /// :cpp:func:`allocator` currently reports as active. This is either the
  /// allocator supplied through :cpp:var:`RuntimeContextOptions::allocator`
  /// or the context-owned arena installed by :cpp:func:`BindExecutionPlan`.
  /// Run-local intermediates and kernel workspaces are always accounted
  /// against this allocator (see :cpp:func:`StampAllocatorMemory`).
  RawBufferAllocator *execution_allocator() noexcept { return allocator_; }
  const RawBufferAllocator *execution_allocator() const noexcept { return allocator_; }

  /// Retention policy applied to the arenas this context creates, see
  /// RuntimeContextOptions::arena_retention.
  std::optional<ArenaRetention> arena_retention() const noexcept { return arena_retention_; }
  size_t arena_retention_cap() const noexcept { return arena_retention_cap_; }

  /// Arena backing submitted workspaces under a custom executor, or ``nullptr``.
  IOArena *scheduled_arena() const noexcept { return scheduled_arena_owner_.get(); }

  /// Returns whether ``tensor`` is backed by this context's owned execution arena.
  bool OwnsExecutionAllocation(const Tensor &tensor) const noexcept {
    if (!tensor.has_allocation())
      return false;
    if (execution_arena_owner_ != nullptr &&
        tensor.allocation_owner() == execution_arena_owner_.get())
      return true;
    if (scheduled_arena_owner_ != nullptr &&
        tensor.allocation_owner() == scheduled_arena_owner_.get())
      return true;
    for (const auto &arena : retired_execution_arena_owners_)
      if (tensor.allocation_owner() == arena.get())
        return true;
    return false;
  }

  /// Returns whether ``tensor`` is backed by this context's owned I/O arena.
  bool OwnsIOAllocation(const Tensor &tensor) const noexcept {
    return io_arena_owner_ != nullptr && tensor.has_allocation() &&
           tensor.allocation_owner() == io_arena_owner_.get();
  }

  /// Returns the non-null static preparation store visible to kernels.
  /// This is separate from the invocation value directory and dynamic residency.
  ValueStore &value_store() noexcept { return *value_store_; }
  const ValueStore &value_store() const noexcept { return *value_store_; }

  /// Returns the shared owner to pass explicitly to nested sessions.
  const std::shared_ptr<ValueStore> &value_store_owner() noexcept { return value_store_; }
  /// Returns a read-only shared owner without permitting preparation mutation.
  std::shared_ptr<const ValueStore> value_store_owner() const noexcept { return value_store_; }

  /// Installs a non-null static preparation store; rejects null.
  /// A session installs its construction-time owner before initializing kernels.
  /// Other root sessions never adopt this owner implicitly.
  void SetValueStore(std::shared_ptr<ValueStore> value_store);

  /// Returns the allocator dedicated to values that cross the runtime
  /// boundary (declared graph outputs and owned input staging buffers).
  /// Before plan binding this is ``nullptr`` when no allocator was supplied
  /// through :cpp:var:`RuntimeContextOptions::io_allocator`.
  /// :cpp:func:`BindExecutionPlan` then installs a context-owned growable
  /// I/O arena, so this accessor is non-null while a session is running.
  RawBufferAllocator *io_allocator() noexcept { return io_allocator_; }
  const RawBufferAllocator *io_allocator() const noexcept { return io_allocator_; }

  /// Temporarily overrides the allocator :cpp:func:`allocator` reports as
  /// active (and propagates it to :cpp:var:`KernelContext::allocator`),
  /// without disturbing :cpp:func:`execution_allocator`. Used by
  /// :cpp:class:`RuntimeSession` to route a node's declared graph outputs to
  /// :cpp:func:`io_allocator` for the duration of that node's kernel
  /// invocation, then restore the execution allocator afterwards.
  ///
  /// @returns The previously active allocator, so the caller can restore it.
  RawBufferAllocator *SetActiveAllocator(RawBufferAllocator *allocator) {
    EXT_ENFORCE(allocator != nullptr, "RuntimeContext: active allocator must not be null.");
    RawBufferAllocator *previous = active_allocator_;
    active_allocator_ = allocator;
    kernel_ctx_.allocator = allocator;
    return previous;
  }

  /// Installs context-owned I/O and execution arenas when the corresponding
  /// external allocators were not supplied. RuntimeSession calls this before
  /// resolving or running any kernel. If a later plan requires a larger
  /// execution arena, the current arena is retained to keep existing
  /// allocation handles valid and a larger arena becomes active.
  void BindExecutionPlan(const ExecutionPlan &plan);

  /// Records, for the node currently being dispatched, which of its output
  /// slots produce a declared graph output (I/O role, ``true``) versus an
  /// intermediate (execution role, ``false``). Set by :cpp:class:`RuntimeSession`
  /// before each node's kernel runs so a kernel can allocate each output slot
  /// directly into its final arena through :cpp:func:`AllocatorForOutput` /
  /// :cpp:func:`MakeOutputTensor`, avoiding the post-hoc migration copy done by
  /// :cpp:func:`RuntimeSession::VerifyOutputAllocators` for a mixed-output node.
  /// An empty vector (the default, and the state after
  /// :cpp:func:`clear_output_slot_io_roles`) means no per-slot roles are known,
  /// so every slot falls back to the currently active allocator.
  void set_output_slot_io_roles(std::vector<bool> io_roles) {
    output_slot_io_roles_ = std::move(io_roles);
  }

  /// Clears the per-output-slot roles recorded by
  /// :cpp:func:`set_output_slot_io_roles`, restoring node-scoped routing.
  void clear_output_slot_io_roles() noexcept { output_slot_io_roles_.clear(); }

  /// Per-output-slot I/O roles recorded for the node currently being
  /// dispatched. See :cpp:func:`set_output_slot_io_roles`.
  const std::vector<bool> &output_slot_io_roles() const noexcept {
    return prepared_output_roles_ ? *prepared_output_roles_ : output_slot_io_roles_;
  }
  const std::vector<bool> *prepared_output_roles() const noexcept { return prepared_output_roles_; }
  void SetPreparedOutputRoles(const std::vector<bool> *roles) noexcept {
    prepared_output_roles_ = roles;
  }

  /// Returns the allocator a kernel should use to materialize output ``slot``
  /// of the node currently being dispatched. When per-slot roles have been
  /// recorded (see :cpp:func:`set_output_slot_io_roles`) and a dedicated I/O
  /// allocator is attached, a declared-output slot resolves to
  /// :cpp:func:`io_allocator` and every other slot to
  /// :cpp:func:`execution_allocator`. Otherwise it falls back to the currently
  /// active allocator, preserving node-scoped routing for kernels and slots
  /// without a recorded role.
  RawBufferAllocator *AllocatorForOutput(int slot) const noexcept {
    if (io_allocator_ != nullptr && slot >= 0 &&
        static_cast<size_t>(slot) < output_slot_io_roles().size()) {
      return output_slot_io_roles()[static_cast<size_t>(slot)] ? io_allocator_ : allocator_;
    }
    return active_allocator_;
  }

  /// Allocates an output tensor for ``slot`` of the node currently being
  /// dispatched, routing it directly to the arena implied by that slot's role
  /// (see :cpp:func:`AllocatorForOutput`). A kernel using this slot-aware form
  /// writes each output straight into its final arena, so a mixed-output node
  /// needs no promotion copy afterwards. Kernels that do not know their output
  /// slot may keep using the free ``MakeOutputTensor(dtype, shape, bytes,
  /// allocator)`` overload with :cpp:func:`allocator`.
  Tensor MakeOutputTensor(int slot, int32_t data_type, const Shape &shape, size_t n_bytes) {
    if (device_arena_) {
      if (inplace_inputs_ != nullptr) {
        Tensor reused;
        if (TryReuseDeviceInputBuffer(slot, data_type, shape, n_bytes, reused))
          return reused;
      }
      return MakeDeviceTensor(data_type, shape, n_bytes);
    }
    return MakeHostOutputTensor(slot, data_type, shape, n_bytes);
  }

  /// Allocates CPU metadata without using the device arena.
  Tensor MakeHostOutputTensor(int slot, int32_t data_type, const Shape &shape, size_t n_bytes) {
    EXT_ENFORCE_INVALID(!device_arena_ || allow_host_tensors_,
                        "RuntimeContext: enable allow_host_tensors for CPU metadata on device '",
                        symbolic::DeviceName(device_), "'.");
    RawBufferAllocator *allocator = AllocatorForOutput(slot);
    if (inplace_inputs_ != nullptr) {
      Tensor reused;
      if (TryReuseInputBuffer(slot, data_type, shape, n_bytes, allocator, reused))
        return reused;
    }
    return ONNX_LIGHT_NAMESPACE::core::runtime::MakeOutputTensor(data_type, shape, n_bytes,
                                                                 allocator);
  }

  /// Records, for the node being dispatched, the input whose buffer each output
  /// may reuse (``-1`` for none), or ``nullptr`` to disable in-place reuse.
  /// Host buffers and :cpp:class:`DeviceArena` storage both qualify.
  /// :cpp:class:`RuntimeSession` sets it only for kernels whose
  /// :cpp:func:`KernelBase::MayRunInPlace` accepts the planned reuse.
  void SetCurrentInPlaceInputs(const std::vector<int32_t> *inputs) noexcept {
    inplace_inputs_ = inputs;
  }
  const std::vector<int32_t> *current_inplace_inputs() const noexcept { return inplace_inputs_; }

  /**
   * Records an event in the shared log when events_enabled() is true.
   *
   * The caller supplies the action and payload. Sets the current node/subgraph
   * and allocator memory; preserves a supplied timestamp or sets it when zero.
   * Input/initializer node indices are -1/-2; removal events keep index -1.
   */
  void RecordEvent(RuntimeEvent event);
  /**
   * Reserves a writable tail for an exact graph-declared persistent input/output pair.
   *
   * Rejects a second attempt for the same binding in one invocation, including when
   * the first attempt declined because capacity is disabled or the layout is unsupported.
   */
  std::optional<PersistentTensor::AppendReservation>
  ReservePersistentAppend(const Tensor &past, const Shape &shape, size_t axis, int input_slot,
                          int output_slot);
  /** Records the completed append; PersistentValueState adopts it only if the entire run succeeds.
   */
  Tensor CommitPersistentAppend(int output_slot, PersistentTensor::AppendReservation reservation,
                                size_t initialized_bytes);

  /// Allocates a temporary/workspace tensor that never crosses the runtime
  /// boundary, always routing it through :cpp:func:`execution_allocator`
  /// regardless of which allocator is currently active. This is the
  /// ``AllocateTemporary`` half of the slot-aware allocation facade: while
  /// :cpp:class:`RuntimeSession` routes a declared-output node through
  /// :cpp:func:`io_allocator` (so :cpp:func:`allocator` reports the I/O arena as
  /// active), a kernel scratch buffer must still come from the execution arena.
  /// Using this overload keeps workspaces out of the I/O arena's retention
  /// budget, whereas allocating a workspace through
  /// ``MakeOutputTensor(dtype, shape, bytes, allocator())`` would pin it in the
  /// I/O arena for the duration of that node. When no execution allocator was
  /// supplied at construction time the tensor owns its bytes inline.
  /// With device_arena configured, storage is allocated from that arena instead.
  ///
  /// @returns A tensor of the requested type and shape whose storage is owned by
  ///          the execution arena (or inline when no execution allocator exists).
  Tensor MakeTemporaryTensor(int32_t data_type, const Shape &shape, size_t n_bytes) {
    if (async_workspaces_ != nullptr)
      return MakeSubmittedWorkspace(data_type, shape, n_bytes);
    if (device_arena_)
      return MakeDeviceTensor(data_type, shape, n_bytes);
    return ONNX_LIGHT_NAMESPACE::core::runtime::MakeOutputTensor(data_type, shape, n_bytes,
                                                                 allocator_);
  }

  /// Returns the configured device arena, or ``nullptr`` for host execution.
  const std::shared_ptr<DeviceArena> &device_arena() const noexcept { return device_arena_; }

  /// Number of symbolic tensor axes observed above their advisory maxima in this context.
  size_t dim_hint_overflows() const noexcept { return dim_hint_overflows_; }
  /// Largest buffer size successfully warmed by dimension-based planning in this context.
  size_t dim_preallocated_bytes() const noexcept { return dim_preallocated_bytes_; }

  /// Logical device the graph is evaluated on (see
  /// :cpp:member:`RuntimeContextOptions::device`). The C++ reference runtime
  /// only ships CPU kernels; :cpp:enumerator:`symbolic::Device::kUndefined`
  /// (the default) and :cpp:enumerator:`symbolic::Device::kCPU` both select
  /// the plain host dispatch entry. Any other device selects the
  /// device-qualified kernel entry, and :cpp:func:`RunNode` fails with a
  /// diagnostic naming the device when no kernel is registered for it.
  symbolic::Device device() const noexcept { return device_; }

  /// Explicit context-local functions consulted after the active model's
  /// session-local functions, before custom kernels and built-in dispatch.
  FunctionMap &functions() noexcept { return functions_; }
  const FunctionMap &functions() const noexcept { return functions_; }

  /// User-provided custom kernel registry consulted by
  /// :cpp:func:`RunNode` before the built-in :cpp:func:`KernelDispatchTable`.
  /// Keys are the canonical ``"<domain>:<op_type>"`` pair with an optional
  /// device suffix, as in :cpp:func:`KernelDispatchTable` (the default
  /// ONNX domain — the empty ``NodeProto::domain()`` — is normalised
  /// to ``"ai.onnx"``). A custom registration overrides any built-in
  /// entry with the same key, but model-local functions and the
  /// built-in control-flow operators (``If``, ``Loop``, ``Scan``,
  /// ``SequenceMap``) still take precedence.
  CustomKernelMap &custom_kernels() noexcept { return custom_kernels_; }
  const CustomKernelMap &custom_kernels() const noexcept { return custom_kernels_; }

  /// Registers a context-local factory with the same contract and device keys
  /// as :cpp:func:`core::runtime::RegisterKernelFn`. Local factories override
  /// global registrations and are inherited by subgraph/function contexts.
  /// Replacement affects future resolutions, not already-resolved kernels.
  /// Registry access must not race with registration or context copying.
  bool RegisterKernelFn(const std::string &domain, const std::string &op_type,
                        symbolic::Device device, NodeKernelFn fn, bool overwrite = true);
  /// Registers a local implementation and its accounting without changing global accounting.
  bool RegisterKernelFn(const std::string &domain, const std::string &op_type,
                        symbolic::Device device, KernelRegistration registration,
                        bool overwrite = true);

  /// Registers or replaces a custom kernel for ``(domain, op_type)``.
  /// Adapts the callback to a factory for this context's device.
  /// The empty domain is normalized to ``"ai.onnx"``. Native kernels with
  /// preparation or mutable state should use :cpp:func:`RegisterKernelFn`.
  void RegisterCustomKernel(const std::string &domain, const std::string &op_type,
                            CustomKernelFn fn);
  void RegisterCustomKernel(const std::string &domain, const std::string &op_type,
                            ContextualCustomKernelFn fn);

  /// Removes the custom kernel registered for ``(domain, op_type)``.
  /// Default-domain aliases are normalised to ``"ai.onnx"``; removes the entry for
  /// this context's device.
  /// Returns ``true`` when an entry was removed, ``false`` otherwise.
  bool UnregisterCustomKernel(const std::string &domain, const std::string &op_type);

  /// Removes every registered custom kernel.
  void ClearCustomKernels();

  /// Returns ``true`` if a tensor named ``name`` is currently held.
  bool Has(const std::string &name) const;
  bool Has(uint32_t slot) const noexcept { return Find<Tensor>(slot) != nullptr; }

  /// Returns ``true`` if any value category is stored under ``name``.
  bool HasValue(const std::string &name) const;
  bool HasValue(uint32_t slot) const noexcept {
    return slot < slots_.size() && slots_[slot].value.index() != 0;
  }

  /// Exchanges all value stores and their stable slot directory in constant time.
  /// Active node-slot bindings follow their directory.
  /// Execution allocators and diagnostics remain unchanged; allocator/resource
  /// references in the value stores move with those stores. Both contexts must
  /// keep any allocators/resources referenced by stored values alive until those
  /// values are restored or destroyed.
  void SwapValues(RuntimeContext &other) noexcept;

  /// Returns the name assigned to ``slot``.
  const std::string &ValueName(uint32_t slot) const;

  /// Returns the number of stable names registered in this context.
  size_t value_slot_count() const noexcept { return slots_.size(); }

  /// Returns a stable identity for this context's slot directory.
  uint64_t value_directory_identity() const noexcept { return value_directory_identity_.id; }

  /// Installs the pre-resolved slots of the node currently being dispatched.
  /// The vectors are owned by RuntimeSession's prepared kernel entry.
  void SetCurrentNodeValueSlots(const std::vector<uint32_t> *inputs,
                                const std::vector<uint32_t> *outputs,
                                const RuntimeSession *session = nullptr) noexcept {
    current_input_slots_ = inputs;
    current_output_slots_ = outputs;
    dispatch_session_ = session;
  }

  const RuntimeSession *dispatch_session() const noexcept { return dispatch_session_; }
  const std::vector<uint32_t> *current_input_slots() const noexcept { return current_input_slots_; }
  const std::vector<uint32_t> *current_output_slots() const noexcept {
    return current_output_slots_;
  }

  /// Returns a pre-resolved current-node input/output slot.
  uint32_t CurrentInputSlot(int index) const;
  uint32_t CurrentOutputSlot(int index) const;

  /// Removes any value stored under ``name``. Returns
  /// ``true`` if an entry was erased, ``false`` otherwise. When a tensor
  /// is erased a :cpp:class:`RuntimeEvent` with action
  /// :cpp:enumerator:`RuntimeEventAction::kRemove` is appended to the
  /// event log; nothing is logged when ``name`` is not present.
  bool Remove(const std::string &name);

  /// Removes the value held by the stable directory slot ``slot``.
  bool Remove(uint32_t slot);

  /// Inserts the tensor under ``name``. The name must not already
  /// be present in any value store; :cpp:func:`Put` supports overwriting.
  /// A :cpp:class:`RuntimeEvent` with action
  /// :cpp:enumerator:`RuntimeEventAction::kAdd` and the supplied ``kind``
  /// is appended to the event log on successful insertion. ``kind``
  /// defaults to :cpp:enumerator:`RuntimeEventKind::kInput`, which is
  /// the typical role of values seeded by the caller before running. A
  /// borrowed input remains zero-copy; its backing storage must outlive its
  /// use by this context.
  void Set(const std::string &name, Tensor tensor,
           RuntimeEventKind kind = RuntimeEventKind::kInput);
  void Set(uint32_t slot, Tensor tensor, RuntimeEventKind kind = RuntimeEventKind::kInput);

  /// Inserts or overwrites the tensor stored under ``name``. Appends a
  /// :cpp:class:`RuntimeEvent` describing the new state with action
  /// :cpp:enumerator:`RuntimeEventAction::kAdd` when ``name`` was absent
  /// and :cpp:enumerator:`RuntimeEventAction::kReplace` when an existing
  /// entry was overwritten. ``kind`` defaults to
  /// :cpp:enumerator:`RuntimeEventKind::kIntermediate`, the typical role
  /// of values written by node kernels through :cpp:func:`SetOutput`.
  /// Borrowed tensors remain zero-copy only when ``kind`` is
  /// :cpp:enumerator:`RuntimeEventKind::kInput`.
  /// Replaces any previous value category under the name. Callers must finish
  /// computing the result before publication invalidates references to the old value.
  void Put(const std::string &name, Tensor tensor,
           RuntimeEventKind kind = RuntimeEventKind::kIntermediate);

  /// Publishes a tensor, structure or encoded value, replacing any previous category.
  /// Routes tensors through Put to preserve allocator and event handling. Non-tensor
  /// values only emit a removal event when they replace an ordinary tensor.
  void PutValue(std::string name, RuntimeValue value,
                RuntimeEventKind kind = RuntimeEventKind::kIntermediate);
  void PutValue(uint32_t slot, RuntimeValue value,
                RuntimeEventKind kind = RuntimeEventKind::kIntermediate);
  const RuntimeValue &GetValue(const std::string &name) const;
  RuntimeValue &GetValue(const std::string &name);
  const RuntimeValue &GetValue(uint32_t slot) const;
  bool HasStructuredValue(const std::string &name) const;

  /**
   * Returns the tensor stored under ``name``.
   *
   * @throws std::out_of_range if ``name`` is not in the map.
   */
  const Tensor &Get(const std::string &name) const;
  Tensor &Get(const std::string &name);

  /// Returns the log shared by this context, its children and copies.
  /// Runtime recording serializes appends; direct access requires no concurrent recording,
  /// clearing or modification through another context.
  const RuntimeEventLog &events() const noexcept;
  RuntimeEventLog &events() noexcept;

  /// Empties the shared event log without changing any context's values.
  void ClearEvents() noexcept;
  /// Moves every recorded event out of this context's shared event log.
  RuntimeEventLog TakeEvents();
  /// Appends events to this context's shared event log.
  void AppendEvents(RuntimeEventLog events);

  /// Creates a fresh child context for executing a subgraph (e.g. the
  /// ``then_branch`` or ``else_branch`` of ``If``, or the ``body`` of
  /// ``Loop`` / ``Scan``). The child context inherits the parent's
  /// kernel context, execution and I/O allocators, function and local factory
  /// registries, value slots, verbosity, runtime parameters and
  /// event-logging flag so outer-scope values are visible inside the subgraph.
  /// :cpp:func:`current_subgraph`
  /// is set to ``(current_node_index(), attr_name)`` on the child.
  /// The subgraph's tensor writes remain local and do not pollute this context.
  /// Events and kernel usage recording share the parent's diagnostic state.
  ///
  /// Returns:
  ///   A new :cpp:class:`RuntimeContext` initialised for subgraph execution.
  RuntimeContext MakeSubgraphContext(const std::string &attr_name) const;

  /// Creates a fresh child context for executing a model-local function.
  /// The child inherits the parent's kernel context, allocator, function
  /// and local factory registries, event-logging flag, verbosity and runtime parameters,
  /// but starts without values so the function's formal inputs are bound
  /// explicitly by the caller.
  /// Events and kernel usage recording share the parent's diagnostic state.
  ///
  /// Returns:
  ///   A new :cpp:class:`RuntimeContext` initialised for function execution.
  RuntimeContext MakeFunctionContext() const;

  /// Creates an independent invocation with fresh allocators and diagnostics.
  /// Preserves the event-logging flag but starts with an empty, independent event log.
  RuntimeContext MakeIsolatedContext() const;

  /// Clears invocation values while preserving allocators, plans and diagnostics.
  /// Initializer views marked with :cpp:func:`MarkSeeded` are kept for the next run.
  void ResetInvocation() noexcept;

  /// Keeps the initializer view stored in ``slot`` across invocations on behalf of
  /// the session identified by ``owner``. Any later write or removal drops the mark.
  void MarkSeeded(uint32_t slot, uint64_t owner) noexcept {
    if (slot < slots_.size() && slots_[slot].value.index() != 0)
      slots_[slot].seed_owner = owner;
  }
  /// Returns the session identifier that seeded ``slot``, or zero.
  uint64_t SeedOwner(uint32_t slot) const noexcept {
    return slot < slots_.size() ? slots_[slot].seed_owner : 0;
  }

  /// Resets the per-invocation state so the context can be reused for a
  /// fresh run: clears all value stores, including the initializer views kept by
  /// :cpp:func:`ResetInvocation`, and the shared event log, and resets
  /// :cpp:func:`current_node_index` to ``-1``. The kernel context, registered model-local functions
  /// and custom kernels, the cached :cpp:class:`ExecutionPlan` instances and the
  /// :cpp:func:`events_enabled` / :cpp:func:`release_intermediates`
  /// settings are intentionally preserved, so the execution-plan cache
  /// is amortised across repeated runs of the same model.
  /// Kernel usage recording is preserved; :cpp:func:`ClearKernelUsage` clears it
  /// separately.
  void Clear() noexcept;

  /// Records a :cpp:enumerator:`RuntimeEventAction::kRunNode` event for
  /// ``node`` in the event log when :cpp:func:`events_enabled` is set.
  /// Summarizes a single kernel dispatch so callers can profile per-node
  /// execution from the event log alongside the tensor add/replace/remove
  /// records: ``timestamp_ns`` is set to ``start_time_ns`` (the wall-clock
  /// time at which the dispatch started) and ``duration_ns`` to its measured
  /// wall-clock duration in nanoseconds. ``domain`` / ``op_type`` identify the
  /// dispatched op and the node's input names are copied into the event. The
  /// invoke logic itself is inlined in :cpp:func:`RunNode` and
  /// :cpp:class:`RuntimeSession` so both the resolve-on-demand and the
  /// resolve-once execution paths log identically. The event also describes
  /// the node's output names, the types, shapes and sizes of its tensor inputs
  /// and outputs, ``start_allocated_bytes`` and ``thread_statistics``.
  /// :cpp:class:`NodeDispatchProfiler` measures the last two.
  void RecordRunNodeEvent(const NodeProto &node, const std::string &domain,
                          const std::string &op_type, int64_t start_time_ns, int64_t duration_ns,
                          int64_t start_allocated_bytes = 0,
                          const RuntimeThreadStatistics &thread_statistics = {},
                          int64_t start_arena_allocated_bytes = 0);

  /// Returns the live bytes that events report for this context's allocator
  /// (:cpp:var:`RuntimeEvent::allocated_bytes`), ``0`` without an allocator.
  int64_t EventAllocatedBytes() const noexcept;

  /// Returns the live bytes across the arenas that events report
  /// (:cpp:var:`RuntimeEvent::arena_allocated_bytes`).
  int64_t EventArenaAllocatedBytes() const noexcept;

  /// Returns the cached default :cpp:class:`ExecutionPlan` for ``graph``,
  /// building it on first use. The plan precomputes, for every node in
  /// ``graph``, the list of input names whose last reference falls at
  /// that node and that are not declared inputs / initializers /
  /// outputs of ``graph`` — i.e. the intermediates that may be removed
  /// from this context as soon as the node has finished executing.
  /// The plan is keyed by the address of ``graph`` and reused across
  /// subsequent runs of the same model, so the analysis is paid only
  /// once for the lifetime of this :cpp:class:`RuntimeContext`.
  const ExecutionPlan &GetExecutionPlan(const GraphProto &graph);

  /// Returns the cached default :cpp:class:`ExecutionPlan` for ``func``,
  /// building it on first use. Same caching semantics as the
  /// :cpp:class:`GraphProto` overload — the structural keep set
  /// consists of the function's declared inputs and outputs.
  const ExecutionPlan &GetExecutionPlan(const FunctionProto &func);

  /// Returns the root plan for ``model``, including nested graphs and local functions.
  ///
  /// The plan is cached under the root graph address so a later graph lookup
  /// reuses the model-wide value directory and arena capacity.
  /// This cache is default-only; session-selected planners do not use it.
  const ExecutionPlan &GetExecutionPlan(const ModelProto &model);

  /// Clears every cached :cpp:class:`ExecutionPlan`. Useful when the
  /// owning model has been mutated in place (rare).
  void ClearExecutionPlans() noexcept;

  /// Enables or disables the per-node release of unused intermediates
  /// performed by :cpp:class:`RuntimeSession` (used when running a
  /// model's graph, by :cpp:class:`SubgraphSession`, and every other
  /// node-list entry point). When enabled, a
  /// name whose last reference (declared input of a node, or captured
  /// input of a subgraph attribute) appears at node ``i`` is removed
  /// from its slot right after
  /// node ``i`` finishes — emitting a
  /// :cpp:enumerator:`RuntimeEventAction::kRemove` event when event
  /// logging is on. Graph / function outputs are always preserved.
  /// Disabled by default to keep intermediate values observable after
  /// the run (e.g. so callers can fetch any node output by name).
  void set_release_intermediates(bool enabled) noexcept { release_intermediates_ = enabled; }
  bool release_intermediates() const noexcept { return release_intermediates_; }

  /// Returns ``true`` if a sequence named ``name`` is currently held.
  bool HasSequence(const std::string &name) const;
  bool HasSequence(uint32_t slot) const noexcept { return Find<Sequence>(slot) != nullptr; }

  /// Inserts or overwrites the sequence stored under ``name``. The
  /// stored sequence's ``name`` field is updated to ``name``.
  /// Replaces any previous value category in the slot.
  void PutSequence(const std::string &name, Sequence sequence);
  void PutSequence(uint32_t slot, Sequence sequence);

  /// Removes the sequence stored under ``name`` if present. Returns
  /// ``true`` if an entry was erased, ``false`` otherwise.
  bool RemoveSequence(const std::string &name);

  /**
   * Returns the sequence stored under ``name``.
   *
   * @throws std::out_of_range if the slot does not contain a sequence.
   */
  const Sequence &GetSequence(const std::string &name) const;
  Sequence &GetSequence(const std::string &name);
  const Sequence &GetSequence(uint32_t slot) const;

  /// Returns ``true`` if a map named ``name`` is currently held.
  bool HasMap(const std::string &name) const;
  bool HasMap(uint32_t slot) const noexcept { return Find<Map>(slot) != nullptr; }

  /// Inserts or overwrites the map under ``name``, replacing any previous category.
  /// Only removal of an ordinary tensor is logged.
  void PutMap(std::string name, Map map);
  void PutMap(uint32_t slot, Map map);

  /// Removes the map stored under ``name`` if present.
  bool RemoveMap(const std::string &name);

  /**
   * Returns the map stored under ``name``.
   *
   * @throws std::out_of_range if ``name`` is not in the map store.
   */
  const Map &GetMap(const std::string &name) const;
  const Map &GetMap(uint32_t slot) const;

  /// Returns ``true`` if a shape named ``name`` is currently held.
  bool HasShape(const std::string &name) const;
  bool HasShape(uint32_t slot) const noexcept { return Find<Shape>(slot) != nullptr; }

  /// Inserts or overwrites the shape under ``name``, replacing any previous category.
  /// Only removal of an ordinary tensor is logged.
  void PutShape(std::string name, Shape shape);
  void PutShape(uint32_t slot, Shape shape);

  /// Removes the shape stored under ``name`` if present. Returns ``true`` if
  /// an entry was erased, ``false`` otherwise.
  bool RemoveShape(const std::string &name);

  /**
   * Returns the shape stored under ``name``.
   *
   * @throws std::out_of_range if ``name`` is not in the shape store.
   */
  const Shape &GetShape(const std::string &name) const;
  const Shape &GetShape(uint32_t slot) const;

private:
  friend class ValueSlotResolver;
  friend uint32_t BindValueSlot(RuntimeContext &rt, std::string_view name);
  uint32_t AppendValueSlot(std::string name);
  void BindExecutionPlan(const ExecutionPlan &plan, bool custom_execution);
  /// Stores a tensor; ``migrate`` copies host storage into the execution allocator.
  void PutTensor(uint32_t slot, Tensor tensor, RuntimeEventKind kind, bool migrate);
  Tensor MakeSubmittedWorkspace(int32_t data_type, const Shape &shape, size_t n_bytes);
  Tensor MakeDeviceTensor(int32_t data_type, const Shape &shape, size_t n_bytes) const;
  void ValidateTensorDevice(const Tensor &tensor) const {
    if (tensor.is_device_resident() ? tensor.device() != device_
                                    : (device_arena_ && !allow_host_tensors_))
      ThrowTensorDeviceMismatch(tensor);
  }
  [[noreturn]] void ThrowTensorDeviceMismatch(const Tensor &tensor) const;
  [[noreturn]] void ThrowEmptyTensorSlot(uint32_t slot) const;
  void ValidateValueDevices(const RuntimeValue &value, size_t depth = 0) const;
  void ValidateSequenceDevices(const Sequence &sequence) const;
  void ValidateMapDevices(const Map &map) const;
  void ValidateStoredValueDevices(uint32_t slot) const;
  /// Moves the buffer of the input planned for in-place reuse by ``output`` into
  /// ``result`` when it is an execution-arena allocation of exactly ``n_bytes``
  /// that nothing else retains, and leaves a read-only view in the input slot.
  bool TryReuseInputBuffer(int output, int32_t data_type, const Shape &shape, size_t n_bytes,
                           RawBufferAllocator *allocator, Tensor &result);
  /// Device counterpart of :cpp:func:`TryReuseInputBuffer`: shares the input's
  /// storage with ``result`` when it was allocated by ``device_arena_``, holds
  /// exactly ``n_bytes`` and no other tensor references it, and leaves a
  /// read-only device view in the input slot.
  bool TryReuseDeviceInputBuffer(int output, int32_t data_type, const Shape &shape, size_t n_bytes,
                                 Tensor &result);
  std::shared_ptr<DeviceArena> device_arena_;
  bool allow_host_tensors_ = false;
  friend class RuntimeSession;
  // Non-null only during inline asynchronous submission: keep scratch alive
  // and publish outputs without reading or moving their pending payloads.
  std::vector<std::shared_ptr<const void>> *async_workspaces_ = nullptr;
  friend void RunNode(const NodeProto &node, RuntimeContext &rt);
  size_t persistent_tensor_initial_capacity_ = 0;
  const RuntimeSession *persistent_session_ = nullptr;
  struct PersistentTensorBinding {
    uint32_t input;
    uint32_t output;
    const Tensor *input_view = nullptr;
    PersistentTensor::AppendLease append;
    std::optional<PersistentTensor> candidate;
  };
  // Created only for feedback execution; child contexts do not inherit permissions.
  std::shared_ptr<std::vector<PersistentTensorBinding>> persistent_tensors_;

  /// Fills ``ev.allocated_bytes`` / ``ev.peak_bytes`` from the currently
  /// attached allocator (:cpp:func:`RawBufferAllocator::TotalAllocatedSize`
  /// and :cpp:func:`RawBufferAllocator::PeakAllocatedSize`). Leaves both at
  /// ``0`` when no allocator is attached.
  void StampAllocatorMemory(RuntimeEvent &ev) const noexcept;
  /// Returns the host allocator, the I/O allocator (owned or caller-supplied)
  /// and the scheduled I/O arena, each once; the other entries are null.
  std::array<const RawBufferAllocator *, 3> DistinctHostArenas() const noexcept;

  /// Owns the fixed-capacity arena installed from an ExecutionPlan when the
  /// caller did not provide an allocator. Declared before value containers so
  /// it outlives every allocator-backed value.
  std::shared_ptr<ExecutionArena> execution_arena_owner_;
  /// Registers this context (and its copies) as a current user of the execution arena.
  struct ExecutionArenaLease {
    explicit ExecutionArenaLease(std::shared_ptr<ExecutionArena> a) : arena(std::move(a)) {
      arena->AddUser();
    }
    ExecutionArenaLease(const ExecutionArenaLease &) = delete;
    ExecutionArenaLease &operator=(const ExecutionArenaLease &) = delete;
    ~ExecutionArenaLease() { arena->RemoveUser(); }
    std::shared_ptr<ExecutionArena> arena;
  };
  std::shared_ptr<ExecutionArenaLease> execution_arena_lease_;
  /// Shares the execution arena of this context with a child and registers the child as a user.
  void ShareExecutionArena(RuntimeContext &child) const;
  /// Holds a lease exactly when the current allocator is the execution arena.
  void UpdateExecutionArenaLease();
  std::vector<std::shared_ptr<ExecutionArena>> retired_execution_arena_owners_;
  std::optional<ArenaRetention> arena_retention_;
  size_t arena_retention_cap_ = 0;
  std::optional<ArenaRetention> io_arena_retention_;
  size_t io_arena_retention_cap_ = 0;
  /// Owns host scratch for custom execution and, absent an external allocator,
  /// backs intermediates whose lifetimes are not bounded by the sequential plan.
  std::shared_ptr<IOArena> scheduled_arena_owner_;
  /// Owns the growable I/O arena installed when the caller did not provide one.
  std::shared_ptr<IOArena> io_arena_owner_;
  struct Slot {
    std::string name;
    SlotValue value;
    bool retained = false;
    /// Identifies the session whose initializer view survives ResetInvocation; zero otherwise.
    uint64_t seed_owner = 0;
  };
  /// Stores slots in fixed-size chunks so that appending bindings never invalidates
  /// references to existing values while indexing stays a shift and a mask.
  class SlotStorage {
  public:
    static constexpr size_t kChunkBits = 6;
    static constexpr size_t kChunkSize = size_t{1} << kChunkBits;

    SlotStorage() = default;
    SlotStorage(const SlotStorage &other) { *this = other; }
    SlotStorage &operator=(const SlotStorage &other) {
      if (this == &other)
        return *this;
      chunks_.clear();
      size_ = 0;
      for (const auto &slot : other)
        push_back(slot);
      return *this;
    }
    SlotStorage(SlotStorage &&) noexcept = default;
    SlotStorage &operator=(SlotStorage &&) noexcept = default;

    void swap(SlotStorage &other) noexcept {
      chunks_.swap(other.chunks_);
      std::swap(size_, other.size_);
    }
    size_t size() const noexcept { return size_; }
    Slot &operator[](size_t i) noexcept { return chunks_[i >> kChunkBits][i & (kChunkSize - 1)]; }
    const Slot &operator[](size_t i) const noexcept {
      return chunks_[i >> kChunkBits][i & (kChunkSize - 1)];
    }
    void push_back(Slot slot) {
      if ((size_ & (kChunkSize - 1)) == 0)
        chunks_.push_back(std::make_unique<Slot[]>(kChunkSize));
      (*this)[size_] = std::move(slot);
      ++size_;
    }

    template <class Owner, class Ref> class Iterator {
    public:
      Iterator(Owner *owner, size_t index) noexcept : owner_(owner), index_(index) {}
      Ref operator*() const noexcept { return (*owner_)[index_]; }
      Iterator &operator++() noexcept {
        ++index_;
        return *this;
      }
      bool operator!=(const Iterator &other) const noexcept { return index_ != other.index_; }

    private:
      Owner *owner_;
      size_t index_;
    };
    Iterator<SlotStorage, Slot &> begin() noexcept { return {this, 0}; }
    Iterator<SlotStorage, Slot &> end() noexcept { return {this, size_}; }
    Iterator<const SlotStorage, const Slot &> begin() const noexcept { return {this, 0}; }
    Iterator<const SlotStorage, const Slot &> end() const noexcept { return {this, size_}; }

  private:
    std::vector<std::unique_ptr<Slot[]>> chunks_;
    size_t size_ = 0;
  };
  SlotStorage slots_;
  StructTypeCatalogue struct_type_catalogue_;
  std::shared_ptr<const QuantizationParameterCatalogue> quantization_parameters_;
  KernelContext kernel_ctx_;
  FunctionMap functions_;
  CustomKernelMap custom_kernels_;
  std::shared_ptr<KernelUsageState> kernel_usage_;
  std::shared_ptr<EventState> events_;
  struct ValueDirectoryIdentity {
    ValueDirectoryIdentity();
    ValueDirectoryIdentity(const ValueDirectoryIdentity &);
    ValueDirectoryIdentity &operator=(const ValueDirectoryIdentity &);
    uint64_t id;
  };
  ValueDirectoryIdentity value_directory_identity_;
  const std::vector<uint32_t> *current_input_slots_ = nullptr;
  const std::vector<uint32_t> *current_output_slots_ = nullptr;
  const std::vector<int32_t> *inplace_inputs_ = nullptr;
  const RuntimeSession *dispatch_session_ = nullptr;
  bool events_enabled_ = false;
  int verbose_ = 0;
  /// Non-owning view on the CPU executor leased by the running session.
  CpuExecutor *cpu_executor_ = nullptr;
  bool release_intermediates_ = false;
  int64_t current_node_index_ = -1;
  /// Index of the control-flow node in the parent graph currently being
  /// executed (see :cpp:func:`set_current_subgraph`). ``-1`` for the
  /// top-level graph.
  int64_t current_subgraph_node_index_ = -1;
  /// Attribute name of the subgraph currently being executed (see
  /// :cpp:func:`set_current_subgraph`). Empty for the top-level graph;
  /// set to ``"body"``, ``"then_branch"``, ``"else_branch"``, etc. when
  /// running a control-flow body subgraph.
  std::string current_subgraph_attr_name_;
  /// Lazily-populated cache of :cpp:class:`ExecutionPlan` instances
  /// keyed by the address of the :cpp:class:`GraphProto` /
  /// :cpp:class:`FunctionProto` they describe. Built on first use by
  /// :cpp:func:`GetExecutionPlan` and reused across subsequent runs of
  /// the same model.
  std::unordered_map<const void *, ExecutionPlan> execution_plans_;
  /// Allocator for :cpp:struct:`RawBuffer` instances. It may be null only
  /// before an allocator-less context is bound to its first ExecutionPlan;
  /// every RuntimeSession installs it before kernel resolution. Backs run-local
  /// intermediates and kernel workspaces; see :cpp:func:`execution_allocator`.
  RawBufferAllocator *allocator_ = nullptr;
  /// Optional dedicated allocator for values crossing the runtime boundary.
  /// Non-owning; ``nullptr`` when no I/O allocator has been attached. See
  /// :cpp:func:`io_allocator`.
  RawBufferAllocator *io_allocator_ = nullptr;
  /// Allocator currently reported by :cpp:func:`allocator`, switched by
  /// :cpp:func:`SetActiveAllocator`. Defaults to :cpp:var:`allocator_`.
  RawBufferAllocator *active_allocator_ = nullptr;
  size_t dim_hint_overflows_ = 0;
  size_t dim_preallocated_bytes_ = 0;
  /// Store shared by the root session and every nested invocation context.
  std::shared_ptr<ValueStore> value_store_;
  /// Per-output-slot I/O roles for the node currently being dispatched, set by
  /// :cpp:class:`RuntimeSession` before each kernel runs. Empty when no roles
  /// are known. See :cpp:func:`set_output_slot_io_roles`.
  std::vector<bool> output_slot_io_roles_;
  const std::vector<bool> *prepared_output_roles_ = nullptr;
  /// Logical device the graph is evaluated on. See :cpp:func:`device`.
  symbolic::Device device_ = symbolic::Device::kUndefined;
};

/// Resolves names at a named API boundary, not during prepared node dispatch.
uint32_t FindValueSlot(const RuntimeContext &rt, std::string_view name) noexcept;
uint32_t BindValueSlot(RuntimeContext &rt, std::string_view name);

/// Temporary reverse directory for preparing many bindings in one pass.
class ValueSlotResolver {
public:
  explicit ValueSlotResolver(RuntimeContext &rt, size_t additional_names = 0);
  uint32_t Bind(std::string_view name);

private:
  RuntimeContext &rt_;
  std::unordered_map<std::string_view, uint32_t> slots_;
};

/**
 * Measures one node dispatch and records its
 * :cpp:enumerator:`RuntimeEventAction::kRunNode` event.
 *
 * Inactive unless :cpp:func:`RuntimeContext::events_enabled` is set. While
 * active, it captures the dispatch start time and the live allocator bytes, and
 * installs a node-local collector for the lifetime of the profiler. That
 * collector gathers the parallel regions of the node and forwards them to the
 * collector previously installed on the calling thread, if any, so a collector
 * shared with other sessions is never read. Construct it on the dispatching thread right
 * before the kernel runs and call :cpp:func:`Record` once the kernel returns.
 */
class NodeDispatchProfiler {
public:
  explicit NodeDispatchProfiler(RuntimeContext &rt);
  ~NodeDispatchProfiler();

  NodeDispatchProfiler(const NodeDispatchProfiler &) = delete;
  NodeDispatchProfiler &operator=(const NodeDispatchProfiler &) = delete;

  /// Returns whether the dispatch is being measured.
  bool active() const noexcept { return active_; }

  /// Records the ``kRunNode`` event of ``node``; does nothing when inactive.
  void Record(const NodeProto &node, const std::string &domain, const std::string &op_type);

  /// Number of regions a node-local collector can store; others are counted as dropped.
  static constexpr size_t kNodeRegionCapacity = 256;

private:
  RuntimeThreadStatistics ThreadStatistics() const;

  RuntimeContext &rt_;
  bool active_ = false;
  int64_t start_time_ns_ = 0;
  std::chrono::steady_clock::time_point start_{};
  int64_t start_allocated_bytes_ = 0;
  int64_t start_arena_allocated_bytes_ = 0;
  uint64_t parent_region_id_ = 0;
  std::thread::id thread_id_{};
  std::unique_ptr<ParallelRegionCollector> collector_;
  std::optional<ParallelRegionCollectorScope> scope_;
};

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
