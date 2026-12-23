// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#ifndef ONNX_LIGHT_ONNX_CORE_RUNTIME_KERNEL_CONTEXT_H
#define ONNX_LIGHT_ONNX_CORE_RUNTIME_KERNEL_CONTEXT_H

// Note: this header intentionally does NOT include
// ``onnx_core/backend_test/test_case.h``, even though that header also needs
// ``KernelContext``/``OpsetId``: ``test_case.h`` itself includes this
// file, and pulling it in here would create a circular ``#include`` that
// silently truncates whichever of the two happens to be entered first
// (relying on include order for correctness).
#include "onnx_core/shapes/peak_memory.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE {

// Kernels retain non-owning node and function references.
class NodeProto;
class FunctionProto;

namespace core::runtime {

class RawBufferAllocator;

// Forward declaration: ``KernelBase::Run`` takes ``RuntimeContext &`` by
// reference, so a forward declaration is sufficient and avoids a circular
// include (``runtime_context.h`` includes this header).
class RuntimeContext;
class ValueStore;
struct KernelTuningKey;
struct KernelTuningParameters;

/// Describes peak live bytes needed by one preparation, excluding the existing store.
struct KernelPreparationMemory {
  size_t source_bytes = 0;
  size_t temporary_bytes = 0;
  size_t prepared_bytes = 0;
};

/// Describes preparation work without exposing kernel-borrowing executable callables.
struct KernelPreparationInfo {
  size_t index = 0;
  std::vector<std::string> source_inputs;
  /// Sources replaced for every inference shape after successful preparation.
  std::vector<std::string> consumed_inputs;
  std::string representation;
  std::vector<std::string> output_slots;
  std::vector<size_t> dependencies;
  bool awaits_runtime_tuning = false;
};

/**
 * Declares immutable work without accessing source payloads.
 *
 * Callables borrow their kernel and model, which outlive the session's work.
 * Dependencies are preceding indices in the enclosing session's declaration list.
 * Execution must publish complete outputs only after successful computation.
 */
struct KernelPreparation {
  KernelPreparationInfo info;
  std::function<KernelPreparationMemory(const RuntimeContext &)> estimate_memory;
  std::function<void(RuntimeContext &)> execute;
  /// Confirms that all consumed_inputs were replaced, including zero-new-byte cache hits.
  std::function<bool()> sources_consumed;
};

/// Immutable opset imports owned by a model or function session.
using OpsetImports = std::unordered_map<std::string, int64_t>;

/**
 * Name-keyed map of model-local :cpp:type:`FunctionProto` definitions.
 *
 * Keys are the canonical ``"<domain>:<op_type>:<overload>"`` triple with the
 * default ONNX domain normalized to ``"ai.onnx"``. Values are non-owning
 * pointers into a caller-owned model.
 */
using FunctionMap = std::unordered_map<std::string, const FunctionProto *>;

/**
 * Lightweight opset identifier used by the backend test library.
 *
 * Mirrors the (domain, version) pair carried by ``OperatorSetIdProto`` but
 * keeps the public API of this library independent from the proto type so
 * test cases can be declared without touching the proto wire format.
 */
struct OpsetId {
  std::string domain;
  int64_t version = 0;

  OpsetId() = default;
  OpsetId(std::string domain_, int64_t version_) : domain(std::move(domain_)), version(version_) {}
};

/// Builds an :ref:`OpsetId` for the default ai.onnx domain (empty string).
inline OpsetId DefaultOpset(int64_t version) { return OpsetId(std::string(), version); }

/**
 * Construction-time context passed to backend test kernel classes.
 *
 * Kernels are implemented as classes whose constructor takes a single
 * ``KernelContext`` argument. The context bundles the opset against which
 * the kernel must behave so the same kernel class can specialize its
 * computation (or perform opset-specific validation) without changing
 * its call sites.
 *
 * Only the ``opset`` field is exposed today; new construction-time inputs
 * (for example a device descriptor or an allocator) can be added later as
 * additional fields without breaking existing kernel classes.
 */
struct KernelContext {
  /// Opset against which the kernel must behave (domain + version).
  OpsetId opset;

  /// Allocator kernels must use to acquire the raw byte storage of the
  /// tensors they return, so no result buffer is allocated outside the
  /// runtime context. ``nullptr`` when the owning
  /// :cpp:class:`RuntimeContext` has no allocator attached (the default),
  /// in which case results fall back to inline ``std::vector`` storage.
  /// Initialized from the allocator supplied to :cpp:class:`RuntimeContext`.
  RawBufferAllocator *allocator = nullptr;
  /// Effective model/function imports. Borrowed from the owning session.
  const OpsetImports *opset_imports = nullptr;
  /// Effective model-local functions. Borrowed from the owning model session.
  const FunctionMap *model_functions = nullptr;
  /// Single-consumer, non-output initializers whose owner explicitly permits retirement.
  /// Borrowed from the session; null for ordinary borrowed-model sessions.
  const std::unordered_set<std::string> *consumable_inputs = nullptr;

  KernelContext() = default;
  explicit KernelContext(OpsetId opset_, RawBufferAllocator *allocator_ = nullptr,
                         const OpsetImports *opset_imports_ = nullptr,
                         const FunctionMap *model_functions_ = nullptr)
      : opset(std::move(opset_)), allocator(allocator_), opset_imports(opset_imports_),
        model_functions(model_functions_) {}
};

/**
 * Base class for every kernel.
 *
 * Each concrete kernel class derives from ``KernelBase`` so it inherits
 * ownership of the construction-time ``KernelContext``. Derived kernels access
 * the context through the protected ``ctx_`` member and typically inherit
 * ``KernelBase``'s constructor via ``using KernelBase::KernelBase;``, which
 * preserves the ``explicit`` qualifier on the single-argument constructor.
 *
 * ``ctx_`` is stored by value so a kernel remains independent of the
 * caller-owned ``KernelContext`` after construction. Backend-test builders
 * construct short-lived contexts and kernels only while materializing
 * reference outputs.
 *
 * ``KernelBase`` is also the runtime dispatch interface: it exposes a virtual
 * :cpp:func:`Run` that the runtime (:cpp:func:`RunNode` /
 * :cpp:class:`RuntimeSession`) calls once per node. Each dispatch-registered
 * kernel overrides :cpp:func:`Run` to read the node's current inputs from
 * prepared slots, invoke its own ``operator()`` and store the produced
 * outputs back. The node the kernel runs for is attached once (during kernel
 * resolution) via :cpp:func:`set_node`; the owning graph / execution plan
 * outlives the kernel, so the stored pointer stays valid for the kernel's life.
 * The default :cpp:func:`Run` throws — only kernels registered in the dispatch
 * table (and the control-flow / custom kernels) override it.
 *
 * Centralizing the context member here keeps every kernel class consistent,
 * makes it trivial to extend the construction-time interface (e.g. by
 * adding new fields to ``KernelContext``), and avoids a repeated
 * boilerplate ``KernelContext ctx_;`` member in each kernel.
 */
class KernelBase {
public:
  explicit KernelBase(const KernelContext &ctx);
  KernelBase(const KernelBase &other);
  KernelBase(KernelBase &&other) noexcept;
  KernelBase &operator=(const KernelBase &) = default;
  KernelBase &operator=(KernelBase &&) noexcept = default;
  virtual ~KernelBase();

  /// Returns the number of kernel instances constructed in this process.
  static uint64_t ConstructionCountForTesting();

  /// Returns the number of kernel instances currently alive in this process.
  static int64_t LiveInstanceCountForTesting();

  /// Attaches the node this kernel runs for. Called once at kernel-resolution
  /// time; the node outlives the kernel.
  void set_node(const NodeProto &node) { node_ = &node; }

  /// Retains implementation-specific accounting independently of subsequent registrations.
  void set_peak_memory(shapes::ComputePeakMemoryNodeFn fn) { peak_memory_ = std::move(fn); }

  /// Returns this implementation's additional memory, not the current global estimate.
  shapes::PeakMemoryEstimate
  ComputePeakMemory(symbolic::Device device,
                    const std::vector<symbolic::SymShape> &input_shapes) const;

  /// Runs the kernel for its node (see :cpp:func:`set_node`) against the
  /// current state of ``rt``: reads the node's current inputs, computes and
  /// writes the outputs back. Safe to call repeatedly. The default throws;
  /// every dispatch-registered kernel overrides it.
  virtual void Run(RuntimeContext &rt);

  /**
   * Returns whether output ``output_index`` may be written into the buffer of
   * input ``input_index`` (the onnxruntime ``MayInplace`` contract).
   *
   * When the execution plan reuses that input in place and this method returns
   * ``true``, :cpp:func:`RuntimeContext::MakeOutputTensor` with the output index
   * hands the input buffer to the output, and the input becomes a read-only view
   * of the same bytes until the plan releases it. A kernel returning ``true``
   * must allocate that output once through the slot-aware
   * :cpp:func:`RuntimeContext::MakeOutputTensor`, keep it as the node result, and
   * never read an input element after writing the output element it overlaps.
   * The default returns ``false``, so every output gets its own buffer.
   */
  virtual bool MayRunInPlace(int input_index, int output_index) const noexcept;

  /**
   * Returns the tuning key for this implementation and ``element_type``.
   *
   * The default returns an undefined key, indicating that the kernel has no
   * tuning schema. Tunable kernels override this together with
   * :cpp:func:`Configure`.
   */
  virtual KernelTuningKey TuningKey(int32_t element_type) const;

  /**
   * Returns the node input whose element type selects the tuning key.
   *
   * The default ``-1`` preserves generic first-available-input selection.
   * Kernels whose control input has a different type override this with the
   * zero-based index of the data input that determines their implementation.
   */
  virtual int32_t TuningInputIndex() const noexcept;

  /**
   * Validates and copies resolved parameters into this kernel's typed,
   * immutable configuration.
   *
   * Called at most once, while a :cpp:class:`RuntimeSession` initializes the
   * kernel and before its first :cpp:func:`Run`.
   */
  virtual void Configure(const KernelTuningParameters &parameters);

  /// Returns whether this node consumes an immutable input it can prepare.
  virtual bool HasPreparations(const std::unordered_set<std::string> &immutable_inputs) const;

  /**
   * Appends declarations for immutable inputs without reading their payloads.
   *
   * The default does nothing. Kernels override this hook when they can transform
   * immutable values into a session-owned execution format. Nested graph and
   * model-local function sessions share ``store`` with their root session.
   */
  virtual void DeclarePreparations(const std::unordered_set<std::string> &immutable_inputs,
                                   std::vector<KernelPreparation> &preparations);

protected:
  KernelContext ctx_;

  /// The node this kernel was built for, or ``nullptr`` when the kernel is used
  /// directly (e.g. in tests) without being resolved through the dispatch path.
  const NodeProto *node_ = nullptr;
  shapes::ComputePeakMemoryNodeFn peak_memory_;
};

} // namespace core::runtime
} // namespace ONNX_LIGHT_NAMESPACE

#endif // ONNX_LIGHT_ONNX_CORE_RUNTIME_KERNEL_CONTEXT_H
