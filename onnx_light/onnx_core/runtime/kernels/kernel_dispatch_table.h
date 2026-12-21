// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <memory>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "onnx_core/runtime/memory/simple_sequence.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_proto/onnx.h"

/**
 * @file kernel_dispatch_table.h
 * @brief Per-(domain, op_type) dispatch table used by
 *        :cpp:func:`RunNode` / :cpp:class:`RuntimeSession` to resolve each
 *        ``NodeProto`` to a matching kernel factory.
 *
 * The generic dispatch mechanism (this file, :cpp:class:`RuntimeContext`,
 * :cpp:func:`RunNode`, ...) lives in ``onnx_core`` so it has no
 * dependency on any particular set of operator kernels. The concrete
 * kernel implementations for every standard ONNX operator remain in
 * ``onnx_kernels`` and register themselves here via
 * :cpp:func:`RegisterKernelFn` instead of being hard-coded in this
 * table, which keeps the ``onnx_core`` -> ``onnx_kernels`` dependency
 * direction from ever being introduced.
 */

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

/// Adapts a callback to a factory without copying or serializing the node.
/// Each resolution copies the callable into a fresh session-owned KernelBase.
NodeKernelFn MakeCustomKernelFactory(CustomKernelFn fn);
NodeKernelFn MakeCustomKernelFactory(ContextualCustomKernelFn fn);

/**
 * Adapts a backend kernel to the lifetime of a :cpp:class:`RuntimeSession`.
 *
 * ``ExecutionScope`` remains backend-defined: constructing it from the active
 * :cpp:class:`RuntimeContext` installs any backend-specific executor bridge
 * for the duration of one kernel invocation. Keeping that policy outside
 * ``onnx_core`` lets downstream libraries reuse the session factory without
 * introducing a dependency from ``onnx_core`` to a concrete backend.
 */
template <typename Kernel, typename ExecutionScope> class SessionKernel final : public Kernel {
  static_assert(std::is_base_of_v<KernelBase, Kernel>,
                "Session kernels must derive from KernelBase.");
  static_assert(std::is_constructible_v<Kernel, const KernelContext &>,
                "Session kernels must be constructible from KernelContext.");
  static_assert(std::is_constructible_v<ExecutionScope, RuntimeContext &>,
                "Execution scopes must be constructible from RuntimeContext.");

public:
  SessionKernel(const NodeProto &node, const KernelContext &kernel_context)
      : Kernel(kernel_context) {
    this->set_node(node);
  }

  void Run(RuntimeContext &rt) override {
    ExecutionScope scope(rt);
    Kernel::Run(rt);
  }
};

/**
 * Builds a backend kernel adapted to the active runtime session.
 *
 * ``Kernel`` supplies the operator implementation and ``ExecutionScope``
 * installs the backend-specific executor bridge while the kernel runs.
 *
 * Returns:
 *   The ready-to-run kernel owned through :cpp:class:`KernelBase`.
 */
template <typename Kernel, typename ExecutionScope>
std::unique_ptr<KernelBase> MakeSessionKernel(const NodeProto &node,
                                              const KernelContext &kernel_context) {
  return std::make_unique<SessionKernel<Kernel, ExecutionScope>>(node, kernel_context);
}

/**
 * Signature of the ``SequenceMap`` output-packing callback: given the
 * input sequence (whose length sets the iteration count) and the
 * per-iteration body outputs (``body_outputs_per_iter[k][i]`` is body
 * output ``k`` at iteration ``i``), returns the ``M`` assembled output
 * sequences. Registered by ``onnx_kernels`` (``kernel::SequenceMap``)
 * so that :cpp:func:`RunNode`'s ``SequenceMap`` orchestration (which
 * must live in ``onnx_core`` since it recursively drives a
 * :cpp:class:`RuntimeSession`) never has to include an ``onnx_kernels``
 * header directly.
 */
using SequenceMapPackFn =
    std::function<Sequences(RuntimeContext &rt, const Sequence &input_sequence,
                            const std::vector<Tensors> &body_outputs_per_iter)>;

/**
 * Returns the ``(normalised_domain, op_type) -> NodeKernelFn`` factory
 * dispatch table. Empty until kernel libraries (e.g. ``onnx_kernels``)
 * populate it via :cpp:func:`RegisterKernelFn`.
 */
const std::unordered_map<std::string, NodeKernelFn> &KernelDispatchTable();

/// Registers a factory usable on any GPU without host access to device buffers.
/// Registers independently of the CPU entry; exact device registrations take precedence.
bool RegisterDeviceAgnosticKernelFn(const std::string &domain, const std::string &op_type,
                                    NodeKernelFn fn);

/// Registers a canonical metadata-only factory that takes precedence on every device.
bool RegisterDeviceIndependentKernelFn(const std::string &domain, const std::string &op_type,
                                       NodeKernelFn fn);

/// Finds the factory for a normalized dispatch key and execution device.
const NodeKernelFn *FindKernelFn(const std::string &key, symbolic::Device device);

/// Marks the built-in ONNX Constant factory as replaceable by seeding a literal.
NodeKernelFn MakeLiteralConstantFactory(NodeKernelFn factory);

/// Returns whether a registered factory permits seeding ONNX Constant literals.
bool SupportsLiteralConstant(const NodeKernelFn &factory);

/**
 * Registers (or replaces) the kernel factory for the identifier
 * (@p domain, @p op_type, @p device) in the shared
 * :cpp:func:`KernelDispatchTable`.
 *
 * Use an empty string for @p domain to denote the default ONNX domain
 * (normalised to :cpp:var:`kDefaultOnnxDomain`). @p device is part of the
 * identifier so that a distinct kernel can be registered per device;
 * :cpp:enumerator:`symbolic::Device::kCPU` (and
 * :cpp:enumerator:`symbolic::Device::kUndefined`) denote the default host
 * entry. Intended to be called once per operator during static
 * initialization by kernel libraries that must not be linked into
 * ``onnx_core`` (e.g. ``onnx_kernels``); see
 * ``onnx_kernels::RegisterKernelFunctions``.
 *
 * When @p overwrite is ``true`` (the default) an existing entry for the same
 * identifier is replaced. Pass ``false`` to register the factory only if no
 * kernel is registered for that identifier yet; this lets bulk built-in
 * registration (``onnx_kernels::RegisterKernelFunctions``) run *without*
 * clobbering an override that a downstream library (e.g. ``onnx-light-cpu``)
 * installed earlier, so a custom kernel wins regardless of the order in which
 * the two registrations happen. Explicit per-operator overrides keep the
 * default ``overwrite = true`` so they always take precedence over the
 * built-ins.
 *
 * Replacement affects future resolutions only. Existing sessions retain
 * their kernels. Registry mutation must not overlap resolution on any thread;
 * separate sessions may run concurrently if their kernels do not share
 * mutable state. Concurrent runs on the same session are not supported.
 *
 * @param domain    The operator domain (``""`` or ``"ai.onnx"`` for standard ONNX).
 * @param op_type   The ONNX operator type name (e.g. ``"Abs"``).
 * @param device    The device the kernel runs on (e.g. :cpp:enumerator:`symbolic::Device::kCPU`).
 * @param fn        The factory implementing kernel construction for this operator.
 * @param overwrite Whether to replace an existing entry (``true``, default) or
 *                  keep it and ignore @p fn when one already exists (``false``).
 * @return ``true`` when @p fn was stored, ``false`` when an existing entry was
 *         kept because @p overwrite was ``false``.
 */
bool RegisterKernelFn(const std::string &domain, const std::string &op_type,
                      symbolic::Device device, NodeKernelFn fn, bool overwrite = true);

/**
 * Registers a factory and its matching estimator together. A refused registration
 * changes neither registry. Success replaces global shape-only accounting and
 * retains the estimator on each future resolved kernel. An empty estimator,
 * including through a bare factory-only registration, selects zero additional memory.
 * Factories produced by MakeKernelFactory retain their associated estimator,
 * including when copied from KernelDispatchTable and registered again.
 * Existing sessions retain their resolved implementation and accounting.
 * Standalone shape-estimator registration is independent and should not be used
 * to replace accounting for an implementation registered through this contract.
 */
bool RegisterKernelFn(const std::string &domain, const std::string &op_type,
                      symbolic::Device device, KernelRegistration registration,
                      bool overwrite = true);

/**
 * Returns the process-wide (global) custom-kernel registry consulted by
 * :cpp:func:`RunNode` / :cpp:class:`RuntimeSession` during kernel resolution.
 *
 * Global custom kernels complement the per-:cpp:class:`RuntimeContext`
 * registry (:cpp:func:`RuntimeContext::RegisterCustomKernel`): they let a
 * caller install a kernel once and have every :cpp:class:`RuntimeContext`
 * pick it up, rather than registering it on each context separately.
 * Resolution precedence is: model-local functions, built-in control-flow
 * operators, per-context custom kernels, **global custom kernels**, then the
 * built-in :cpp:func:`KernelDispatchTable`. A per-context registration for the
 * same ``(domain, op_type)`` therefore overrides the global one.
 *
 * Keys are the canonical ``"<domain>:<op_type>"`` pair (the default ONNX
 * domain — the empty ``NodeProto::domain()`` — is normalised to
 * :cpp:var:`kDefaultOnnxDomain`).
 *
 * Like the built-in :cpp:func:`KernelDispatchTable`, this registry is a plain
 * process-wide singleton and is **not** synchronised: register / unregister
 * global kernels before starting concurrent :cpp:func:`RunNode` /
 * :cpp:class:`RuntimeSession::Run` calls (e.g. during start-up), not while
 * other threads are resolving nodes.
 */
const CustomKernelMap &GlobalCustomKernels();

/**
 * Registers (or replaces) a process-wide (global) custom kernel for
 * (@p domain, @p op_type) in :cpp:func:`GlobalCustomKernels`. The empty
 * domain is normalised to :cpp:var:`kDefaultOnnxDomain`. Unlike
 * :cpp:func:`RegisterKernelFn` (which registers a per-device kernel
 * *factory*), @p fn keeps the simple "run the whole node now" contract of
 * :cpp:type:`CustomKernelFn`. Registration converts it to a
 * :cpp:type:`NodeKernelFn`; each resolution creates a new session-owned
 * adapter retaining the callable and a non-owning pointer to the node.
 */
void RegisterGlobalCustomKernel(const std::string &domain, const std::string &op_type,
                                CustomKernelFn fn);
void RegisterGlobalCustomKernel(const std::string &domain, const std::string &op_type,
                                ContextualCustomKernelFn fn);

/// Registers a factory in the global custom override registry. This registry
/// retains the precedence of the callback convenience API, but stores only
/// factories and uses the same session-owned lifecycle as RegisterKernelFn.
void RegisterGlobalCustomKernelFactory(const std::string &domain, const std::string &op_type,
                                       NodeKernelFn fn);

/**
 * Removes the process-wide custom kernel registered for (@p domain,
 * @p op_type). The empty domain is normalised to :cpp:var:`kDefaultOnnxDomain`.
 * Returns ``true`` when an entry was removed, ``false`` otherwise.
 */
bool UnregisterGlobalCustomKernel(const std::string &domain, const std::string &op_type);

/**
 * Removes every process-wide custom kernel registration from
 * :cpp:func:`GlobalCustomKernels`.
 */
void ClearGlobalCustomKernels();

/**
 * Returns the currently registered ``SequenceMap`` output-packing
 * callback, or an empty ``std::function`` if none has been registered
 * yet (see :cpp:func:`RegisterSequenceMapPackFn`).
 */
const SequenceMapPackFn &GetSequenceMapPackFn();

/**
 * Registers the ``SequenceMap`` output-packing callback (see
 * :cpp:type:`SequenceMapPackFn`). Called once by
 * ``onnx_kernels::RegisterKernelFunctions``.
 */
void RegisterSequenceMapPackFn(SequenceMapPackFn fn);

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
