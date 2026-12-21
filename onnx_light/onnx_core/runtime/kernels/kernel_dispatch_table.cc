// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"

#include "onnx_core/shapes/dispatch_table.h"

#include <string>
#include <unordered_map>
#include <utility>

#include "onnx_proto/onnx_helper.h"

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

namespace {

// Stores only a callable and a non-owning node pointer, never a node cache.
class CustomKernelAdapter : public KernelBase {
public:
  CustomKernelAdapter(const NodeProto &node, const KernelContext &kernel_context,
                      ContextualCustomKernelFn fn)
      : KernelBase(kernel_context), fn_(std::move(fn)) {
    set_node(node);
  }
  void Run(RuntimeContext &rt) override { fn_(*node_, rt, ctx_); }

private:
  ContextualCustomKernelFn fn_;
};

struct RegisteredKernelFactory {
  KernelRegistration registration;
  bool supports_literal_constant = false;

  std::unique_ptr<KernelBase> operator()(const NodeProto &node, RuntimeContext &rt,
                                         const KernelContext &ctx) const {
    auto kernel = registration.factory(node, rt, ctx);
    EXT_ENFORCE_INVALID(kernel != nullptr, "Kernel factory returned null.");
    kernel->set_peak_memory(registration.peak_memory);
    return kernel;
  }
};

// Returns the ``"<domain>:<op_type>"`` dispatch key, normalising an empty
// domain to :cpp:var:`kDefaultOnnxDomain`.
std::string DispatchKey(const std::string &domain, const std::string &op_type) {
  return NormaliseDomain(domain) + ":" + op_type;
}

// Returns the device-qualified dispatch key. The identifier of a kernel is
// ``(domain, op_type, device)``; :cpp:func:`symbolic::DeviceKeySuffix` keeps
// the default host devices (:cpp:enumerator:`symbolic::Device::kCPU` and
// :cpp:enumerator:`symbolic::Device::kUndefined`) in the plain
// ``"<domain>:<op_type>"`` form so existing keys are unchanged, and appends
// ``":<device>"`` for any other device to disambiguate.
std::string DispatchKey(const std::string &domain, const std::string &op_type,
                        symbolic::Device device) {
  return DispatchKey(domain, op_type) + symbolic::DeviceKeySuffix(device);
}

// Returns the mutable dispatch table singleton. Only
// :cpp:func:`RegisterKernelFn` writes to it; :cpp:func:`KernelDispatchTable`
// exposes a read-only view for lookups.
std::unordered_map<std::string, NodeKernelFn> &MutableKernelDispatchTable() {
  static std::unordered_map<std::string, NodeKernelFn> table;
  return table;
}

bool RegisterFactory(const std::string &domain, const std::string &op_type, symbolic::Device device,
                     RegisteredKernelFactory factory, bool overwrite) {
  auto &table = MutableKernelDispatchTable();
  const std::string key = DispatchKey(domain, op_type, device);
  if (!overwrite && table.contains(key))
    return false;
  EXT_ENFORCE_INVALID(factory.registration.factory, "Kernel registration requires a factory.");
  auto estimator = factory.registration.peak_memory;
  NodeKernelFn dispatch = std::move(factory);
  shapes::RegisterComputePeakMemoryFn(domain, op_type, device, std::move(estimator));
  table[key] = std::move(dispatch);
  return true;
}

std::unordered_map<std::string, NodeKernelFn> &DeviceAgnosticKernelTable() {
  static std::unordered_map<std::string, NodeKernelFn> table;
  return table;
}

std::unordered_map<std::string, NodeKernelFn> &DeviceIndependentKernelTable() {
  static std::unordered_map<std::string, NodeKernelFn> table;
  return table;
}

// Returns the mutable ``SequenceMap`` output-packing callback singleton.
SequenceMapPackFn &MutableSequenceMapPackFn() {
  static SequenceMapPackFn fn;
  return fn;
}

// Returns the process-wide (global) custom-kernel registry singleton. Only the
// Register/Unregister/Clear global helpers mutate it; :cpp:func:`GlobalCustomKernels`
// exposes a read-only view consulted during kernel resolution.
CustomKernelMap &MutableGlobalCustomKernels() {
  static CustomKernelMap kernels;
  return kernels;
}

// Returns the canonical ``"<domain>:<op_type>"`` custom-kernel key, normalising
// an empty domain to :cpp:var:`kDefaultOnnxDomain` (matching the key form used
// by :cpp:func:`RuntimeContext::RegisterCustomKernel` and the resolution logic
// in ``run_nodes.cc``).
std::string CustomKernelKey(const std::string &domain, const std::string &op_type) {
  return NormaliseDomain(domain) + ":" + op_type;
}

} // namespace

const std::unordered_map<std::string, NodeKernelFn> &KernelDispatchTable() {
  return MutableKernelDispatchTable();
}

bool RegisterDeviceAgnosticKernelFn(const std::string &domain, const std::string &op_type,
                                    NodeKernelFn fn) {
  return DeviceAgnosticKernelTable()
      .try_emplace(DispatchKey(domain, op_type), std::move(fn))
      .second;
}

bool RegisterDeviceIndependentKernelFn(const std::string &domain, const std::string &op_type,
                                       NodeKernelFn fn) {
  EXT_ENFORCE_INVALID(fn, "Kernel registration requires a factory.");
  return DeviceIndependentKernelTable()
      .try_emplace(DispatchKey(domain, op_type), std::move(fn))
      .second;
}

const NodeKernelFn *FindKernelFn(const std::string &key, symbolic::Device device) {
  const auto &independent = DeviceIndependentKernelTable();
  if (const auto it = independent.find(key); it != independent.end())
    return &it->second;
  const auto &table = KernelDispatchTable();
  const auto it = table.find(key + symbolic::DeviceKeySuffix(device));
  if (it != table.end())
    return &it->second;
  if (symbolic::IsGPU(device)) {
    const auto &agnostic = DeviceAgnosticKernelTable();
    const auto found = agnostic.find(key);
    if (found != agnostic.end())
      return &found->second;
  }
  return nullptr;
}

NodeKernelFn MakeLiteralConstantFactory(NodeKernelFn factory) {
  EXT_ENFORCE_INVALID(factory, "Kernel registration requires a factory.");
  return RegisteredKernelFactory{{std::move(factory), {}}, true};
}

bool SupportsLiteralConstant(const NodeKernelFn &factory) {
  for (const NodeKernelFn *current = &factory;;) {
    const auto *registered = current->target<RegisteredKernelFactory>();
    if (registered == nullptr)
      return false;
    if (registered->supports_literal_constant)
      return true;
    current = &registered->registration.factory;
  }
}

bool RegisterKernelFn(const std::string &domain, const std::string &op_type,
                      symbolic::Device device, NodeKernelFn fn, bool overwrite) {
  if (auto *registered = fn.target<RegisteredKernelFactory>())
    return RegisterFactory(domain, op_type, device, std::move(*registered), overwrite);
  return RegisterKernelFn(domain, op_type, device, KernelRegistration{std::move(fn), {}},
                          overwrite);
}

NodeKernelFn MakeKernelFactory(KernelRegistration registration) {
  EXT_ENFORCE_INVALID(registration.factory, "Kernel registration requires a factory.");
  return RegisteredKernelFactory{std::move(registration)};
}

bool RegisterKernelFn(const std::string &domain, const std::string &op_type,
                      symbolic::Device device, KernelRegistration registration, bool overwrite) {
  return RegisterFactory(domain, op_type, device, {std::move(registration)}, overwrite);
}

const CustomKernelMap &GlobalCustomKernels() { return MutableGlobalCustomKernels(); }

NodeKernelFn MakeCustomKernelFactory(CustomKernelFn fn) {
  return MakeCustomKernelFactory([fn = std::move(fn)](const NodeProto &node, RuntimeContext &rt,
                                                      const KernelContext &) { fn(node, rt); });
}

NodeKernelFn MakeCustomKernelFactory(ContextualCustomKernelFn fn) {
  return [fn = std::move(fn)](const NodeProto &node, RuntimeContext &,
                              const KernelContext &kernel_context) {
    return std::make_unique<CustomKernelAdapter>(node, kernel_context, fn);
  };
}

void RegisterGlobalCustomKernel(const std::string &domain, const std::string &op_type,
                                CustomKernelFn fn) {
  RegisterGlobalCustomKernelFactory(domain, op_type, MakeCustomKernelFactory(std::move(fn)));
}

void RegisterGlobalCustomKernel(const std::string &domain, const std::string &op_type,
                                ContextualCustomKernelFn fn) {
  RegisterGlobalCustomKernelFactory(domain, op_type, MakeCustomKernelFactory(std::move(fn)));
}

void RegisterGlobalCustomKernelFactory(const std::string &domain, const std::string &op_type,
                                       NodeKernelFn fn) {
  MutableGlobalCustomKernels()[CustomKernelKey(domain, op_type)] = std::move(fn);
}

bool UnregisterGlobalCustomKernel(const std::string &domain, const std::string &op_type) {
  return MutableGlobalCustomKernels().erase(CustomKernelKey(domain, op_type)) > 0;
}

void ClearGlobalCustomKernels() {
  auto &kernels = MutableGlobalCustomKernels();
  while (!kernels.empty()) {
    CustomKernelMap callbacks;
    callbacks.swap(kernels);
  }
}

const SequenceMapPackFn &GetSequenceMapPackFn() { return MutableSequenceMapPackFn(); }

void RegisterSequenceMapPackFn(SequenceMapPackFn fn) { MutableSequenceMapPackFn() = std::move(fn); }

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
