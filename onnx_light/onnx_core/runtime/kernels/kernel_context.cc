// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/kernels/kernel_context.h"

#include "onnx_core/runtime/tuning/kernel_tuning.h"
#include "onnx_core/shapes/dispatch_table.h"
#include "onnx_light_helpers.h"

#include <atomic>

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

namespace {

std::atomic<uint64_t> kernel_construction_count{0};
std::atomic<int64_t> live_kernel_instance_count{0};

void RecordKernelConstruction() {
  kernel_construction_count.fetch_add(1, std::memory_order_relaxed);
  live_kernel_instance_count.fetch_add(1, std::memory_order_relaxed);
}

} // namespace

KernelBase::KernelBase(const KernelContext &ctx) : ctx_(ctx) { RecordKernelConstruction(); }

KernelBase::KernelBase(const KernelBase &other)
    : ctx_(other.ctx_), node_(other.node_), peak_memory_(other.peak_memory_) {
  RecordKernelConstruction();
}

KernelBase::KernelBase(KernelBase &&other) noexcept
    : ctx_(std::move(other.ctx_)), node_(other.node_), peak_memory_(std::move(other.peak_memory_)) {
  RecordKernelConstruction();
}

KernelBase::~KernelBase() { live_kernel_instance_count.fetch_sub(1, std::memory_order_relaxed); }

uint64_t KernelBase::ConstructionCountForTesting() {
  return kernel_construction_count.load(std::memory_order_relaxed);
}

int64_t KernelBase::LiveInstanceCountForTesting() {
  return live_kernel_instance_count.load(std::memory_order_relaxed);
}

// Default implementation for kernels that are not runnable through the dispatch
// path (e.g. helper kernels used only via their ``operator()``). Every
// dispatch-registered kernel overrides this.
void KernelBase::Run(RuntimeContext & /*rt*/) {
  EXT_THROW_INVALID("KernelBase::Run: this kernel does not implement Run().");
}

bool KernelBase::MayRunInPlace(int /*input_index*/, int /*output_index*/) const noexcept {
  return false;
}

shapes::PeakMemoryEstimate
KernelBase::ComputePeakMemory(symbolic::Device device,
                              const std::vector<symbolic::SymShape> &input_shapes) const {
  EXT_ENFORCE_INVALID(node_ != nullptr, "Peak-memory accounting requires an attached node.");
  return shapes::ComputePeakMemory(peak_memory_, device, *node_, input_shapes);
}

KernelTuningKey KernelBase::TuningKey(int32_t) const { return {}; }

int32_t KernelBase::TuningInputIndex() const noexcept { return -1; }

void KernelBase::Configure(const KernelTuningParameters &) {
  EXT_THROW_INVALID("KernelBase::Configure is not implemented for this tunable kernel.");
}

bool KernelBase::HasPreparations(const std::unordered_set<std::string> &) const { return false; }

void KernelBase::DeclarePreparations(const std::unordered_set<std::string> &,
                                     std::vector<KernelPreparation> &) {}

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
