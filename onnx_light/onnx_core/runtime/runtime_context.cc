// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/runtime_context.h"

#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/kernels/value_store.h"
#include "onnx_core/runtime/memory/device_arena.h"
#include "onnx_core/runtime/tuning/cpu_executor.h"
#include "onnx_proto/onnx_helper.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <iterator>
#include <mutex>
#include <span>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

struct RuntimeContext::KernelUsageState {
  std::atomic<bool> enabled{false};
  std::mutex mutex;
  std::vector<std::string> names;
};

struct RuntimeContext::EventState {
  std::mutex mutex;
  RuntimeEventLog log;
};

namespace {

uint64_t NextValueDirectoryIdentity() noexcept {
  static std::atomic<uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

void EnsureAllocatorBacked(Tensor &tensor, RawBufferAllocator *allocator, RuntimeEventKind kind,
                           symbolic::Device device) {
  if (tensor.is_device_resident())
    return;
  // STRING tensors store their payload in string_data instead of raw bytes.
  if (allocator == nullptr || static_cast<DataType>(tensor.data_type) == DataType::STRING) {
    return;
  }
  if (tensor.is_borrowed() &&
      (kind == RuntimeEventKind::kInput ||
       (tensor.is_initializer_view() &&
        (device == symbolic::Device::kUndefined || device == symbolic::Device::kCPU)))) {
    return;
  }
  // Initializer storage is host-resident and read-only, not run-local workspace.
  if (kind == RuntimeEventKind::kInitializer &&
      (device == symbolic::Device::kUndefined || device == symbolic::Device::kCPU)) {
    return;
  }
  // Tensor was already allocated by a kernel that received the allocator
  // directly — nothing to migrate.
  if (tensor.has_allocation()) {
    return;
  }
  const size_t n_bytes = tensor.size_bytes();
  // Keep truly empty inline tensors as-is (no bytes and no allocator binding).
  if (n_bytes == 0) {
    return;
  }
  const uint8_t *src = tensor.bytes();
  RawBuffer *allocated = allocator->Allocate(n_bytes);
  EXT_ENFORCE(allocated != nullptr,
              "RuntimeContext: allocator returned a null RawBuffer allocation.");
  EXT_ENFORCE(src != nullptr, "RuntimeContext: tensor has non-zero size with a null data pointer.");
  std::memcpy(allocated->data(), src, n_bytes);
  tensor.SetAllocation(allocator, allocated);
}

int64_t NowNanos() noexcept {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

// Decodes up to ``capacity`` values of dtype ``dtype`` starting at ``ptr``
// into a fixed-size ``double`` array. Returns the number of values
// written. Returns 0 for dtypes that are not representable as ``double``
// here.
int32_t DecodeNumericValues(int32_t dtype, const uint8_t *ptr, int64_t element_count,
                            int32_t capacity, std::array<double, kRuntimeEventValueLimit> &out) {
  const int32_t n =
      static_cast<int32_t>(std::min<int64_t>(static_cast<int64_t>(capacity), element_count));
  out.fill(0.0);
  switch (static_cast<DataType>(dtype)) {
  case DataType::FLOAT: {
    const float *p = reinterpret_cast<const float *>(ptr);
    for (int32_t i = 0; i < n; ++i)
      out[i] = static_cast<double>(p[i]);
    return n;
  }
  case DataType::DOUBLE: {
    const double *p = reinterpret_cast<const double *>(ptr);
    for (int32_t i = 0; i < n; ++i)
      out[i] = p[i];
    return n;
  }
  case DataType::INT8: {
    const int8_t *p = reinterpret_cast<const int8_t *>(ptr);
    for (int32_t i = 0; i < n; ++i)
      out[i] = static_cast<double>(p[i]);
    return n;
  }
  case DataType::INT16: {
    const int16_t *p = reinterpret_cast<const int16_t *>(ptr);
    for (int32_t i = 0; i < n; ++i)
      out[i] = static_cast<double>(p[i]);
    return n;
  }
  case DataType::INT32: {
    const int32_t *p = reinterpret_cast<const int32_t *>(ptr);
    for (int32_t i = 0; i < n; ++i)
      out[i] = static_cast<double>(p[i]);
    return n;
  }
  case DataType::INT64: {
    const int64_t *p = reinterpret_cast<const int64_t *>(ptr);
    for (int32_t i = 0; i < n; ++i)
      out[i] = static_cast<double>(p[i]);
    return n;
  }
  case DataType::UINT8:
  case DataType::BOOL: {
    for (int32_t i = 0; i < n; ++i)
      out[i] = static_cast<double>(ptr[i]);
    return n;
  }
  case DataType::UINT16: {
    const uint16_t *p = reinterpret_cast<const uint16_t *>(ptr);
    for (int32_t i = 0; i < n; ++i)
      out[i] = static_cast<double>(p[i]);
    return n;
  }
  case DataType::UINT32: {
    const uint32_t *p = reinterpret_cast<const uint32_t *>(ptr);
    for (int32_t i = 0; i < n; ++i)
      out[i] = static_cast<double>(p[i]);
    return n;
  }
  case DataType::UINT64: {
    const uint64_t *p = reinterpret_cast<const uint64_t *>(ptr);
    for (int32_t i = 0; i < n; ++i)
      out[i] = static_cast<double>(p[i]);
    return n;
  }
  default:
    out.fill(0.0);
    return 0;
  }
}

// Resolves the node_index recorded on an event from its kind and the index
// of the node currently executing: ``-1`` for graph inputs, ``-2`` for
// initializers, and the producing node index for intermediate / output
// tensors.
int64_t ResolveNodeIndex(RuntimeEventKind kind, int64_t current_node_index) noexcept {
  switch (kind) {
  case RuntimeEventKind::kInput:
    return -1;
  case RuntimeEventKind::kInitializer:
    return -2;
  default:
    return current_node_index;
  }
}

RuntimeEvent MakeAddOrReplaceEvent(RuntimeEventAction action, RuntimeEventKind kind,
                                   const std::string &name, const Tensor &tensor,
                                   bool capture_values) {
  RuntimeEvent ev;
  ev.action = action;
  ev.kind = kind;
  ev.name = name;
  ev.device = tensor.is_device_resident() ? symbolic::GPUIndex(tensor.device()) : -1;
  const int64_t count = tensor.element_count();
  if (!capture_values) {
    ev.data_type = tensor.data_type;
    ev.shape = tensor.shape;
    return ev;
  }
  const int32_t capacity = static_cast<int32_t>(kRuntimeEventValueLimit);
  const int32_t truncated_count = static_cast<int32_t>(std::min<int64_t>(count, capacity));
  // Always populate the fixed-size value buffer with the first
  // min(element_count, kRuntimeEventValueLimit) entries; truncate the
  // remainder.
  if (static_cast<DataType>(tensor.data_type) == DataType::STRING) {
    for (int32_t i = 0; i < truncated_count && static_cast<size_t>(i) < tensor.string_data.size();
         ++i) {
      ev.string_values[i] = tensor.string_data[i];
    }
    ev.value_count = truncated_count;
  } else if (!tensor.is_device_resident() && tensor.bytes() != nullptr && tensor.size_bytes() > 0) {
    ev.value_count =
        DecodeNumericValues(tensor.data_type, tensor.bytes(), count, capacity, ev.values);
  } else {
    ev.value_count = 0;
  }
  if (count > capacity) {
    // Signal the truncated payload with data_type = -1 and an empty
    // shape so the bounded event log clearly flags large tensors.
    ev.data_type = -1;
  } else {
    ev.data_type = tensor.data_type;
    ev.shape = tensor.shape;
  }
  return ev;
}

} // namespace

std::string RuntimeEvent::summary() const {
  std::ostringstream oss;
  oss << "[" << RuntimeEventActionName(action) << "/" << RuntimeEventKindName(kind) << "] ";
  if (action == RuntimeEventAction::kRunNode) {
    if (!op_domain.empty()) {
      oss << op_domain << "::";
    }
    oss << op_type << "(";
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (i > 0) {
        oss << ", ";
      }
      oss << inputs[i];
    }
    oss << ")";
  } else {
    oss << "'" << name << "'";
  }
  if (node_index >= 0) {
    oss << " node#" << node_index;
  }
  if (action == RuntimeEventAction::kRunNode) {
    oss << " took " << duration_ns << "ns";
    if (cpu_executor_instance_id != 0) {
      oss << " executor#" << cpu_executor_instance_id << "/" << cpu_effective_threads;
    }
  }
  if (action == RuntimeEventAction::kPersistentStorage) {
    oss << " storage_allocations=" << storage_allocations
        << " storage_bytes=" << storage_allocated_bytes
        << " prefix_copied=" << storage_prefix_copied_bytes
        << " append_copied=" << storage_append_copied_bytes << " reused=" << storage_reuse_count;
  }
  oss << " mem=" << allocated_bytes << "B peak=" << peak_bytes << "B";
  return oss.str();
}

std::array<const RawBufferAllocator *, 3> RuntimeContext::DistinctHostArenas() const noexcept {
  // ``io_allocator_`` covers both the owned I/O arena and a caller-supplied one.
  std::array<const RawBufferAllocator *, 3> arenas = {allocator_, io_allocator_,
                                                      scheduled_arena_owner_.get()};
  for (size_t i = 1; i < arenas.size(); ++i)
    if (std::find(arenas.begin(), arenas.begin() + i, arenas[i]) != arenas.begin() + i)
      arenas[i] = nullptr;
  return arenas;
}

void RuntimeContext::StampAllocatorMemory(RuntimeEvent &ev) const noexcept {
  if (device_arena_) {
    ev.allocated_bytes = static_cast<int64_t>(device_arena_->TotalAllocatedSize());
    ev.peak_bytes = static_cast<int64_t>(device_arena_->PeakAllocatedSize());
    ev.arena_allocated_bytes = ev.allocated_bytes;
    ev.reserved_bytes = static_cast<int64_t>(device_arena_->HeldSize());
    return;
  }
  if (allocator_ != nullptr) {
    ev.allocated_bytes = static_cast<int64_t>(allocator_->TotalAllocatedSize());
    ev.peak_bytes = static_cast<int64_t>(allocator_->PeakAllocatedSize());
  }
  size_t live = 0;
  size_t held = 0;
  for (const RawBufferAllocator *arena : DistinctHostArenas()) {
    if (arena == nullptr)
      continue;
    live += arena->TotalAllocatedSize();
    held += arena->HeldSize();
  }
  ev.arena_allocated_bytes = static_cast<int64_t>(live);
  ev.reserved_bytes = static_cast<int64_t>(held);
}

int64_t RuntimeContext::EventAllocatedBytes() const noexcept {
  if (device_arena_)
    return static_cast<int64_t>(device_arena_->TotalAllocatedSize());
  return allocator_ == nullptr ? 0 : static_cast<int64_t>(allocator_->TotalAllocatedSize());
}

int64_t RuntimeContext::EventArenaAllocatedBytes() const noexcept {
  if (device_arena_)
    return static_cast<int64_t>(device_arena_->TotalAllocatedSize());
  size_t live = 0;
  for (const RawBufferAllocator *arena : DistinctHostArenas())
    if (arena != nullptr)
      live += arena->TotalAllocatedSize();
  return static_cast<int64_t>(live);
}

void RuntimeContext::RecordRunNodeEvent(const NodeProto &node, const std::string &domain,
                                        const std::string &op_type, int64_t start_time_ns,
                                        int64_t duration_ns, int64_t start_allocated_bytes,
                                        const RuntimeThreadStatistics &thread_statistics,
                                        int64_t start_arena_allocated_bytes) {
  if (!events_enabled_) {
    return;
  }
  // Record the dispatch as a kRunNode RuntimeEvent so callers can profile
  // per-node execution from the event log alongside the tensor
  // add/replace/remove records.
  RuntimeEvent ev;
  ev.action = RuntimeEventAction::kRunNode;
  ev.kind = RuntimeEventKind::kUnknown;
  ev.timestamp_ns = start_time_ns;
  ev.data_type = static_cast<int32_t>(DataType::UNDEFINED);
  ev.value_count = 0;
  ev.op_domain = domain;
  ev.op_type = op_type;
  const size_t input_count = static_cast<size_t>(node.input_size());
  ev.inputs.reserve(input_count);
  for (size_t i = 0; i < input_count; ++i) {
    ev.inputs.push_back(node.input(i));
  }
  ev.node_name = node.name();
  ev.outputs.assign(node.output().begin(), node.output().end());
  const auto describe = [this](const std::vector<uint32_t> *slots,
                               const std::vector<std::string> &names, std::vector<int32_t> &types,
                               std::vector<std::vector<int64_t>> &shapes, int64_t &bytes) {
    types.reserve(names.size());
    shapes.reserve(names.size());
    for (size_t i = 0; i < names.size(); ++i) {
      auto slot = !names[i].empty() && slots && i < slots->size() ? (*slots)[i] : kMissingSlot;
      if (!names[i].empty() && (slot >= slots_.size() || ValueName(slot) != names[i]))
        slot = FindValueSlot(*this, names[i]);
      if (!Has(slot)) {
        types.push_back(0);
        shapes.emplace_back();
        continue;
      }
      const Tensor &tensor = GetTensor(slot);
      types.push_back(tensor.data_type);
      shapes.emplace_back(tensor.shape.begin(), tensor.shape.end());
      bytes += static_cast<int64_t>(tensor.size_bytes());
      // String elements live outside the raw storage.
      if (tensor.data_type == static_cast<int32_t>(DataType::STRING))
        for (const std::string &value : tensor.AsStrings())
          bytes += static_cast<int64_t>(value.size());
    }
  };
  describe(current_input_slots_, ev.inputs, ev.input_types, ev.input_shapes, ev.input_bytes);
  describe(current_output_slots_, ev.outputs, ev.output_types, ev.output_shapes, ev.output_bytes);
  ev.start_allocated_bytes = start_allocated_bytes;
  ev.start_arena_allocated_bytes = start_arena_allocated_bytes;
  ev.thread_statistics = thread_statistics;
  ev.duration_ns = duration_ns;
  if (cpu_executor_ != nullptr) {
    ev.cpu_executor_instance_id = cpu_executor_->instance_id();
    ev.cpu_effective_threads = cpu_executor_->effective_threads();
  }
  RecordEvent(std::move(ev));
}

RuntimeContext::~RuntimeContext() = default;

void RuntimeContext::RecordEvent(RuntimeEvent event) {
  if (!events_enabled_)
    return;
  if (event.timestamp_ns == 0)
    event.timestamp_ns = NowNanos();
  event.node_index = event.action == RuntimeEventAction::kRemove
                         ? -1
                         : ResolveNodeIndex(event.kind, current_node_index_);
  event.subgraph_node_index = current_subgraph_node_index_;
  event.subgraph_attr_name = current_subgraph_attr_name_;
  StampAllocatorMemory(event);
  std::lock_guard<std::mutex> lock(events_->mutex);
  events_->log.push_back(std::move(event));
}

RuntimeContext::RuntimeContext(KernelContext kernel_ctx, RuntimeContextOptions options,
                               std::shared_ptr<KernelUsageState> kernel_usage,
                               std::shared_ptr<EventState> events)
    : device_arena_(std::move(options.device_arena)),
      allow_host_tensors_(options.allow_host_tensors), kernel_ctx_(std::move(kernel_ctx)),
      kernel_usage_(std::move(kernel_usage)), events_(std::move(events)),
      events_enabled_(options.events_enabled), verbose_(options.verbose),
      cpu_executor_(options.cpu_executor), release_intermediates_(options.release_intermediates),
      io_allocator_(options.io_allocator), value_store_(std::make_shared<ValueStore>()),
      device_(options.device) {
  EXT_ENFORCE_INVALID(!device_arena_ ||
                          (symbolic::IsGPU(device_) && device_arena_->device() == device_),
                      "RuntimeContext: device arena does not match the execution device.");
  allocator_ = options.allocator;
  active_allocator_ = allocator_;
  kernel_ctx_.allocator = active_allocator_;
  arena_retention_ = options.arena_retention;
  arena_retention_cap_ = options.arena_retention_cap;
  io_arena_retention_ = options.io_arena_retention ? options.io_arena_retention : arena_retention_;
  io_arena_retention_cap_ =
      options.io_arena_retention ? options.io_arena_retention_cap : arena_retention_cap_;
  if (arena_retention_) {
    if (auto *arena = dynamic_cast<ExecutionArena *>(allocator_))
      arena->SetRetentionPolicy(*arena_retention_, arena_retention_cap_);
    else if (auto *io = dynamic_cast<IOArena *>(allocator_))
      io->SetRetentionPolicy(*arena_retention_, arena_retention_cap_);
  }
  if (io_arena_retention_) {
    if (auto *arena = dynamic_cast<ExecutionArena *>(io_allocator_))
      arena->SetRetentionPolicy(*io_arena_retention_, io_arena_retention_cap_);
    else if (auto *io = dynamic_cast<IOArena *>(io_allocator_))
      io->SetRetentionPolicy(*io_arena_retention_, io_arena_retention_cap_);
  }
}

RuntimeContext::RuntimeContext()
    : RuntimeContext(KernelContext{}, RuntimeContextOptions{}, std::make_shared<KernelUsageState>(),
                     std::make_shared<EventState>()) {}

RuntimeContext::RuntimeContext(KernelContext kernel_ctx, RuntimeContextOptions options)
    : RuntimeContext(std::move(kernel_ctx), options, std::make_shared<KernelUsageState>(),
                     std::make_shared<EventState>()) {}

RuntimeContext::ValueDirectoryIdentity::ValueDirectoryIdentity()
    : id(NextValueDirectoryIdentity()) {}

RuntimeContext::ValueDirectoryIdentity::ValueDirectoryIdentity(const ValueDirectoryIdentity &)
    : ValueDirectoryIdentity() {}

RuntimeContext::ValueDirectoryIdentity &
RuntimeContext::ValueDirectoryIdentity::operator=(const ValueDirectoryIdentity &) {
  id = NextValueDirectoryIdentity();
  return *this;
}

RuntimeContext::RuntimeContext(RuntimeContextOptions options)
    : RuntimeContext(KernelContext{}, options, std::make_shared<KernelUsageState>(),
                     std::make_shared<EventState>()) {}

RuntimeContext::RuntimeContext(const RuntimeContext &source, RuntimeContextOptions options)
    : RuntimeContext(source.kernel_ctx_, options, std::make_shared<KernelUsageState>(),
                     source.events_) {
  functions_ = source.functions_;
  custom_kernels_ = source.custom_kernels_;
  struct_type_catalogue_ = source.struct_type_catalogue_;
  quantization_parameters_ = source.quantization_parameters_;
}

void RuntimeContext::SetValueStore(std::shared_ptr<ValueStore> value_store) {
  EXT_ENFORCE(value_store != nullptr, "RuntimeContext: value store must not be null.");
  value_store_ = std::move(value_store);
}

void RuntimeContext::set_current_subgraph(int64_t node_index, const std::string &attr_name) {
  current_subgraph_node_index_ = node_index;
  current_subgraph_attr_name_ = attr_name;
}

void RuntimeContext::set_struct_type_catalogue(const StructTypeCatalogue &catalogue) {
  struct_type_catalogue_ = catalogue;
}

void RuntimeContext::ShareExecutionArena(RuntimeContext &child) const {
  child.execution_arena_owner_ = execution_arena_owner_;
  child.UpdateExecutionArenaLease();
}

void RuntimeContext::UpdateExecutionArenaLease() {
  const bool current =
      execution_arena_owner_ != nullptr && allocator_ == execution_arena_owner_.get();
  if (!current) {
    execution_arena_lease_.reset();
  } else if (execution_arena_lease_ == nullptr ||
             execution_arena_lease_->arena != execution_arena_owner_) {
    execution_arena_lease_ = std::make_shared<ExecutionArenaLease>(execution_arena_owner_);
  }
}

void RuntimeContext::BindExecutionPlan(const ExecutionPlan &plan) {
  BindExecutionPlan(plan, false);
}

void RuntimeContext::BindExecutionPlan(const ExecutionPlan &plan, bool custom_execution) {
  if (device_arena_)
    return;
  const size_t capacity = plan.arena_capacity();
  if (io_allocator_ == nullptr) {
    io_arena_owner_ = IOArena::Create(capacity);
    if (io_arena_retention_)
      io_arena_owner_->SetRetentionPolicy(*io_arena_retention_, io_arena_retention_cap_);
    io_allocator_ = io_arena_owner_.get();
  }
  const bool external_allocator = allocator_ != nullptr &&
                                  allocator_ != execution_arena_owner_.get() &&
                                  allocator_ != scheduled_arena_owner_.get();
  if (custom_execution && scheduled_arena_owner_ == nullptr) {
    scheduled_arena_owner_ = IOArena::Create(external_allocator ? 0 : capacity);
    if (arena_retention_)
      scheduled_arena_owner_->SetRetentionPolicy(*arena_retention_, arena_retention_cap_);
  }
  if (external_allocator)
    return;
  if (custom_execution) {
    allocator_ = scheduled_arena_owner_.get();
  } else {
    if (execution_arena_owner_ == nullptr || capacity > execution_arena_owner_->capacity()) {
      auto arena = std::make_shared<ExecutionArena>(capacity);
      if (execution_arena_owner_ != nullptr) {
        // A larger arena replaces the old one but keeps its retention policy.
        arena->SetRetentionPolicy(execution_arena_owner_->retention_policy(),
                                  execution_arena_owner_->retention_cap());
        // Run scopes no longer bracket the retired arena: once no context uses
        // it as its current allocator it caches nothing, so buffers returned to
        // it afterwards are released immediately.
        execution_arena_lease_.reset();
        execution_arena_owner_->Retire();
        retired_execution_arena_owners_.push_back(std::move(execution_arena_owner_));
      } else if (arena_retention_) {
        arena->SetRetentionPolicy(*arena_retention_, arena_retention_cap_);
      }
      execution_arena_owner_ = std::move(arena);
    }
    if (allocator_ == execution_arena_owner_.get()) {
      UpdateExecutionArenaLease();
      return;
    }
    allocator_ = execution_arena_owner_.get();
  }
  // Every allocator transition updates the lease, so an arena only counts the
  // contexts that currently allocate from it.
  UpdateExecutionArenaLease();
  active_allocator_ = allocator_;
  kernel_ctx_.allocator = allocator_;
}

Tensor RuntimeContext::MakeSubmittedWorkspace(int32_t data_type, const Shape &shape,
                                              size_t n_bytes) {
  if (device_arena_) {
    Tensor tensor = MakeDeviceTensor(data_type, shape, n_bytes);
    async_workspaces_->push_back(tensor.device_storage());
    return tensor;
  }
  Tensor tensor = ONNX_LIGHT_NAMESPACE::core::runtime::MakeOutputTensor(
      data_type, shape, n_bytes, scheduled_arena_owner_.get());
  async_workspaces_->push_back(tensor.PinIOAllocation(*scheduled_arena_owner_));
  return tensor;
}

Tensor RuntimeContext::MakeDeviceTensor(int32_t dtype, const Shape &shape, size_t bytes) const {
  const int64_t count = shape.product(0, shape.size(), "device allocation");
  EXT_ENFORCE_INVALID(dtype != DataType::STRING && PackedByteSize(dtype, count) == bytes,
                      "RuntimeContext: device allocation byte size does not match the tensor.");
  Tensor tensor = Tensor::FromDeviceStorage("", dtype, shape, device_arena_->Allocate(bytes));
  ValidateTensorDevice(tensor);
  return tensor;
}

void RuntimeContext::ThrowTensorDeviceMismatch(const Tensor &tensor) const {
  if (tensor.is_device_resident())
    onnx_light_helpers::ThrowInvalidArgument(
        "RuntimeContext: tensor storage is on a different execution device.");
  onnx_light_helpers::ThrowInvalidArgument(
      "RuntimeContext: host tensors require an explicit device transfer.");
}

void RuntimeContext::ThrowEmptyTensorSlot(uint32_t slot) const {
  onnx_light_helpers::ThrowInvalidArgument(onnx_light_helpers::MakeString(
      "RuntimeContext: tensor slot ", slot, " ('",
      slot < slots_.size() ? slots_[slot].name : std::string("?"), "') is empty."));
}

void RuntimeContext::ValidateValueDevices(const RuntimeValue &value, size_t depth) const {
  EXT_ENFORCE_INVALID(depth <= RuntimeValue::kMaxDepth,
                      "RuntimeContext: maximum structured value depth exceeded.");
  switch (value.kind) {
  case RuntimeValue::Kind::kTensor:
    ValidateTensorDevice(value.tensor);
    break;
  case RuntimeValue::Kind::kStruct:
    for (const auto &[name, field] : value.fields)
      ValidateValueDevices(field, depth + 1);
    break;
  case RuntimeValue::Kind::kSequence:
    for (const RuntimeValue &element : value.elements)
      ValidateValueDevices(element, depth + 1);
    break;
  case RuntimeValue::Kind::kEncoded:
  case RuntimeValue::Kind::kView:
  case RuntimeValue::Kind::kChart:
    break;
  }
}

void RuntimeContext::ValidateSequenceDevices(const Sequence &sequence) const {
  for (const Tensor &tensor : sequence.values)
    ValidateTensorDevice(tensor);
}

void RuntimeContext::ValidateMapDevices(const Map &map) const {
  ValidateTensorDevice(map.keys);
  ValidateTensorDevice(map.values);
}

void RuntimeContext::ValidateStoredValueDevices(uint32_t slot) const {
  if (slot == kMissingSlot)
    return;
  EXT_ENFORCE_INVALID(slot < slots_.size(), "RuntimeContext: value slot ", slot,
                      " is outside the directory of ", slots_.size(), " names.");
  const SlotValue &stored = slots_[slot].value;
  if (const auto *tensor = std::get_if<Tensor>(&stored))
    ValidateTensorDevice(*tensor);
  else if (const auto *value = std::get_if<RuntimeValue>(&stored))
    ValidateValueDevices(*value);
  else if (const auto *sequence = std::get_if<Sequence>(&stored))
    ValidateSequenceDevices(*sequence);
  else if (const auto *map = std::get_if<Map>(&stored))
    ValidateMapDevices(*map);
}

bool RuntimeContext::TryReuseInputBuffer(int output, int32_t data_type, const Shape &shape,
                                         size_t n_bytes, RawBufferAllocator *allocator,
                                         Tensor &result) {
  if (output < 0 || static_cast<size_t>(output) >= inplace_inputs_->size())
    return false;
  const int32_t input = (*inplace_inputs_)[static_cast<size_t>(output)];
  if (input < 0 || current_input_slots_ == nullptr ||
      static_cast<size_t>(input) >= current_input_slots_->size())
    return false;
  const uint32_t slot = (*current_input_slots_)[static_cast<size_t>(input)];
  if (slot == kMissingSlot || slot >= slots_.size() || slots_[slot].retained)
    return false;
  // Only intermediates of the execution allocator qualify: graph inputs, I/O
  // allocations, initializers and views keep their storage.
  Tensor *donor = std::get_if<Tensor>(&slots_[slot].value);
  if (donor == nullptr || n_bytes == 0 || allocator == nullptr || allocator != allocator_ ||
      donor->is_device_resident() || donor->is_borrowed() || !donor->has_allocation() ||
      donor->data_type == DataType::STRING || donor->allocation_owner() != allocator ||
      donor->size_bytes() != n_bytes || donor->allocation()->size() != n_bytes)
    return false;
  Tensor view = donor->BorrowView();
  // A leased allocation may still be read asynchronously: its view keeps the lease.
  if (view.borrowed_owner() != nullptr)
    return false;
  RawBuffer *buffer = donor->ReleaseAllocation().Release();
  *donor = std::move(view);
  result = Tensor();
  result.data_type = data_type;
  result.shape = shape;
  result.SetAllocation(allocator, buffer);
  return true;
}

bool RuntimeContext::TryReuseDeviceInputBuffer(int output, int32_t data_type, const Shape &shape,
                                               size_t n_bytes, Tensor &result) {
  if (output < 0 || static_cast<size_t>(output) >= inplace_inputs_->size())
    return false;
  const int32_t input = (*inplace_inputs_)[static_cast<size_t>(output)];
  if (input < 0 || current_input_slots_ == nullptr ||
      static_cast<size_t>(input) >= current_input_slots_->size())
    return false;
  const uint32_t slot = (*current_input_slots_)[static_cast<size_t>(input)];
  if (slot == kMissingSlot || slot >= slots_.size() || slots_[slot].retained)
    return false;
  // Only intermediates owned by this context's arena qualify: views, adopted
  // storage and storage shared with another tensor keep their bytes.
  Tensor *donor = std::get_if<Tensor>(&slots_[slot].value);
  if (donor == nullptr || n_bytes == 0 || data_type == DataType::STRING ||
      !donor->is_device_resident() || donor->is_device_view())
    return false;
  const std::shared_ptr<DeviceStorage> &storage = donor->device_storage();
  if (storage.use_count() != 1 || storage->arena() != device_arena_.get() ||
      storage->size_bytes() != n_bytes || donor->size_bytes() != n_bytes)
    return false;
  const int64_t count = shape.product(0, shape.size(), "device allocation");
  if (PackedByteSize(data_type, count) != n_bytes)
    return false;
  Tensor view = donor->BorrowView();
  result = Tensor::FromDeviceStorage(std::string(), data_type, shape, storage);
  *donor = std::move(view);
  ValidateTensorDevice(result);
  return true;
}

bool RuntimeContext::kernel_usage_enabled() const noexcept {
  return kernel_usage_->enabled.load(std::memory_order_relaxed);
}

void RuntimeContext::set_kernel_usage_enabled(bool enabled) {
  const std::lock_guard<std::mutex> lock(kernel_usage_->mutex);
  kernel_usage_->enabled.store(enabled, std::memory_order_relaxed);
}

void RuntimeContext::RecordKernelUsage(std::string_view name) {
  if (!kernel_usage_enabled()) {
    return;
  }
  const std::lock_guard<std::mutex> lock(kernel_usage_->mutex);
  // Rechecks under the lock so disabling also waits for in-flight appends.
  if (kernel_usage_enabled() && kernel_usage_->names.size() < kKernelUsageLimit) {
    kernel_usage_->names.emplace_back(name);
  }
}

std::vector<std::string> RuntimeContext::GetKernelUsage() const {
  const std::lock_guard<std::mutex> lock(kernel_usage_->mutex);
  return kernel_usage_->names;
}

void RuntimeContext::ClearKernelUsage() {
  const std::lock_guard<std::mutex> lock(kernel_usage_->mutex);
  kernel_usage_->names.clear();
}

const RuntimeEventLog &RuntimeContext::events() const noexcept { return events_->log; }

RuntimeEventLog &RuntimeContext::events() noexcept { return events_->log; }

void RuntimeContext::ClearEvents() noexcept {
  std::lock_guard<std::mutex> lock(events_->mutex);
  events_->log.clear();
}

RuntimeEventLog RuntimeContext::TakeEvents() {
  std::lock_guard<std::mutex> lock(events_->mutex);
  RuntimeEventLog events;
  events.swap(events_->log);
  return events;
}

void RuntimeContext::AppendEvents(RuntimeEventLog events) {
  std::lock_guard<std::mutex> lock(events_->mutex);
  events_->log.insert(events_->log.end(), std::make_move_iterator(events.begin()),
                      std::make_move_iterator(events.end()));
}

void RuntimeContext::Clear() noexcept {
  for (auto &slot : slots_)
    slot.seed_owner = 0;
  ResetInvocation();
  ClearEvents();
}

void RuntimeContext::Set(const std::string &name, Tensor tensor, RuntimeEventKind kind) {
  Set(BindValueSlot(*this, name), std::move(tensor), kind);
}
void RuntimeContext::Set(uint32_t slot, Tensor tensor, RuntimeEventKind kind) {
  // A seeded initializer view acts as a default that a caller-supplied value replaces.
  EXT_ENFORCE(!HasValue(slot) || SeedOwner(slot) != 0, "RuntimeContext::Set: a value named '",
              ValueName(slot), "' already exists.");
  Put(slot, std::move(tensor), kind);
}

void RuntimeContext::Put(const std::string &value_name, Tensor tensor, RuntimeEventKind kind) {
  Put(BindValueSlot(*this, value_name), std::move(tensor), kind);
}

void RuntimeContext::PutView(const std::string &name, Tensor view) {
  PutView(BindValueSlot(*this, name), std::move(view));
}

void RuntimeContext::Put(uint32_t slot, Tensor tensor, RuntimeEventKind kind) {
  PutTensor(slot, std::move(tensor), kind, true);
}

void RuntimeContext::PutView(uint32_t slot, Tensor view) {
  PutTensor(slot, std::move(view), RuntimeEventKind::kIntermediate, false);
}

void RuntimeContext::PutTensor(uint32_t slot, Tensor tensor, RuntimeEventKind kind, bool migrate) {
  ValidateTensorDevice(tensor);
  if (migrate && async_workspaces_ == nullptr && !retains_output(slot))
    EnsureAllocatorBacked(tensor, allocator_, kind, device_);
  if (events_enabled_) {
    const RuntimeEventAction action =
        HasValue(slot) ? RuntimeEventAction::kReplace : RuntimeEventAction::kAdd;
    RecordEvent(
        MakeAddOrReplaceEvent(action, kind, ValueName(slot), tensor, async_workspaces_ == nullptr));
  }
  // Stored values are identified by their slot; ValueName(slot) gives the graph name.
  tensor.name.clear();
  tensor.slot = slot;
  slots_[slot].seed_owner = 0;
  slots_[slot].value = std::move(tensor);
}

void RuntimeContext::PutValue(std::string name, RuntimeValue value, RuntimeEventKind kind) {
  PutValue(BindValueSlot(*this, name), std::move(value), kind);
}

void RuntimeContext::PutValue(uint32_t slot, RuntimeValue value, RuntimeEventKind kind) {
  if (value.kind == RuntimeValue::Kind::kTensor) {
    Put(slot, std::move(value.tensor), kind);
  } else {
    ValueName(slot);
    ValidateValueDevices(value);
    Remove(slot);
    slots_[slot].value = std::move(value);
  }
}

void RuntimeContext::PutSequence(const std::string &name, Sequence sequence) {
  PutSequence(BindValueSlot(*this, name), std::move(sequence));
}

void RuntimeContext::PutSequence(uint32_t slot, Sequence sequence) {
  ValidateSequenceDevices(sequence);
  sequence.name = ValueName(slot);
  Remove(slot);
  slots_[slot].value = std::move(sequence);
}

namespace {
template <class T>
const T &GetStored(const RuntimeContext &rt, uint32_t slot, std::string_view name,
                   const char *kind) {
  if (const auto *value = rt.Find<T>(slot))
    return *value;
  throw std::out_of_range("RuntimeContext: no " + std::string(kind) + " named '" +
                          std::string(name) + "'.");
}
} // namespace

const Sequence &RuntimeContext::GetSequence(const std::string &name) const {
  return GetStored<Sequence>(*this, FindValueSlot(*this, name), name, "sequence");
}
const Sequence &RuntimeContext::GetSequence(uint32_t slot) const {
  return GetStored<Sequence>(*this, slot, ValueName(slot), "sequence");
}
Sequence &RuntimeContext::GetSequence(const std::string &name) {
  return const_cast<Sequence &>(std::as_const(*this).GetSequence(name));
}

void RuntimeContext::PutMap(std::string name, Map map) {
  PutMap(BindValueSlot(*this, name), std::move(map));
}
void RuntimeContext::PutMap(uint32_t slot, Map map) {
  ValidateMapDevices(map);
  map.name = ValueName(slot);
  Remove(slot);
  slots_[slot].value = std::move(map);
}

const Map &RuntimeContext::GetMap(const std::string &name) const {
  return GetStored<Map>(*this, FindValueSlot(*this, name), name, "map");
}
const Map &RuntimeContext::GetMap(uint32_t slot) const {
  return GetStored<Map>(*this, slot, ValueName(slot), "map");
}

void RuntimeContext::PutShape(std::string name, Shape shape) {
  PutShape(BindValueSlot(*this, name), std::move(shape));
}
void RuntimeContext::PutShape(uint32_t slot, Shape shape) {
  ValueName(slot);
  Remove(slot);
  slots_[slot].value = std::move(shape);
}

const Shape &RuntimeContext::GetShape(const std::string &name) const {
  return GetStored<Shape>(*this, FindValueSlot(*this, name), name, "shape");
}
const Shape &RuntimeContext::GetShape(uint32_t slot) const {
  return GetStored<Shape>(*this, slot, ValueName(slot), "shape");
}
const RuntimeValue &RuntimeContext::GetValue(const std::string &name) const {
  return GetStored<RuntimeValue>(*this, FindValueSlot(*this, name), name, "structured value");
}
RuntimeValue &RuntimeContext::GetValue(const std::string &name) {
  return const_cast<RuntimeValue &>(std::as_const(*this).GetValue(name));
}
const RuntimeValue &RuntimeContext::GetValue(uint32_t slot) const {
  return GetStored<RuntimeValue>(*this, slot, ValueName(slot), "structured value");
}

bool RuntimeContext::Has(const std::string &name) const { return Has(FindValueSlot(*this, name)); }
bool RuntimeContext::HasValue(const std::string &name) const {
  return HasValue(FindValueSlot(*this, name));
}
bool RuntimeContext::HasStructuredValue(const std::string &name) const {
  return Find<RuntimeValue>(FindValueSlot(*this, name)) != nullptr;
}
bool RuntimeContext::HasSequence(const std::string &name) const {
  return HasSequence(FindValueSlot(*this, name));
}
bool RuntimeContext::HasMap(const std::string &name) const {
  return HasMap(FindValueSlot(*this, name));
}
bool RuntimeContext::HasShape(const std::string &name) const {
  return HasShape(FindValueSlot(*this, name));
}
bool RuntimeContext::RemoveSequence(const std::string &name) {
  const auto slot = FindValueSlot(*this, name);
  return HasSequence(slot) && Remove(slot);
}
bool RuntimeContext::RemoveMap(const std::string &name) {
  const auto slot = FindValueSlot(*this, name);
  return HasMap(slot) && Remove(slot);
}
bool RuntimeContext::RemoveShape(const std::string &name) {
  const auto slot = FindValueSlot(*this, name);
  return HasShape(slot) && Remove(slot);
}
bool RuntimeContext::Remove(const std::string &name) { return Remove(FindValueSlot(*this, name)); }
bool RuntimeContext::Remove(uint32_t slot) {
  if (!HasValue(slot))
    return false;
  const bool log = events_enabled_ && Has(slot);
  slots_[slot].seed_owner = 0;
  slots_[slot].value.emplace<std::monostate>();
  if (log)
    RecordEvent({.action = RuntimeEventAction::kRemove, .name = ValueName(slot)});
  return true;
}

RuntimeContext::SlotValue RuntimeContext::TakeSlot(uint32_t slot) {
  ValueName(slot);
  slots_[slot].seed_owner = 0;
  return std::exchange(slots_[slot].value, std::monostate{});
}
void RuntimeContext::RestoreSlot(uint32_t slot, SlotValue value) {
  ValueName(slot);
  slots_[slot].seed_owner = 0;
  slots_[slot].value = std::move(value);
}

uint32_t RuntimeContext::AppendValueSlot(std::string name) {
  EXT_ENFORCE_INVALID(!name.empty(), "RuntimeContext: a value slot name must not be empty.");
  EXT_ENFORCE_INVALID(slots_.size() < kMissingSlot,
                      "RuntimeContext: value slot directory exceeds uint32_t capacity.");
  const auto slot = static_cast<uint32_t>(slots_.size());
  slots_.push_back({std::move(name), {}});
  return slot;
}

uint32_t FindValueSlot(const RuntimeContext &rt, std::string_view name) noexcept {
  for (uint32_t slot = 0; slot < rt.value_slot_count(); ++slot)
    if (rt.ValueName(slot) == name)
      return slot;
  return RuntimeContext::kMissingSlot;
}

uint32_t BindValueSlot(RuntimeContext &rt, std::string_view name) {
  const auto slot = FindValueSlot(rt, name);
  return slot == RuntimeContext::kMissingSlot ? rt.AppendValueSlot(std::string(name)) : slot;
}

ValueSlotResolver::ValueSlotResolver(RuntimeContext &rt, size_t additional_names) : rt_(rt) {
  slots_.reserve(rt.value_slot_count() + additional_names);
  for (uint32_t slot = 0; slot < rt.value_slot_count(); ++slot)
    slots_.emplace(rt.ValueName(slot), slot);
}
uint32_t ValueSlotResolver::Bind(std::string_view name) {
  if (name.empty())
    return RuntimeContext::kMissingSlot;
  const auto found = slots_.find(name);
  if (found != slots_.end())
    return found->second;
  const auto slot = rt_.AppendValueSlot(std::string(name));
  slots_.emplace(rt_.ValueName(slot), slot);
  return slot;
}

void RuntimeContext::set_retained_outputs(const std::unordered_set<std::string> &names) {
  for (auto &slot : slots_)
    slot.retained = false;
  for (const auto &name : names)
    slots_[BindValueSlot(*this, name)].retained = true;
}
bool RuntimeContext::retains_output(const std::string &name) const noexcept {
  return retains_output(FindValueSlot(*this, name));
}

const std::string &RuntimeContext::ValueName(uint32_t slot) const {
  EXT_ENFORCE_INVALID(slot < slots_.size(), "RuntimeContext: value slot ", slot,
                      " is outside the directory of ", slots_.size(), " names.");
  return slots_[slot].name;
}

uint32_t RuntimeContext::CurrentInputSlot(int index) const {
  EXT_ENFORCE_INVALID(current_input_slots_ != nullptr && index >= 0 &&
                          static_cast<size_t>(index) < current_input_slots_->size(),
                      "RuntimeContext: current node input slot ", index, " is unavailable.");
  const uint32_t slot = (*current_input_slots_)[static_cast<size_t>(index)];
  EXT_ENFORCE_INVALID(slot != std::numeric_limits<uint32_t>::max(),
                      "RuntimeContext: current node input #", index, " is unset.");
  return slot;
}

uint32_t RuntimeContext::CurrentOutputSlot(int index) const {
  EXT_ENFORCE_INVALID(current_output_slots_ != nullptr && index >= 0 &&
                          static_cast<size_t>(index) < current_output_slots_->size(),
                      "RuntimeContext: current node output slot ", index, " is unavailable.");
  const uint32_t slot = (*current_output_slots_)[static_cast<size_t>(index)];
  EXT_ENFORCE_INVALID(slot != std::numeric_limits<uint32_t>::max(),
                      "RuntimeContext: current node output #", index, " is unset.");
  return slot;
}

const Tensor &RuntimeContext::Get(const std::string &name) const {
  const Tensor &tensor = GetStored<Tensor>(*this, FindValueSlot(*this, name), name, "tensor");
  ValidateTensorDevice(tensor);
  return tensor;
}

Tensor &RuntimeContext::Get(const std::string &name) {
  return const_cast<Tensor &>(std::as_const(*this).Get(name));
}

const ExecutionPlan &RuntimeContext::GetExecutionPlan(const GraphProto &graph) {
  const void *key = static_cast<const void *>(&graph);
  auto it = execution_plans_.find(key);
  if (it == execution_plans_.end()) {
    it = execution_plans_.emplace(key, ExecutionPlan(graph)).first;
  }
  return it->second;
}

const ExecutionPlan &RuntimeContext::GetExecutionPlan(const FunctionProto &func) {
  const void *key = static_cast<const void *>(&func);
  auto it = execution_plans_.find(key);
  if (it == execution_plans_.end()) {
    it = execution_plans_.emplace(key, ExecutionPlan(func)).first;
  }
  return it->second;
}

const ExecutionPlan &RuntimeContext::GetExecutionPlan(const ModelProto &model) {
  EXT_ENFORCE_INVALID(model.has_graph(),
                      "RuntimeContext::GetExecutionPlan: model does not contain a graph.");
  const void *key = static_cast<const void *>(&model.graph());
  auto it = execution_plans_.find(key);
  if (it == execution_plans_.end()) {
    it = execution_plans_.emplace(key, ExecutionPlan(model)).first;
  }
  return it->second;
}

void RuntimeContext::ClearExecutionPlans() noexcept { execution_plans_.clear(); }

bool RuntimeContext::RegisterKernelFn(const std::string &domain, const std::string &op_type,
                                      symbolic::Device device, NodeKernelFn fn, bool overwrite) {
  const std::string d = NormaliseDomain(domain);
  const std::string key = d + ":" + op_type + symbolic::DeviceKeySuffix(device);
  if (!overwrite && custom_kernels_.find(key) != custom_kernels_.end()) {
    return false;
  }
  EXT_ENFORCE_INVALID(fn, "Kernel registration requires a factory.");
  custom_kernels_[key] = std::move(fn);
  return true;
}

bool RuntimeContext::RegisterKernelFn(const std::string &domain, const std::string &op_type,
                                      symbolic::Device device, KernelRegistration registration,
                                      bool overwrite) {
  const std::string key =
      NormaliseDomain(domain) + ":" + op_type + symbolic::DeviceKeySuffix(device);
  if (!overwrite && custom_kernels_.contains(key))
    return false;
  return RegisterKernelFn(domain, op_type, device, MakeKernelFactory(std::move(registration)),
                          overwrite);
}

void RuntimeContext::RegisterCustomKernel(const std::string &domain, const std::string &op_type,
                                          CustomKernelFn fn) {
  RegisterKernelFn(domain, op_type, device_, MakeCustomKernelFactory(std::move(fn)));
}

void RuntimeContext::RegisterCustomKernel(const std::string &domain, const std::string &op_type,
                                          ContextualCustomKernelFn fn) {
  RegisterKernelFn(domain, op_type, device_, MakeCustomKernelFactory(std::move(fn)));
}

bool RuntimeContext::UnregisterCustomKernel(const std::string &domain, const std::string &op_type) {
  const std::string d = NormaliseDomain(domain);
  return custom_kernels_.erase(d + ":" + op_type + symbolic::DeviceKeySuffix(device_)) > 0;
}

void RuntimeContext::ClearCustomKernels() { custom_kernels_.clear(); }

RuntimeContext RuntimeContext::MakeSubgraphContext(const std::string &attr_name) const {
  RuntimeContext child(kernel_ctx_,
                       RuntimeContextOptions{
                           .allocator = allocator_,
                           .io_allocator = io_allocator_,
                           .events_enabled = events_enabled_,
                           .verbose = verbose_,
                           .release_intermediates = release_intermediates_,
                           .device = device_,
                           .cpu_executor = cpu_executor_,
                           .device_arena = device_arena_,
                           .allow_host_tensors = allow_host_tensors_,
                       },
                       kernel_usage_, events_);
  ShareExecutionArena(child);
  child.retired_execution_arena_owners_ = retired_execution_arena_owners_;
  child.scheduled_arena_owner_ = scheduled_arena_owner_;
  child.io_arena_owner_ = io_arena_owner_;
  child.current_input_slots_ = current_input_slots_;
  child.current_output_slots_ = current_output_slots_;
  child.value_store_ = value_store_;
  child.functions() = functions_;
  child.custom_kernels() = custom_kernels_;
  child.set_struct_type_catalogue(struct_type_catalogue_);
  child.set_quantization_parameters(quantization_parameters_);
  child.slots_ = slots_;
  for (auto &slot : child.slots_)
    slot.retained = false;
  child.set_current_subgraph(current_node_index_, attr_name);
  return child;
}

std::optional<PersistentTensor::AppendReservation>
RuntimeContext::ReservePersistentAppend(const Tensor &past, const Shape &shape, size_t axis,
                                        int input_slot, int output_slot) {
  if (!persistent_tensors_ || persistent_session_ != dispatch_session_ || !current_input_slots_ ||
      !current_output_slots_ || input_slot < 0 || output_slot < 0)
    return std::nullopt;
  if (current_input_slots_->size() <= static_cast<size_t>(input_slot) ||
      current_output_slots_->size() <= static_cast<size_t>(output_slot) ||
      (!output_slot_io_roles().empty() &&
       static_cast<size_t>(output_slot) >= output_slot_io_roles().size()))
    return std::nullopt;
  const auto input = (*current_input_slots_)[input_slot];
  if (Find<Tensor>(input) != &past)
    return std::nullopt;
  const auto output = (*current_output_slots_)[output_slot];
  auto binding =
      std::find_if(persistent_tensors_->begin(), persistent_tensors_->end(), [&](const auto &item) {
        return item.input == input && item.output == output && item.input_view == &past &&
               item.append.Matches(past);
      });
  if (binding == persistent_tensors_->end())
    return std::nullopt;
  return binding->append.Reserve(shape, axis, persistent_tensor_initial_capacity_,
                                 AllocatorForOutput(output_slot), this);
}

Tensor RuntimeContext::CommitPersistentAppend(int output_slot,
                                              PersistentTensor::AppendReservation reservation,
                                              size_t initialized_bytes) {
  EXT_ENFORCE_INVALID(persistent_tensors_ && persistent_session_ == dispatch_session_,
                      "RuntimeContext: no active persistent invocation.");
  const auto output = CurrentOutputSlot(output_slot);
  auto binding = std::find_if(persistent_tensors_->begin(), persistent_tensors_->end(),
                              [&](const auto &item) { return item.output == output; });
  EXT_ENFORCE_INVALID(binding != persistent_tensors_->end(),
                      "RuntimeContext: output has no persistent binding.");
  binding->candidate = reservation.Commit(initialized_bytes);
  return binding->candidate->BorrowView();
}

RuntimeContext RuntimeContext::MakeFunctionContext() const {
  RuntimeContext child(kernel_ctx_,
                       RuntimeContextOptions{
                           .allocator = allocator_,
                           .io_allocator = io_allocator_,
                           .events_enabled = events_enabled_,
                           .verbose = verbose_,
                           .release_intermediates = release_intermediates_,
                           .device = device_,
                           .cpu_executor = cpu_executor_,
                           .device_arena = device_arena_,
                           .allow_host_tensors = allow_host_tensors_,
                       },
                       kernel_usage_, events_);
  ShareExecutionArena(child);
  child.retired_execution_arena_owners_ = retired_execution_arena_owners_;
  child.scheduled_arena_owner_ = scheduled_arena_owner_;
  child.io_arena_owner_ = io_arena_owner_;
  child.value_store_ = value_store_;
  child.functions() = functions_;
  child.custom_kernels() = custom_kernels_;
  child.set_struct_type_catalogue(struct_type_catalogue_);
  child.set_quantization_parameters(quantization_parameters_);
  if (events_enabled_)
    child.set_current_subgraph(current_subgraph_node_index_, current_subgraph_attr_name_);
  return child;
}

RuntimeContext RuntimeContext::MakeIsolatedContext() const {
  RuntimeContext isolated(*this, RuntimeContextOptions{
                                     .events_enabled = events_enabled_,
                                     .verbose = verbose_,
                                     .release_intermediates = release_intermediates_,
                                     .device = device_,
                                     .cpu_executor = cpu_executor_,
                                     .device_arena = device_arena_,
                                     .allow_host_tensors = allow_host_tensors_,
                                 });
  isolated.events_ = std::make_shared<EventState>();
  return isolated;
}

void RuntimeContext::SwapValues(RuntimeContext &other) noexcept {
  slots_.swap(other.slots_);
  std::swap(value_directory_identity_.id, other.value_directory_identity_.id);
  std::swap(current_input_slots_, other.current_input_slots_);
  std::swap(current_output_slots_, other.current_output_slots_);
  std::swap(dispatch_session_, other.dispatch_session_);
}

void RuntimeContext::ResetInvocation() noexcept {
  for (auto &slot : slots_)
    if (slot.seed_owner == 0)
      slot.value.emplace<std::monostate>();
  current_node_index_ = -1;
}

NodeDispatchProfiler::NodeDispatchProfiler(RuntimeContext &rt)
    : rt_(rt), active_(rt.events_enabled()) {
  if (!active_)
    return;
  start_allocated_bytes_ = rt.EventAllocatedBytes();
  start_arena_allocated_bytes_ = rt.EventArenaAllocatedBytes();
  parent_region_id_ = CurrentParallelRegionId();
  thread_id_ = std::this_thread::get_id();
  // A node-local collector holds only the regions of this dispatch, so they can
  // be read while other sessions keep writing to a shared collector, which
  // still receives every region.
  collector_ = std::make_unique<ParallelRegionCollector>(kNodeRegionCapacity,
                                                         CurrentParallelRegionCollector());
  scope_.emplace(collector_.get(), CurrentParallelRegionRunId(), parent_region_id_);
  start_time_ns_ = std::chrono::duration_cast<std::chrono::nanoseconds>(
                       std::chrono::system_clock::now().time_since_epoch())
                       .count();
  start_ = std::chrono::steady_clock::now();
}

NodeDispatchProfiler::~NodeDispatchProfiler() = default;

RuntimeThreadStatistics NodeDispatchProfiler::ThreadStatistics() const {
  RuntimeThreadStatistics statistics;
  statistics.dropped_regions = collector_->dropped_events();
  const std::span<const ParallelRegionEvent> events = collector_->events();
  // Keep the regions started by this dispatch and the regions nested in them.
  // A region is recorded when it ends, so nested regions precede their parent.
  std::unordered_map<uint64_t, uint64_t> parents;
  for (const ParallelRegionEvent &event : events)
    parents.emplace(event.region_id, event.parent_region_id);
  const auto top_level = [&](const ParallelRegionEvent &event) {
    return event.parent_region_id == parent_region_id_ && event.calling_thread_id == thread_id_;
  };
  std::unordered_set<uint64_t> own;
  for (const ParallelRegionEvent &event : events)
    if (top_level(event))
      own.insert(event.region_id);
  for (const ParallelRegionEvent &event : events) {
    bool belongs = own.contains(event.region_id);
    for (uint64_t parent = event.parent_region_id; !belongs && parent != parent_region_id_;) {
      if (own.contains(parent)) {
        belongs = true;
        break;
      }
      const auto found = parents.find(parent);
      if (found == parents.end())
        break;
      parent = found->second;
    }
    if (!belongs)
      continue;
    ++statistics.regions;
    statistics.nested_inline_regions += event.nested_inline ? 1 : 0;
    statistics.max_requested_threads =
        std::max(statistics.max_requested_threads, event.requested_threads);
    statistics.max_admitted_threads =
        std::max(statistics.max_admitted_threads, event.admitted_threads);
    statistics.max_observed_threads =
        std::max(statistics.max_observed_threads, event.observed_threads);
    if (top_level(event)) {
      statistics.total_iterations += event.total_iterations;
      statistics.wall_time_ns += event.wall_time_ns.value_or(0);
      statistics.process_cpu_time_ns += event.process_cpu_time_ns.value_or(0);
    }
  }
  return statistics;
}

void NodeDispatchProfiler::Record(const NodeProto &node, const std::string &domain,
                                  const std::string &op_type) {
  if (!active_)
    return;
  const int64_t duration_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - start_)
                                  .count();
  rt_.RecordRunNodeEvent(node, domain, op_type, start_time_ns_, duration_ns, start_allocated_bytes_,
                         ThreadStatistics(), start_arena_allocated_bytes_);
}

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
