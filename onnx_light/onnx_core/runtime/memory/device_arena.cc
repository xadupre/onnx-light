// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/memory/device_arena.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

namespace {

constexpr std::array<std::pair<DeviceArenaRetention, const char *>, 4> kRetentionNames = {{
    {DeviceArenaRetention::kUnbounded, "unbounded"},
    {DeviceArenaRetention::kFixed, "fixed"},
    {DeviceArenaRetention::kShrinkAfterRun, "shrink_after_run"},
    {DeviceArenaRetention::kRunPeak, "run_peak"},
}};

} // namespace

const char *DeviceArenaRetentionName(DeviceArenaRetention policy) noexcept {
  for (const auto &[value, name] : kRetentionNames)
    if (value == policy)
      return name;
  return "unknown";
}

DeviceArenaRetention ParseDeviceArenaRetention(std::string_view name) {
  for (const auto &[value, known] : kRetentionNames)
    if (name == known)
      return value;
  throw std::invalid_argument("DeviceArena: unknown retention policy '" + std::string(name) +
                              "'; expected unbounded, fixed, shrink_after_run or run_peak.");
}

/// Arena-backed storage; destruction returns its block to the arena.
class DeviceArena::Storage final : public DeviceStorage {
public:
  Storage(std::shared_ptr<DeviceArena> arena, size_t bytes) noexcept
      : arena_(std::move(arena)), bytes_(bytes) {}

  ~Storage() override {
    arena_->Release(std::move(slot_), std::move(index_), counted_ ? bytes_ : 0, counted_);
  }

  Storage(const Storage &) = delete;
  Storage &operator=(const Storage &) = delete;

  symbolic::Device device() const noexcept override { return arena_->device(); }
  void *data() const noexcept override { return slot_.empty() ? nullptr : block()->data(); }
  size_t size_bytes() const noexcept override { return bytes_; }

  DeviceArena *arena() const noexcept override { return arena_.get(); }
  DeviceBlock *block() const noexcept {
    return slot_.empty() ? nullptr : slot_.front().block.get();
  }

private:
  friend class DeviceArena;

  std::shared_ptr<DeviceArena> arena_;
  /// Holds the block in a one-element list node that is spliced into the
  /// arena's free list on release, so releasing never allocates.
  FreeList slot_;
  CapacityIndex::node_type index_;
  size_t bytes_;
  /// Whether the arena counts this storage as live.
  bool counted_ = false;
};

DeviceArena::DeviceArena(symbolic::Device device, size_t retention_cap)
    : device_(device), retention_policy_(retention_cap == std::numeric_limits<size_t>::max()
                                             ? DeviceArenaRetention::kUnbounded
                                             : DeviceArenaRetention::kFixed),
      retention_cap_(retention_cap) {
  EXT_ENFORCE_INVALID(symbolic::IsGPU(device_), "DeviceArena: device must be a GPU.");
}

DeviceArena::~DeviceArena() = default;

std::shared_ptr<DeviceStorage> DeviceArena::Allocate(size_t bytes) {
  std::shared_ptr<DeviceArena> self = weak_from_this().lock();
  EXT_ENFORCE_INVALID(self != nullptr, "DeviceArena: the arena must be owned by std::shared_ptr.");
  auto storage = std::make_shared<Storage>(std::move(self), bytes);
  if (bytes != 0) {
    const std::lock_guard<std::mutex> lock(mutex_);
    auto it = free_by_capacity_.lower_bound(bytes);
    if (it != free_by_capacity_.end()) {
      retained_size_ -= it->first;
      AddLiveCapacityLocked(it->first);
      storage->slot_.splice(storage->slot_.end(), free_blocks_, it->second);
      storage->index_ = free_by_capacity_.extract(it);
      ++allocated_count_;
      total_allocated_size_ += bytes;
      peak_allocated_size_ = std::max(peak_allocated_size_, total_allocated_size_);
      storage->counted_ = true;
      return storage;
    }
  }
  FreeList slot;
  CapacityIndex::node_type index;
  if (bytes != 0) {
    // The backend runs without the lock so it may call back into Python or
    // release other storages of this arena.
    std::unique_ptr<DeviceBlock> block = AllocateBlock(bytes);
    EXT_ENFORCE_INVALID(
        block != nullptr && block->data() != nullptr && block->size_bytes() >= bytes,
        "DeviceArena: the backend returned an invalid block for ", bytes, " bytes.");
    const size_t capacity = block->size_bytes();
    slot.push_back(FreeBlock{std::move(block), {}});
    CapacityIndex node_owner;
    node_owner.emplace(capacity, slot.begin());
    index = node_owner.extract(node_owner.begin());
  }
  const std::lock_guard<std::mutex> lock(mutex_);
  if (!slot.empty()) {
    ++block_allocation_count_;
    reserved_size_ += index.key();
    AddLiveCapacityLocked(index.key());
  }
  storage->slot_ = std::move(slot);
  storage->index_ = std::move(index);
  ++allocated_count_;
  total_allocated_size_ += bytes;
  peak_allocated_size_ = std::max(peak_allocated_size_, total_allocated_size_);
  storage->counted_ = true;
  return storage;
}

void DeviceArena::Fill(DeviceStorage &storage, uint8_t value, size_t bytes) {
  const auto *owned = dynamic_cast<const Storage *>(&storage);
  EXT_ENFORCE_INVALID(owned != nullptr && owned->arena() == this && bytes <= owned->size_bytes(),
                      "DeviceArena::Fill: the storage is not owned by this arena or the fill "
                      "size exceeds it.");
  if (bytes != 0)
    FillBlock(*owned->block(), value, bytes);
}

std::shared_ptr<DeviceStorage> DeviceArena::Clone(const DeviceStorage &source) {
  const auto *owned = dynamic_cast<const Storage *>(&source);
  EXT_ENFORCE_INVALID(owned != nullptr && owned->arena() == this,
                      "DeviceArena::Clone: the source storage is not owned by this arena.");
  std::shared_ptr<DeviceStorage> copy = Allocate(owned->size_bytes());
  if (owned->size_bytes() != 0)
    CopyBlock(*static_cast<Storage &>(*copy).block(), *owned->block(), owned->size_bytes());
  return copy;
}

void DeviceArena::CopyBlock(DeviceBlock &, const DeviceBlock &, size_t) {
  throw std::invalid_argument(
      "DeviceArena::CopyBlock is not implemented by this arena, its tensors cannot be copied.");
}

void DeviceArena::FillBlock(DeviceBlock &, uint8_t, size_t) {
  throw std::invalid_argument(
      "DeviceArena::FillBlock is not implemented by this arena, its tensors cannot be filled.");
}

void DeviceArena::Release(FreeList slot, CapacityIndex::node_type index, size_t bytes,
                          bool counted) noexcept {
  size_t cap = 0;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (counted) {
      total_allocated_size_ -= bytes;
      --allocated_count_;
    }
    cap = EffectiveCapLocked();
    if (!slot.empty()) {
      live_capacity_ -= index.key();
      auto entry = slot.begin();
      free_blocks_.splice(free_blocks_.end(), slot);
      retained_size_ += index.key();
      index.mapped() = entry;
      entry->by_capacity = free_by_capacity_.insert(std::move(index));
    }
  }
  EvictUntil(cap);
}

std::unique_ptr<DeviceBlock> DeviceArena::PopEvictable(size_t cap) noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (retained_size_ <= cap || free_blocks_.empty())
    return nullptr;
  FreeBlock &oldest = free_blocks_.front();
  const size_t capacity = oldest.by_capacity->first;
  std::unique_ptr<DeviceBlock> block = std::move(oldest.block);
  free_by_capacity_.erase(oldest.by_capacity);
  free_blocks_.pop_front();
  retained_size_ -= capacity;
  reserved_size_ -= capacity;
  return block;
}

size_t DeviceArena::EvictUntil(size_t cap) noexcept {
  size_t released = 0;
  // Each block is destroyed outside the lock because backends may reenter the arena.
  while (std::unique_ptr<DeviceBlock> block = PopEvictable(cap))
    released += block->size_bytes();
  return released;
}

size_t DeviceArena::TotalAllocatedSize() const noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  return total_allocated_size_;
}

size_t DeviceArena::PeakAllocatedSize() const noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  return peak_allocated_size_;
}

void DeviceArena::ResetPeak() noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  peak_allocated_size_ = total_allocated_size_;
}

size_t DeviceArena::ReservedSize() const noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  return reserved_size_;
}

size_t DeviceArena::RetainedSize() const noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  return retained_size_;
}

size_t DeviceArena::retained_count() const noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  return free_blocks_.size();
}

size_t DeviceArena::allocated_count() const noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  return allocated_count_;
}

size_t DeviceArena::block_allocation_count() const noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  return block_allocation_count_;
}

size_t DeviceArena::retention_cap() const noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  return retention_cap_;
}

void DeviceArena::SetRetentionCap(size_t retention_cap) noexcept {
  SetRetentionPolicy(retention_cap == std::numeric_limits<size_t>::max()
                         ? DeviceArenaRetention::kUnbounded
                         : DeviceArenaRetention::kFixed,
                     retention_cap);
}

DeviceArenaRetention DeviceArena::retention_policy() const noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  return retention_policy_;
}

void DeviceArena::SetRetentionPolicy(DeviceArenaRetention policy, size_t retention_cap) noexcept {
  size_t cap = 0;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    retention_policy_ = policy;
    // A run-peak cap is unknown until a run ends.
    retention_cap_ =
        policy == DeviceArenaRetention::kFixed ? retention_cap : std::numeric_limits<size_t>::max();
    cap = EffectiveCapLocked();
  }
  EvictUntil(cap);
}

void DeviceArena::BeginRun() noexcept {
  const std::lock_guard<std::mutex> lock(mutex_);
  if (active_runs_++ == 0) {
    run_start_capacity_ = live_capacity_;
    run_peak_capacity_ = live_capacity_;
  }
}

void DeviceArena::EndRun() noexcept {
  size_t cap = 0;
  {
    const std::lock_guard<std::mutex> lock(mutex_);
    if (active_runs_ == 0 || --active_runs_ != 0)
      return;
    if (retention_policy_ == DeviceArenaRetention::kRunPeak)
      retention_cap_ = run_peak_capacity_ - run_start_capacity_;
    cap = retention_policy_ == DeviceArenaRetention::kShrinkAfterRun ? 0 : EffectiveCapLocked();
  }
  EvictUntil(cap);
}

size_t DeviceArena::EffectiveCapLocked() const noexcept {
  switch (retention_policy_) {
  case DeviceArenaRetention::kFixed:
    return retention_cap_;
  case DeviceArenaRetention::kRunPeak:
    return active_runs_ != 0 ? std::numeric_limits<size_t>::max() : retention_cap_;
  case DeviceArenaRetention::kUnbounded:
  case DeviceArenaRetention::kShrinkAfterRun:
    break;
  }
  return std::numeric_limits<size_t>::max();
}

void DeviceArena::AddLiveCapacityLocked(size_t capacity) noexcept {
  live_capacity_ += capacity;
  if (active_runs_ != 0)
    run_peak_capacity_ = std::max(run_peak_capacity_, live_capacity_);
}

size_t DeviceArena::Trim() noexcept { return EvictUntil(0); }

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
