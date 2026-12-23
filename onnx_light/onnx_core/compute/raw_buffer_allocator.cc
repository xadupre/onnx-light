// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/compute/raw_buffer_allocator.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <iterator>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

AllocationHandle::AllocationHandle() noexcept = default;

AllocationHandle::AllocationHandle(RawBufferAllocator *owner, RawBuffer *buffer)
    : owner_(owner), buffer_(buffer), logical_size_(buffer == nullptr ? 0 : buffer->size()),
      retained_capacity_(buffer == nullptr ? 0 : buffer->capacity()) {
  EXT_ENFORCE(owner != nullptr, "AllocationHandle: allocator owner must not be null.");
  EXT_ENFORCE(buffer != nullptr, "AllocationHandle: buffer must not be null.");
}

AllocationHandle::AllocationHandle(RawBufferAllocator *owner, IOLease lease)
    : owner_(owner), buffer_(lease.buffer()),
      logical_size_(lease.buffer() == nullptr ? 0 : lease.logical_size()),
      retained_capacity_(lease.buffer() == nullptr ? 0 : lease.buffer()->capacity()) {
  EXT_ENFORCE(owner != nullptr, "AllocationHandle: allocator owner must not be null.");
  EXT_ENFORCE(static_cast<bool>(lease), "AllocationHandle: lease must pin an allocation.");
  lease_ = std::make_shared<IOLease>(std::move(lease));
}

RawBuffer *AllocationHandle::Release() noexcept {
  // A lease-backed handle owns no raw buffer the caller can adopt; return its
  // buffer to the arena and report that nothing was transferred.
  RawBuffer *buffer = lease_ != nullptr ? nullptr : buffer_;
  lease_.reset();
  owner_ = nullptr;
  buffer_ = nullptr;
  logical_size_ = 0;
  retained_capacity_ = 0;
  return buffer;
}

void AllocationHandle::Reset() noexcept {
  if (lease_ != nullptr) {
    // Returns the buffer through the lease and drops this handle's reference to
    // the arena, which the lease keeps alive.
    lease_.reset();
  } else if (buffer_ != nullptr) {
    owner_->Free(buffer_);
  }
  owner_ = nullptr;
  buffer_ = nullptr;
  logical_size_ = 0;
  retained_capacity_ = 0;
}

SimpleRawBufferAllocator::SimpleRawBufferAllocator(size_t capacity) : buffers_(capacity) {
  free_slots_.reserve(capacity);
  index_map_.reserve(capacity);
  // Push indices in reverse so slot 0 is popped first.
  for (size_t i = capacity; i-- > 0;) {
    free_slots_.push_back(i);
  }
}

RawBuffer *SimpleRawBufferAllocator::Allocate(size_t n_bytes) {
  if (free_slots_.empty()) {
    throw std::bad_alloc();
  }
  const size_t i = free_slots_.back();
  free_slots_.pop_back();
  // Size the buffer without zero-filling it: the caller is expected to fully
  // overwrite the result, so clearing the memory first would be wasted work.
  buffers_[i].resize(n_bytes);
  index_map_[&buffers_[i]] = i;
  total_allocated_size_ += n_bytes;
  if (total_allocated_size_ > peak_allocated_size_) {
    peak_allocated_size_ = total_allocated_size_;
  }
  ++allocated_count_;
  return &buffers_[i];
}

void SimpleRawBufferAllocator::Free(RawBuffer *buf) {
  const auto it = index_map_.find(buf);
  if (it == index_map_.end()) {
    throw std::invalid_argument(
        "SimpleRawBufferAllocator::Free: buffer does not belong to this allocator.");
  }
  const size_t i = it->second;
  total_allocated_size_ -= buffers_[i].size();
  --allocated_count_;
  buffers_[i] = RawBuffer{};
  index_map_.erase(it);
  free_slots_.push_back(i);
}

size_t SimpleRawBufferAllocator::TotalAllocatedSize() const { return total_allocated_size_; }

size_t SimpleRawBufferAllocator::PeakAllocatedSize() const { return peak_allocated_size_; }

void SimpleRawBufferAllocator::ResetPeak() { peak_allocated_size_ = total_allocated_size_; }

size_t SimpleRawBufferAllocator::capacity() const noexcept { return buffers_.size(); }

size_t SimpleRawBufferAllocator::allocated_count() const noexcept { return allocated_count_; }

ExecutionArena::ExecutionArena(size_t capacity, size_t retention_cap)
    : buffers_(capacity), live_slots_(capacity, false), lru_prev_(capacity, kNoSlot),
      lru_next_(capacity, kNoSlot), slot_capacities_(capacity, 0), retention_(retention_cap),
      live_capacities_(capacity, 0) {
  unused_slots_.reserve(capacity);
  spare_bucket_nodes_.reserve(capacity);
  for (size_t i = capacity; i-- > 0;) {
    unused_slots_.push_back(i);
  }
}

size_t ExecutionArena::SlotIndex(const RawBuffer *buf) const noexcept {
  const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(buf);
  const std::uintptr_t first = reinterpret_cast<std::uintptr_t>(buffers_.data());
  if (buffers_.empty() || address < first) {
    return buffers_.size();
  }
  const std::uintptr_t offset = address - first;
  if (offset % sizeof(RawBuffer) != 0 || offset / sizeof(RawBuffer) >= buffers_.size()) {
    return buffers_.size();
  }
  return static_cast<size_t>(offset / sizeof(RawBuffer));
}

void ExecutionArena::PushFreeBucket(size_t capacity, size_t i) {
  auto bucket = free_buckets_.lower_bound(capacity);
  if (bucket == free_buckets_.end() || bucket->first != capacity) {
    if (spare_bucket_nodes_.empty()) {
      bucket = free_buckets_.emplace_hint(bucket, capacity, std::vector<size_t>{});
    } else {
      FreeBucketNode node = std::move(spare_bucket_nodes_.back());
      spare_bucket_nodes_.pop_back();
      node.key() = capacity;
      node.mapped().clear();
      bucket = free_buckets_.insert(bucket, std::move(node));
    }
  }
  bucket->second.push_back(i);
}

void ExecutionArena::EraseFreeBucket(
    std::map<size_t, std::vector<size_t>>::iterator bucket) noexcept {
  // At most one bucket exists per slot, so the reserved spare vector never reallocates.
  spare_bucket_nodes_.push_back(free_buckets_.extract(bucket));
}

RawBuffer *ExecutionArena::Allocate(size_t n_bytes) {
  size_t i;
  size_t previous_capacity = 0;
  auto bucket = free_buckets_.lower_bound(n_bytes);

  if (retention_.frozen() && n_bytes != 0 && bucket == free_buckets_.end()) {
    throw std::runtime_error(
        "ExecutionArena::Allocate: the arena is frozen and cannot serve " +
        std::to_string(n_bytes) + " bytes; largest free buffer: " +
        std::to_string(free_buckets_.empty() ? 0 : free_buckets_.rbegin()->first) +
        " bytes, live: " + std::to_string(retention_.live_capacity()) +
        " bytes, retained: " + std::to_string(retained_size_) + " bytes.");
  }

  if (bucket != free_buckets_.end()) {
    i = bucket->second.back();
    previous_capacity = buffers_[i].capacity();
    buffers_[i].resize(n_bytes);
    SyncCapacity(i);
    bucket->second.pop_back();
    if (bucket->second.empty()) {
      EraseFreeBucket(bucket);
    }
    UntrackFreeSlot(i);
    retained_size_ -= previous_capacity;
    --retained_count_;
  } else if (!unused_slots_.empty()) {
    i = unused_slots_.back();
    buffers_[i].resize(n_bytes);
    SyncCapacity(i);
    unused_slots_.pop_back();
  } else if (!free_buckets_.empty()) {
    bucket = std::prev(free_buckets_.end());
    i = bucket->second.back();
    previous_capacity = buffers_[i].capacity();
    buffers_[i].resize(n_bytes);
    SyncCapacity(i);
    bucket->second.pop_back();
    if (bucket->second.empty()) {
      EraseFreeBucket(bucket);
    }
    UntrackFreeSlot(i);
    retained_size_ -= previous_capacity;
    --retained_count_;
  } else {
    throw std::bad_alloc();
  }

  RawBuffer *buffer = &buffers_[i];
  live_slots_[i] = true;
  live_capacities_[i] = buffer->capacity();
  retention_.AddLive(live_capacities_[i]);
  total_allocated_size_ += n_bytes;
  peak_allocated_size_ = std::max(peak_allocated_size_, total_allocated_size_);
  ++allocated_count_;
  return buffer;
}

void ExecutionArena::Free(RawBuffer *buf) {
  const size_t i = SlotIndex(buf);
  if (i >= buffers_.size() || !live_slots_[i]) {
    throw std::invalid_argument("ExecutionArena::Free: buffer is not live in this arena.");
  }

  const size_t logical_size = buffers_[i].size();
  const size_t retained_capacity = buffers_[i].capacity();
  PushFreeBucket(retained_capacity, i);
  buffers_[i].resize(0);
  SyncCapacity(i);
  total_allocated_size_ -= logical_size;
  retained_size_ += retained_capacity;
  ++retained_count_;
  --allocated_count_;
  live_slots_[i] = false;
  retention_.RemoveLive(live_capacities_[i]);
  TrackFreeSlot(i);
  EnforceRetentionCap();
}

size_t ExecutionArena::TotalAllocatedSize() const { return total_allocated_size_; }

size_t ExecutionArena::PeakAllocatedSize() const { return peak_allocated_size_; }

void ExecutionArena::ResetPeak() { peak_allocated_size_ = total_allocated_size_; }

size_t ExecutionArena::capacity() const noexcept { return buffers_.size(); }

size_t ExecutionArena::allocated_count() const noexcept { return allocated_count_; }

size_t ExecutionArena::RetainedSize() const noexcept { return retained_size_; }

size_t ExecutionArena::HeldSize() const noexcept { return held_size_; }

void ExecutionArena::SyncCapacity(size_t i) noexcept {
  const size_t capacity = buffers_[i].capacity();
  held_size_ = held_size_ - slot_capacities_[i] + capacity;
  slot_capacities_[i] = capacity;
}

size_t ExecutionArena::retained_count() const noexcept { return retained_count_; }

size_t ExecutionArena::retention_cap() const noexcept { return retention_.cap(); }

void ExecutionArena::SetRetentionCap(size_t retention_cap) noexcept {
  retention_.SetCap(retention_cap);
  EnforceRetentionCap();
}

ArenaRetention ExecutionArena::retention_policy() const noexcept { return retention_.policy(); }

void ExecutionArena::SetRetentionPolicy(ArenaRetention policy, size_t retention_cap) noexcept {
  retention_.Set(policy, retention_cap);
  EnforceRetentionCap();
}

void ExecutionArena::StopCaching() noexcept {
  SetRetentionPolicy(ArenaRetention::kFixed, 0);
  Trim();
}

void ExecutionArena::AddUser() noexcept { users_.fetch_add(1); }

void ExecutionArena::RemoveUser() noexcept {
  if (users_.fetch_sub(1) == 1 && retired_.load())
    StopCaching();
}

void ExecutionArena::Retire() noexcept {
  retired_.store(true);
  if (users_.load() == 0)
    StopCaching();
}

void ExecutionArena::BeginRun() noexcept { retention_.BeginRun(); }

void ExecutionArena::EndRun() noexcept {
  if (const std::optional<size_t> cap = retention_.EndRun())
    EvictAbove(*cap);
}

void ExecutionArena::TrackFreeSlot(size_t i) {
  lru_prev_[i] = lru_tail_;
  lru_next_[i] = kNoSlot;
  if (lru_tail_ == kNoSlot) {
    lru_head_ = i;
  } else {
    lru_next_[lru_tail_] = i;
  }
  lru_tail_ = i;
}

void ExecutionArena::UntrackFreeSlot(size_t i) {
  const size_t prev = lru_prev_[i];
  const size_t next = lru_next_[i];
  if (prev == kNoSlot) {
    lru_head_ = next;
  } else {
    lru_next_[prev] = next;
  }
  if (next == kNoSlot) {
    lru_tail_ = prev;
  } else {
    lru_prev_[next] = prev;
  }
  lru_prev_[i] = kNoSlot;
  lru_next_[i] = kNoSlot;
}

size_t ExecutionArena::EnforceRetentionCap() noexcept {
  return EvictAbove(retention_.EffectiveCap());
}

size_t ExecutionArena::EvictAbove(size_t cap) noexcept {
  size_t evicted = 0;
  while (retained_size_ > cap && lru_head_ != kNoSlot) {
    const size_t i = lru_head_;
    const size_t retained_capacity = buffers_[i].capacity();
    const auto bucket = free_buckets_.find(retained_capacity);
    auto &slots = bucket->second;
    slots.erase(std::find(slots.begin(), slots.end(), i));
    if (slots.empty()) {
      EraseFreeBucket(bucket);
    }
    // Assigning an empty buffer releases the retained bytes; the slot address stays stable.
    buffers_[i] = RawBuffer{};
    SyncCapacity(i);
    unused_slots_.push_back(i);
    retained_size_ -= retained_capacity;
    --retained_count_;
    UntrackFreeSlot(i);
    evicted += retained_capacity;
  }
  return evicted;
}

size_t ExecutionArena::Trim() noexcept {
  const size_t released = retained_size_;
  while (!free_buckets_.empty()) {
    const auto bucket = free_buckets_.begin();
    for (const size_t i : bucket->second) {
      // Assigning an empty buffer releases the retained bytes; the slot address stays stable.
      buffers_[i] = RawBuffer{};
      SyncCapacity(i);
      unused_slots_.push_back(i);
      lru_prev_[i] = kNoSlot;
      lru_next_[i] = kNoSlot;
    }
    EraseFreeBucket(bucket);
  }
  lru_head_ = kNoSlot;
  lru_tail_ = kNoSlot;
  retained_size_ = 0;
  retained_count_ = 0;
  return released;
}

// ---------------------------------------------------------------------------
// IOLease
// ---------------------------------------------------------------------------

IOLease::IOLease(std::shared_ptr<IOArena> arena, RawBuffer *buffer, size_t logical_size) noexcept
    : arena_(std::move(arena)), buffer_(buffer), logical_size_(logical_size) {}

IOLease::IOLease(IOLease &&other) noexcept
    : arena_(std::move(other.arena_)), buffer_(other.buffer_), logical_size_(other.logical_size_) {
  other.buffer_ = nullptr;
  other.logical_size_ = 0;
}

IOLease &IOLease::operator=(IOLease &&other) noexcept {
  if (this != &other) {
    Reset();
    arena_ = std::move(other.arena_);
    buffer_ = other.buffer_;
    logical_size_ = other.logical_size_;
    other.buffer_ = nullptr;
    other.logical_size_ = 0;
  }
  return *this;
}

IOLease::~IOLease() { Reset(); }

void IOLease::Reset() noexcept {
  if (buffer_ != nullptr) {
    arena_->ReturnLease(buffer_);
    buffer_ = nullptr;
    logical_size_ = 0;
    arena_.reset();
  }
}

// ---------------------------------------------------------------------------
// IOArena
// ---------------------------------------------------------------------------

IOArena::IOArena(size_t capacity, size_t retention_cap)
    : buffers_(capacity), live_slots_(capacity, false), leased_slots_(capacity, false),
      slot_capacities_(capacity, 0), retention_(retention_cap), live_capacities_(capacity, 0) {
  unused_slots_.reserve(capacity);
  slot_indices_.reserve(capacity);
  for (size_t i = capacity; i-- > 0;) {
    unused_slots_.push_back(i);
    slot_indices_.emplace(&buffers_[i], i);
  }
}

std::shared_ptr<IOArena> IOArena::Create(size_t initial_capacity, size_t retention_cap) {
  return std::shared_ptr<IOArena>(new IOArena(initial_capacity, retention_cap));
}

RawBuffer *IOArena::Allocate(size_t n_bytes) {
  size_t i;
  size_t previous_capacity = 0;
  auto bucket = free_buckets_.lower_bound(n_bytes);

  if (retention_.frozen() && n_bytes != 0 && bucket == free_buckets_.end()) {
    throw std::runtime_error(
        "IOArena::Allocate: the arena is frozen and cannot serve " + std::to_string(n_bytes) +
        " bytes; largest free buffer: " +
        std::to_string(free_buckets_.empty() ? 0 : free_buckets_.rbegin()->first) +
        " bytes, live: " + std::to_string(retention_.live_capacity()) +
        " bytes, retained: " + std::to_string(retained_size_) + " bytes.");
  }

  if (bucket != free_buckets_.end()) {
    i = bucket->second.back();
    previous_capacity = buffers_[i].capacity();
    buffers_[i].resize(n_bytes);
    SyncCapacity(i);
    bucket->second.pop_back();
    if (bucket->second.empty()) {
      free_buckets_.erase(bucket);
    }
    UntrackFreeSlot(i);
    retained_size_ -= previous_capacity;
    --retained_count_;
  } else if (!unused_slots_.empty()) {
    i = unused_slots_.back();
    buffers_[i].resize(n_bytes);
    SyncCapacity(i);
    unused_slots_.pop_back();
  } else if (!free_buckets_.empty()) {
    bucket = std::prev(free_buckets_.end());
    i = bucket->second.back();
    previous_capacity = buffers_[i].capacity();
    buffers_[i].resize(n_bytes);
    SyncCapacity(i);
    bucket->second.pop_back();
    if (bucket->second.empty()) {
      free_buckets_.erase(bucket);
    }
    UntrackFreeSlot(i);
    retained_size_ -= previous_capacity;
    --retained_count_;
  } else {
    i = buffers_.size();
    RawBuffer buffer(n_bytes);
    // Reserving geometrically keeps growth amortized; reserving before any
    // mutation keeps the slot structures consistent if an allocation fails.
    const size_t target = std::max<size_t>(i + 1, 2 * i);
    if (live_slots_.capacity() <= i)
      live_slots_.reserve(target);
    if (leased_slots_.capacity() <= i)
      leased_slots_.reserve(target);
    if (slot_capacities_.capacity() <= i)
      slot_capacities_.reserve(target);
    if (live_capacities_.capacity() <= i)
      live_capacities_.reserve(target);
    if (static_cast<float>(slot_indices_.bucket_count()) * slot_indices_.max_load_factor() <
        static_cast<float>(i + 1))
      slot_indices_.reserve(target);
    buffers_.push_back(std::move(buffer));
    slot_indices_.emplace(&buffers_.back(), i);
    live_slots_.push_back(false);
    leased_slots_.push_back(false);
    slot_capacities_.push_back(0);
    live_capacities_.push_back(0);
    SyncCapacity(i);
  }

  RawBuffer *buffer = &buffers_[i];
  live_slots_[i] = true;
  live_capacities_[i] = buffer->capacity();
  retention_.AddLive(live_capacities_[i]);
  total_allocated_size_ += n_bytes;
  peak_allocated_size_ = std::max(peak_allocated_size_, total_allocated_size_);
  ++allocated_count_;
  return buffer;
}

void IOArena::Free(RawBuffer *buf) {
  const auto slot = slot_indices_.find(buf);
  if (slot == slot_indices_.end() || !live_slots_[slot->second] || leased_slots_[slot->second]) {
    throw std::invalid_argument("IOArena::Free: buffer is not live in this arena.");
  }

  const size_t i = slot->second;
  const size_t logical_size = buffers_[i].size();
  const size_t retained_capacity = buffers_[i].capacity();
  free_buckets_[retained_capacity].push_back(i);
  buffers_[i].resize(0);
  SyncCapacity(i);
  total_allocated_size_ -= logical_size;
  retained_size_ += retained_capacity;
  ++retained_count_;
  --allocated_count_;
  live_slots_[i] = false;
  retention_.RemoveLive(live_capacities_[i]);
  TrackFreeSlot(i);
  EnforceRetentionCap();
}

IOLease IOArena::Export(RawBuffer *buf) {
  const auto slot = slot_indices_.find(buf);
  if (slot == slot_indices_.end() || !live_slots_[slot->second] || leased_slots_[slot->second]) {
    throw std::invalid_argument("IOArena::Export: buffer is not live in this arena.");
  }

  const size_t i = slot->second;
  const size_t logical_size = buffers_[i].size();
  // The buffer stays live and counted; ownership moves from the caller to the
  // lease, which pins the storage until it is released.
  leased_slots_[i] = true;
  --allocated_count_;
  ++leased_count_;
  return IOLease(shared_from_this(), buf, logical_size);
}

AllocationHandle IOArena::ExportHandle(RawBuffer *buf) {
  return AllocationHandle(this, Export(buf));
}

AllocationHandle IOArena::ExportHandle(AllocationHandle &&handle) {
  if (!handle || handle.holds_lease()) {
    throw std::invalid_argument(
        "IOArena::ExportHandle: handle must own a plain allocator-backed buffer.");
  }
  IOLease lease = Export(handle.buffer());
  handle.Release();
  return AllocationHandle(this, std::move(lease));
}

void IOArena::ReturnLease(RawBuffer *buf) noexcept {
  const auto slot = slot_indices_.find(buf);
  assert(slot != slot_indices_.end());
  const size_t i = slot->second;
  const size_t logical_size = buffers_[i].size();
  const size_t retained_capacity = buffers_[i].capacity();
  free_buckets_[retained_capacity].push_back(i);
  buffers_[i].resize(0);
  SyncCapacity(i);
  total_allocated_size_ -= logical_size;
  retained_size_ += retained_capacity;
  ++retained_count_;
  --leased_count_;
  live_slots_[i] = false;
  leased_slots_[i] = false;
  retention_.RemoveLive(live_capacities_[i]);
  TrackFreeSlot(i);
  EnforceRetentionCap();
}

size_t IOArena::TotalAllocatedSize() const { return total_allocated_size_; }

size_t IOArena::PeakAllocatedSize() const { return peak_allocated_size_; }

void IOArena::ResetPeak() { peak_allocated_size_ = total_allocated_size_; }

size_t IOArena::capacity() const noexcept { return buffers_.size(); }

size_t IOArena::allocated_count() const noexcept { return allocated_count_; }

size_t IOArena::leased_count() const noexcept { return leased_count_; }

size_t IOArena::RetainedSize() const noexcept { return retained_size_; }

size_t IOArena::HeldSize() const noexcept { return held_size_; }

void IOArena::SyncCapacity(size_t i) noexcept {
  const size_t capacity = buffers_[i].capacity();
  held_size_ = held_size_ - slot_capacities_[i] + capacity;
  slot_capacities_[i] = capacity;
}

size_t IOArena::retained_count() const noexcept { return retained_count_; }

size_t IOArena::retention_cap() const noexcept { return retention_.cap(); }

void IOArena::SetRetentionCap(size_t retention_cap) noexcept {
  retention_.SetCap(retention_cap);
  EnforceRetentionCap();
}

ArenaRetention IOArena::retention_policy() const noexcept { return retention_.policy(); }

void IOArena::SetRetentionPolicy(ArenaRetention policy, size_t retention_cap) noexcept {
  retention_.Set(policy, retention_cap);
  EnforceRetentionCap();
}

void IOArena::BeginRun() noexcept { retention_.BeginRun(); }

void IOArena::EndRun() noexcept {
  if (const std::optional<size_t> cap = retention_.EndRun())
    EvictAbove(*cap);
}

void IOArena::TrackFreeSlot(size_t i) {
  lru_order_.push_back(i);
  lru_iter_[i] = std::prev(lru_order_.end());
}

void IOArena::UntrackFreeSlot(size_t i) {
  const auto it = lru_iter_.find(i);
  lru_order_.erase(it->second);
  lru_iter_.erase(it);
}

size_t IOArena::EnforceRetentionCap() noexcept { return EvictAbove(retention_.EffectiveCap()); }

size_t IOArena::EvictAbove(size_t cap) noexcept {
  size_t evicted = 0;
  while (retained_size_ > cap && !lru_order_.empty()) {
    const size_t i = lru_order_.front();
    const size_t retained_capacity = buffers_[i].capacity();
    const auto bucket = free_buckets_.find(retained_capacity);
    auto &slots = bucket->second;
    slots.erase(std::find(slots.begin(), slots.end(), i));
    if (slots.empty()) {
      free_buckets_.erase(bucket);
    }
    // Assigning an empty buffer releases the retained bytes; the slot address
    // stays stable, so slot_indices_ remains valid. Live and leased buffers are
    // never on a free bucket, so they are untouched.
    buffers_[i] = RawBuffer{};
    SyncCapacity(i);
    unused_slots_.push_back(i);
    retained_size_ -= retained_capacity;
    --retained_count_;
    lru_order_.pop_front();
    lru_iter_.erase(i);
    evicted += retained_capacity;
  }
  return evicted;
}

size_t IOArena::Trim() noexcept {
  const size_t released = retained_size_;
  for (auto &bucket : free_buckets_) {
    for (const size_t i : bucket.second) {
      // Assigning an empty buffer releases the retained bytes; the slot address
      // stays stable, so slot_indices_ remains valid. Live and leased buffers
      // are never on a free bucket, so they are untouched.
      buffers_[i] = RawBuffer{};
      SyncCapacity(i);
      unused_slots_.push_back(i);
    }
  }
  free_buckets_.clear();
  lru_order_.clear();
  lru_iter_.clear();
  retained_size_ = 0;
  retained_count_ = 0;
  return released;
}

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
