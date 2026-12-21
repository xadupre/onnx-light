// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/memory/arena_retention.h"
#include "onnx_core/runtime/memory/simple_tensor.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

/**
 * One backend allocation owned by a :cpp:class:`DeviceArena`.
 *
 * Destruction returns the memory to the backend. The pointer and size must
 * remain stable for the block's lifetime, and the destructor must not throw.
 */
class DeviceBlock {
public:
  virtual ~DeviceBlock() = default;
  /// Returns an opaque device pointer that must never be dereferenced on the host.
  virtual void *data() const noexcept = 0;
  /// Returns the usable capacity of the block in bytes.
  virtual size_t size_bytes() const noexcept = 0;
};

/**
 * Reusing arena for the memory of one non-CPU device.
 *
 * Every runtime device allocation goes through :cpp:func:`Allocate`, which
 * reuses the smallest retained block large enough for the request and only
 * asks the backend for a new block through :cpp:func:`AllocateBlock` when no
 * retained block fits. Releasing a tensor returns its block to the arena
 * instead of to the backend. Backends customize the arena by implementing
 * :cpp:func:`AllocateBlock` and, if device tensors must be copyable,
 * :cpp:func:`CopyBlock`; the reuse policy cannot be bypassed.
 *
 * A retention cap bounds the total capacity kept on the free lists. When a
 * release pushes the retained capacity above the cap, the least-recently-freed
 * blocks are returned to the backend. Live blocks are never evicted. The cap
 * defaults to unbounded. :cpp:enum:`ArenaRetention` selects how the cap is
 * chosen; the run-based policies rely on :cpp:func:`BeginRun` and
 * :cpp:func:`EndRun`, which :cpp:class:`RuntimeSession` calls around every run.
 *
 * Storages keep their arena alive, so an arena must be owned by
 * ``std::shared_ptr``. The arena is thread-safe; backend callbacks run without
 * holding its lock.
 */
class DeviceArena : public ArenaCapacity, public std::enable_shared_from_this<DeviceArena> {
public:
  /**
   * Constructs an arena for ``device``.
   *
   * @param device         GPU device whose memory the backend allocates.
   * @param retention_cap  Maximum total capacity kept on the retained free
   *                       lists. Defaults to unbounded, disabling eviction.
   */
  explicit DeviceArena(symbolic::Device device,
                       size_t retention_cap = std::numeric_limits<size_t>::max());
  virtual ~DeviceArena();

  DeviceArena(const DeviceArena &) = delete;
  DeviceArena &operator=(const DeviceArena &) = delete;

  /// Returns the device whose memory this arena manages.
  symbolic::Device device() const noexcept { return device_; }

  /**
   * Allocates ``bytes`` from the smallest sufficient retained block, or from a
   * new backend block when none fits.
   *
   * The returned storage reports exactly ``bytes`` and returns its block to
   * this arena when destroyed. Zero-byte requests do not reach the backend.
   *
   * @throws std::invalid_argument if the arena is not owned by ``std::shared_ptr``
   *         or the backend returns an invalid block.
   */
  std::shared_ptr<DeviceStorage> Allocate(size_t bytes);

  /**
   * Fills the first ``bytes`` of storage owned by this arena with ``value``.
   *
   * @throws std::invalid_argument if ``storage`` is not owned by this arena,
   *         ``bytes`` exceeds its size, or the arena does not implement
   *         :cpp:func:`FillBlock`.
   */
  void Fill(DeviceStorage &storage, uint8_t value, size_t bytes);

  /**
   * Copies storage owned by this arena into a new allocation from this arena.
   *
   * @throws std::invalid_argument if ``source`` is not owned by this arena or
   *         if the arena does not implement :cpp:func:`CopyBlock`.
   */
  std::shared_ptr<DeviceStorage> Clone(const DeviceStorage &source);

  /// Returns the logical bytes held by live storages.
  size_t TotalAllocatedSize() const noexcept;

  /// Returns the peak logical live-byte count.
  size_t PeakAllocatedSize() const noexcept;

  /// Resets the live-byte peak to the current live-byte count.
  void ResetPeak() noexcept;

  /// Returns the capacity of every backend block held, live or retained.
  size_t ReservedSize() const noexcept;

  /**
   * Returns the storage capacity held for this arena: :cpp:func:`ReservedSize`
   * plus the memory the backend keeps cached for it
   * (:cpp:func:`BackendCachedSize`).
   *
   * It has the meaning of :cpp:func:`ExecutionArena::HeldSize` and
   * :cpp:func:`IOArena::HeldSize`, so the capacity of an arena is read the
   * same way on every device.
   */
  size_t HeldSize() const noexcept override;

  /// Returns the total capacity of free retained blocks.
  size_t RetainedSize() const noexcept;

  /// Returns the number of free retained blocks.
  size_t retained_count() const noexcept;

  /// Returns the number of live storages.
  size_t allocated_count() const noexcept;

  /// Returns how many blocks were requested from the backend since construction.
  size_t block_allocation_count() const noexcept;

  /// Returns the maximum total capacity kept on the retained free lists.
  size_t retention_cap() const noexcept;

  /// Sets a fixed retention cap and evicts least-recently-freed blocks if
  /// needed. An unbounded cap selects :cpp:enumerator:`ArenaRetention::kUnbounded`,
  /// any other value :cpp:enumerator:`ArenaRetention::kFixed`.
  void SetRetentionCap(size_t retention_cap) noexcept;

  /// Returns the active retention policy.
  ArenaRetention retention_policy() const noexcept;

  /**
   * Selects the retention policy and evicts blocks above the resulting cap.
   *
   * @param policy         Retention strategy.
   * @param retention_cap  Cap in bytes, used only by
   *                       :cpp:enumerator:`ArenaRetention::kFixed`.
   */
  void SetRetentionPolicy(ArenaRetention policy, size_t retention_cap = 0) noexcept;

  /**
   * Marks the start of a run. Runs nest and may overlap; only the outermost
   * one is measured. Pair every call with :cpp:func:`EndRun`.
   */
  void BeginRun() noexcept;

  /// Marks the end of a run and, after the outermost one, applies the
  /// run-based retention policies.
  void EndRun() noexcept;

  /**
   * Returns every free retained block to the backend.
   *
   * @returns The number of retained bytes released.
   */
  size_t Trim() noexcept;

protected:
  /**
   * Returns the memory the backend keeps cached for this arena outside its
   * blocks, such as a device memory pool that keeps freed blocks for reuse.
   * Must not throw. The default implementation returns ``0``.
   */
  virtual size_t BackendCachedSize() const noexcept { return 0; }

  /**
   * Allocates a new backend block of at least ``bytes`` bytes on
   * :cpp:func:`device`. Called only by :cpp:func:`Allocate` when no retained
   * block fits, never with zero bytes.
   */
  virtual std::unique_ptr<DeviceBlock> AllocateBlock(size_t bytes) = 0;

  /**
   * Copies the first ``bytes`` bytes of ``source`` into ``destination`` on
   * :cpp:func:`device` without staging through host memory. The copy must be
   * complete, or ordered before any later use of either block, on return.
   * Only :cpp:func:`Clone` calls it, that is when a device tensor is copied,
   * for example into a retained sequence; plain tensor outputs are never
   * copied. The default implementation throws ``std::invalid_argument``, so
   * tensors of an arena that does not override it cannot be copied.
   */
  virtual void CopyBlock(DeviceBlock &destination, const DeviceBlock &source, size_t bytes);

  /**
   * Fills the first ``bytes`` of ``destination`` on :cpp:func:`device` with
   * ``value``. Called by :cpp:func:`Fill`; the default implementation throws.
   */
  virtual void FillBlock(DeviceBlock &destination, uint8_t value, size_t bytes);

private:
  class Storage;

  struct FreeBlock;
  using FreeList = std::list<FreeBlock>;
  using CapacityIndex = std::multimap<size_t, FreeList::iterator>;
  struct FreeBlock {
    std::unique_ptr<DeviceBlock> block;
    CapacityIndex::iterator by_capacity;
  };

  /// Returns a released block to the retained free lists. ``slot`` and ``index``
  /// are the pre-allocated bookkeeping nodes of that block, so releasing never
  /// allocates. ``counted`` tells whether the storage was counted as live.
  void Release(FreeList slot, CapacityIndex::node_type index, size_t bytes, bool counted) noexcept;
  /// Removes the least-recently-freed block when the retained capacity exceeds
  /// the cap; returns ``nullptr`` when nothing must be evicted. A policy cap
  /// carries the retention epoch it was computed in: once another thread changes
  /// the policy or starts or ends a run, the current effective cap replaces it.
  /// An explicit cap (``epoch`` empty, as in ``Trim``) always applies.
  std::unique_ptr<DeviceBlock> PopEvictable(size_t cap, std::optional<uint64_t> epoch) noexcept;
  /// Evicts least-recently-freed blocks until the retained capacity fits the cap.
  size_t EvictUntil(size_t cap, std::optional<uint64_t> epoch) noexcept;

  const symbolic::Device device_;
  mutable std::mutex mutex_;
  /// Free blocks in least-recently-freed order; front is the eviction candidate.
  FreeList free_blocks_;
  CapacityIndex free_by_capacity_;
  /// Retention policy; its live capacity counts the backend blocks held by live storages.
  ArenaRetentionState retention_;
  size_t total_allocated_size_ = 0;
  size_t peak_allocated_size_ = 0;
  size_t reserved_size_ = 0;
  size_t retained_size_ = 0;
  size_t allocated_count_ = 0;
  size_t block_allocation_count_ = 0;
};

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
