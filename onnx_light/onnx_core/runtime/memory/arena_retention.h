// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_light_helpers.h"

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string_view>

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

/**
 * Interface shared by every arena, host or device, to read the storage it
 * holds.
 */
class ArenaCapacity {
public:
  virtual ~ArenaCapacity() = default;

  /**
   * Returns the storage capacity held by the arena, live or retained,
   * including the memory its backend keeps cached for it. Must not throw.
   */
  virtual size_t HeldSize() const noexcept = 0;
};

/**
 * Strategy deciding how much freed memory an arena keeps for reuse instead of
 * returning it to its backend. Shared by :cpp:class:`ExecutionArena`,
 * :cpp:class:`IOArena` and :cpp:class:`DeviceArena`.
 */
enum class ArenaRetention {
  /// Keeps every freed buffer, like onnxruntime's default arena. Memory only
  /// goes back to the backend through ``Trim``.
  kUnbounded,
  /// Keeps at most a fixed number of bytes; see ``SetRetentionCap``.
  kFixed,
  /// Keeps every buffer freed during a run, then releases every free buffer
  /// when the outermost run ends, like onnxruntime's arena shrinkage.
  kShrinkAfterRun,
  /// Keeps every buffer freed during a run. When the outermost run ends, the
  /// cap becomes the peak capacity that run held beyond what was live when it
  /// started, which is what the next similar run needs to allocate nothing
  /// new. Unbounded until a run ends.
  kRunPeak,
  /// Keeps every buffer like ``kUnbounded`` and refuses any new allocation or
  /// resize: a request is served only by a retained buffer of sufficient
  /// capacity, otherwise the arena throws without calling its backend.
  /// Zero-byte requests stay allowed. Meant for steady state, after a warmup.
  kFrozen,
};

/// Returns the lowercase name of ``policy``, for example ``"run_peak"``.
const char *ArenaRetentionName(ArenaRetention policy) noexcept;

/// Parses a name returned by :cpp:func:`ArenaRetentionName`.
/// @throws std::invalid_argument if ``name`` is not a known policy.
ArenaRetention ParseArenaRetention(std::string_view name);

/**
 * Retention bookkeeping shared by the arenas: active policy, cap, run nesting
 * and the live capacity measured by :cpp:enumerator:`ArenaRetention::kRunPeak`.
 *
 * The owning arena reports every capacity that becomes live or free, and
 * enforces :cpp:func:`EffectiveCap` after a release and the value returned by
 * :cpp:func:`EndRun` after a run.
 *
 * @note This class is not thread-safe; the owning arena serializes access.
 */
class ArenaRetentionState {
public:
  /// Starts with a fixed ``cap``, or :cpp:enumerator:`ArenaRetention::kUnbounded` for the maximum.
  explicit ArenaRetentionState(size_t cap = std::numeric_limits<size_t>::max()) noexcept;

  /// Returns the active policy.
  ArenaRetention policy() const noexcept { return policy_; }

  /// Returns whether the arena must refuse any allocation a retained buffer cannot serve.
  bool frozen() const noexcept { return policy_ == ArenaRetention::kFrozen; }

  /// Returns the configured or measured cap; unbounded policies report the maximum.
  size_t cap() const noexcept { return cap_; }

  /// Selects ``policy``; ``cap`` is used only by :cpp:enumerator:`ArenaRetention::kFixed`.
  void Set(ArenaRetention policy, size_t cap) noexcept;

  /// Selects :cpp:enumerator:`ArenaRetention::kFixed`, or ``kUnbounded`` for the maximum cap.
  void SetCap(size_t cap) noexcept;

  /// Returns the cap to enforce now; run-based policies defer eviction during a run.
  size_t EffectiveCap() const noexcept;

  /// Marks the start of a run. Runs nest; only the outermost one is measured.
  void BeginRun() noexcept;

  /// Marks the end of a run. Returns the cap to enforce when the outermost run
  /// ended, and ``std::nullopt`` for a nested run or an unmatched call.
  std::optional<size_t> EndRun() noexcept;

  /// Records ``capacity`` bytes that became live.
  void AddLive(size_t capacity) noexcept;

  /// Records ``capacity`` bytes that stopped being live.
  void RemoveLive(size_t capacity) noexcept;

  /// Returns the capacity currently held by live buffers.
  size_t live_capacity() const noexcept { return live_capacity_; }

  /// Returns a counter that changes whenever the cap to enforce may change: a
  /// new policy or the start or end of an outermost run. A cap computed under
  /// one epoch is stale under another one.
  uint64_t epoch() const noexcept { return epoch_; }

private:
  ArenaRetention policy_;
  size_t cap_;
  size_t active_runs_ = 0;
  size_t live_capacity_ = 0;
  size_t run_start_capacity_ = 0;
  size_t run_peak_capacity_ = 0;
  uint64_t epoch_ = 0;
};

/**
 * Calls ``BeginRun`` on construction and ``EndRun`` on destruction of an arena
 * such as :cpp:class:`ExecutionArena`, :cpp:class:`IOArena` or
 * :cpp:class:`DeviceArena`. A null arena is ignored.
 */
template <typename Arena> class ArenaRunScope {
public:
  explicit ArenaRunScope(Arena *arena) noexcept : arena_(arena) {
    if (arena_)
      arena_->BeginRun();
  }
  ~ArenaRunScope() {
    if (arena_)
      arena_->EndRun();
  }
  ArenaRunScope(const ArenaRunScope &) = delete;
  ArenaRunScope &operator=(const ArenaRunScope &) = delete;

private:
  Arena *arena_;
};

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
