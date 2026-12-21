// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/memory/arena_retention.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <utility>

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

namespace {

constexpr size_t kUnboundedCap = std::numeric_limits<size_t>::max();

constexpr std::array<std::pair<ArenaRetention, const char *>, 5> kRetentionNames = {{
    {ArenaRetention::kUnbounded, "unbounded"},
    {ArenaRetention::kFixed, "fixed"},
    {ArenaRetention::kShrinkAfterRun, "shrink_after_run"},
    {ArenaRetention::kRunPeak, "run_peak"},
    {ArenaRetention::kFrozen, "frozen"},
}};

} // namespace

const char *ArenaRetentionName(ArenaRetention policy) noexcept {
  for (const auto &[value, name] : kRetentionNames)
    if (value == policy)
      return name;
  return "unknown";
}

ArenaRetention ParseArenaRetention(std::string_view name) {
  for (const auto &[value, known] : kRetentionNames)
    if (name == known)
      return value;
  throw std::invalid_argument(
      "Arena: unknown retention policy '" + std::string(name) +
      "'; expected unbounded, fixed, shrink_after_run, run_peak or frozen.");
}

ArenaRetentionState::ArenaRetentionState(size_t cap) noexcept
    : policy_(cap == kUnboundedCap ? ArenaRetention::kUnbounded : ArenaRetention::kFixed),
      cap_(cap) {}

void ArenaRetentionState::Set(ArenaRetention policy, size_t cap) noexcept {
  ++epoch_;
  policy_ = policy;
  // A run-peak cap is unknown until a run ends.
  cap_ = policy == ArenaRetention::kFixed ? cap : kUnboundedCap;
}

void ArenaRetentionState::SetCap(size_t cap) noexcept {
  Set(cap == kUnboundedCap ? ArenaRetention::kUnbounded : ArenaRetention::kFixed, cap);
}

size_t ArenaRetentionState::EffectiveCap() const noexcept {
  switch (policy_) {
  case ArenaRetention::kFixed:
    return cap_;
  case ArenaRetention::kRunPeak:
    return active_runs_ != 0 ? kUnboundedCap : cap_;
  case ArenaRetention::kUnbounded:
  case ArenaRetention::kShrinkAfterRun:
  case ArenaRetention::kFrozen:
    break;
  }
  return kUnboundedCap;
}

void ArenaRetentionState::BeginRun() noexcept {
  if (active_runs_++ == 0) {
    ++epoch_;
    run_start_capacity_ = live_capacity_;
    run_peak_capacity_ = live_capacity_;
  }
}

std::optional<size_t> ArenaRetentionState::EndRun() noexcept {
  if (active_runs_ == 0 || --active_runs_ != 0)
    return std::nullopt;
  ++epoch_;
  if (policy_ == ArenaRetention::kRunPeak)
    cap_ = run_peak_capacity_ - run_start_capacity_;
  return policy_ == ArenaRetention::kShrinkAfterRun ? 0 : EffectiveCap();
}

void ArenaRetentionState::AddLive(size_t capacity) noexcept {
  live_capacity_ += capacity;
  if (active_runs_ != 0)
    run_peak_capacity_ = std::max(run_peak_capacity_, live_capacity_);
}

void ArenaRetentionState::RemoveLive(size_t capacity) noexcept {
  live_capacity_ -= std::min(live_capacity_, capacity);
}

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
