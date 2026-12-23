// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "process_id.h"

#include <atomic>

#if defined(_WIN32)
#define NOMINMAX
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#endif

namespace ONNX_LIGHT_NAMESPACE::core::runtime::detail {
namespace {

uint64_t ReadProcessId() noexcept {
#if defined(_WIN32)
  return static_cast<uint64_t>(GetCurrentProcessId());
#else
  return static_cast<uint64_t>(getpid());
#endif
}

std::atomic<uint64_t> &ProcessIdSlot() noexcept {
  static std::atomic<uint64_t> slot{0};
  return slot;
}

#if !defined(_WIN32)
void RefreshProcessIdInChild() noexcept {
  ProcessIdSlot().store(ReadProcessId(), std::memory_order_release);
}
#endif

uint64_t InitializeProcessId() noexcept {
#if !defined(_WIN32)
  // Without the child handler the cache would go stale; fall back to system calls.
  if (pthread_atfork(nullptr, nullptr, &RefreshProcessIdInChild) != 0) {
    return 0;
  }
#endif
  ProcessIdSlot().store(ReadProcessId(), std::memory_order_release);
  return 1;
}

} // namespace

uint64_t CachedProcessId() noexcept {
  static const uint64_t cached = InitializeProcessId();
  if (cached == 0) {
    return ReadProcessId();
  }
  return ProcessIdSlot().load(std::memory_order_acquire);
}

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime::detail
