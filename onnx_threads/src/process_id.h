// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_threads/config.h"

#include <cstdint>

namespace ONNX_LIGHT_NAMESPACE::core::runtime::detail {

// Returns the current process id from a cache refreshed in fork children, so hot
// fork checks avoid a system call.
uint64_t CachedProcessId() noexcept;

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime::detail
