// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>

#include "onnx_light_helpers.h"

namespace ONNX_LIGHT_NAMESPACE::core::expressions {

/**
 * @brief A dimension value: either a concrete integer or a symbolic string.
 *
 * `int64_t` is used when the dimension is statically known; `std::string`
 * when it is symbolic (e.g. `"batch"` or `"seq_length+1"`).
 *
 * @code{.cpp}
 * DimType d1 = int64_t{64};       // concrete dimension
 * DimType d2 = std::string{"N"};  // symbolic dimension
 * @endcode
 */
using DimType = std::variant<int64_t, std::string>;

/// Memoization cache mapping a symbolic expression string to its simplified form.
using SimplifiedExpressionCache = std::unordered_map<std::string, DimType>;

} // namespace ONNX_LIGHT_NAMESPACE::core::expressions
