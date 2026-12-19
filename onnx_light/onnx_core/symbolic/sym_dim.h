// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_light_helpers.h"

#include <cstdint>
#include <string>
#include <utility>
#include <variant>

namespace ONNX_LIGHT_NAMESPACE::core::symbolic {

/**
 * A single shape dimension that is either a concrete non-negative integer or
 * a symbolic expression represented as a string. ``SymDim`` is used by
 * ``SymShape`` to describe both fully-known and partially-symbolic shapes.
 */
class SymDim {
public:
  /// Default constructs a zero-valued integer dimension.
  SymDim() : value_(static_cast<int64_t>(0)) {}

  /// Constructs an integer-valued dimension.
  SymDim(int64_t value) : value_(value) {}

  /// Constructs a symbolic dimension expressed as a string expression.
  SymDim(std::string expr) : value_(std::move(expr)) {}

  /// Convenience overload for C string literals.
  SymDim(const char *expr) : value_(std::string(expr)) {}

  /// Returns ``true`` when the dimension holds a concrete integer value.
  bool IsInt() const noexcept { return std::holds_alternative<int64_t>(value_); }

  /// Returns ``true`` when the dimension holds a symbolic expression string.
  bool IsExpr() const noexcept { return std::holds_alternative<std::string>(value_); }

  /// Returns the integer value. Throws ``std::bad_variant_access`` if the
  /// dimension is not an integer.
  int64_t AsInt() const { return std::get<int64_t>(value_); }

  /// Returns the symbolic expression. Throws ``std::bad_variant_access`` if
  /// the dimension is not a string expression.
  const std::string &AsExpr() const { return std::get<std::string>(value_); }

  /// Equality compares both the alternative and the underlying value.
  bool operator==(const SymDim &other) const noexcept { return value_ == other.value_; }
  bool operator!=(const SymDim &other) const noexcept { return !(*this == other); }

  /// Returns a human-readable representation of the dimension: the integer
  /// value for concrete dimensions, or the symbolic expression for string
  /// dimensions.
  std::string ToString() const;

private:
  std::variant<int64_t, std::string> value_;
};

} // namespace ONNX_LIGHT_NAMESPACE::core::symbolic
