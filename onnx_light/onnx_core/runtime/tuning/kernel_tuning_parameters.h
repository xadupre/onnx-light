// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/symbolic/sym_tensor.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <type_traits>
#include <unordered_map>
#include <variant>

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

using symbolic::Device;

/**
 * Identifies one tunable kernel implementation and element type.
 *
 * ``tuning_abi`` must change whenever persisted parameters for the
 * implementation become incompatible.
 */
struct KernelTuningKey {
  std::string library;
  std::string kernel;
  std::string implementation;
  int32_t element_type = 0;
  Device device = Device::kUndefined;
  uint32_t tuning_abi = 0;

  bool operator==(const KernelTuningKey &) const = default;
};

/** Hashes every field of a :cpp:class:`KernelTuningKey`. */
struct KernelTuningKeyHash {
  size_t operator()(const KernelTuningKey &key) const noexcept;
};

/** Stores one portable scalar tuning value. */
using TuningValue = std::variant<int64_t, double, bool, std::string>;

/**
 * Returns the stable type name of a tuning value.
 *
 * Returns:
 *   One of ``"int64"``, ``"double"``, ``"bool"``, or ``"string"``.
 */
std::string_view TuningValueTypeName(const TuningValue &value) noexcept;

/** Stores the named values associated with an exact tuning key. */
struct KernelTuningParameters {
  KernelTuningKey key;
  std::unordered_map<std::string, TuningValue> values;

  /** Returns whether a named value is present. */
  bool Contains(std::string_view name) const;

  /**
   * Returns a named value with its exact scalar type, or ``nullptr``.
   *
   * This query-style accessor returns ``nullptr`` when the name is absent or
   * when it exists with another scalar type.
   *
   * Returns:
   *   A pointer to the requested value, or ``nullptr``.
   */
  template <typename T> const T *TryGet(std::string_view name) const noexcept {
    static_assert(std::is_same_v<T, int64_t> || std::is_same_v<T, double> ||
                      std::is_same_v<T, bool> || std::is_same_v<T, std::string>,
                  "T must be one of the TuningValue alternatives.");
    auto found = values.find(std::string(name));
    return found == values.end() ? nullptr : std::get_if<T>(&found->second);
  }

  /**
   * Returns a named value with its exact scalar type.
   *
   * @throws std::invalid_argument if the name is absent or has another type.
   *
   * Returns:
   *   The requested value.
   */
  template <typename T> const T &Get(std::string_view name) const {
    static_assert(std::is_same_v<T, int64_t> || std::is_same_v<T, double> ||
                      std::is_same_v<T, bool> || std::is_same_v<T, std::string>,
                  "T must be one of the TuningValue alternatives.");
    auto found = values.find(std::string(name));
    if (found == values.end()) {
      ThrowMissingValue(name);
    }
    const T *value = std::get_if<T>(&found->second);
    if (value == nullptr) {
      ThrowWrongType(name, TuningTypeName<T>(), TuningValueTypeName(found->second));
    }
    return *value;
  }

private:
  template <typename T> static constexpr std::string_view TuningTypeName() {
    if constexpr (std::is_same_v<T, int64_t>) {
      return "int64";
    } else if constexpr (std::is_same_v<T, double>) {
      return "double";
    } else if constexpr (std::is_same_v<T, bool>) {
      return "bool";
    } else {
      return "string";
    }
  }

  [[noreturn]] static void ThrowMissingValue(std::string_view name);
  [[noreturn]] static void ThrowWrongType(std::string_view name, std::string_view expected,
                                          std::string_view actual);
};

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
