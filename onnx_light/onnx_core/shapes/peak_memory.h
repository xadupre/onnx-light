// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/symbolic/sym_dim.h"

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE {
class NodeProto;

namespace core::symbolic {
enum class Device : int32_t;
class SymShape;
} // namespace core::symbolic

namespace core::shapes {

/**
 * Describes additional peak memory in bytes, excluding declared inputs and outputs.
 * ``worst_case`` is always present, as a nonnegative integer or a nonempty
 * symbolic expression. An unresolved symbol requires a caller-supplied bound
 * before memory admission; it never means zero bytes.
 *
 * ``average_case`` is absent when no justified expectation is available.
 * Deterministic workspace requirements have equal worst and average cases.
 */
struct PeakMemoryEstimate {
  symbolic::SymDim worst_case{"peak_memory_unknown"};
  std::optional<symbolic::SymDim> average_case;

  PeakMemoryEstimate() = default;
  /// Constructs a concrete upper bound without assuming an average.
  PeakMemoryEstimate(int64_t bytes) : worst_case(bytes) {}
  PeakMemoryEstimate(symbolic::SymDim maximum, std::optional<symbolic::SymDim> average)
      : worst_case(std::move(maximum)), average_case(std::move(average)) {}
  static PeakMemoryEstimate Exact(symbolic::SymDim bytes) { return {bytes, bytes}; }
  bool operator==(const PeakMemoryEstimate &) const = default;
};

/// Returns an unresolved operator-wide bound, covering every invocation and device.
PeakMemoryEstimate UnknownPeakMemory(const std::string &domain, const std::string &op_type);

/** Node-aware peak-memory estimator, with access to attributes and optional input names. */
using ComputePeakMemoryNodeFn = std::function<PeakMemoryEstimate(
    symbolic::Device, const NodeProto &, const std::vector<symbolic::SymShape> &)>;

} // namespace core::shapes
} // namespace ONNX_LIGHT_NAMESPACE
