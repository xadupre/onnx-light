// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/memory/simple_map.h"
#include "onnx_core/runtime/memory/simple_tensor.h"

#include <string>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::core::backend_test {

using namespace ::onnx_light::core::runtime;

/// Materialized inputs/outputs produced by a lazy case builder.
struct IoData {
  Tensors inputs;
  Tensors outputs;
  /// Map-typed inputs (e.g. for CastMap, DictVectorizer). When present,
  /// ``BuildSingleNodeCase`` declares the corresponding graph input with a
  /// ``map(key_type, value_type)`` TypeProto and stores the Map in the
  /// ``DataSet::maps`` collection so the runtime can retrieve it by name.
  std::vector<Map> maps = {};
  /// Graph input name of each entry of ``maps`` (same length). Each name must
  /// match a non-empty entry in the node's ``input`` list.
  std::vector<std::string> map_names = {};
  /// Whether ``outputs`` contains generated reference values. False explicitly
  /// marks an input-only performance data set; it is distinct from a model
  /// which legitimately produces no outputs.
  bool expected_outputs_generated = true;
};

} // namespace ONNX_LIGHT_NAMESPACE::core::backend_test
