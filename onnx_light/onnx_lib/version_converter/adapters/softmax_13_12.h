// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Softmax and LogSoftmax in default domain from version 13 to 12

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "onnx_lib/version_converter/adapters/adapter.h"

namespace ONNX_LIGHT_NAMESPACE::version_conversion {

class Softmax_13_12 final : public Adapter {
public:
  explicit Softmax_13_12(const std::string &op_name) : Adapter(op_name, OpSetID(13), OpSetID(12)) {}

  void adapt_softmax_13_12(const std::shared_ptr<Graph> &graph, Node *node) const {
    (void)graph; // Suppress unused parameter warning
    ONNX_ASSERTM(node->inputs().size() >= 1, "Softmax node must have at least 1 input")

    const auto *input = node->inputs()[0];
    const int64_t new_axis = getValidatedAxis(node, input, -1);
    if (new_axis < 0) {
      const auto input_rank = static_cast<int64_t>(input->sizes().size());
      node->i_(kaxis, input_rank + new_axis);
    }

    // Neighboring Flatten and Reshape nodes can be part of the original model.
    // Check their arity without rewriting their connections.
    if (node->inputs()[0]->node()->kind() == kFlatten) {
      const Node *flatten = node->inputs()[0]->node();
      ONNX_ASSERTM(flatten->inputs().size() >= 1, "Flatten node must have at least 1 input")
    }

    for (const Use &u : node->output()->uses()) {
      if (u.user->kind() == kReshape) {
        ONNX_ASSERTM(!u.user->outputs().empty(), "Reshape node must have at least 1 output")
      }
    }
  }

  Node *adapt(std::shared_ptr<Graph> graph, Node *node) const override {
    adapt_softmax_13_12(graph, node);
    return node;
  }
};

} // namespace ONNX_LIGHT_NAMESPACE::version_conversion
