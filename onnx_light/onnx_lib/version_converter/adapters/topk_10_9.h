// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_lib/version_converter/adapters/adapter.h"

namespace ONNX_LIGHT_NAMESPACE::version_conversion {

class TopK_10_9 final : public Adapter {
public:
  TopK_10_9() : Adapter("TopK", OpSetID(10), OpSetID(9)) {}

  Node *adapt(std::shared_ptr<Graph> graph, Node *node) const override {
    ONNX_ASSERTM(node->inputs().size() == 2, "TopK requires a K input.")
    auto *value = node->inputs()[1];
    auto *producer = value->node();
    const bool is_constant = producer->kind() == kConstant &&
                             (producer->domain().empty() || producer->domain() == "ai.onnx");
    const Tensor *tensor;
    if (is_constant) {
      ONNX_ASSERTM(producer->inputs().empty() && producer->outputs().size() == 1 &&
                       producer->hasAttribute(kvalue) &&
                       producer->kindOf(kvalue) == AttributeKind::t,
                   "TopK K must come from a Constant with a tensor value.")
      tensor = &producer->t(kvalue);
    } else {
      ONNX_ASSERTM(graph->is_constant_initializer(value),
                   "TopK K must be constant; dynamic inputs and overridable initializers cannot "
                   "be converted to attributes.")
      const auto initializer = graph->getInitializer(value->uniqueName());
      ONNX_ASSERTM(initializer != graph->initializers().end(), "TopK K initializer not found.")
      tensor = &*initializer;
    }

    ONNX_ASSERTM(tensor->sizes().size() == 1 && tensor->sizes()[0] == 1,
                 "TopK K must be a one-dimensional tensor of size 1.")
    ONNX_ASSERTM(!tensor->is_segment() && !tensor->has_data_location() &&
                     tensor->external_data().empty(),
                 "TopK K must contain inline tensor data.")
    ONNX_ASSERTM(tensor->is_raw_data() ? tensor->int64s().empty() : tensor->int64s().size() == 1,
                 "TopK K must have exactly one element in a single storage field.")
    const auto values = ReadInt64Tensor(*tensor);
    ONNX_ASSERTM(values.size() == 1 && values[0] > 0,
                 "TopK K must contain a single positive value.")
    node->i_(kk, values[0]);
    node->removeInput(1);
    if (value->uses().empty()) {
      if (is_constant)
        producer->destroy();
      else
        graph->eraseInitializerAndInput(value);
    }
    return node;
  }
};

} // namespace ONNX_LIGHT_NAMESPACE::version_conversion
