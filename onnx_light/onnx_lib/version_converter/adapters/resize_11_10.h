// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Adapter for Resize in default domain from version 11 to 10

#pragma once

#include <memory>
#include <string>

#include "onnx_lib/version_converter/adapters/adapter.h"

namespace ONNX_LIGHT_NAMESPACE::version_conversion {

class Resize_11_10 final : public Adapter {
public:
  Resize_11_10() : Adapter("Resize", OpSetID(11), OpSetID(10)) {}

  Node *adapt(std::shared_ptr<Graph>, Node *node) const override {
    const Symbol coordinate_mode("coordinate_transformation_mode");
    const Symbol nearest_mode("nearest_mode");
    const Symbol exclude_outside("exclude_outside");
    const std::string mode = node->hasAttribute(kmode) ? node->s(kmode) : "nearest";
    ONNX_ASSERTM(mode == "nearest" || mode == "linear",
                 "Resize in opset 10 supports only nearest and linear modes, got ", mode);
    ONNX_ASSERTM(node->hasAttribute(coordinate_mode) && node->s(coordinate_mode) == "asymmetric",
                 "Resize in opset 10 requires coordinate_transformation_mode=asymmetric.");
    ONNX_ASSERTM(mode != "nearest" ||
                     (node->hasAttribute(nearest_mode) && node->s(nearest_mode) == "floor"),
                 "Nearest Resize in opset 10 requires nearest_mode=floor.");
    ONNX_ASSERTM(!node->hasAttribute(exclude_outside) || node->i(exclude_outside) == 0,
                 "Resize in opset 10 requires exclude_outside=0.");

    const auto &inputs = node->inputs();
    ONNX_ASSERTM(inputs.size() == 3 || inputs.size() == 4,
                 "Resize in opset 11 requires three or four input slots.");
    ONNX_ASSERTM(inputs[0]->node()->kind() != kUndefined && inputs[2]->node()->kind() != kUndefined,
                 "Resize in opset 10 requires X and scales.");
    ONNX_ASSERTM(inputs.size() == 3 || inputs[3]->node()->kind() == kUndefined,
                 "Resize in opset 10 does not support the sizes input.");

    if (inputs.size() == 4) {
      node->removeInput(3);
    }
    // ROI and extrapolation are only used by tf_crop_and_resize.
    node->removeInput(1);
    for (Symbol attribute : {coordinate_mode, nearest_mode, exclude_outside,
                             Symbol("cubic_coeff_a"), Symbol("extrapolation_value")}) {
      if (node->hasAttribute(attribute)) {
        node->removeAttribute(attribute);
      }
    }
    return node;
  }
};

} // namespace ONNX_LIGHT_NAMESPACE::version_conversion
