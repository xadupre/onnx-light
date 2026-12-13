// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/shapes/shapes/math/shape_math.h"

#include "onnx_core/shapes/shape_check.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::math {

void ComputeShapeNeg(ShapesContext &ctx, const NodeProto &node, const char *x) {
  CheckNodeOpAndOutput(node, "Neg", "ComputeShapeNeg");
  // Neg is element-wise in every supported opset revision: the output
  // dtype and shape match the input.
  if (!ctx.Has(x) && ctx.HasType(x) && ctx.GetType(x).has_tensor_type()) {
    ctx.SetType(node.output(0), ctx.GetType(x));
    return;
  }
  const SymTensor &input = ctx.Get(x);
  ctx.Set(node.output(0), SymTensor(nullptr, input.Dtype(), input.Shape()));
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::math
