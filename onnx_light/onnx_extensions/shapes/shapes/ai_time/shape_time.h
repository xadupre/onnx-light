// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/shapes/shapes_context.h"
#include "onnx_proto/onnx.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::ai_time {

void ComputeShapeTime(core::shapes::ShapesContext &ctx, const NodeProto &node);

} // namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::ai_time
