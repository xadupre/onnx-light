// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/shapes/shapes_context.h"
#include "onnx_proto/onnx.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::frame {

/**
 * Infers the output of the ``frame.onnx`` operators FrameShape, FrameConcat, FrameSlice and
 * FrameGather. The view outputs receive a ViewTypeProto with their number of rows, the schema
 * of their blocks and their column order whenever the inputs determine them.
 */
void ComputeShapeFrame(core::shapes::ShapesContext &ctx, const NodeProto &node);

} // namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::frame
