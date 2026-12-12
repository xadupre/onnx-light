// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "onnx_light_helpers.h"

namespace ONNX_LIGHT_NAMESPACE {

class TensorProto;

/// Keeps an unloaded backing reference opaque to shape inference, without changing its bytes
/// or preventing explicit loading. Does not change other tensors sharing the original source.
ONNX_LIGHT_PROTO_API void KeepDeferredWeightOpaqueToShapeInference(TensorProto &tensor);

/// Returns whether shape inference may read an unloaded deferred payload for value annotations.
ONNX_LIGHT_PROTO_API bool CanReadDeferredWeightForShapeInference(const TensorProto &tensor);

} // namespace ONNX_LIGHT_NAMESPACE
