// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/light_op_schema/light_op_schema.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_op::frame {

using core::schema::LightOpSchema;

/// The frame.onnx operator domain string.
inline constexpr const char *kDomain = "frame.onnx";

/**
 * Returns the versioned schema history of the operators of the ``frame.onnx`` domain:
 * FrameShape, FrameConcat, FrameSlice, FrameGather, FrameGraph and FrameSQL.
 */
std::vector<LightOpSchema> GetAllOnnxOpFrameSchemasWithHistory(const std::string &op_type = "",
                                                               bool init_doc = true);

} // namespace ONNX_LIGHT_NAMESPACE::onnx_op::frame
