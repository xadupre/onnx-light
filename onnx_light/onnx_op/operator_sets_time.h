// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/light_op_schema/light_op_schema.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_op::time {

using core::schema::LightOpSchema;

inline constexpr const char *kDomain = "ai.time";

std::vector<LightOpSchema> GetAllOnnxOpTimeSchemasWithHistory(const std::string &op_type = "",
                                                              bool init_doc = true);

} // namespace ONNX_LIGHT_NAMESPACE::onnx_op::time
