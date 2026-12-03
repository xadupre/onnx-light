// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0
//
// libFuzzer harness for ``onnx_light::shape_inference::InferShapes``.
//
// Parses complete ModelProto bytes. The seed corpus supplies structured
// models; the last byte also selects inference options without framing.

#include "onnx_lib/shape_inference/implementation.h"
#include "onnx_proto/onnx.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

using ONNX_LIGHT_NAMESPACE::InferenceError;
using ONNX_LIGHT_NAMESPACE::ModelProto;
using ONNX_LIGHT_NAMESPACE::OpSchemaRegistry;
using ONNX_LIGHT_NAMESPACE::ShapeInferenceOptions;
using ONNX_LIGHT_NAMESPACE::TensorProto;
using ONNX_LIGHT_NAMESPACE::ValueInfoProto;
namespace shape_inference = ONNX_LIGHT_NAMESPACE::shape_inference;

namespace {

int TensorElemType(const ValueInfoProto &value) {
  if (value.has_type() && value.type().has_tensor_type()) {
    return value.type().tensor_type().elem_type();
  }
  return TensorProto::UNDEFINED;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  if (size == 0) {
    return 0;
  }
  ModelProto model;
  try {
    if (!model.ParseFromString(std::string(reinterpret_cast<const char *>(data), size)) ||
        !model.has_graph()) {
      return 0;
    }
  } catch (...) {
    return 0;
  }
  const uint8_t flags = data[size - 1];
  const bool strict = (flags & 1) != 0;
  const bool data_prop = (flags & 8) != 0;
  try {
    shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                 ShapeInferenceOptions((flags & 2) != 0, strict, data_prop));
  } catch (...) {
    // Malformed inputs may raise either inference or protobuf validation errors.
    return 0;
  }
  if (strict && size <= 4096 && model.graph().output_size() != 0) {
    // Avoid comparing symbolic shapes or requiring previously unknown outputs to stay unknown.
    std::vector<int> element_types;
    for (const auto &output : model.graph().output()) {
      element_types.push_back(TensorElemType(output));
    }
    // Newly inferred types can reveal type-check errors; disable that check on the repeat pass.
    try {
      shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                   ShapeInferenceOptions(false, 1, data_prop));
    } catch (const InferenceError &) {
      // Partial information from the first pass may expose malformed inputs on the second.
      return 0;
    }
    for (int i = 0; i < model.graph().output_size(); ++i) {
      const auto dtype = element_types.at(static_cast<size_t>(i));
      if (dtype != TensorProto::UNDEFINED && dtype != TensorElemType(model.graph().output(i))) {
        std::abort();
      }
    }
  }
  return 0;
}
