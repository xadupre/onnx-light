// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0
//
// libFuzzer harness for ``onnx_light::shape_inference::InferShapes``.
// Complete protobuf models remain unframed; a flag enables structured fallback.

#include "shape_inference_model.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::fuzz {

bool DecodeShapeInferenceInput(const uint8_t *data, size_t size, ModelProto &model,
                               bool &structured) {
  structured = false;
  if (size == 0) {
    return false;
  }
  try {
    if (model.ParseFromString(std::string(reinterpret_cast<const char *>(data), size)) &&
        model.has_graph()) {
      return true;
    }
  } catch (...) {
    // Invalid protobuf input may throw during parsing.
  }
  if ((data[size - 1] & 4) == 0) {
    return false;
  }
  model = ShapeInferenceModelBuilder(data, size - 1).Build();
  structured = true;
  return true;
}

void InferShapeInferenceModel(ModelProto &model, bool structured,
                              const ShapeInferenceOptions &options) {
  shape_inference::InferShapes(model, OpSchemaRegistry::Instance(), options);
  if (!structured) {
    return;
  }
  const std::unordered_map<std::string, int> opsets{{"", 16}, {"fuzz", 1}};
  for (auto &node : *model.mutable_graph()->mutable_node()) {
    if (node.domain() != "fuzz" || node.op_type() != "GraphList") {
      continue;
    }
    for (auto &attr : *node.mutable_attribute()) {
      if (attr.type() != AttributeProto::GRAPHS) {
        continue;
      }
      for (auto &body : *attr.mutable_graphs()) {
        shape_inference::InferShapes(&body, opsets, OpSchemaRegistry::Instance(), options);
      }
    }
  }
}

namespace {

void CollectTensorTypes(const GraphProto &graph, std::vector<size_t> &path, size_t depth,
                        TensorTypeSnapshot &snapshot) {
  const auto collect_values = [&](const auto &values, size_t field) {
    size_t index = 0;
    for (const auto &value : values) {
      if (value.has_type() && value.type().has_tensor_type()) {
        const auto &tensor = value.type().tensor_type();
        TensorTypeFacts facts;
        facts.elem_type = tensor.elem_type();
        facts.has_shape = tensor.has_shape();
        if (facts.has_shape) {
          for (const auto &dim : tensor.shape().dim()) {
            facts.dims.emplace_back(dim.has_dim_value() ? std::optional<int64_t>(dim.dim_value())
                                                        : std::nullopt);
          }
        }
        if (facts.elem_type != TensorProto::UNDEFINED || facts.has_shape) {
          auto key = path;
          key.push_back(field);
          key.push_back(index);
          snapshot.emplace(std::move(key), std::move(facts));
        }
      }
      ++index;
    }
  };
  collect_values(graph.input(), 0);
  collect_values(graph.value_info(), 1);
  collect_values(graph.output(), 2);

  if (depth == 32) {
    return;
  }
  size_t node_index = 0;
  for (const auto &node : graph.node()) {
    size_t attr_index = 0;
    for (const auto &attr : node.attribute()) {
      const auto visit = [&](const GraphProto &body, size_t graph_index) {
        path.insert(path.end(), {node_index, attr_index, graph_index});
        CollectTensorTypes(body, path, depth + 1, snapshot);
        path.resize(path.size() - 3);
      };
      if (attr.has_g()) {
        visit(attr.g(), 0);
      }
      size_t graph_index = 1;
      for (const auto &body : attr.graphs()) {
        visit(body, graph_index++);
      }
      ++attr_index;
    }
    ++node_index;
  }
}

} // namespace

TensorTypeSnapshot SnapshotTensorTypes(const GraphProto &graph) {
  TensorTypeSnapshot snapshot;
  std::vector<size_t> path;
  CollectTensorTypes(graph, path, 0, snapshot);
  return snapshot;
}

bool PreservesKnownTensorTypes(const TensorTypeSnapshot &before, const TensorTypeSnapshot &after) {
  for (const auto &[key, expected] : before) {
    const auto found = after.find(key);
    if (found == after.end()) {
      return false;
    }
    const auto &actual = found->second;
    if (expected.elem_type != TensorProto::UNDEFINED && expected.elem_type != actual.elem_type) {
      return false;
    }
    if (expected.has_shape) {
      if (!actual.has_shape || expected.dims.size() != actual.dims.size()) {
        return false;
      }
      for (size_t i = 0; i < expected.dims.size(); ++i) {
        if (expected.dims[i] && expected.dims[i] != actual.dims[i]) {
          return false;
        }
      }
    }
  }
  return true;
}

} // namespace ONNX_LIGHT_NAMESPACE::fuzz

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  using namespace ONNX_LIGHT_NAMESPACE;
  if (size == 0) {
    return 0;
  }
  ModelProto model;
  bool structured = false;
  if (!fuzz::DecodeShapeInferenceInput(data, size, model, structured)) {
    return 0;
  }
  const uint8_t flags = data[size - 1];
  const bool strict = (flags & 1) != 0;
  const bool data_prop = (flags & 8) != 0;
  try {
    fuzz::InferShapeInferenceModel(model, structured,
                                   ShapeInferenceOptions((flags & 2) != 0, strict, data_prop));
  } catch (...) {
    // Malformed inputs may raise either inference or protobuf validation errors.
    return 0;
  }
  if (strict && (structured || size <= 4096)) {
    const auto before = fuzz::SnapshotTensorTypes(model.graph());
    try {
      fuzz::InferShapeInferenceModel(model, structured, ShapeInferenceOptions(false, 1, data_prop));
    } catch (const InferenceError &) {
      // Partial information from the first pass may expose malformed inputs on the second.
      return 0;
    }
    if (!fuzz::PreservesKnownTensorTypes(before, fuzz::SnapshotTensorTypes(model.graph()))) {
      std::abort();
    }
  }
  return 0;
}
