// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_lib/shape_inference/implementation.h"
#include "onnx_proto/onnx.h"

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::fuzz {

class ShapeInferenceModelBuilder {
public:
  ShapeInferenceModelBuilder(const uint8_t *data, size_t size) : data_(data), size_(size) {}

  ModelProto Build() {
    const int kind = Next() % 4;
    const int depth = 1 + Next() % 2;
    const int width = 1 + Next() % 4;
    const int length = 1 + Next() % 3;
    const int dtype = Next() % 2 == 0 ? TensorProto::FLOAT : TensorProto::INT64;
    malformed_ = (Next() & 1) != 0;

    ModelProto model;
    model.set_ir_version(8);
    model.add_opset_import()->set_version(16);
    auto &graph = *model.mutable_graph();
    graph.set_name("main");
    AddInput(graph, "state", dtype, {width});
    AddInput(graph, "cond", TensorProto::BOOL, {});
    AddInput(graph, "trips", TensorProto::INT64, {});
    AddInput(graph, "sequence", dtype, {length, width});

    std::string output;
    if (kind < 3) {
      output = AddControlFlow(graph, "state", "cond", "trips", "sequence", depth, kind);
    } else {
      output = AddLeaf(graph, "state");
      auto *opset = model.add_opset_import();
      opset->set_domain("fuzz");
      opset->set_version(1);
      auto &node = AddNode(graph, "GraphList", {"state"}, {"unused"});
      node.set_domain("fuzz");
      auto *attr = node.add_attribute();
      attr->set_name("bodies");
      attr->set_type(AttributeProto::GRAPHS);
      const int count = 1 + Next() % 2;
      for (int i = 0; i < count; ++i) {
        auto &body = *attr->add_graphs();
        const auto prefix = NewName();
        const auto state = prefix + "_state";
        const auto cond = prefix + "_cond";
        const auto trips = prefix + "_trips";
        const auto sequence = prefix + "_sequence";
        body.set_name(prefix);
        AddInput(body, state, dtype, {width});
        AddInput(body, cond, TensorProto::BOOL, {});
        AddInput(body, trips, TensorProto::INT64, {});
        AddInput(body, sequence, dtype, {length, width});
        body.add_output()->set_name(
            AddControlFlow(body, state, cond, trips, sequence, depth, Next() % 3));
      }
    }
    SetTensorType(*graph.add_output(), output, dtype, {width});
    return model;
  }

private:
  uint8_t Next() {
    if (size_ == 0) {
      return 0;
    }
    --size_;
    return *data_++;
  }

  std::string NewName() { return "v" + std::to_string(next_value_++); }

  static void SetTensorType(ValueInfoProto &value, const std::string &name, int dtype,
                            std::initializer_list<int> dims) {
    value.set_name(name);
    auto *tensor = value.mutable_type()->mutable_tensor_type();
    tensor->set_elem_type(dtype);
    auto *shape = tensor->mutable_shape();
    for (const int dim : dims) {
      shape->add_dim()->set_dim_value(dim);
    }
  }

  static void AddInput(GraphProto &graph, const std::string &name, int dtype,
                       std::initializer_list<int> dims) {
    SetTensorType(*graph.add_input(), name, dtype, dims);
  }

  static NodeProto &AddNode(GraphProto &graph, const char *op,
                            std::initializer_list<std::string> inputs,
                            std::initializer_list<std::string> outputs) {
    auto *node = graph.add_node();
    node->set_op_type(op);
    for (const auto &input : inputs) {
      node->add_input(input);
    }
    for (const auto &output : outputs) {
      node->add_output(output);
    }
    return *node;
  }

  static GraphProto &AddBody(NodeProto &node, const char *name) {
    auto *attr = node.add_attribute();
    attr->set_name(name);
    attr->set_type(AttributeProto::GRAPH);
    auto *graph = attr->mutable_g();
    graph->set_name(name);
    return *graph;
  }

  std::string AddLeaf(GraphProto &graph, const std::string &value) {
    const auto output = NewName() + "_out";
    if ((Next() & 1) == 0) {
      AddNode(graph, "Identity", {value}, {output});
    } else {
      AddNode(graph, "Add", {value, value}, {output});
    }
    return output;
  }

  std::string AddValue(GraphProto &graph, const std::string &value, const std::string &cond,
                       const std::string &trips, const std::string &sequence, int depth) {
    if (depth == 0) {
      return AddLeaf(graph, value);
    }
    return AddControlFlow(graph, value, cond, trips, sequence, depth, Next() % 3);
  }

  std::string AddControlFlow(GraphProto &graph, const std::string &value, const std::string &cond,
                             const std::string &trips, const std::string &sequence, int depth,
                             int kind) {
    const auto prefix = NewName();
    const auto output = prefix + "_out";
    if (kind == 0) {
      auto &node = AddNode(graph, "If", {cond}, {output});
      for (const char *name : {"then_branch", "else_branch"}) {
        auto &body = AddBody(node, name);
        body.add_output()->set_name(AddValue(body, value, cond, trips, sequence, depth - 1));
      }
      return output;
    }

    if (kind == 1) {
      auto &node = AddNode(graph, "Loop", {trips, cond, value}, {output, prefix + "_samples"});
      auto &body = AddBody(node, "body");
      body.add_input()->set_name(prefix + "_iteration");
      body.add_input()->set_name(prefix + "_cond");
      body.add_input()->set_name(prefix + "_state");
      AddNode(body, "Identity", {prefix + "_cond"}, {prefix + "_next_cond"});
      body.add_output()->set_name(prefix + "_next_cond");
      const auto next =
          AddValue(body, prefix + "_state", prefix + "_cond", trips, sequence, depth - 1);
      body.add_output()->set_name(next);
      AddNode(body, "Identity", {next}, {prefix + "_sample"});
      body.add_output()->set_name(prefix + "_sample");
      MakeMalformed(body, prefix);
    } else {
      auto &node = AddNode(graph, "Scan", {value, sequence}, {output, prefix + "_samples"});
      auto *count = node.add_attribute();
      count->set_name("num_scan_inputs");
      count->set_type(AttributeProto::INT);
      count->set_i(1);
      auto &body = AddBody(node, "body");
      body.add_input()->set_name(prefix + "_state");
      body.add_input()->set_name(prefix + "_item");
      AddNode(body, "Add", {prefix + "_state", prefix + "_item"}, {prefix + "_combined"});
      body.add_output()->set_name(prefix + "_combined");
      body.add_output()->set_name(
          AddValue(body, prefix + "_combined", cond, trips, sequence, depth - 1));
      MakeMalformed(body, prefix);
    }
    return output;
  }

  void MakeMalformed(GraphProto &body, const std::string &prefix) {
    if (malformed_ && !made_malformed_) {
      body.add_input()->set_name(prefix + "_extra");
      made_malformed_ = true;
    }
  }

  const uint8_t *data_;
  size_t size_;
  int next_value_ = 0;
  bool malformed_ = false;
  bool made_malformed_ = false;
};

struct TensorTypeFacts {
  int elem_type = TensorProto::UNDEFINED;
  bool has_shape = false;
  std::vector<std::optional<int64_t>> dims;
};

using TensorTypeSnapshot = std::map<std::vector<size_t>, TensorTypeFacts>;

bool DecodeShapeInferenceInput(const uint8_t *data, size_t size, ModelProto &model,
                               bool &structured);
void InferShapeInferenceModel(ModelProto &model, bool structured,
                              const ShapeInferenceOptions &options);
TensorTypeSnapshot SnapshotTensorTypes(const GraphProto &graph);
bool PreservesKnownTensorTypes(const TensorTypeSnapshot &before, const TensorTypeSnapshot &after);

} // namespace ONNX_LIGHT_NAMESPACE::fuzz
