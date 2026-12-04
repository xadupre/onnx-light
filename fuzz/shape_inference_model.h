// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_proto/onnx.h"
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <string>

namespace ONNX_LIGHT_NAMESPACE::fuzz {

// Each body has a leaf computation or an If with two smaller bodies. No
// dimension, arity, or recursion limit is taken directly from the input.
class ShapeInferenceModelBuilder {
public:
  ShapeInferenceModelBuilder(const uint8_t *data, size_t size) : data_(data), size_(size) {}

  ModelProto Build() {
    const uint8_t kind = Next() % 4;
    const int depth = Next() % 3;
    const int width = 1 + Next() % 4;
    const int length = 2 + Next() % 3;
    const int dtype = Next() % 2 == 0 ? TensorProto::FLOAT : TensorProto::INT64;
    ModelProto model;
    model.set_ir_version(8);
    model.add_opset_import()->set_version(16);
    auto &graph = *model.mutable_graph();
    graph.set_name("main");
    AddInput(graph, "state", dtype, {width});
    AddInput(graph, "cond", TensorProto::BOOL, {});

    switch (kind) {
    case 0:
      graph.add_output()->set_name(AddValue(graph, "state", "cond", depth));
      break;
    case 1: {
      AddInput(graph, "trips", TensorProto::INT64, {});
      auto &loop = AddNode(graph, "Loop", {"trips", "cond", "state"}, {"final", "samples"});
      auto &body = AddBody(loop, "body");
      body.add_input()->set_name("iteration");
      body.add_input()->set_name("keep_going");
      body.add_input()->set_name("carried");
      AddNode(body, "Identity", {"keep_going"}, {"next_cond"});
      body.add_output()->set_name("next_cond");
      const auto next = AddValue(body, "carried", "keep_going", depth);
      body.add_output()->set_name(next);
      AddNode(body, "Identity", {next}, {"sample"});
      body.add_output()->set_name("sample");
      graph.add_output()->set_name("final");
      graph.add_output()->set_name("samples");
      break;
    }
    case 2: {
      AddInput(graph, "sequence", dtype, {length, width});
      auto &scan = AddNode(graph, "Scan", {"state", "sequence"}, {"final", "samples"});
      auto *count = scan.add_attribute();
      count->set_name("num_scan_inputs");
      count->set_type(AttributeProto::INT);
      count->set_i(1);
      auto &body = AddBody(scan, "body");
      body.add_input()->set_name("carried");
      body.add_input()->set_name("item");
      AddNode(body, "Add", {"carried", "item"}, {"combined"});
      body.add_output()->set_name("combined");
      body.add_output()->set_name(AddValue(body, "combined", "cond", depth));
      graph.add_output()->set_name("final");
      graph.add_output()->set_name("samples");
      break;
    }
    default: {
      // No standard control-flow operator consumes GRAPHS. Preserve these
      // bodies on a custom op while still exercising inference on a known op.
      graph.add_output()->set_name(AddValue(graph, "state", "cond", depth));
      auto *opset = model.add_opset_import();
      opset->set_domain("fuzz");
      opset->set_version(1);
      auto &node = AddNode(graph, "GraphList", {"state", "cond"}, {"unused"});
      node.set_domain("fuzz");
      auto *attr = node.add_attribute();
      attr->set_name("bodies");
      attr->set_type(AttributeProto::GRAPHS);
      const int count = 1 + Next() % 2;
      for (int i = 0; i < count; ++i) {
        FillBody(*attr->add_graphs(), "state", "cond", depth);
      }
      break;
    }
    }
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

  static void AddInput(GraphProto &graph, const char *name, int dtype,
                       std::initializer_list<int> dims) {
    auto *input = graph.add_input();
    input->set_name(name);
    auto *tensor = input->mutable_type()->mutable_tensor_type();
    tensor->set_elem_type(dtype);
    auto *shape = tensor->mutable_shape();
    for (const int dim : dims) {
      shape->add_dim()->set_dim_value(dim);
    }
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

  void FillBody(GraphProto &graph, const std::string &value, const char *cond, int depth) {
    graph.set_name("branch");
    graph.add_output()->set_name(AddValue(graph, value, cond, depth));
  }

  std::string AddValue(GraphProto &graph, const std::string &value, const char *cond, int depth) {
    const auto output = "value_" + std::to_string(next_value_++);
    if (depth == 0) {
      if (Next() % 2 == 0) {
        AddNode(graph, "Identity", {value}, {output});
      } else {
        AddNode(graph, "Add", {value, value}, {output});
      }
    } else {
      auto &node = AddNode(graph, "If", {cond}, {output});
      FillBody(AddBody(node, "then_branch"), value, cond, depth - 1);
      FillBody(AddBody(node, "else_branch"), value, cond, depth - 1);
    }
    return output;
  }

  const uint8_t *data_;
  size_t size_;
  int next_value_ = 0;
};

} // namespace ONNX_LIGHT_NAMESPACE::fuzz
