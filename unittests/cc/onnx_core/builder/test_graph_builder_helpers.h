// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/builder/graph_builder.h"
#include "onnx_op/operator_sets.h"

#include <initializer_list>
#include <unordered_map>

namespace Test::graph_builder_test {

using namespace ONNX_LIGHT_NAMESPACE;

// Schema provider backed by the built-in ONNX operator schemas.
inline core::builder::GraphBuilder::SchemaLookupFn SchemaLookup() {
  return [](const std::string &op_type) {
    return onnx_op::GetAllOnnxOpSchemasWithHistory(op_type, /*init_doc=*/false);
  };
}

inline core::symbolic::SymShape MakeShape(std::initializer_list<int64_t> dims) {
  core::symbolic::SymShape shape;
  for (int64_t d : dims) {
    shape.PushBack(core::symbolic::SymDim(d));
  }
  return shape;
}

inline void ComputeReferenceMemory(core::compute::ComputeContext &context, const GraphProto &graph,
                                   const core::builder::GraphBuilder &builder,
                                   const std::unordered_map<std::string, std::string> &tags) {
  const auto &source = builder.Shapes();
  context.Shapes() = source.MakeChildContext(graph);
  const auto copy_value = [&](const std::string &name) {
    if (!name.empty() && (source.Has(name) || source.HasType(name)))
      context.Shapes().CopyValueFrom(name, source, name);
  };
  for (const auto &initializer : graph.initializer())
    copy_value(initializer.name());
  for (const auto &node : graph.node()) {
    for (const auto &input : node.input())
      copy_value(input);
    for (const auto &output : node.output())
      copy_value(output);
  }
  context.ComputeInPlaceReuseGraph(graph, context.Shapes(), false, tags);
  context.ComputePeakMemory(graph, builder.device());
}

inline const core::compute::ComputeContext &
ProfileBuilderMemory(core::builder::GraphBuilder &builder, const GraphProto &graph) {
  auto &context = const_cast<core::compute::ComputeContext &>(builder.Compute());
  context.RefreshIncrementalMemory(graph.node(), context.Shapes(), builder.device());
  return context;
}

} // namespace Test::graph_builder_test
