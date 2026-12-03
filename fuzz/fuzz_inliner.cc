// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0
//
// The final byte selects raw/structured input and the inliner mode.

#include "onnx_lib/checker.h"
#include "onnx_lib/inliner/inliner.h"
#include "onnx_manipulations/parser.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>

namespace {

using namespace ONNX_LIGHT_NAMESPACE;

constexpr auto kStructured = 0x01;
constexpr auto kConvertVersion = 0x02;
constexpr auto kSelect = 0x04;
constexpr auto kExclude = 0x08;
constexpr auto kSchemaFunctions = 0x10;
constexpr auto kMismatchedOpsets = 0x20;
constexpr auto kCheckResult = 0x40;
constexpr auto kCycle = 0x80;

ModelProto MakeModel(uint8_t options, uint8_t variant) {
  ModelProto model;
  const auto status = OnnxParser::Parse(model, R"(
    <ir_version: 10, opset_import: ["" : 22, "local" : 1]>
    main (float[N] X, bool C) => (float[N] Y) {
      T = local.Outer(X)
      U = HardSwish(T)
      Y = If(C) <
        then_branch = then_graph () => (float[N] R) { R = local.Outer(U) },
        else_branch = else_graph () => (float[N] R) { R = local.Leaf(U) }
      >
    }
    <domain: "local", opset_import: ["" : 22, "local" : 1]>
    Leaf <alpha> (x) => (y) {
      c = Constant <value_float: float = @alpha>()
      y = Add(x, c)
    }
    <domain: "local", opset_import: ["" : 22, "local" : 1]>
    Outer (x) => (y) {
      t = local.Leaf(x)
      y = Identity(t)
    }
  )");
  if (!status.IsOK())
    std::abort();
  auto &leaf = model.ref_functions()[0];
  leaf.ref_attribute().clear();
  auto *alpha = leaf.add_attribute_proto();
  alpha->set_name("alpha");
  alpha->set_type(AttributeProto::FLOAT);
  alpha->set_f(static_cast<float>(variant) / 16.0f);
  if (variant & 1)
    leaf.ref_node()[1].set_op_type("Mul");
  if (options & kMismatchedOpsets)
    leaf.ref_opset_import()[0].set_version(21);
  if (options & kCycle) {
    leaf.ref_node()[1].set_op_type("Outer");
    leaf.ref_node()[1].set_domain("local");
  }
  return model;
}

bool HasLocalCall(const GraphProto &graph) {
  for (const auto &node : graph.ref_node()) {
    if (node.ref_domain() == "local" &&
        (node.ref_op_type() == "Leaf" || node.ref_op_type() == "Outer"))
      return true;
    for (const auto &attr : node.ref_attribute()) {
      if (attr.has_g() && HasLocalCall(attr.ref_g()))
        return true;
      for (const auto &subgraph : attr.ref_graphs())
        if (HasLocalCall(subgraph))
          return true;
    }
  }
  return false;
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  if (size == 0)
    return 0;
  const auto options = data[size - 1];
  const bool structured = (options & kStructured) != 0;
  ModelProto model;
  if (structured) {
    model = MakeModel(options, size > 1 ? data[0] : 0);
  } else {
    try {
      if (!model.ParseFromString(std::string(reinterpret_cast<const char *>(data), size - 1)))
        return 0;
    } catch (const onnx_light_helpers::ParseLimitExceeded &) {
      return 0;
    }
    if (!model.has_graph())
      return 0;
  }

  // The native API exposes cycle checking separately from the graph rewrite.
  try {
    inliner::CheckFunctionCallCycles(model);
  } catch (const checker::ValidationError &) {
    if (structured && !(options & kCycle))
      throw;
    return 0;
  }
  if (structured && (options & kCycle))
    std::abort();
  try {
    if (options & kSelect) {
      inliner::FunctionIdVector ids;
      for (size_t i = 0; i < model.ref_functions().size(); i += 2) {
        const auto &function = model.ref_functions()[i];
        ids.emplace_back(function.ref_domain().sv(), function.ref_name().sv());
      }
      if (options & kSchemaFunctions)
        ids.emplace_back("", "HardSwish");
      const auto selection = inliner::FunctionIdSet::Create(std::move(ids), options & kExclude);
      if (options & kSchemaFunctions)
        inliner::InlineSelectedFunctions(model, *selection, nullptr);
      else
        inliner::InlineSelectedLocalFunctions(model, *selection);
    } else {
      inliner::InlineLocalFunctions(model, options & kConvertVersion);
    }
  } catch (const std::runtime_error &) {
    if (structured && !(options & kMismatchedOpsets))
      throw;
    return 0;
  }

  if (structured && !(options & (kSelect | kMismatchedOpsets | kCycle)) &&
      (!model.ref_functions().empty() || HasLocalCall(model.ref_graph())))
    std::abort();

  if (options & kCheckResult) {
    try {
      checker::check_model(model);
    } catch (const checker::ValidationError &) {
      // Raw inputs and deliberately mismatched opsets need not produce valid models.
      if (structured && !(options & (kMismatchedOpsets | kCycle)))
        throw;
    }
  }
  return 0;
}
