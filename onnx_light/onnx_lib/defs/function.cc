// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_lib/defs/function.h"

#include <limits>
#include <optional>
#include <sstream>
#include <unordered_map>

#include "onnx_lib/inliner/inliner.h"

namespace ONNX_LIGHT_NAMESPACE {
void FunctionExpandHelper(const NodeProto &node, const FunctionProto &func, GraphProto &g,
                          const std::string &node_prefix) {
  // Create a temporary unique node prefix for tensor names
  std::string uniq_prefix = node_prefix;
  if (uniq_prefix.empty()) {
    const void *address = static_cast<const void *>(&node);
    std::stringstream ss;
    ss << address;
    uniq_prefix = ss.str();
  }
  std::string node_name =
      node.has_name() ? node.ref_name().value() : std::string(func.ref_name()) + uniq_prefix;
  inliner::Renamer renamer(node_name, g);
  std::unordered_map<std::string, AttributeProto> attr_map;

  for (int idx = 0; idx < (int)node.ref_input().size(); ++idx) {
    if (idx >= (int)func.ref_input().size()) {
      ONNX_THROW("Input for function node " + node_name + " is out of bounds");
    }
    renamer.BindName(func.ref_input()[idx], node.ref_input()[idx]);
  }
  for (size_t idx = node.ref_input().size(); idx < func.ref_input().size(); ++idx) {
    renamer.BindName(func.ref_input()[idx], "");
  }
  const size_t formal_output_count = static_cast<size_t>(func.ref_output().size());
  size_t actual_output_count = static_cast<size_t>(node.ref_output().size());
  while (actual_output_count > formal_output_count &&
         node.ref_output()[actual_output_count - 1].empty()) {
    --actual_output_count;
  }
  for (size_t idx = 0; idx < actual_output_count; ++idx) {
    if (idx >= formal_output_count) {
      ONNX_THROW("Output for function node " + node_name + " is out of bounds");
    }
    // If the node output is missing, the corresponding function output should
    // be treated as an internal value (not as missing) because it could also be
    // an intermediate value.
    if (node.ref_output()[idx].empty()) {
      continue;
    }
    renamer.BindName(func.ref_output()[idx], node.ref_output()[idx]);
  }

  for (const auto &attr : node.ref_attribute()) {
    attr_map[attr.ref_name()] = attr;
  }

  // For undefined attributes of the function node
  // add default values obtained from the function schema.
  // get the domain version for function schema
  std::optional<int64_t> domain_version;
  const std::string node_domain = node.domain();
  for (const auto &opset_import : func.ref_opset_import()) {
    if (opset_import.domain() == node_domain) {
      domain_version = opset_import.ref_version();
    }
  }
  if (!domain_version) {
    ONNX_THROW("No opset import registered for domain '", node_domain, "' in function proto");
  }
  if (*domain_version < 0 || *domain_version > std::numeric_limits<int>::max()) {
    ONNX_THROW("Opset import version ", *domain_version, " for domain '", node_domain,
               "' in function proto is out of supported range");
  }

  const OpSchemaRegistry *schema_registry = OpSchemaRegistry::Instance();
  const auto *const schema = schema_registry->GetSchema(
      node.ref_op_type(), static_cast<int>(*domain_version), node_domain);
  if (schema == nullptr) {
    ONNX_THROW("No schema registered for op '", node.ref_op_type(), "' in domain '", node_domain,
               "' at version ", *domain_version, " while expanding function node ", node_name);
  }
  const auto &default_attrs = schema->attributes();

  for (const auto &[attr_name, attr] : default_attrs) {
    if (!attr_map.count(attr_name)) {
      attr_map[attr_name] = attr.default_value;
    }
  }

  for (const auto &function_node : func.ref_node()) {
    NodeProto *new_node = g.add_node();
    new_node->CopyFrom(function_node);
    new_node->clr_attribute();
    for (const auto &attr : function_node.ref_attribute()) {
      if (attr.has_ref_attr_name()) {
        if (attr_map.count(attr.ref_ref_attr_name())) {
          AttributeProto *new_attr = new_node->add_attribute();
          new_attr->CopyFrom(attr_map[attr.ref_ref_attr_name()]);
          new_attr->set_name(attr.ref_name());
        }
      } else {
        AttributeProto *new_attr = new_node->add_attribute();
        new_attr->CopyFrom(attr);
      }
    }
    renamer.RenameNode(*new_node);
  }
}

FunctionBodyHelper::NodeList FunctionBodyHelper::BuildNodes(const std::vector<NodeDef> &node_defs) {
  NodeList nodes;
  BuildNodes(nodes, node_defs);
  return nodes;
}

void FunctionBodyHelper::BuildNodes(NodeList &nodes, const std::vector<NodeDef> &node_defs) {
  nodes.reserve(nodes.size() + node_defs.size());

  for (const NodeDef &node : node_defs) {
    NodeProto &n = nodes.add();

    n.set_op_type(node.op_type);
    n.set_domain(node.domain);
    for (const auto &i : node.inputs) {
      *n.add_input() = i;
    }
    for (const auto &o : node.outputs) {
      *n.add_output() = o;
    }
    for (const auto &attr : node.attributes) {
      *n.add_attribute() = attr.proto;
    }
  }
}

void FunctionBodyHelper::BuildNodes(FunctionProto &functionProto,
                                    const std::vector<NodeDef> &node_defs) {
  for (const auto &node : node_defs) {
    auto *np = functionProto.add_node();

    np->set_op_type(node.op_type);
    np->set_domain(node.domain);
    for (const auto &inp : node.inputs) {
      *np->add_input() = inp;
    }
    for (const auto &o : node.outputs) {
      *np->add_output() = o;
    }
    for (const auto &attr : node.attributes) {
      *np->add_attribute() = attr.proto;
    }
  }
}

bool FunctionBodyHelper::BuildFunctionProto(FunctionProto &functionProto, const OpSchema &schema,
                                            const std::vector<NodeDef> &node_defs,
                                            const OperatorSetList &relied_opsets) {
  BuildNodes(functionProto, node_defs);

  for (const auto &relied_opset : relied_opsets) {
    *functionProto.add_opset_import() = relied_opset;
  }

  functionProto.set_name(schema.Name());
  functionProto.set_domain(schema.domain());
  for (const auto &input : schema.inputs()) {
    *functionProto.add_input() = input.GetName();
  }
  for (const auto &output : schema.outputs()) {
    *functionProto.add_output() = output.GetName();
  }
  return true;
}

} // namespace ONNX_LIGHT_NAMESPACE
