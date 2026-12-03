// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "onnx_manipulations/parser.h"
#include "onnx_manipulations/printer.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <string_view>

namespace ONNX_LIGHT_NAMESPACE::fuzz {

inline bool TextSupported(const GraphProto &graph);

template <typename Range, typename Predicate> bool All(const Range &range, Predicate predicate) {
  return std::all_of(range.begin(), range.end(), predicate);
}

inline bool TextSupported(const TensorProto &tensor) {
  using T = TensorProto::DataType;
  if (tensor.data_location() == TensorProto::EXTERNAL)
    return !tensor.ref_external_data().empty();
  // The printer replaces unsupported payloads with "...".
  switch (static_cast<T>(tensor.data_type())) {
  case T::FLOAT:
  case T::DOUBLE:
  case T::FLOAT16:
  case T::BFLOAT16:
  case T::FLOAT8E4M3FN:
  case T::FLOAT8E4M3FNUZ:
  case T::FLOAT8E5M2:
  case T::FLOAT8E5M2FNUZ:
  case T::FLOAT8E8M0:
  case T::INT8:
  case T::INT16:
  case T::INT32:
  case T::INT64:
  case T::UINT8:
  case T::UINT16:
  case T::UINT32:
  case T::UINT64:
  case T::BOOL:
    return true;
  case T::STRING:
    return !tensor.has_raw_data();
  default:
    return false;
  }
}

inline bool TextSupported(const TypeProto &type) {
  if (type.has_struct_type())
    return false;
  if (type.has_sequence_type())
    return TextSupported(type.ref_sequence_type().ref_elem_type());
  if (type.has_optional_type())
    return TextSupported(type.ref_optional_type().ref_elem_type());
  if (type.has_map_type())
    return TextSupported(type.ref_map_type().ref_value_type());
  return true;
}

inline bool BareIdentifier(std::string_view name) {
  return !name.empty() && (IsAlpha(name.front()) || name.front() == '_') &&
         All(name, [](char c) { return IsAlpha(c) || IsDigit(c) || c == '_'; });
}

inline bool TypeKeyword(std::string_view name) {
  using K = KeyWordMap::KeyWord;
  const std::string id(name);
  const auto keyword = KeyWordMap::Lookup(id);
  return PrimitiveTypeNameMap::Lookup(id) != 0 || keyword == K::SEQ_TYPE ||
         keyword == K::MAP_TYPE || keyword == K::OPTIONAL_TYPE ||
         keyword == K::SPARSE_TENSOR_TYPE || keyword == K::OPAQUE_TYPE;
}

inline bool TextSupported(const AttributeProto &attr) {
  using A = AttributeProto::AttributeType;
  if (!BareIdentifier(attr.ref_name().sv()) ||
      AttributeTypeNameMap::ToString(attr.type()) == "undefined")
    return false;
  if (attr.has_ref_attr_name())
    return BareIdentifier(attr.ref_ref_attr_name().sv());
  switch (attr.type()) {
  case A::TENSOR:
    // Attribute parsing distinguishes types from tensors using the token after the type.
    return TextSupported(attr.ref_t()) &&
           (attr.ref_t().ref_name().empty() || BareIdentifier(attr.ref_t().ref_name().sv())) &&
           (attr.ref_t().data_location() != TensorProto::EXTERNAL ||
            !attr.ref_t().ref_name().empty());
  case A::GRAPH: {
    const auto name = attr.ref_g().ref_name().sv();
    // Attribute parsing tests for a type or float before trying a graph.
    float number;
    return BareIdentifier(name) && !TypeKeyword(name) && !OnnxParser(name).Parse(number).IsOK() &&
           TextSupported(attr.ref_g());
  }
  case A::TYPE_PROTO:
    return TextSupported(attr.ref_tp());
  case A::TENSORS:
    return attr.ref_tensors().empty();
  case A::GRAPHS:
    return attr.ref_graphs().empty();
  case A::TYPE_PROTOS:
    return attr.ref_type_protos().empty();
  case A::SPARSE_TENSOR:
  case A::SPARSE_TENSORS:
    return false;
  default:
    return true;
  }
}

inline bool TextSupported(const NodeProto &node) {
  auto domain = node.ref_domain().sv();
  while (!domain.empty()) {
    const auto dot = domain.find('.');
    if (!BareIdentifier(domain.substr(0, dot)))
      return false;
    if (dot == std::string_view::npos)
      break;
    domain.remove_prefix(dot + 1);
    if (domain.empty())
      return false;
  }
  return (node.ref_op_type().empty() ? node.ref_domain().empty()
                                     : BareIdentifier(node.ref_op_type().sv())) &&
         (node.ref_overload().empty() || BareIdentifier(node.ref_overload().sv())) &&
         All(node.ref_attribute(), [](const auto &attr) { return TextSupported(attr); });
}

inline bool TextSupported(const GraphProto &graph) {
  auto value = [](const ValueInfoProto &info) {
    if (info.has_type() && !TextSupported(info.ref_type()))
      return false;
    if (info.has_type() && info.ref_type().has_type())
      return true;
    // The printer emits a bare identifier even when it is also a type keyword.
    return !TypeKeyword(info.ref_name().sv());
  };
  return graph.ref_extended_initializer().empty() &&
         All(graph.ref_initializer(),
             [](const auto &tensor) {
               return !tensor.ref_name().empty() && TextSupported(tensor);
             }) &&
         All(graph.ref_input(), value) && All(graph.ref_output(), value) &&
         All(graph.ref_value_info(), value) &&
         All(graph.ref_node(), [](const auto &node) { return TextSupported(node); });
}

inline bool TextSupported(const FunctionProto &function) {
  auto untyped_name = [](const auto &name) { return !TypeKeyword(name.sv()); };
  return All(function.ref_node(), [](const auto &node) { return TextSupported(node); }) &&
         All(function.ref_attribute(),
             [](const auto &name) { return BareIdentifier(name.sv()); }) &&
         All(function.ref_input(), untyped_name) && All(function.ref_output(), untyped_name);
}

inline bool TextSupported(const ModelProto &model) {
  return TextSupported(model.ref_graph()) &&
         All(model.ref_functions(), [](const auto &function) { return TextSupported(function); });
}

template <typename Proto> void CheckTextRoundTrip(const Proto &proto) {
  if (!TextSupported(proto))
    return;
  std::ostringstream printed;
  printed << proto;
  const auto text = printed.str();
  Proto reparsed;
  OnnxParser parser(text);
  const auto status = parser.Parse(reparsed);
  if (!status.IsOK() || !parser.EndOfInput()) {
    std::fputs("ONNX printed text did not reparse:\n", stderr);
    std::fwrite(text.data(), 1, text.size(), stderr);
    std::abort();
  }
  std::ostringstream reprinted;
  reprinted << reparsed;
  if (reprinted.str() != text)
    std::abort();
}

} // namespace ONNX_LIGHT_NAMESPACE::fuzz
