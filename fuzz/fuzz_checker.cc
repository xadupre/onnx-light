// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0
//
// libFuzzer harness for ``onnx_light::checker::check_model``.
//
// Feeds random bytes to ``ModelProto::ParseFromString`` and, on a
// successful parse, runs the structural checker on the resulting model.
// Mirrors the behaviour of the former ``onnx_light/fuzz/fuzz_checker.py``
// atheris target, but uses libFuzzer's ``LLVMFuzzerTestOneInput`` ABI
// directly so the harness can run under OSS-Fuzz's standard C++
// pipeline (libFuzzer + ASan/UBSan/MSan).

#include "onnx_lib/checker.h"
#include "onnx_proto/onnx.h"

#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>

namespace {

using namespace ONNX_LIGHT_NAMESPACE;

void CheckString(std::string_view text) {
  for (size_t i = 0; i < text.size();) {
    const auto lead = static_cast<uint8_t>(text[i++]);
    if (lead < 0x80)
      continue;
    if (lead < 0xc2 || lead > 0xf4)
      std::abort();
    const size_t count = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
    const auto low = lead == 0xe0 ? 0xa0 : lead == 0xf0 ? 0x90 : 0x80;
    const auto high = lead == 0xed ? 0x9f : lead == 0xf4 ? 0x8f : 0xbf;
    if (count > text.size() - i || static_cast<uint8_t>(text[i]) < low ||
        static_cast<uint8_t>(text[i]) > high)
      std::abort();
    for (size_t end = i + count; i < end; ++i)
      if ((static_cast<uint8_t>(text[i]) & 0xc0) != 0x80)
        std::abort();
  }
}

template <typename... Strings> void CheckStrings(const Strings &...strings) {
  (CheckString(strings.sv()), ...);
}

template <typename Range> void CheckStringList(const Range &strings) {
  for (const auto &str : strings)
    CheckStrings(str);
}

template <typename Range> void CheckEntries(const Range &entries) {
  for (const auto &entry : entries)
    CheckStrings(entry.ref_key(), entry.ref_value());
}

void CheckFields(const TypeProto &type) {
  CheckStrings(type.ref_denotation());
  auto shape = [](const TensorShapeProto &value) {
    for (const auto &dim : value.ref_dim())
      CheckStrings(dim.ref_dim_param(), dim.ref_denotation());
  };
  if (type.has_tensor_type())
    shape(type.ref_tensor_type().ref_shape());
  if (type.has_sparse_tensor_type())
    shape(type.ref_sparse_tensor_type().ref_shape());
  if (type.has_opaque_type())
    CheckStrings(type.ref_opaque_type().ref_domain(), type.ref_opaque_type().ref_name());
  if (type.has_sequence_type())
    CheckFields(type.ref_sequence_type().ref_elem_type());
  if (type.has_optional_type())
    CheckFields(type.ref_optional_type().ref_elem_type());
  if (type.has_map_type())
    CheckFields(type.ref_map_type().ref_value_type());
}

void CheckFields(const TensorProto &tensor) {
  CheckStrings(tensor.ref_name(), tensor.ref_doc_string());
  CheckEntries(tensor.ref_external_data());
  CheckEntries(tensor.ref_metadata_props());
  // string_data and raw_data are protobuf bytes, not string fields.
}

void CheckFields(const SparseTensorProto &tensor) {
  CheckFields(tensor.ref_values());
  CheckFields(tensor.ref_indices());
}

void CheckFields(const ValueInfoProto &value) {
  CheckStrings(value.ref_name(), value.ref_doc_string());
  CheckEntries(value.ref_metadata_props());
  CheckFields(value.ref_type());
}

void CheckFields(const GraphProto &graph);

void CheckFields(const AttributeProto &attr) {
  CheckStrings(attr.ref_name(), attr.ref_ref_attr_name(), attr.ref_doc_string());
  // s and strings are protobuf bytes as well.
  if (attr.has_t())
    CheckFields(attr.ref_t());
  if (attr.has_sparse_tensor())
    CheckFields(attr.ref_sparse_tensor());
  if (attr.has_g())
    CheckFields(attr.ref_g());
  if (attr.has_tp())
    CheckFields(attr.ref_tp());
  for (const auto &tensor : attr.ref_tensors())
    CheckFields(tensor);
  for (const auto &tensor : attr.ref_sparse_tensors())
    CheckFields(tensor);
  for (const auto &graph : attr.ref_graphs())
    CheckFields(graph);
  for (const auto &type : attr.ref_type_protos())
    CheckFields(type);
}

void CheckFields(const NodeProto &node) {
  CheckStrings(node.ref_name(), node.ref_op_type(), node.ref_domain(), node.ref_overload(),
               node.ref_doc_string());
  CheckStringList(node.ref_input());
  CheckStringList(node.ref_output());
  CheckEntries(node.ref_metadata_props());
  for (const auto &attr : node.ref_attribute())
    CheckFields(attr);
  for (const auto &config : node.ref_device_configurations()) {
    CheckStrings(config.ref_configuration_id());
    for (const auto &spec : config.ref_sharding_spec()) {
      CheckStrings(spec.ref_tensor_name());
      for (const auto &dim : spec.ref_sharded_dim())
        for (const auto &sharding : dim.ref_simple_sharding())
          CheckStrings(sharding.ref_dim_param());
    }
  }
}

void CheckFields(const GraphProto &graph) {
  CheckStrings(graph.ref_name(), graph.ref_doc_string());
  CheckEntries(graph.ref_metadata_props());
  for (const auto &annotation : graph.ref_quantization_annotation()) {
    CheckStrings(annotation.ref_tensor_name());
    CheckEntries(annotation.ref_quant_parameter_tensor_names());
  }
  for (const auto &node : graph.ref_node())
    CheckFields(node);
  for (const auto &tensor : graph.ref_initializer())
    CheckFields(tensor);
  for (const auto &tensor : graph.ref_sparse_initializer())
    CheckFields(tensor);
  for (const auto *values : {&graph.ref_input(), &graph.ref_output(), &graph.ref_value_info()})
    for (const auto &value : *values)
      CheckFields(value);
}

void CheckFields(const ModelProto &model) {
  CheckStrings(model.ref_producer_name(), model.ref_producer_version(), model.ref_domain(),
               model.ref_doc_string());
  CheckEntries(model.ref_metadata_props());
  for (const auto &opset : model.ref_opset_import())
    CheckStrings(opset.ref_domain());
  for (const auto &config : model.ref_configuration()) {
    CheckStrings(config.ref_name());
    CheckStringList(config.ref_device());
  }
  CheckFields(model.ref_graph());
  for (const auto &function : model.ref_functions()) {
    CheckStrings(function.ref_name(), function.ref_domain(), function.ref_overload(),
                 function.ref_doc_string());
    CheckStringList(function.ref_input());
    CheckStringList(function.ref_output());
    CheckStringList(function.ref_attribute());
    CheckEntries(function.ref_metadata_props());
    for (const auto &opset : function.ref_opset_import())
      CheckStrings(opset.ref_domain());
    for (const auto &value : function.ref_value_info())
      CheckFields(value);
    for (const auto &attr : function.ref_attribute_proto())
      CheckFields(attr);
    for (const auto &node : function.ref_node())
      CheckFields(node);
  }
}

} // namespace

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
  ModelProto model;
  try {
    if (!model.ParseFromString(std::string(reinterpret_cast<const char *>(data), size)))
      return 0;
  } catch (const onnx_light_helpers::ParseLimitExceeded &) {
    return 0;
  }
  try {
    checker::check_model(model, /*full_check=*/true);
  } catch (const std::runtime_error &) {
    return 0;
  }
  // The lightweight protobuf has no public descriptor API; walk ONNX fields explicitly.
  CheckFields(model);
  return 0;
}
