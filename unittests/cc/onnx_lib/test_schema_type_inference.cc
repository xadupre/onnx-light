// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0

#include "onnx_lib/shape_inference/implementation.h"
#include "onnx_manipulations/data_type_utils.h"

#include <algorithm>
#include <gtest/gtest.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE {
namespace {

bool HasKnownType(const TypeProto &type) {
  switch (type.value_case()) {
  case TypeProto::kTensorType:
    return type.tensor_type().elem_type() != TensorProto::UNDEFINED;
  case TypeProto::kSparseTensorType:
    return type.sparse_tensor_type().elem_type() != TensorProto::UNDEFINED;
  case TypeProto::kSequenceType:
    return HasKnownType(type.sequence_type().elem_type());
  case TypeProto::kOptionalType:
    return HasKnownType(type.optional_type().elem_type());
  case TypeProto::kMapType:
    return type.map_type().key_type() != TensorProto::UNDEFINED &&
           HasKnownType(type.map_type().value_type());
  default:
    return false;
  }
}

using TypeBindings = std::unordered_map<std::string, DataType>;

TypeBindings BindInputTypes(const OpSchema &schema, size_t count, size_t offset) {
  TypeBindings bindings;
  std::unordered_set<DataType> used;
  for (size_t i = 0; i < count; ++i) {
    const auto &param = schema.inputs()[i];
    if (bindings.contains(param.GetTypeStr()) || param.GetTypes().empty()) {
      continue;
    }
    std::vector<DataType> allowed(param.GetTypes().begin(), param.GetTypes().end());
    std::ranges::sort(allowed, [](DataType lhs, DataType rhs) { return *lhs < *rhs; });
    std::vector<DataType> unused;
    for (auto type : allowed) {
      if (!used.contains(type)) {
        unused.push_back(type);
      }
    }
    const auto &choices = unused.empty() ? allowed : unused;
    auto type = choices[offset % choices.size()];
    bindings.emplace(param.GetTypeStr(), type);
    used.insert(type);
  }
  return bindings;
}

bool AddRequiredAttributes(const OpSchema &schema, NodeProto &node) {
  for (const auto &[name, attr] : schema.attributes()) {
    if (!attr.required) {
      continue;
    }
    auto *value = node.add_attribute();
    value->set_name(name);
    value->set_type(attr.type);
    switch (attr.type) {
    case AttributeProto::FLOAT:
      value->set_f(1.0f);
      break;
    case AttributeProto::INT:
      value->set_i(1);
      break;
    case AttributeProto::STRING:
      value->set_s("a");
      break;
    case AttributeProto::FLOATS:
      value->add_floats(1.0f);
      break;
    case AttributeProto::INTS:
      value->add_ints(1);
      break;
    case AttributeProto::STRINGS:
      value->add_strings("a");
      break;
    default:
      return false;
    }
  }
  return true;
}

TEST(SchemaTypeInference, OutputFollowsBoundInputType) {
  RegisterAllOnnxOperatorSchemas();
  const int default_opset =
      OpSchemaRegistry::DomainToVersionRange::Instance().LastReleaseVersionMap().at("");
  size_t checked = 0;
  for (const auto &schema : OpSchemaRegistry::get_all_schemas_with_history()) {
    if (schema.deprecated() || !schema.has_type_and_shape_inference_function() ||
        schema.inputs().empty() || schema.outputs().empty()) {
      continue;
    }
    SCOPED_TRACE(schema.domain() + ":" + schema.Name() + "-" +
                 std::to_string(schema.SinceVersion()));
    const size_t input_count =
        std::min(schema.inputs().size(), static_cast<size_t>(std::max(0, schema.max_input())));
    for (size_t offset = 0; offset < 3; ++offset) {
      SCOPED_TRACE(offset);
      auto bindings = BindInputTypes(schema, input_count, offset);
      if (bindings.empty() || !std::ranges::any_of(schema.outputs(), [&](const auto &param) {
            return param.GetIsHomogeneous() && bindings.contains(param.GetTypeStr());
          })) {
        continue;
      }

      ModelProto model;
      model.set_ir_version(IR_VERSION);
      auto *opset = model.add_opset_import();
      opset->set_domain(schema.domain());
      opset->set_version(schema.SinceVersion());
      if (!schema.domain().empty()) {
        model.add_opset_import()->set_version(default_opset);
      }
      auto *graph = model.mutable_graph();
      graph->set_name("schema_type_constraint");
      auto *node = graph->add_node();
      node->set_domain(schema.domain());
      node->set_op_type(schema.Name());
      if (!AddRequiredAttributes(schema, *node)) {
        continue;
      }
      for (size_t i = 0; i < input_count; ++i) {
        const auto name = "X" + std::to_string(i);
        auto *input = graph->add_input();
        input->set_name(name);
        node->add_input(name);
        if (const auto it = bindings.find(schema.inputs()[i].GetTypeStr()); it != bindings.end()) {
          *input->mutable_type() = Utils::DataTypeUtils::ToTypeProto(it->second);
        }
      }
      for (int i = 0; i < std::max(1, schema.min_output()); ++i) {
        const auto name = "Y" + std::to_string(i);
        node->add_output(name);
        graph->add_output()->set_name(name);
      }
      try {
        shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                     ShapeInferenceOptions(false, 1, false));
      } catch (const InferenceError &) {
        // Schema-derived types and placeholder attributes need not describe a valid instance.
        continue;
      }
      for (int i = 0; i < model.graph().output_size(); ++i) {
        const auto &param =
            schema.outputs()[std::min(static_cast<size_t>(i), schema.outputs().size() - 1)];
        const auto it = bindings.find(param.GetTypeStr());
        const auto &output = model.graph().output(i);
        if (param.GetIsHomogeneous() && it != bindings.end() && output.has_type() &&
            HasKnownType(output.type())) {
          ++checked;
          EXPECT_EQ(*Utils::DataTypeUtils::ToType(output.type()), *it->second) << param.GetName();
        }
      }
    }
  }
  EXPECT_GT(checked, 0u);
}

TEST(SchemaTypeInference, EyeLikeWithUnknownInputType) {
  RegisterAllOnnxOperatorSchemas();
  for (const int version : {9, 22}) {
    for (const bool custom_producer : {false, true}) {
      SCOPED_TRACE(::testing::Message() << "opset=" << version << ", custom=" << custom_producer);
      ModelProto model;
      model.set_ir_version(IR_VERSION);
      model.add_opset_import()->set_version(version);
      auto *graph = model.mutable_graph();
      graph->set_name("unknown_input");
      auto *input = graph->add_input();
      input->set_name(custom_producer ? "X" : "T");
      if (custom_producer) {
        input->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
        auto *opset = model.add_opset_import();
        opset->set_domain("custom.domain");
        opset->set_version(1);
        auto *producer = graph->add_node();
        producer->set_op_type("Custom");
        producer->set_domain("custom.domain");
        producer->add_input("X");
        producer->add_output("T");
      }
      auto *node = graph->add_node();
      node->set_op_type("EyeLike");
      node->add_input("T");
      node->add_output("Y");
      auto *dtype = node->add_attribute();
      dtype->set_name("dtype");
      dtype->set_type(AttributeProto::INT);
      dtype->set_i(TensorProto::INT64);
      graph->add_output()->set_name("Y");

      ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                   ShapeInferenceOptions(true, 1, false)));
      const auto &type = model.graph().output(0).type();
      ASSERT_TRUE(type.has_tensor_type());
      EXPECT_EQ(type.tensor_type().elem_type(), TensorProto::INT64);
      EXPECT_FALSE(type.tensor_type().has_shape());
    }
  }
}

} // namespace
} // namespace ONNX_LIGHT_NAMESPACE
