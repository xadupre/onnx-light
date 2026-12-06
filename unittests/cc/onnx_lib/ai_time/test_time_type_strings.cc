// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_manipulations/data_type_utils.h"
#include <gtest/gtest.h>
#include <string>
#include <utility>

using namespace ONNX_LIGHT_NAMESPACE;

TEST(TimeTypeStrings, RoundTrip) {
  for (const auto &entry : {std::pair{"timestamp", TensorProto::TIMESTAMP},
                            std::pair{"duration", TensorProto::DURATION}}) {
    const std::string name = entry.first;
    const auto type = static_cast<int32_t>(entry.second);
    SCOPED_TRACE(name);
    EXPECT_EQ(Utils::DataTypeUtils::ToDataTypeString(type), name);
    for (const auto &text : {"tensor(" + name + ")", "seq(tensor(" + name + "))",
                             "optional(tensor(" + name + "))", "sparse_tensor(" + name + ")"}) {
      const auto canonical = Utils::DataTypeUtils::ToType(text);
      EXPECT_EQ(*canonical, text);
      EXPECT_EQ(*Utils::DataTypeUtils::ToType(Utils::DataTypeUtils::ToTypeProto(canonical)), text);
    }
    const auto tensor_type = Utils::DataTypeUtils::ToType("tensor(" + name + ")");
    const TypeProto &tensor = Utils::DataTypeUtils::ToTypeProto(tensor_type);
    EXPECT_EQ(tensor.ref_tensor_type().ref_elem_type(), type);
  }
  const auto int64_type = Utils::DataTypeUtils::ToType("int64");
  const TypeProto &int64_tensor = Utils::DataTypeUtils::ToTypeProto(int64_type);
  EXPECT_EQ(int64_tensor.ref_tensor_type().ref_elem_type(), TensorProto::INT64);
  EXPECT_EQ(Utils::DataTypeUtils::ToDataTypeString(TensorProto::INT64), "int64");
}
