// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_lib/checker.h"
#include <gtest/gtest.h>
#include <string>

namespace ONNX_LIGHT_NAMESPACE::Test {

TEST(TimeChecker, TemporalTensorStorage) {
  checker::CheckerContext ctx;
  for (auto type : {TensorProto::TIMESTAMP, TensorProto::DURATION}) {
    TensorProto tensor;
    tensor.set_name("time");
    tensor.set_data_type(type);
    tensor.add_dims(2);
    tensor.add_int64_data(-1);
    tensor.add_int64_data(2);
    EXPECT_NO_THROW(checker::check_tensor(tensor, ctx));
    tensor.add_int64_data(3);
    EXPECT_THROW(checker::check_tensor(tensor, ctx), checker::ValidationError);
    tensor.clear_int64_data();
    tensor.set_raw_data(std::string(16, '\0'));
    EXPECT_NO_THROW(checker::check_tensor(tensor, ctx));
    tensor.set_raw_data(std::string(15, '\0'));
    EXPECT_THROW(checker::check_tensor(tensor, ctx), checker::ValidationError);
    tensor.set_raw_data(std::string(17, '\0'));
    EXPECT_THROW(checker::check_tensor(tensor, ctx), checker::ValidationError);
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::Test
