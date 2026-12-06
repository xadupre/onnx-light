// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_lib/checker.h"
#include "onnx_proto/onnx_verify.h"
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

TEST(TimeVerifier, TemporalTensorSegments) {
  for (auto type : {TensorProto::TIMESTAMP, TensorProto::DURATION}) {
    TensorProto tensor;
    tensor.set_name("time");
    tensor.set_data_type(type);
    tensor.add_dims(4);
    tensor.mutable_segment()->set_begin(1);
    tensor.mutable_segment()->set_end(3);
    tensor.add_int64_data(-1);
    tensor.add_int64_data(2);
    EXPECT_NO_THROW(VerifyTensor(tensor));

    tensor.mutable_segment()->set_begin(2);
    tensor.mutable_segment()->set_end(2);
    tensor.clear_int64_data();
    EXPECT_NO_THROW(VerifyTensor(tensor));
    tensor.add_int64_data(0);
    EXPECT_THROW(VerifyTensor(tensor), std::invalid_argument);

    tensor.clear_int64_data();
    tensor.mutable_segment()->set_begin(-1);
    EXPECT_THROW(VerifyTensor(tensor), std::invalid_argument);
    tensor.mutable_segment()->set_begin(1);
    tensor.mutable_segment()->set_end(5);
    EXPECT_THROW(VerifyTensor(tensor), std::invalid_argument);
    tensor.mutable_segment()->clear_begin();
    EXPECT_THROW(VerifyTensor(tensor), std::invalid_argument);
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::Test
