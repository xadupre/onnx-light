// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_proto/onnx.h"
#include <array>
#include <optional>

namespace ONNX_LIGHT_NAMESPACE::core::schema::time {

enum class BinaryOp { Add, Sub, Mul, Div };

struct BinarySignature {
  BinaryOp op;
  int32_t left;
  int32_t right;
  int32_t result;
};

inline constexpr std::array<BinarySignature, 16> kBinarySignatures{{
    {BinaryOp::Add, TensorProto::TIMESTAMP, TensorProto::DURATION, TensorProto::TIMESTAMP},
    {BinaryOp::Add, TensorProto::DURATION, TensorProto::TIMESTAMP, TensorProto::TIMESTAMP},
    {BinaryOp::Add, TensorProto::DURATION, TensorProto::DURATION, TensorProto::DURATION},
    {BinaryOp::Sub, TensorProto::TIMESTAMP, TensorProto::TIMESTAMP, TensorProto::DURATION},
    {BinaryOp::Sub, TensorProto::TIMESTAMP, TensorProto::DURATION, TensorProto::TIMESTAMP},
    {BinaryOp::Sub, TensorProto::DURATION, TensorProto::DURATION, TensorProto::DURATION},
    {BinaryOp::Mul, TensorProto::DURATION, TensorProto::INT64, TensorProto::DURATION},
    {BinaryOp::Mul, TensorProto::INT64, TensorProto::DURATION, TensorProto::DURATION},
    {BinaryOp::Mul, TensorProto::DURATION, TensorProto::FLOAT, TensorProto::DURATION},
    {BinaryOp::Mul, TensorProto::FLOAT, TensorProto::DURATION, TensorProto::DURATION},
    {BinaryOp::Mul, TensorProto::DURATION, TensorProto::DOUBLE, TensorProto::DURATION},
    {BinaryOp::Mul, TensorProto::DOUBLE, TensorProto::DURATION, TensorProto::DURATION},
    {BinaryOp::Div, TensorProto::DURATION, TensorProto::INT64, TensorProto::DURATION},
    {BinaryOp::Div, TensorProto::DURATION, TensorProto::FLOAT, TensorProto::DURATION},
    {BinaryOp::Div, TensorProto::DURATION, TensorProto::DOUBLE, TensorProto::DURATION},
    {BinaryOp::Div, TensorProto::DURATION, TensorProto::DURATION, TensorProto::FLOAT},
}};

/// Returns the natural result type, or no value for an invalid input combination.
inline std::optional<int32_t> BinaryResultType(BinaryOp op, int32_t left, int32_t right) {
  for (const auto &signature : kBinarySignatures) {
    if (signature.op == op && signature.left == left && signature.right == right)
      return signature.result;
  }
  return std::nullopt;
}

/// Returns whether an explicit target preserves the operation's result semantics.
inline bool IsValidTarget(int32_t natural, int64_t to) {
  return natural == TensorProto::FLOAT
             ? to == TensorProto::FLOAT || to == TensorProto::DOUBLE || to == TensorProto::INT64
             : to == natural;
}

} // namespace ONNX_LIGHT_NAMESPACE::core::schema::time
