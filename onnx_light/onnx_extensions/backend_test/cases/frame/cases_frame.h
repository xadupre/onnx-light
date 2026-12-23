// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/backend_test/test_case.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test {

/**
 * Collects the backend cases of the ``frame.onnx`` operators. Every case reads a view
 * initializer, applies the operator and checks the output of FrameShape, the only tensor output.
 */
void CollectFrameTestCases(std::vector<core::backend_test::TestCase> &registry,
                           const std::string &op_type, core::backend_test::TestMode mode);

} // namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test
