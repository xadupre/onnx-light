// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/backend_test/test_case.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test {
void CollectTimeTestCases(std::vector<core::backend_test::TestCase> &registry,
                          const std::string &op_type, core::backend_test::TestMode mode);
}
