// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace example {

void RunCudaAbs(int device_index, const float *input, float *output, std::size_t bytes);

} // namespace example
