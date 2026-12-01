// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>

namespace example {

void *AllocateCuda(int device_index, std::size_t bytes);
void FreeCuda(int device_index, void *data) noexcept;
void CopyCuda(int device_index, void *output, const void *input, std::size_t bytes);
void InitializeCuda(int device_index, float *data, std::size_t count);
void VerifyCuda(int device_index, const float *data, std::size_t count);
void RunCudaAbs(int device_index, const float *input, float *output, std::size_t count);

} // namespace example
