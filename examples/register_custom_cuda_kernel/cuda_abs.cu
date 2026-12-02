// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "cuda_abs.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace example {
namespace {

void CheckCuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

unsigned int Blocks(std::size_t count) {
  return static_cast<unsigned int>(std::min(count / 256 + (count % 256 != 0), std::size_t{128}));
}

__device__ float InputValue(std::size_t index) {
  switch (index % 4) {
  case 0:
    return -1.0f;
  case 1:
    return 2.0f;
  case 2:
    return -3.5f;
  default:
    return -0.0f;
  }
}

__global__ void Abs(const float *input, float *output, std::size_t count) {
  const std::size_t stride = blockDim.x * gridDim.x;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
    output[i] = fabsf(input[i]);
  }
}

__global__ void Initialize(float *data, std::size_t count) {
  const std::size_t stride = blockDim.x * gridDim.x;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
    data[i] = InputValue(i);
  }
}

__global__ void Verify(const float *data, std::size_t count) {
  const std::size_t stride = blockDim.x * gridDim.x;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
    if (data[i] != fabsf(InputValue(i)) || signbit(data[i]))
      __trap();
  }
}

} // namespace

void *AllocateCuda(int device_index, std::size_t bytes) {
  CheckCuda(cudaSetDevice(device_index), "cudaSetDevice");
  void *data = nullptr;
  if (bytes != 0)
    CheckCuda(cudaMalloc(&data, bytes), "cudaMalloc");
  return data;
}

void FreeCuda(int device_index, void *data) noexcept {
  if (data == nullptr)
    return;
  cudaError_t status = cudaSetDevice(device_index);
  if (status == cudaSuccess)
    status = cudaFree(data);
  if (status != cudaSuccess)
    std::fprintf(stderr, "FreeCuda: %s\n", cudaGetErrorString(status));
}

void CopyCuda(int device_index, void *output, const void *input, std::size_t bytes) {
  CheckCuda(cudaSetDevice(device_index), "cudaSetDevice");
  if (bytes != 0)
    CheckCuda(cudaMemcpy(output, input, bytes, cudaMemcpyDeviceToDevice), "copy device to device");
}

void InitializeCuda(int device_index, float *data, std::size_t count) {
  CheckCuda(cudaSetDevice(device_index), "cudaSetDevice");
  if (count == 0)
    return;
  Initialize<<<Blocks(count), 256>>>(data, count);
  CheckCuda(cudaGetLastError(), "launch Initialize");
  CheckCuda(cudaDeviceSynchronize(), "initialize device tensor");
}

void VerifyCuda(int device_index, const float *data, std::size_t count) {
  CheckCuda(cudaSetDevice(device_index), "cudaSetDevice");
  if (count == 0)
    return;
  // A mismatch traps on the GPU; only the CUDA status returns to the host.
  Verify<<<Blocks(count), 256>>>(data, count);
  CheckCuda(cudaGetLastError(), "launch Verify");
  CheckCuda(cudaDeviceSynchronize(), "verify device tensor");
}

void RunCudaAbs(int device_index, const float *input, float *output, std::size_t count) {
  CheckCuda(cudaSetDevice(device_index), "cudaSetDevice");
  if (count == 0)
    return;
  Abs<<<Blocks(count), 256>>>(input, output, count);
  CheckCuda(cudaGetLastError(), "launch Abs");
  CheckCuda(cudaDeviceSynchronize(), "execute Abs");
}

} // namespace example
