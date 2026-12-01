// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "cuda_abs.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <memory>
#include <stdexcept>
#include <string>

namespace example {
namespace {

void CheckCuda(cudaError_t status, const char *operation) {
  if (status != cudaSuccess) {
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
  }
}

struct DeviceFree {
  void operator()(float *data) const noexcept {
    const cudaError_t status = cudaFree(data);
    if (status != cudaSuccess) {
      std::fprintf(stderr, "cudaFree: %s\n", cudaGetErrorString(status));
    }
  }
};

__global__ void AbsInPlace(float *data, std::size_t count) {
  const std::size_t stride = blockDim.x * gridDim.x;
  for (std::size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count; i += stride) {
    data[i] = fabsf(data[i]);
  }
}

} // namespace

void RunCudaAbs(int device_index, const float *input, float *output, std::size_t bytes) {
  CheckCuda(cudaSetDevice(device_index), "cudaSetDevice");

  float *data = nullptr;
  CheckCuda(cudaMalloc(&data, bytes), "cudaMalloc");
  const std::unique_ptr<float, DeviceFree> device_data(data);
  CheckCuda(cudaMemcpy(device_data.get(), input, bytes, cudaMemcpyHostToDevice),
            "cudaMemcpy host to device");

  constexpr unsigned int threads = 256;
  constexpr std::size_t max_blocks = 128;
  const std::size_t count = bytes / sizeof(float);
  const auto blocks =
      static_cast<unsigned int>(std::min((count + threads - 1) / threads, max_blocks));
  AbsInPlace<<<blocks, threads>>>(device_data.get(), count);
  CheckCuda(cudaGetLastError(), "launch AbsInPlace");

  // The blocking copy also waits for the kernel before the host tensor is published.
  CheckCuda(cudaMemcpy(output, device_data.get(), bytes, cudaMemcpyDeviceToHost),
            "cudaMemcpy device to host");
}

} // namespace example
