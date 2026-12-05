// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_context.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

class Time : public core::runtime::KernelBase {
public:
  explicit Time(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
