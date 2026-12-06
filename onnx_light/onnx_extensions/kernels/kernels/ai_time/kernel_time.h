// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_context.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::ai_time {

core::shapes::PeakMemoryEstimate
ComputePeakMemory(core::symbolic::Device device, const NodeProto &node,
                  const std::vector<core::symbolic::SymShape> &inputs);

class Add : public core::runtime::KernelBase {
public:
  explicit Add(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

class Sub : public core::runtime::KernelBase {
public:
  explicit Sub(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

class Mul : public core::runtime::KernelBase {
public:
  explicit Mul(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

class Div : public core::runtime::KernelBase {
public:
  explicit Div(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

class Cast : public core::runtime::KernelBase {
public:
  explicit Cast(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

class ReduceSum : public core::runtime::KernelBase {
public:
  explicit ReduceSum(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

class ReduceMean : public core::runtime::KernelBase {
public:
  explicit ReduceMean(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

class ReduceMin : public core::runtime::KernelBase {
public:
  explicit ReduceMin(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

class ReduceMax : public core::runtime::KernelBase {
public:
  explicit ReduceMax(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::ai_time
