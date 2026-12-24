// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_context.h"

/**
 * Kernels of the ``frame.onnx`` operators. A view stays a ViewProto whose dense blocks hold
 * column-major matrices of shape [number of columns, number of rows].
 */
namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::frame {

/// Returns (num_rows, num_columns, num_blocks) of a view as a 1-D INT64 tensor.
class FrameShape : public core::runtime::KernelBase {
public:
  explicit FrameShape(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

/// Concatenates views and tensors along columns (axis=1) or views along rows (axis=0).
class FrameConcat : public core::runtime::KernelBase {
public:
  explicit FrameConcat(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

/// Slices the rows (axis=0) or the logical columns (axis=1) of a view.
class FrameSlice : public core::runtime::KernelBase {
public:
  explicit FrameSlice(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

/// Gathers the rows (axis=0) or the logical columns (axis=1) of a view.
class FrameGather : public core::runtime::KernelBase {
public:
  explicit FrameGather(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

/// Builds a chart (ChartProto) drawing a view with the type and options given as attributes.
class FrameGraph : public core::runtime::KernelBase {
public:
  explicit FrameGraph(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

/// Queries a view with ``SELECT ... FROM t [WHERE ...] [ORDER BY ...] [LIMIT n] [OFFSET m]``.
class FrameSQL : public core::runtime::KernelBase {
public:
  explicit FrameSQL(const core::runtime::KernelContext &ctx) : KernelBase(ctx) {}
  void Run(core::runtime::RuntimeContext &rt) override;
};

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::frame
