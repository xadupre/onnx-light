// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/shapes/peak_memory.h"
#include "onnx_extensions/kernels/kernels/auto_pad.h"
#include "onnx_extensions/kernels/tuning/portable_parallel_tuning.h"

#include <cstdint>
#include <functional>
#include <string>
#include <tuple>
#include <utility>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels {
// Re-exports the runtime types moved to ``onnx_core::runtime`` so
// kernel implementations below can keep referring to them
// unqualified, matching pre-move code.
using namespace ::onnx_light::core::runtime;

namespace kernel {
using ::onnx_light::core::runtime::DefaultOpset;
using ::onnx_light::core::runtime::KernelBase;
using ::onnx_light::core::runtime::KernelContext;
using ::onnx_light::core::runtime::OpsetId;

/**
 * Estimates the peak scratch memory (in bytes) required to evaluate an
 * ``Attention`` node through a shape-only convenience overload. It takes the
 * :cpp:enum:`Device` the operator runs on followed by the shapes of the
 * node's inputs.
 *
 * Bounds all supported dtypes and executors: one FLOAT32 score row per
 * possible concurrent batch/head task, half-precision promotions and
 * intermediate results, and temporary caches. Declared final outputs are
 * excluded. This overload assumes all four outputs are returned and supports
 * rank-4 Q/K/V; packed inputs require the node-aware overload. Symbolic
 * dimensions remain in the byte expression. Missing shapes yield an unresolved bound.
 *
 * @param device       Device on which the operator executes (currently does
 *                     not affect the estimate).
 * @param input_shapes Shapes of the node's inputs, in order; ``input_shapes[0]``
 *                     is ``Q``, followed by ``K``, ``V`` and optional inputs.
 * @returns A conservative worst-case bound without an inferred average.
 * @throws std::invalid_argument if a contributing dimension is negative or
 *         the scratch allocation exceeds ``int64_t``.
 */
core::shapes::PeakMemoryEstimate
ComputePeakMemoryAttention(core::symbolic::Device device,
                           const std::vector<core::symbolic::SymShape> &input_shapes);

/**
 * Bounds portable Attention workspace for rank-3 or rank-4 inputs.
 * The packed rank-3 layout uses the node's positive ``q_num_heads`` and
 * ``kv_num_heads`` attributes; without them the worst-case bound is unresolved.
 * Score scratch is bounded by ``4 * batch * q_num_heads *
 * (kv_seq + past_seq)`` bytes, with no scratch for empty batches or queries.
 * Also includes half-precision promotions, intermediate FLOAT32 results,
 * packed-layout reordering and temporary caches. Declared final outputs
 * are excluded; an omitted qk output is neither allocated nor estimated.
 * Symbolic dimensions remain in the byte expression. Missing estimation
 * information produces an unresolved worst-case bound without an average.
 * Negative dimensions, invalid head counts and arithmetic overflow raise
 * ``std::invalid_argument``.
 *
 * @param device Device on which the operator executes.
 * @param node Attention node, including head attributes and optional cache input names.
 * @param input_shapes Input shapes in node input order, including empty optional slots.
 * @returns A conservative worst-case bound without an inferred average.
 */
core::shapes::PeakMemoryEstimate
ComputePeakMemoryAttention(core::symbolic::Device device, const NodeProto &node,
                           const std::vector<core::symbolic::SymShape> &input_shapes);

/**
 * Estimates peak scratch memory for a ``LinearAttention`` node.
 *
 * Includes half-precision promotions and intermediate results, plus one
 * reusable FLOAT32 auxiliary vector for delta update rules. Without node
 * attributes this overload conservatively bounds head geometry using packed
 * hidden dimensions. A zero or symbolic query width cannot bound missing query
 * heads and produces an unresolved bound. Returned final outputs are excluded.
 * Other symbolic dimensions are preserved; missing shapes produce an unresolved bound.
 *
 * @param device       Device on which the operator executes.
 * @param input_shapes Shapes of query, key, value, and optional inputs.
 * @returns A conservative worst-case bound without an inferred average.
 * @throws std::invalid_argument if a contributing dimension is negative or
 *         the scratch allocation exceeds ``int64_t``.
 */
core::shapes::PeakMemoryEstimate
ComputePeakMemoryLinearAttention(core::symbolic::Device device,
                                 const std::vector<core::symbolic::SymShape> &input_shapes);

/// Estimates portable LinearAttention workspace using head attributes and declared outputs.
core::shapes::PeakMemoryEstimate
ComputePeakMemoryLinearAttention(core::symbolic::Device device, const NodeProto &node,
                                 const std::vector<core::symbolic::SymShape> &input_shapes);

/// Bounds the portable RMSNormalization kernel's additional workspace, excluding declared outputs.
core::shapes::PeakMemoryEstimate
ComputePeakMemoryRMSNormalization(core::symbolic::Device device, const NodeProto &node,
                                  const std::vector<core::symbolic::SymShape> &inputs);

/**
 * Computes opt-in paged attention for finite FLOAT/FLOAT16/BFLOAT16 Q/K/V of
 * shape [batch,heads,L,D], including grouped-query attention.
 *
 * Registers through RuntimeContext::RegisterKernelFn in domain ``ai.rt``
 * as ``PagedAttention``; it does not replace ONNX Attention. Q and new K/V
 * have equal sequence lengths. Prior pages remain immutable, including partial
 * pages. Dense FLOAT/FLOAT16/BFLOAT16 and inline INT8/UINT8/INT4/UINT4/INT2/UINT2
 * affine pages may coexist.
 * Affine decoding supports scalar, per-axis and blocked FLOAT scales; other
 * scale types, external payloads and structured encodings are rejected.
 * Prior dense pages require owner-retaining storage (RuntimeValue::Retain).
 */
class PagedAttention : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.rt:PagedAttention";
  explicit PagedAttention(const KernelContext &context);
  struct Format {
    int32_t storage_type = DataType::FLOAT;
    float scale = 1;
    int32_t zero_point = 0;
  };
  struct Formats {
    Format key, value;
  };
  struct Options {
    int64_t block_size = 16, max_tokens = 4096;
    bool is_causal = true;
    int64_t left_window_size = -1;
  };
  using FormatSelector =
      std::function<Formats(const Tensor &key, const Tensor &value, int64_t past_length)>;
  /// Constructs a kernel whose policy selects the appended page formats for every execution.
  PagedAttention(const KernelContext &context, FormatSelector format_selector);
  /// Reports one successful direct invocation; Run publishes only Y and present, not statistics.
  struct Statistics {
    /// Counts new stored payload bytes written by copying or conversion, excluding metadata/Y.
    uint64_t copied_bytes = 0;
    /// Counts FLOAT bytes decoded for attended tokens, counting repeated queries separately.
    uint64_t dequantized_bytes = 0;
    /// Counts peak numerical scratch bytes, excluding outputs, cache payloads and metadata.
    uint64_t peak_workspace_bytes = 0;
    /// Counts pages whose immutable metadata is validated rather than reused.
    uint64_t validated_pages = 0;
  };
  struct Result {
    Tensor Y;
    RuntimeValue present;
    Statistics statistics;
  };

  /// Returns an empty cache ready for a first append.
  static RuntimeValue EmptyCache();
  /// Appends independently formatted pages and computes bounded-workspace attention.
  Result operator()(const Tensor &q, const Tensor &k, const Tensor &v, const RuntimeValue &past,
                    const Options &options, RuntimeContext *rt = nullptr) const;
  /// Executes four inputs and publishes Y/present only after successful computation.
  void Run(RuntimeContext &rt) override;
  static constexpr bool CanRunInPlace() noexcept { return false; }

private:
  struct CacheAnalysis;
  std::shared_ptr<CacheAnalysis> cache_analysis_;
  FormatSelector format_selector_;
};

/**
 * Decodes the valid prefix of one dense or affine paged-cache payload to FLOAT.
 *
 * @param value Payload stored in a page's key or value field.
 * @param length Number of valid leading rows to decode.
 * @param catalogue Structured-type catalogue used to validate encoded values.
 * @param allocator Optional destination allocator.
 * @return Owned FLOAT tensor with shape ``[batch,heads,length,width]``.
 */
Tensor DecodePagedCachePayload(const RuntimeValue &value, int64_t length,
                               const StructTypeCatalogue &catalogue = {},
                               RawBufferAllocator *allocator = nullptr);

/**
 * Quantizes selected paged-cache blocks with independent scalar K/V parameters.
 *
 * ``block_indices`` is a rank-one INT64 tensor of unique zero-based block
 * indices. Scales are positive scalar FLOAT tensors. Each scalar zero point
 * selects its output storage type. INT8, UINT8, INT4, UINT4, INT2 and UINT2
 * produce affine pages; FLOAT, FLOAT16 and BFLOAT16 produce dense pages.
 * Selected dense or affine blocks are decoded and converted; unselected
 * immutable blocks retain their existing storage.
 */
class QuantizePagedCache : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.rt:QuantizePagedCache";
  using KernelBase::KernelBase;
  void Run(RuntimeContext &rt) override;
  RuntimeValue operator()(const RuntimeValue &cache, const Tensor &block_indices,
                          const Tensor &key_scale, const Tensor &key_zero_point,
                          const Tensor &value_scale, const Tensor &value_zero_point,
                          const StructTypeCatalogue &catalogue = {},
                          RuntimeContext *rt = nullptr) const;
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

// ---------------------------------------------------------------------------
// Reference implementations of the ``nn`` (neural network) backend test
// kernels.
//
// Each kernel is exposed as a small class whose constructor takes a
// :ref:`KernelContext` (carrying the opset against which the kernel must
// behave) and whose ``operator()`` performs the computation.
//
// Two flavors of ``operator()`` are provided:
//
//   * The returning overload (``Tensor operator()(...) const``) allocates a
//     fresh ``Tensor`` whose data buffer is owned by the returned value.
//   * The in-place overload (``void operator()(..., Tensor &output) const``)
//     writes results into a caller-supplied output tensor whose buffer has
//     already been allocated. The caller is responsible for setting
//     ``output.data_type``, ``output.shape`` and sizing ``output.data`` to
//     match the operator's expected output; the kernel validates these
//     attributes and throws ``std::invalid_argument`` on mismatch.
//
// ``AveragePool`` mirrors the ONNX ``AveragePool`` operator restricted to
// FLOAT or FLOAT16 tensors with a non-empty ``kernel_shape``. It supports an
// arbitrary number of spatial dimensions (N, C, D1, ..., Dk), the
// ``strides`` attribute (default 1 along every spatial axis), explicit
// ``pads`` (default 0 along every spatial begin/end), ``dilations``
// (default 1 along every spatial axis), ``ceil_mode`` (default 0 —
// floor), ``count_include_pad`` (default 0), and the ``auto_pad`` attribute
// (one of ``NOTSET`` (default), ``SAME_UPPER``, ``SAME_LOWER`` or
// ``VALID``; when ``auto_pad`` is not ``NOTSET`` the ``pads`` argument
// must be empty and the begin/end padding is computed from ``auto_pad``).
// The kernel exposes only the primary output ``y``; the optional second
// ``Indices`` output (added in opset 22) is not produced.
//
// Each kernel class also exposes a ``static constexpr bool CanRunInPlace()``
// query indicating whether the output tensor's data buffer may alias one of
// the input tensors' buffers. ``AveragePool``'s output shape generally
// differs from its input, so storage cannot be shared with an input.
// ---------------------------------------------------------------------------

/// N-D average pooling on a FLOAT tensor laid out as ``(N, C, D1, ..., Dk)``.
/// ``kernel_shape`` must have ``k`` entries; ``strides``, ``pads`` and
/// ``dilations`` (lengths ``k``, ``2 * k`` and ``k`` respectively) default
/// to all-ones / all-zeros / all-ones when omitted. ``auto_pad`` defaults
/// to ``NOTSET`` (use explicit ``pads``); when set to ``SAME_UPPER``,
/// ``SAME_LOWER`` or ``VALID`` the ``pads`` argument must be empty and
/// the begin/end padding is computed from the input shape.
class AveragePool : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:AveragePool";
  void Run(RuntimeContext &rt) override;
  using KernelBase::KernelBase;

  /// All attributes explicit. ``strides`` may be empty (treated as all 1),
  /// ``pads`` may be empty (treated as all 0) and ``dilations`` may be
  /// empty (treated as all 1).
  Tensor operator()(const Tensor &x, const Shape &kernel_shape, const Shape &strides = {},
                    const Shape &pads = {}, bool ceil_mode = false, bool count_include_pad = false,
                    const Shape &dilations = {}, AutoPad auto_pad = AutoPad::kNotSet,
                    RuntimeContext *rt = nullptr) const;

  void operator()(const Tensor &x, const Shape &kernel_shape, const Shape &strides,
                  const Shape &pads, bool ceil_mode, bool count_include_pad, Tensor &output,
                  const Shape &dilations = {}, AutoPad auto_pad = AutoPad::kNotSet) const;

  /// Output shape generally differs from the input shape, so the output
  /// buffer cannot in general alias the input buffer.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// Global average pooling on a FLOAT tensor laid out as ``(N, C, D1, ..., Dk)``.
/// The output shape is ``(N, C, 1, 1, ..., 1)`` — each spatial dimension is
/// reduced to 1 by computing the mean over all elements in that dimension.
class GlobalAveragePool : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:GlobalAveragePool";
  static void RegisterTuningSchemas();
  void Run(RuntimeContext &rt) override;
  explicit GlobalAveragePool(const KernelContext &ctx);

  /// Returns a FLOAT output tensor of shape ``(N, C, 1, 1, ..., 1)``.
  Tensor operator()(const Tensor &x, RuntimeContext *rt = nullptr) const;

  /// Output shape differs from the input shape, so storage cannot be shared.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// Global max pooling on a FLOAT tensor laid out as ``(N, C, D1, ..., Dk)``.
/// The output shape is ``(N, C, 1, 1, ..., 1)`` — each spatial dimension is
/// reduced to 1 by computing the maximum over all elements in that dimension.
class GlobalMaxPool : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:GlobalMaxPool";
  static void RegisterTuningSchemas();
  void Run(RuntimeContext &rt) override;
  explicit GlobalMaxPool(const KernelContext &ctx);

  /// Returns a FLOAT output tensor of shape ``(N, C, 1, 1, ..., 1)``.
  Tensor operator()(const Tensor &x, RuntimeContext *rt = nullptr) const;

  /// Output shape differs from the input shape, so storage cannot be shared.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// Global Lp pooling on a FLOAT, DOUBLE, FLOAT16, or BFLOAT16 tensor laid out
/// as ``(N, C, D1, ..., Dk)``.
/// The output shape is ``(N, C, 1, 1, ..., 1)`` — each spatial dimension is
/// reduced to 1 by computing the Lp norm over all elements in that dimension.
/// The default value of ``p`` is 2 (L2 norm). When ``p == 1`` this is L1
/// pooling; ``p == 2`` (default) gives L2 pooling (without averaging).
class GlobalLpPool : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:GlobalLpPool";
  static void RegisterTuningSchemas();
  void Run(RuntimeContext &rt) override;
  explicit GlobalLpPool(const KernelContext &ctx);

  /// Returns an output tensor of shape ``(N, C, 1, 1, ..., 1)`` with the input dtype.
  /// ``p`` is a finite positive exponent (default 2); opset 1 allows fractional values.
  /// Computes in the log domain to avoid intermediate overflow and underflow.
  /// Empty spatial dimensions produce zeros.
  Tensor operator()(const Tensor &x, double p = 2, RuntimeContext *rt = nullptr) const;

  /// Output shape differs from the input shape, so storage cannot be shared.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// N-D Lp pooling on a FLOAT tensor laid out as ``(N, C, D1, ..., Dk)``.
/// Implements the ONNX ``LpPool`` operator: for every output position, the
/// kernel computes ``(sum |x_i|^p)^(1/p)`` over the input values inside the
/// pooling window. Positions outside ``[0, in_dim)`` (i.e. in the padded
/// region) contribute ``0`` to the sum (matching the upstream ONNX
/// reference, where the input is zero-padded before pooling).
///
/// ``kernel_shape`` must have ``k`` entries; ``strides``, ``pads`` and
/// ``dilations`` (lengths ``k``, ``2 * k`` and ``k`` respectively) default
/// to all-ones / all-zeros / all-ones when omitted. ``auto_pad`` defaults
/// to ``NOTSET`` (use explicit ``pads``); when set to ``SAME_UPPER``,
/// ``SAME_LOWER`` or ``VALID`` the ``pads`` argument must be empty and the
/// begin/end padding is computed from the input shape. ``p`` defaults to
/// ``2`` (L2 norm).
class LpPool : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:LpPool";
  void Run(RuntimeContext &rt) override;
  using KernelBase::KernelBase;

  /// All attributes explicit. ``strides`` may be empty (treated as all 1),
  /// ``pads`` may be empty (treated as all 0) and ``dilations`` may be empty
  /// (treated as all 1).
  Tensor operator()(const Tensor &x, const Shape &kernel_shape, const Shape &strides = {},
                    const Shape &pads = {}, int64_t p = 2, bool ceil_mode = false,
                    const Shape &dilations = {}, AutoPad auto_pad = AutoPad::kNotSet,
                    RuntimeContext *rt = nullptr) const;

  /// Output shape generally differs from the input shape, so the output
  /// buffer cannot in general alias the input buffer.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// Inference-mode BatchNormalization on a FLOAT input laid out as
/// ``(N, C, D1, ..., Dk)`` (any rank >= 2; rank 1 is also accepted with
/// ``C`` treated as 1). All four extra inputs (``scale``, ``B``,
/// ``input_mean``, ``input_var``) must be 1-D FLOAT tensors of length
/// ``C``. The kernel implements the inference formula
/// ``Y = (X - input_mean) / sqrt(input_var + epsilon) * scale + B``
/// using NumPy-style broadcasting along the channel axis. Training mode
/// (``training_mode = 1``, opset 14+) is also supported via
/// ``TrainingForward``: it normalizes ``X`` with the per-channel batch
/// statistics and returns the updated running mean / variance. Models using
/// the opset-9 schema request training with five outputs, including the saved
/// batch mean and variance.
class BatchNormalization : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:BatchNormalization";
  void Run(RuntimeContext &rt) override;
  explicit BatchNormalization(const KernelContext &ctx);
  static void RegisterTuningSchemas();

  /// Returns the inference-mode primary output ``Y``. ``epsilon`` defaults
  /// to 1e-5f, the upstream default.
  Tensor operator()(const Tensor &x, const Tensor &scale, const Tensor &bias,
                    const Tensor &input_mean, const Tensor &input_var, float epsilon = 1e-5f,
                    RuntimeContext *rt = nullptr) const;

  void operator()(const Tensor &x, const Tensor &scale, const Tensor &bias,
                  const Tensor &input_mean, const Tensor &input_var, Tensor &output,
                  float epsilon = 1e-5f, RuntimeContext *rt = nullptr) const;

  /// Returns the training-mode outputs ``(Y, running_mean, running_var)``
  /// for ``training_mode = 1`` (opset 14+). The per-channel batch ``mean``
  /// and (population) ``var`` are computed over every axis except the
  /// channel axis, ``Y`` is normalized with those batch statistics, and the
  /// running estimates are updated as
  /// ``running = input * momentum + saved * (1 - momentum)``. ``momentum``
  /// defaults to 0.9f and ``epsilon`` to 1e-5f, the upstream defaults.
  std::tuple<Tensor, Tensor, Tensor> TrainingForward(const Tensor &x, const Tensor &scale,
                                                     const Tensor &bias, const Tensor &input_mean,
                                                     const Tensor &input_var, float epsilon = 1e-5f,
                                                     float momentum = 0.9f,
                                                     RuntimeContext *rt = nullptr) const;

  /// Output ``Y`` has the same shape as ``X`` so the output buffer may
  /// alias the input ``X`` buffer.
  static constexpr bool CanRunInPlace() noexcept { return true; }

private:
  std::tuple<Tensor, Tensor, Tensor, Tensor, Tensor>
  TrainingForwardImpl(const Tensor &x, const Tensor &scale, const Tensor &bias,
                      const Tensor &input_mean, const Tensor &input_var, float epsilon,
                      float momentum, RuntimeContext *rt, bool legacy_outputs) const;
};

/// Reference implementation of ``InstanceNormalization`` (opset 1, 6, 22).
///
/// Normalizes a FLOAT, FLOAT16 or BFLOAT16 input ``X`` of shape ``(N, C, D1, ..., Dk)`` (rank
/// >= 2) per-instance, per-channel:
///
/// ``Y = scale * (X - mean) / sqrt(var + epsilon) + B``
///
/// where ``mean`` and ``var`` are computed over the spatial dimensions
/// ``D1, ..., Dk`` for every ``(n, c)`` pair. ``scale`` and ``B`` are 1-D
/// tensors of length ``C`` with the same element type as ``X``. Half-precision
/// inputs are decoded to float32 before computing the statistics and affine transform.
class InstanceNormalization : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:InstanceNormalization";
  void Run(RuntimeContext &rt) override;
  explicit InstanceNormalization(const KernelContext &ctx);
  static void RegisterTuningSchemas();

  /// Returns the output ``Y``. ``epsilon`` defaults to 1e-5f, the upstream
  /// default.
  Tensor operator()(const Tensor &x, const Tensor &scale, const Tensor &bias, float epsilon = 1e-5f,
                    RuntimeContext *rt = nullptr) const;

  void operator()(const Tensor &x, const Tensor &scale, const Tensor &bias, Tensor &output,
                  float epsilon = 1e-5f) const;

  /// Output ``Y`` has the same shape as ``X`` so the output buffer may
  /// alias the input ``X`` buffer.
  static constexpr bool CanRunInPlace() noexcept { return true; }
};

/// Reference implementation of ``GroupNormalization`` (opset 18, 21).
///
/// Groups the ``C`` channel dimension of a FLOAT input ``X`` of shape
/// ``(N, C, D1, ..., Dk)`` (rank >= 2) into ``num_groups`` equal-sized
/// groups, normalizes each ``(n, group)`` block over its channels and
/// spatial dims, then applies a per-channel affine ``scale * x + bias``:
///
/// ``Y = scale * (X - mean) / sqrt(var + epsilon) + bias``
///
/// The kernel implements the opset-21 contract where ``scale`` and ``bias``
/// are 1-D FLOAT tensors of length ``C``. ``num_groups`` must divide ``C``.
class GroupNormalization : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:GroupNormalization";
  void Run(RuntimeContext &rt) override;
  explicit GroupNormalization(const KernelContext &ctx);
  static void RegisterTuningSchemas();

  /// Returns the output ``Y``. ``epsilon`` defaults to 1e-5f, the upstream
  /// default.
  Tensor operator()(const Tensor &x, const Tensor &scale, const Tensor &bias, int64_t num_groups,
                    float epsilon = 1e-5f, RuntimeContext *rt = nullptr) const;

  void operator()(const Tensor &x, const Tensor &scale, const Tensor &bias, int64_t num_groups,
                  Tensor &output, float epsilon = 1e-5f) const;

  /// Output ``Y`` has the same shape as ``X`` so the output buffer may
  /// alias the input ``X`` buffer.
  static constexpr bool CanRunInPlace() noexcept { return true; }
};

/// Reference implementation of ``LayerNormalization`` (opset 17).
///
/// Normalizes a FLOAT, FLOAT16 or BFLOAT16 input ``X`` of arbitrary rank ``r`` along the last
/// ``r - axis`` dimensions, then applies a per-element affine transform
/// using ``Scale`` and the optional ``B`` (both broadcastable to the
/// normalized shape ``X.shape[axis:]``):
///
/// ``Mean = ReduceMean(X, axes=[axis,...,r-1])``
/// ``Var  = ReduceMean((X - Mean)^2, axes=[axis,...,r-1])``
/// ``InvStdDev = 1 / sqrt(Var + epsilon)``
/// ``Y = (X - Mean) * InvStdDev * Scale + B``
///
/// In addition to the normalized output ``Y``, the kernel also returns the
/// per-row ``Mean`` and ``InvStdDev`` tensors. Their shape mirrors ``X``
/// with the trailing ``r - axis`` dimensions collapsed to 1. Both statistics
/// use FLOAT stash precision. Half inputs are promoted before normalization,
/// then rounded back to the input dtype before the affine stage.
class LayerNormalization : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:LayerNormalization";
  void Run(RuntimeContext &rt) override;
  explicit LayerNormalization(const KernelContext &ctx);
  static void RegisterTuningSchemas();

  /// Returns the tuple ``(Y, Mean, InvStdDev)``. ``axis`` defaults to ``-1``
  /// and ``epsilon`` to ``1e-5f`` to match the upstream defaults. ``b`` may
  /// be a default-constructed ``Tensor{}`` to indicate that the bias is
  /// absent.
  std::tuple<Tensor, Tensor, Tensor> operator()(const Tensor &x, const Tensor &scale,
                                                const Tensor &b, int64_t axis = -1,
                                                float epsilon = 1e-5f,
                                                RuntimeContext *rt = nullptr) const;

  /// In-place overload. ``y`` must have the same shape and dtype as ``x``.
  /// ``mean`` and ``inv_std_dev`` must have ``x``'s outer shape (i.e.
  /// ``x.shape[:axis]``) padded with 1s up to ``x``'s rank.
  void operator()(const Tensor &x, const Tensor &scale, const Tensor &b, Tensor &y, Tensor &mean,
                  Tensor &inv_std_dev, int64_t axis = -1, float epsilon = 1e-5f) const;

  /// Output ``Y`` has the same shape as ``X`` so the output buffer may
  /// alias the input ``X`` buffer.
  static constexpr bool CanRunInPlace() noexcept { return true; }
};

/// Reference implementation of ``RMSNormalization`` (opset 23).
///
/// Normalizes a FLOAT, FLOAT16 or BFLOAT16 input ``X`` of arbitrary rank ``r`` by dividing it by
/// the root-mean-square computed over the last ``r - axis`` dimensions, then
/// multiplies the normalized result by ``scale`` (with unidirectional
/// broadcasting):
///
/// ``Y = X / sqrt(mean(X * X, axes=normalized_axes) + epsilon) * scale``
///
/// where ``normalized_axes = [axis, ..., r - 1]``. ``scale`` must be
/// broadcastable to the normalized shape (i.e. ``X.shape[axis:]``).
/// ``X`` and ``scale`` may have different dtypes; ``Y`` has the dtype of
/// ``scale``. Half inputs are promoted to FLOAT before normalization, then the
/// normalized values are rounded to the dtype of ``scale`` before multiplying
/// by ``scale``.
class RMSNormalization : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:RMSNormalization";
  void Run(RuntimeContext &rt) override;
  explicit RMSNormalization(const KernelContext &ctx);
  static void RegisterTuningSchemas();

  /// Returns the output ``Y``. ``axis`` defaults to ``-1`` and ``epsilon``
  /// to ``1e-5f`` to match the upstream defaults.
  Tensor operator()(const Tensor &x, const Tensor &scale, int64_t axis = -1, float epsilon = 1e-5f,
                    RuntimeContext *rt = nullptr) const;

  void operator()(const Tensor &x, const Tensor &scale, Tensor &output, int64_t axis = -1,
                  float epsilon = 1e-5f, RuntimeContext *rt = nullptr) const;

  /// Output ``Y`` has the same shape as ``X`` so the output buffer may
  /// alias the input ``X`` buffer.
  static constexpr bool CanRunInPlace() noexcept { return true; }
};

/// Reference implementation of ``MeanVarianceNormalization`` (opset 9, 13, 29).
///
/// Normalizes each element as
/// ``Y = (X - mean(X, axes)) / sqrt(mean((X - mean(X, axes))^2, axes))``.
/// The default axes are ``[0, 2, 3]``. Opset 29 adds ``epsilon`` after the
/// standard deviation and promotes half-precision inputs to FLOAT.
class MeanVarianceNormalization : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:MeanVarianceNormalization";
  void Run(RuntimeContext &rt) override;
  explicit MeanVarianceNormalization(const KernelContext &ctx);
  static void RegisterTuningSchemas();

  Tensor operator()(const Tensor &x, const Shape &axes = {0, 2, 3}, RuntimeContext *rt = nullptr,
                    float epsilon = 1e-9f) const;
  void operator()(const Tensor &x, Tensor &output, const Shape &axes = {0, 2, 3},
                  float epsilon = 1e-9f) const;

  /// Output ``Y`` has the same shape as ``X`` so the output buffer may
  /// alias the input ``X`` buffer.
  static constexpr bool CanRunInPlace() noexcept { return true; }
};

/// Flattens an input tensor of any element type into a 2-D matrix. Given an
/// input of shape ``(d_0, d_1, ..., d_n)`` and integer attribute ``axis``,
/// the output has shape ``(d_0 * d_1 * ... * d_(axis-1), d_axis * ... * d_n)``.
/// ``axis`` defaults to 1 and may be negative (counted from the back). When
/// ``axis == 0`` the outer dimension is 1 and the inner dimension is the
/// product of every input dimension. When ``axis == rank`` the outer
/// dimension is the product of every input dimension and the inner
/// dimension is 1.
///
/// The output reuses the input data buffer byte-for-byte (Flatten is a pure
/// view operation), so every element type supported by
/// :cpp:func:`PackedByteSize` is accepted. The output dtype always matches
/// the input dtype.
class Flatten : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:Flatten";
  void Run(RuntimeContext &rt) override;
  using KernelBase::KernelBase;

  /// Returns the 2-D output tensor, sharing device storage. ``axis`` follows ONNX semantics.
  Tensor operator()(const Tensor &input, int64_t axis = 1, RuntimeContext *rt = nullptr) const;
  void operator()(const Tensor &input, int64_t axis, Tensor &output) const;

  /// Always runs in place: the runtime path publishes a view of the input
  /// (compute::IsInPlaceViewNode).
  static constexpr bool CanRunInPlace() noexcept { return true; }
};

/// Reference implementation of ``Dropout`` (opset 12+ behavior).
///
/// ``Dropout`` takes an input tensor ``data`` and optional scalar ``ratio`` /
/// ``training_mode`` controls. In inference mode (``training_mode=false``),
/// ``output`` is a copy of ``data`` and ``mask`` (when requested) is all ones.
/// A device-resident input shares storage with the inference output.
/// In training mode, each element is kept with probability ``1-ratio`` and
/// scaled by ``1/(1-ratio)``.
///
/// This backend test kernel currently supports FLOAT and DOUBLE tensors for
/// ``data``. ``ratio`` must be in ``[0, 1)``.
class Dropout : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:Dropout";
  void Run(RuntimeContext &rt) override;
  using KernelBase::KernelBase;

  std::pair<Tensor, Tensor> operator()(const Tensor &data, float ratio = 0.5f,
                                       bool training_mode = false, int64_t seed = kNoSeed,
                                       RuntimeContext *rt = nullptr) const;

  Tensor operator()(const Tensor &data, float ratio, bool training_mode, Tensor &mask,
                    int64_t seed = kNoSeed, RuntimeContext *rt = nullptr) const;

  static constexpr int64_t kNoSeed = -1;
  static constexpr bool CanRunInPlace() noexcept { return true; }
};

/// Reference implementation of ``LRN`` (Local Response Normalization).
///
/// Implements
///
///   ``Y[n, c, d1, ..., dk] = X[n, c, d1, ..., dk] /``
///   ``(bias + alpha / size * square_sum[n, c, d1, ..., dk]) ** beta``
///
/// where ``square_sum[n, c, d1, ..., dk]`` is the sum of squares over the
/// channel window
/// ``i in [max(0, c - floor((size-1)/2)), min(C-1, c + ceil((size-1)/2))]``.
///
/// The kernel accepts FLOAT, FLOAT16 or BFLOAT16 inputs of rank ``>= 2`` laid out as
/// ``(N, C, D1, ..., Dk)``. ``size`` must be a strictly positive integer.
/// ``alpha`` defaults to ``0.0001``, ``beta`` to ``0.75`` and ``bias`` to
/// ``1.0`` (the ONNX defaults). The output shape and dtype match the input.
/// Half-precision inputs are decoded to float32 before computing the sum of squares.
class LRN : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:LRN";
  void Run(RuntimeContext &rt) override;
  using KernelBase::KernelBase;

  /// Returns an output tensor whose shape and dtype match ``x``.
  Tensor operator()(const Tensor &x, int64_t size, float alpha = 0.0001f, float beta = 0.75f,
                    float bias = 1.0f, RuntimeContext *rt = nullptr) const;

  /// Output shape matches input shape, so storage may alias the input buffer.
  static constexpr bool CanRunInPlace() noexcept { return true; }
};

/// Reference implementation of ``LpNormalization``.
///
/// Computes ``output = input / Lp_norm(input, axis)`` element-wise along the
/// given ``axis`` (negative values count from the end). When the Lp norm
/// along a slice is zero, the corresponding output slice is set to zero to
/// avoid division by zero.
///
/// The kernel accepts FLOAT inputs of any rank ``>= 1``. ``axis`` defaults
/// to ``-1`` (the last axis). ``p`` must be either ``1`` (L1 norm) or
/// ``2`` (L2 norm) and defaults to ``2``. The output shape matches the
/// input shape.
class LpNormalization : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:LpNormalization";
  void Run(RuntimeContext &rt) override;
  explicit LpNormalization(const KernelContext &ctx);
  static void RegisterTuningSchemas();

  /// Returns a FLOAT output tensor whose shape matches ``x``.
  Tensor operator()(const Tensor &x, int64_t axis = -1, int64_t p = 2,
                    RuntimeContext *rt = nullptr) const;

  /// Output shape matches input shape, so storage may alias the input buffer.
  static constexpr bool CanRunInPlace() noexcept { return true; }
};

/// N-D max pooling on a numeric tensor laid out as ``(N, C, D1, ..., Dk)``.
/// Supported element types are ``FLOAT``, ``DOUBLE``, ``INT8`` and ``UINT8``;
/// the output type matches the input type.
/// Implements the ONNX ``MaxPool`` operator restricted to ``storage_order=0``
/// (row-major). ``kernel_shape`` must have ``k`` entries; ``strides``,
/// ``pads`` and ``dilations`` (lengths ``k``, ``2 * k`` and ``k``
/// respectively) default to all-ones / all-zeros / all-ones when omitted.
/// ``auto_pad`` defaults to ``NOTSET`` (use explicit ``pads``); when set to
/// ``SAME_UPPER``, ``SAME_LOWER`` or ``VALID`` the ``pads`` argument must be
/// empty and the begin/end padding is computed from the input shape.
///
/// The :cpp:func:`operator()` overload returns only the primary output ``Y``.
/// :cpp:func:`WithIndices` additionally produces the optional ``Indices``
/// tensor (``int64`` flat indices into the un-padded input buffer, mirroring
/// the upstream ONNX semantics).
class MaxPool : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:MaxPool";
  void Run(RuntimeContext &rt) override;
  using KernelBase::KernelBase;

  /// Returns the primary output ``Y`` (tensor of the pooled values; same
  /// element type as ``x``).
  Tensor operator()(const Tensor &x, const Shape &kernel_shape, const Shape &strides = {},
                    const Shape &pads = {}, bool ceil_mode = false, const Shape &dilations = {},
                    int64_t storage_order = 0, AutoPad auto_pad = AutoPad::kNotSet,
                    RuntimeContext *rt = nullptr) const;

  /// Returns ``(Y, Indices)`` where ``Indices`` is an ``int64`` tensor with
  /// the same shape as ``Y`` containing the flat indices into the un-padded
  /// input ``(N, C, D1, ..., Dk)`` buffer. ``storage_order`` selects the
  /// flattening of the selected spatial coordinate: ``0`` (row major) or
  /// ``1`` (column major).
  std::pair<Tensor, Tensor> WithIndices(const Tensor &x, const Shape &kernel_shape,
                                        const Shape &strides = {}, const Shape &pads = {},
                                        bool ceil_mode = false, const Shape &dilations = {},
                                        int64_t storage_order = 0,
                                        AutoPad auto_pad = AutoPad::kNotSet,
                                        RuntimeContext *rt = nullptr) const;

  /// Output shape generally differs from the input shape.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// N-D ``MaxUnpool`` on a FLOAT tensor with ``int64`` indices. Implements the
/// ONNX ``MaxUnpool`` operator: each value of ``x`` is scattered into a
/// zero-initialized output buffer at the linear index given by ``indices``
/// (interpreted as the flat ``(N, C, D1, ..., Dk)`` offset of the output).
///
/// Two overloads are provided: one that derives the output shape from the
/// ``kernel_shape``, ``strides`` and ``pads`` attributes, and one that takes
/// an explicit rank-1 ``int64`` ``output_shape`` tensor (if specified, the
/// ``pads`` attribute is ignored, matching the ONNX spec).
class MaxUnpool : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:MaxUnpool";
  void Run(RuntimeContext &rt) override;
  using KernelBase::KernelBase;

  /// Two-input form: derives the output shape from ``kernel_shape``,
  /// ``strides`` and ``pads`` (defaults: 1 and 0).
  Tensor operator()(const Tensor &x, const Tensor &indices, const Shape &kernel_shape,
                    const Shape &strides = {}, const Shape &pads = {},
                    RuntimeContext *rt = nullptr) const;

  /// Three-input form: ``output_shape`` is a rank-1 ``int64`` tensor giving
  /// the full output shape ``(N, C, D1, ..., Dk)``.
  Tensor operator()(const Tensor &x, const Tensor &indices, const Tensor &output_shape,
                    const Shape &kernel_shape, const Shape &strides = {}, const Shape &pads = {},
                    RuntimeContext *rt = nullptr) const;

  /// Output shape differs from input shape.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// 2-D ``MaxRoiPool`` kernel restricted to FLOAT inputs/outputs. Implements
/// the ONNX ``MaxRoiPool`` operator: for each RoI ``[batch_id, x1, y1, x2,
/// y2]`` the kernel scales the corner coordinates by ``spatial_scale``,
/// rounds them to the nearest integer feature-map cell, divides the
/// resulting region into a ``pooled_shape[0] x pooled_shape[1]`` grid of
/// bins, and produces one max value per (channel, bin) pair. Empty bins
/// (e.g. when the scaled RoI is smaller than the requested pooled output)
/// emit ``0`` — mirroring the upstream reference implementation in
/// ``onnx/reference/ops/op_max_roi_pool.py``.
class MaxRoiPool : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:MaxRoiPool";
  void Run(RuntimeContext &rt) override;
  /// Attributes carried by the ONNX ``MaxRoiPool`` operator.
  struct Attributes {
    /// ROI pool output shape (height, width). Required; must contain
    /// exactly two positive entries.
    Shape pooled_shape;
    /// Multiplicative spatial scale factor (default 1.0).
    float spatial_scale = 1.0f;
  };

  using KernelBase::KernelBase;

  /// Returns the pooled output ``Y`` of shape
  /// ``(num_rois, C, pooled_shape[0], pooled_shape[1])``.
  Tensor operator()(const Tensor &x, const Tensor &rois, const Attributes &attrs,
                    RuntimeContext *rt = nullptr) const;

  /// In-place variant that writes into a pre-allocated ``output`` tensor of
  /// the expected shape and FLOAT dtype.
  void operator()(const Tensor &x, const Tensor &rois, const Attributes &attrs,
                  Tensor &output) const;

  /// Output element layout (num_rois, C, pooled_shape[0], pooled_shape[1])
  /// differs from any input, so storage cannot be shared.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// One-layer RNN on FLOAT tensors using ``Tanh`` by default.
/// Implements the upstream ONNX ``RNN`` formula
///
///   ``H_t = tanh(X_t @ W^T + W_b + H_{t-1} @ R^T + R_b)``
///
/// for ``layout=0``, with ``X.shape = [seq_length, batch_size,
/// input_size]``; ``W.shape = [num_directions, hidden_size, input_size]``;
/// ``R.shape = [num_directions, hidden_size, hidden_size]``; optional
/// ``B.shape = [num_directions, 2 * hidden_size]`` (``[Wb, Rb]``); optional
/// ``initial_h.shape = [num_directions, batch_size, hidden_size]``,
/// defaulting to zeros. ``layout=1`` (batch-major) is also supported: the
/// kernel transposes ``X``/``initial_h`` on entry and the outputs on exit
/// so the core time-major loop is unchanged. ``Run`` supports ONNX activation
/// names and parameters per direction. ``direction`` may be ``"forward"``, ``"reverse"`` or
/// ``"bidirectional"`` (``num_directions`` is ``2`` for the last, ``1``
/// otherwise); ``sequence_lens`` is not supported (every batch must share
/// the same sequence length); ``clip`` is not supported.
///
/// The two outputs are produced together: ``Y`` has shape
/// ``[seq_length, num_directions, batch_size, hidden_size]`` and is the
/// concatenation of every per-time-step hidden state; ``Y_h`` has shape
/// ``[num_directions, batch_size, hidden_size]`` and equals the last time
/// step of ``Y``.
class RNN : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:RNN";
  void Run(RuntimeContext &rt) override;
  using KernelBase::KernelBase;

  /// Returns the pair ``(Y, Y_h)``. ``b`` may be a default-constructed
  /// (empty-shape) ``Tensor`` to indicate the optional ``B`` input is
  /// missing; same convention for ``initial_h``. ``layout`` may be ``0``
  /// (time-major, the default) or ``1`` (batch-major); for ``layout=1``
  /// the kernel transposes ``X``/``initial_h`` on entry and the outputs
  /// on exit so the core time-major loop is unchanged. ``direction`` may
  /// be ``"forward"``, ``"reverse"`` or ``"bidirectional"``.
  std::pair<Tensor, Tensor> operator()(const Tensor &x, const Tensor &w, const Tensor &r,
                                       const Tensor &b = Tensor{},
                                       const Tensor &initial_h = Tensor{}, int64_t layout = 0,
                                       const std::string &direction = "forward",
                                       RuntimeContext *rt = nullptr) const;

  /// Output shape generally differs from the input shape, so storage
  /// cannot in general be shared.
  static constexpr bool CanRunInPlace() noexcept { return false; }

private:
  std::pair<Tensor, Tensor> Compute(const Tensor &x, const Tensor &w, const Tensor &r,
                                    const Tensor &b, const Tensor &initial_h, int64_t layout,
                                    const std::string &direction, RuntimeContext *rt,
                                    const NodeProto *node) const;
};

/// One-layer GRU on FLOAT tensors using the default ``Sigmoid``/``Tanh``
/// activations. Implements the upstream ONNX ``GRU`` formula
///
///   ``z_t = sigmoid(X_t @ Wz^T + H_{t-1} @ Rz^T + Wbz + Rbz)``
///   ``r_t = sigmoid(X_t @ Wr^T + H_{t-1} @ Rr^T + Wbr + Rbr)``
///   ``h_t = tanh   (X_t @ Wh^T + (r_t (.) H_{t-1}) @ Rh^T + Wbh + Rbh)``
///       (``linear_before_reset == 0``, the default)
///   ``h_t = tanh   (X_t @ Wh^T + r_t (.) (H_{t-1} @ Rh^T + Rbh) + Wbh)``
///       (``linear_before_reset != 0``)
///   ``H_t = (1 - z_t) (.) h_t + z_t (.) H_{t-1}``
///
/// for both ``layout=0`` (``X.shape = [seq_length, batch_size,
/// input_size]``; optional ``initial_h.shape = [num_directions,
/// batch_size, hidden_size]``) and ``layout=1`` (``X.shape = [batch_size,
/// seq_length, input_size]``; optional ``initial_h.shape = [batch_size,
/// num_directions, hidden_size]``). ``W.shape = [num_directions,
/// 3 * hidden_size, input_size]``; ``R.shape = [num_directions,
/// 3 * hidden_size, hidden_size]``; optional ``B.shape = [num_directions,
/// 6 * hidden_size]`` (``[Wb, Rb]`` each with 3 gate blocks in the ONNX
/// gate order ``z, r, h``); ``initial_h`` defaults to zeros.
/// ``sequence_lens`` is not supported (every batch must share the same
/// sequence length); ``clip`` is not supported. ``Run`` supports ONNX
/// activation names and parameters per gate and direction.
/// ``direction`` may be ``"forward"``, ``"reverse"`` or
/// ``"bidirectional"`` (``num_directions`` is ``2`` for the last, ``1``
/// otherwise).
///
/// The two outputs are produced together: for ``layout=0``, ``Y`` has shape
/// ``[seq_length, num_directions, batch_size, hidden_size]`` and is the
/// concatenation of every per-time-step hidden state; ``Y_h`` has shape
/// ``[num_directions, batch_size, hidden_size]`` and equals the last time
/// step of ``Y``. For ``layout=1`` the corresponding shapes are
/// ``[batch_size, seq_length, num_directions, hidden_size]`` and
/// ``[batch_size, num_directions, hidden_size]``.
class GRU : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:GRU";
  void Run(RuntimeContext &rt) override;
  using KernelBase::KernelBase;

  /// Returns the pair ``(Y, Y_h)``. ``b`` may be a default-constructed
  /// (empty-shape) ``Tensor`` to indicate the optional ``B`` input is
  /// missing; same convention for ``initial_h``. ``linear_before_reset``
  /// matches the ONNX attribute of the same name (default ``0``).
  /// ``layout`` matches the ONNX attribute of the same name (default
  /// ``0``). ``direction`` may be ``"forward"``, ``"reverse"`` or
  /// ``"bidirectional"``.
  std::pair<Tensor, Tensor> operator()(const Tensor &x, const Tensor &w, const Tensor &r,
                                       const Tensor &b = Tensor{},
                                       const Tensor &initial_h = Tensor{},
                                       int64_t linear_before_reset = 0, int64_t layout = 0,
                                       const std::string &direction = "forward",
                                       RuntimeContext *rt = nullptr) const;

  /// Output shape generally differs from the input shape, so storage
  /// cannot in general be shared.
  static constexpr bool CanRunInPlace() noexcept { return false; }

private:
  std::pair<Tensor, Tensor> Compute(const Tensor &x, const Tensor &w, const Tensor &r,
                                    const Tensor &b, const Tensor &initial_h,
                                    int64_t linear_before_reset, int64_t layout,
                                    const std::string &direction, RuntimeContext *rt,
                                    const NodeProto *node) const;
};

/// One-layer LSTM on FLOAT tensors using the default
/// ``Sigmoid``/``Tanh``/``Tanh`` activations. Implements the upstream ONNX
/// ``LSTM`` formula
///
///   ``it = sigmoid(Xt @ Wi^T + Ht-1 @ Ri^T + Pi (.) Ct-1 + Wbi + Rbi)``
///   ``ft = sigmoid(Xt @ Wf^T + Ht-1 @ Rf^T + Pf (.) Ct-1 + Wbf + Rbf)``
///   ``ct = tanh   (Xt @ Wc^T + Ht-1 @ Rc^T               + Wbc + Rbc)``
///   ``Ct = ft (.) Ct-1 + it (.) ct``
///   ``ot = sigmoid(Xt @ Wo^T + Ht-1 @ Ro^T + Po (.) Ct   + Wbo + Rbo)``
///   ``Ht = ot (.) tanh(Ct)``
///
/// for ``W.shape = [num_directions, 4 * hidden_size, input_size]``;
/// ``R.shape = [num_directions, 4 * hidden_size, hidden_size]``; optional
/// ``B.shape = [num_directions, 8 * hidden_size]`` (``[Wb, Rb]`` each with
/// 4 gate blocks in the ONNX gate order ``i, o, f, c``); optional
/// ``P.shape = [num_directions, 3 * hidden_size]`` (peephole weights in
/// gate order ``i, o, f``). ``sequence_lens`` is not supported (every
/// batch must share the same sequence length); ``clip`` and ``input_forget``
/// are not supported. ``Run`` supports ONNX activation names and parameters
/// per gate and direction. ``direction`` may be
/// ``"forward"``, ``"reverse"`` or ``"bidirectional"`` (``num_directions``
/// is ``2`` for the last, ``1`` otherwise).
///
/// Both ``layout`` values defined by ONNX are supported:
///   * ``layout == 0`` (default): ``X.shape = [seq_length, batch_size,
///     input_size]``; optional ``initial_h.shape = initial_c.shape =
///     [num_directions, batch_size, hidden_size]``; ``Y.shape =
///     [seq_length, num_directions, batch_size, hidden_size]``;
///     ``Y_h.shape = Y_c.shape = [num_directions, batch_size,
///     hidden_size]``.
///   * ``layout == 1``: ``X.shape = [batch_size, seq_length,
///     input_size]``; optional ``initial_h.shape = initial_c.shape =
///     [batch_size, num_directions, hidden_size]``; ``Y.shape =
///     [batch_size, seq_length, num_directions, hidden_size]``;
///     ``Y_h.shape = Y_c.shape = [batch_size, num_directions,
///     hidden_size]``.
///
/// The three outputs are produced together: ``Y`` is the concatenation of
/// every per-time-step hidden state, ``Y_h`` equals the last time step of
/// ``Y`` and ``Y_c`` is the final cell state.
class LSTM : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:LSTM";
  void Run(RuntimeContext &rt) override;
  using KernelBase::KernelBase;

  /// Returns the tuple ``(Y, Y_h, Y_c)``. ``b``, ``initial_h``,
  /// ``initial_c`` and ``p`` may each be a default-constructed
  /// (empty-shape) ``Tensor`` to indicate that the corresponding optional
  /// input is missing. ``layout`` selects between the two ONNX layouts
  /// (``0`` or ``1``); any other value is rejected. ``direction`` may be
  /// ``"forward"``, ``"reverse"`` or ``"bidirectional"``.
  std::tuple<Tensor, Tensor, Tensor>
  operator()(const Tensor &x, const Tensor &w, const Tensor &r, const Tensor &b = Tensor{},
             const Tensor &initial_h = Tensor{}, const Tensor &initial_c = Tensor{},
             const Tensor &p = Tensor{}, int64_t layout = 0,
             const std::string &direction = "forward", RuntimeContext *rt = nullptr) const;

  /// Output shape generally differs from the input shape, so storage
  /// cannot in general be shared.
  static constexpr bool CanRunInPlace() noexcept { return false; }

private:
  std::tuple<Tensor, Tensor, Tensor> Compute(const Tensor &x, const Tensor &w, const Tensor &r,
                                             const Tensor &b, const Tensor &initial_h,
                                             const Tensor &initial_c, const Tensor &p,
                                             int64_t layout, const std::string &direction,
                                             RuntimeContext *rt, const NodeProto *node) const;
};

/// Reference implementation of ``ai.onnx::Attention`` (v23 / v24).
///
/// Computes scaled dot-product attention. The baseline computation is
///
///   ``Y = Softmax((Q @ K^T) * scale + attn_bias, axis=-1) @ V``
///
/// where ``attn_bias`` is derived from the optional ``attn_mask`` input
/// (and/or the ``is_causal`` attribute) as described below.
///
/// Both rank-4 layouts ``(batch, num_heads, seq, head_size)`` and rank-3
/// "fused" layouts ``(batch, seq, num_heads * head_size)`` are accepted.
/// When rank-3 inputs are used the ``q_num_heads`` and ``kv_num_heads``
/// attributes must be set and ``Y`` is returned with the same rank-3
/// layout as the inputs.
///
/// Supported features (mirroring the upstream operator):
///
///   * ``scale`` attribute — when unset the implementation uses
///     ``1 / sqrt(head_size)``.
///   * ``is_causal`` attribute — applies an upper-triangular ``-inf`` mask
///     aligned to the upper-left corner of the ``(q_seq_len,
///     total_kv_seq_len)`` score matrix (accounting for any cached KV).
///   * ``softcap`` attribute — when ``> 0``, the pre-softmax scores are
///     scaled by ``softcap * tanh(s / softcap)``.
///   * ``qk_matmul_output_mode`` attribute (0/1/2/3) — selects which stage
///     of the QK pipeline is exposed in the auxiliary ``qk_matmul`` output
///     (0: raw ``(Q @ K^T) * scale``; 1: with bias; 2: after softcap; 3:
///     after softmax).
///   * Grouped Query Attention (``q_num_heads`` multiple of
///     ``kv_num_heads``).
///   * Optional ``attn_mask`` input: FLOAT (rank 2-4, broadcasted to
///     ``(batch, q_num_heads, q_seq_len, total_kv_seq_len)`` and added as
///     a bias) or BOOL (rank 2-4, ``true`` means "attend"; ``false``
///     becomes ``-inf``). When the mask's last dimension is shorter than
///     ``total_kv_seq_len`` it is padded with ``-inf`` / ``false``.
///   * Optional ``past_key``/``past_value`` rank-4 FLOAT inputs that are
///     concatenated along the sequence axis with ``K``/``V`` to form the
///     ``present_key``/``present_value`` outputs.
///   * Optional ``nonpad_kv_seqlen`` INT64 input (v24): a 1-D tensor of
///     length ``batch_size`` giving the number of non-padding key/value
///     positions per batch. Positions ``j >= nonpad_kv_seqlen[b]`` are
///     masked out with ``-inf``.
///
/// Not modeled: the ``softmax_precision`` attribute.
class Attention : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:Attention";
  explicit Attention(const KernelContext &ctx);
  static void RegisterTuningSchemas();
  void Run(RuntimeContext &rt) override;
  /// Bundles every optional scalar/string attribute of the upstream
  /// ``ai.onnx::Attention`` operator. ``has_scale`` controls whether
  /// ``scale`` overrides the default ``1 / sqrt(head_size)``. When the
  /// inputs are rank-3 (fused layout), ``q_num_heads`` and ``kv_num_heads``
  /// must both be positive; otherwise both default to ``0`` (auto-detected
  /// from the rank-4 input shapes).
  struct Attributes {
    bool has_scale = false;         ///< When true, ``scale`` overrides the default.
    float scale = 0.0f;             ///< Multiplier applied to the ``Q @ K^T`` dot product
                                    ///< before the optional bias and softmax. When
                                    ///< ``has_scale`` is false the kernel uses
                                    ///< ``1 / sqrt(head_size)`` instead.
    bool is_causal = false;         ///< When true, applies a causal upper-triangular ``-inf`` mask.
    float softcap = 0.0f;           ///< When ``> 0``, applies ``softcap * tanh(s / softcap)``.
    int qk_matmul_output_mode = 0;  ///< 0: raw; 1: + bias; 2: after softcap; 3: after softmax.
    int64_t q_num_heads = 0;        ///< Required when inputs are rank-3.
    int64_t kv_num_heads = 0;       ///< Required when inputs are rank-3.
    int64_t left_window_size = -1;  ///< -1 is unbounded; otherwise includes this many left keys.
    int64_t right_window_size = -1; ///< -1 is unbounded; otherwise includes this many right keys.
  };

  /// Bundles every output produced by the kernel. ``Y`` is always
  /// populated; ``present_key`` / ``present_value`` mirror the upstream
  /// optional outputs and equal ``K`` / ``V`` (or their concatenation with
  /// the past tensors when those were supplied). ``qk_matmul_output``
  /// reflects the chosen ``qk_matmul_output_mode`` and is always rank-4
  /// FLOAT ``(batch, q_num_heads, q_seq_len, total_kv_seq_len)``.
  struct Result {
    Tensor Y;                ///< Primary output (same rank as Q).
    Tensor present_key;      ///< Rank-4 ``(batch, kv_num_heads, total_kv_seq_len, head_size)``.
    Tensor present_value;    ///< Rank-4 ``(batch, kv_num_heads, total_kv_seq_len, v_head_size)``.
    Tensor qk_matmul_output; ///< Auxiliary tensor (mode-dependent).
  };

  /// Default-attribute overload. ``scale = 1 / sqrt(head_size)``, no mask,
  /// no causal, no softcap, no past KV.
  Tensor operator()(const Tensor &Q, const Tensor &K, const Tensor &V,
                    RuntimeContext *rt = nullptr) const;

  /// Explicit ``scale`` overload, no mask.
  Tensor operator()(const Tensor &Q, const Tensor &K, const Tensor &V, float scale,
                    RuntimeContext *rt = nullptr) const;

  /// Explicit ``scale`` plus an optional FLOAT attention bias whose shape
  /// must broadcast to ``(batch, q_num_heads, q_seq_len, kv_seq_len)``.
  /// A default-constructed ``Tensor`` omits the mask.
  Tensor operator()(const Tensor &Q, const Tensor &K, const Tensor &V, float scale,
                    const Tensor &attn_mask, RuntimeContext *rt = nullptr) const;

  /// In-place overload writing into a caller-allocated ``output`` tensor.
  /// ``output`` must already be FLOAT and shape
  /// ``(batch, q_num_heads, q_seq_len, v_head_size)``.
  void operator()(const Tensor &Q, const Tensor &K, const Tensor &V, float scale,
                  const Tensor *attn_mask, Tensor &output) const;

  /// Comprehensive overload covering every supported feature. ``attn_mask``,
  /// ``past_key``, ``past_value`` and ``nonpad_kv_seqlen`` may be ``nullptr``
  /// to mean "absent". ``nonpad_kv_seqlen`` is a 1-D INT64 tensor of length
  /// ``batch_size`` masking out trailing (padding) key/value positions.
  Result operator()(const Tensor &Q, const Tensor &K, const Tensor &V, const Attributes &attrs,
                    const Tensor *attn_mask = nullptr, const Tensor *past_key = nullptr,
                    const Tensor *past_value = nullptr, const Tensor *nonpad_kv_seqlen = nullptr,
                    RuntimeContext *rt = nullptr) const;

  /// Attention computes a fresh output buffer from independent reads of
  /// Q, K, V and never aliases an input buffer.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// Reference 2-D ``DeformConv`` kernel restricted to FLOAT tensors.
///
/// Implements the deformable convolution defined in
/// https://arxiv.org/abs/1703.06211 and https://arxiv.org/abs/1811.11168,
/// matching the upstream ``ai.onnx::DeformConv`` operator (since opset 19;
/// the opset 22 update only widens ``T`` to also accept ``bfloat16`` —
/// not modeled here). Only the rank-4 (2-D image) case ``X.shape =
/// (N, C, H, W)`` is supported.
///
/// Attributes mirror the ONNX schema:
///
///   * ``kernel_shape`` (optional): inferred from ``W.shape[2:]`` when
///     omitted.
///   * ``strides`` / ``dilations`` (optional, default all ones).
///   * ``pads`` (optional, default all zeros, length ``2 * spatial_rank`` in
///     ``[h_begin, w_begin, h_end, w_end]`` order).
///   * ``group`` (default 1) — channels grouped along ``C`` / ``oC``.
///   * ``offset_group`` (default 1) — number of offset groups; ``C`` must be
///     divisible by ``offset_group``.
///
/// Inputs:
///   * ``x``    — FLOAT rank-4 ``(N, C, H, W)``.
///   * ``w``    — FLOAT rank-4 ``(oC, C/group, kH, kW)``.
///   * ``offset`` — FLOAT rank-4 ``(N, offset_group * kH * kW * 2, oH, oW)``;
///     the inner ``2`` channels are stored ``(y, x)``.
///   * ``b``     — Optional 1-D FLOAT bias of length ``oC``; an empty-shape
///     ``Tensor`` indicates absence (treated as zeros).
///   * ``mask``  — Optional FLOAT rank-4 mask
///     ``(N, offset_group * kH * kW, oH, oW)``; an empty-shape ``Tensor``
///     indicates absence (treated as ones).
class DeformConv : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:DeformConv";
  void Run(RuntimeContext &rt) override;
  /// Attributes carried by the ONNX ``DeformConv`` operator. Defaults match
  /// the upstream schema (since opset 19).
  struct Attributes {
    Shape kernel_shape;       ///< Defaults to ``W.shape[2:]``.
    Shape strides;            ///< Defaults to all ones.
    Shape pads;               ///< Defaults to all zeros (length ``2 * rank``).
    Shape dilations;          ///< Defaults to all ones.
    int64_t group = 1;        ///< Number of conv groups.
    int64_t offset_group = 1; ///< Number of offset groups.
  };

  using KernelBase::KernelBase;

  Tensor operator()(const Tensor &x, const Tensor &w, const Tensor &offset, const Tensor &b,
                    const Tensor &mask, const Attributes &attrs,
                    RuntimeContext *rt = nullptr) const;

  void operator()(const Tensor &x, const Tensor &w, const Tensor &offset, const Tensor &b,
                  const Tensor &mask, const Attributes &attrs, Tensor &output) const;

  /// Output shape differs from any input, so storage cannot be shared.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// Reference N-D ``Conv`` kernel restricted to FLOAT tensors.
///
/// Implements the standard convolution defined by the upstream
/// ``ai.onnx::Conv`` operator. Inputs are laid out as ``X.shape =
/// (N, C, D1, ..., Dk)``, ``W.shape = (M, C/group, k1, ..., kk)``; output
/// shape is ``(N, M, oD1, ..., oDk)``. Supports the ``kernel_shape``,
/// ``strides``, ``pads``, ``dilations``, ``group`` and ``auto_pad``
/// attributes (``NOTSET``, ``SAME_UPPER``, ``SAME_LOWER``, ``VALID``).
class Conv : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:Conv";
  explicit Conv(const KernelContext &ctx);
  static void RegisterTuningSchemas();
  void Run(RuntimeContext &rt) override;
  /// Attributes carried by the ONNX ``Conv`` operator.
  struct Attributes {
    Shape kernel_shape;                  ///< Defaults to ``W.shape[2:]``.
    Shape strides;                       ///< Defaults to all ones.
    Shape pads;                          ///< Defaults to all zeros (length ``2 * rank``).
    Shape dilations;                     ///< Defaults to all ones.
    int64_t group = 1;                   ///< Number of conv groups.
    AutoPad auto_pad = AutoPad::kNotSet; ///< Padding strategy.
  };

  /// Returning overload. ``B`` may be a default-constructed (empty-shape)
  /// ``Tensor`` to indicate the optional bias is missing.
  Tensor operator()(const Tensor &x, const Tensor &w, const Tensor &b, const Attributes &attrs,
                    RuntimeContext *rt = nullptr) const;

  /// In-place overload writing into a caller-allocated FLOAT ``output``.
  void operator()(const Tensor &x, const Tensor &w, const Tensor &b, const Attributes &attrs,
                  Tensor &output) const;

  /// Output shape generally differs from the input, so storage cannot be shared.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// Reference N-D ``ConvInteger`` kernel.
///
/// Inputs ``x`` and ``w`` are 8-bit integer tensors (``int8`` or ``uint8``)
/// and the output ``y`` is ``int32``. The optional ``x_zero_point`` must be
/// a scalar with the same dtype as ``x``; the optional ``w_zero_point`` may
/// be a scalar or a 1-D length-``M`` tensor (per-output-channel) with the
/// same dtype as ``w``. Empty-shape ``Tensor`` indicates absence.
class ConvInteger : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:ConvInteger";
  explicit ConvInteger(const KernelContext &ctx);
  static void RegisterTuningSchemas();
  void Run(RuntimeContext &rt) override;
  /// Attributes carried by the ONNX ``ConvInteger`` operator.
  struct Attributes {
    Shape kernel_shape;
    Shape strides;
    Shape pads;
    Shape dilations;
    int64_t group = 1;
    AutoPad auto_pad = AutoPad::kNotSet;
  };

  /// Returning overload.
  Tensor operator()(const Tensor &x, const Tensor &w, const Tensor &x_zero_point,
                    const Tensor &w_zero_point, const Attributes &attrs,
                    RuntimeContext *rt = nullptr) const;

  /// In-place overload writing into a caller-allocated INT32 ``output``.
  void operator()(const Tensor &x, const Tensor &w, const Tensor &x_zero_point,
                  const Tensor &w_zero_point, const Attributes &attrs, Tensor &output) const;

  /// Output dtype differs from input dtype, so storage cannot be shared.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// Reference N-D ``ConvTranspose`` kernel restricted to FLOAT tensors.
///
/// Implements the upstream ``ai.onnx::ConvTranspose``. Input layout is
/// ``X.shape = (N, C, D1, ..., Dk)`` and ``W.shape = (C, M/group, k1, ..., kk)``.
/// When ``output_shape`` is provided the per-axis padding is derived per
/// the upstream spec; otherwise the output spatial dim is
/// ``stride[i] * (iD[i] - 1) + output_padding[i] +
///  ((k[i]-1)*dil[i]+1) - pads[start] - pads[end]``.
class ConvTranspose : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:ConvTranspose";
  explicit ConvTranspose(const KernelContext &ctx);
  static void RegisterTuningSchemas();
  void Run(RuntimeContext &rt) override;
  /// Attributes carried by the ONNX ``ConvTranspose`` operator.
  struct Attributes {
    Shape kernel_shape;
    Shape strides;
    Shape pads;
    Shape dilations;
    Shape output_padding;
    Shape output_shape;
    int64_t group = 1;
    AutoPad auto_pad = AutoPad::kNotSet;
  };

  /// Returning overload.
  Tensor operator()(const Tensor &x, const Tensor &w, const Tensor &b, const Attributes &attrs,
                    RuntimeContext *rt = nullptr) const;

  /// In-place overload writing into a caller-allocated FLOAT ``output``.
  void operator()(const Tensor &x, const Tensor &w, const Tensor &b, const Attributes &attrs,
                  Tensor &output) const;

  /// Output shape generally differs from the input, so storage cannot be shared.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// Reference N-D ``Col2Im`` kernel restricted to FLOAT tensors.
/// Implements the upstream ``ai.onnx::Col2Im`` operator (since opset 18),
/// rearranging column blocks back into a multi-dimensional batched image.
///
/// Inputs:
///   * ``input`` — FLOAT rank-3 tensor of shape
///     ``(N, C * product(block_shape), L)`` where ``L`` is the number of
///     blocks enumerated in lexicographic order.
///   * ``image_shape`` — INT64 1-D tensor of length ``n_spatial`` giving
///     the spatial dimensions ``(d_1, ..., d_n)`` of the output image.
///   * ``block_shape`` — INT64 1-D tensor of length ``n_spatial`` giving
///     the (un-dilated) block shape.
///
/// Attributes mirror the ONNX schema:
///   * ``dilations`` (optional, defaults to all ones).
///   * ``pads``      (optional, defaults to all zeros, length
///     ``2 * n_spatial`` in ``[d1_begin, ..., dn_begin, d1_end, ..., dn_end]``
///     order).
///   * ``strides``   (optional, defaults to all ones).
///
/// Output: FLOAT rank-``2 + n_spatial`` tensor of shape
/// ``(N, C, image_shape[0], ..., image_shape[n_spatial - 1])``. Overlapping
/// block contributions are summed (matching PyTorch's ``fold``).
class Col2Im : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:Col2Im";
  void Run(RuntimeContext &rt) override;
  /// Attributes carried by the ONNX ``Col2Im`` operator.
  struct Attributes {
    Shape dilations; ///< Defaults to all ones.
    Shape pads;      ///< Defaults to all zeros (length ``2 * n_spatial``).
    Shape strides;   ///< Defaults to all ones.
  };

  using KernelBase::KernelBase;

  Tensor operator()(const Tensor &input, const Tensor &image_shape, const Tensor &block_shape,
                    const Attributes &attrs, RuntimeContext *rt = nullptr) const;

  void operator()(const Tensor &input, const Tensor &image_shape, const Tensor &block_shape,
                  const Attributes &attrs, Tensor &output) const;

  /// Output shape differs from input shape, so storage cannot be shared.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// Reference implementation of ``ai.onnx::RotaryEmbedding`` (v23).
///
/// Applies the rotary positional embedding (RoPE) defined in
/// https://arxiv.org/pdf/2104.09864 to the input tensor ``X``. The kernel
/// accepts both the rank-3 layout ``(batch_size, sequence_length,
/// hidden_size)`` (in which case ``num_heads`` must be provided and
/// ``hidden_size = num_heads * head_size``) and the rank-4 layout
/// ``(batch_size, num_heads, sequence_length, head_size)``. The output has
/// the same shape and dtype as ``X``.
///
/// ``cos_cache`` and ``sin_cache`` are either rank-2
/// ``(max_position_id_plus_1, head_size / 2)`` tables indexed by the
/// optional ``position_ids`` input or rank-3
/// ``(batch_size, sequence_length, head_size / 2)`` tensors used directly
/// when ``position_ids`` is omitted. When ``rotary_embedding_dim`` is
/// non-zero the last dimension of the caches must equal
/// ``rotary_embedding_dim / 2`` and rotation is applied only to the first
/// ``rotary_embedding_dim`` channels of each head; the remaining channels
/// are passed through unchanged.
///
/// When ``interleaved`` is true, even/odd channels of each head are paired
/// instead of the (default) splitting into two contiguous halves.
class RotaryEmbedding : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:RotaryEmbedding";
  void Run(RuntimeContext &rt) override;
  /// Attributes carried by the ONNX ``RotaryEmbedding`` operator. All
  /// defaults match the upstream schema.
  struct Attributes {
    bool interleaved = false;         ///< Pair (0,1),(2,3),... instead of (0,h/2),(1,h/2+1),...
    int64_t rotary_embedding_dim = 0; ///< 0 means "rotate all of head_size".
    int64_t num_heads = 0;            ///< Required when ``X`` is rank-3.
  };

  using KernelBase::KernelBase;

  /// Returning overload. ``position_ids`` may be a default-constructed
  /// (empty-shape) ``Tensor`` to indicate the optional input is missing.
  Tensor operator()(const Tensor &X, const Tensor &cos_cache, const Tensor &sin_cache,
                    const Tensor &position_ids, const Attributes &attrs,
                    RuntimeContext *rt = nullptr) const;

  /// In-place overload writing into a caller-allocated output of the same
  /// shape and dtype as ``X``.
  void operator()(const Tensor &X, const Tensor &cos_cache, const Tensor &sin_cache,
                  const Tensor *position_ids, const Attributes &attrs, Tensor &output,
                  RuntimeContext *rt = nullptr) const;

  /// Output shape matches input shape; storage could theoretically alias
  /// ``X`` but the in-place overload above does not exploit it.
  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// Reference implementation of ``ai.onnx::CausalConvWithState`` (v27 and v29).
///
/// Stateful causal 1D depthwise convolution used by Gated DeltaNet
/// (Qwen3.5) and Mamba (Jamba, FalconMamba). Replaces the
/// ``Concat + Conv + Slice`` pattern with a single fused operation that
/// also supports an optional fused SiLU/Swish activation.
///
/// Tensors are rank-3:
/// - ``input``: ``(batch_size, channels, length)``
/// - ``weight``: ``(channels, 1, k)`` (depthwise: ``group = channels``)
/// - ``bias`` (optional): ``(channels)``
/// - ``past_state`` (optional): ``(batch_size, channels, (k - 1) * dilation)``;
///   when absent the carry is implicitly zero-padding.
/// - ``output``: same shape as ``input``
/// - ``present_state``: ``(batch_size, channels, (k - 1) * dilation)`` containing
///   the last ``(k - 1) * dilation`` consecutive raw values of the padded
///   sequence (``[past_state, input]``) along the causal axis.
class CausalConvWithState : public KernelBase {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:CausalConvWithState";
  void Run(RuntimeContext &rt) override;
  /// Attributes carried by the ``CausalConvWithState`` operator.
  struct Attributes {
    /// Fused activation. Allowed values: ``"none"`` (default), ``"silu"``,
    /// ``"swish"`` (alias for ``"silu"``).
    std::string activation = "none";
    /// Spacing between kernel taps; state retains consecutive raw samples.
    int64_t dilation = 1;
  };

  using KernelBase::KernelBase;

  /// Returning overload. ``bias`` and ``past_state`` may be
  /// default-constructed (empty-shape) ``Tensor`` values to indicate the
  /// optional inputs are missing.
  std::pair<Tensor, Tensor> operator()(const Tensor &input, const Tensor &weight,
                                       const Tensor &bias, const Tensor &past_state,
                                       const Attributes &attrs, RuntimeContext *rt = nullptr) const;

  /// In-place overload writing into caller-allocated output tensors.
  /// ``bias`` and ``past_state`` may be ``nullptr`` for the optional inputs.
  void operator()(const Tensor &input, const Tensor &weight, const Tensor *bias,
                  const Tensor *past_state, const Attributes &attrs, Tensor &output,
                  Tensor &present_state) const;

  static constexpr bool CanRunInPlace() noexcept { return false; }
};

/// Reference ``LinearAttention`` kernel for FLOAT, FLOAT16 and BFLOAT16 tensors.
///
/// Implements the unified linear attention recurrence defined by the upstream
/// ``ai.onnx::LinearAttention`` operator (since opset 27). Supports four
/// ``update_rule`` variants: ``"linear"``, ``"gated"``, ``"delta"``, and
/// ``"gated_delta"``. Inputs use 3D packed format ``(B, T, H*D)``; the
/// recurrent state is 4D ``(B, H_kv, d_k, d_v)``. Group-query attention
/// (GQA) is supported when ``q_num_heads`` is a positive multiple of
/// ``kv_num_heads``. Half-precision (FLOAT16/BFLOAT16) activations are
/// promoted to FLOAT32 for the recurrence and the outputs are demoted back.
class LinearAttention : public tuning::ParallelTunableKernel {
public:
  static constexpr const char *name = "onnx_kernels:CPU:ai.onnx:LinearAttention";
  explicit LinearAttention(const KernelContext &ctx);
  static void RegisterTuningSchemas();
  void Run(RuntimeContext &rt) override;
  /// Attributes carried by the ONNX ``LinearAttention`` operator.
  struct Attributes {
    std::string update_rule = "gated_delta"; ///< Recurrence type.
    bool has_scale = false;                  ///< When true, ``scale`` overrides the default.
    float scale = 0.0f;                      ///< Output scaling factor; 0 means 1/sqrt(d_k).
    int64_t q_num_heads = 0;                 ///< Number of query heads (required).
    int64_t kv_num_heads = 0;                ///< Number of key heads (required).
    int64_t chunk_size = 64;                 ///< Chunk size hint (not used in reference impl).
    int64_t v_num_heads = 0;                 ///< Opset 29 value/state heads; 0 uses kv_num_heads.
  };

  /// Bundles every output produced by the kernel.
  struct Result {
    Tensor output;        ///< Packed ``(B, T, H_o * d_v)``; H_o is H_q or explicit H_v.
    Tensor present_state; ///< Final state ``(B, H_v, d_k, d_v)``.
    Tensor states;        ///< On request, post-update states ``(B, T, H_v, d_k, d_v)``.
  };

  /// Default-attribute overload (update_rule="linear", scale=auto).
  Tensor operator()(const Tensor &query, const Tensor &key, const Tensor &value,
                    RuntimeContext *rt = nullptr) const;

  /// Comprehensive overload covering every supported feature.
  Result operator()(const Tensor &query, const Tensor &key, const Tensor &value,
                    const Attributes &attrs, const Tensor *past_state = nullptr,
                    const Tensor *decay = nullptr, const Tensor *beta = nullptr,
                    RuntimeContext *rt = nullptr, bool return_states = false) const;

  static constexpr bool CanRunInPlace() noexcept { return false; }

private:
  Result ComputeFloat(const Tensor &query, const Tensor &key, const Tensor &value,
                      const Attributes &attrs, const Tensor *past_state, const Tensor *decay,
                      const Tensor *beta, RuntimeContext *rt,
                      std::optional<int32_t> trajectory_dtype, RuntimeContext *trajectory_rt) const;
};

} // namespace kernel
} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels
