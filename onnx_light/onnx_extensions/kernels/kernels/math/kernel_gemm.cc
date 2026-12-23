// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/math/include_math_kernels.h"

#include "onnx_core/runtime/kernels/float16_promote.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/kernels/parallel_for.h"
#include "onnx_core/runtime/kernels/value_store.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/tuning/kernel_tuning.h"
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

namespace {

constexpr const char *kGemmName = "kernel::Gemm";
constexpr uint32_t kTuningAbi = 1;

constexpr std::array<int32_t, 4> kSupportedElementTypes = {
    static_cast<int32_t>(DataType::FLOAT), static_cast<int32_t>(DataType::DOUBLE),
    static_cast<int32_t>(DataType::FLOAT16), static_cast<int32_t>(DataType::BFLOAT16)};

Shape GemmOutputShape(const Shape &a, const Shape &b, int64_t transA, int64_t transB) {
  EXT_ENFORCE_INVALID(!a.empty(), kGemmName, " input A must have rank at least 1.");
  EXT_ENFORCE_INVALID(b.size() == 2, kGemmName, " input B must have rank 2.");
  Shape shape = a;
  if (transA && shape.size() > 1) {
    std::swap(shape[shape.size() - 2], shape[shape.size() - 1]);
  }
  EXT_ENFORCE_INVALID(shape[shape.size() - 1] == b[transB ? 1 : 0], kGemmName,
                      " incompatible contraction dimensions.");
  shape[shape.size() - 1] = b[transB ? 0 : 1];
  return shape;
}

void ValidateGemmTensor(const Tensor &tensor) {
  const int64_t count = tensor.shape.product(0, tensor.shape.size(), kGemmName);
  const size_t bytes = PackedByteSize(tensor.data_type, count);
  EXT_ENFORCE_INVALID(tensor.size_bytes() == bytes && (bytes == 0 || tensor.bytes() != nullptr),
                      kGemmName, " tensor payload does not match its shape.");
}

Shape ValidateGemmInputs(const Tensor &a, const Shape &b, const Tensor *c, int64_t transA,
                         int64_t transB, int64_t opset) {
  EXT_ENFORCE_INVALID(opset >= 29 || a.shape.size() == 2, kGemmName,
                      " input A must have rank 2 before opset 29.");
  ValidateGemmTensor(a);
  b.product(0, b.size(), kGemmName);
  const Shape shape = GemmOutputShape(a.shape, b, transA, transB);
  PackedByteSize(a.data_type, shape.product(0, shape.size(), kGemmName));
  if (c != nullptr) {
    EXT_ENFORCE_INVALID(c->data_type == a.data_type, kGemmName,
                        " input C must share dtype with A and B.");
    ValidateGemmTensor(*c);
    EXT_ENFORCE_INVALID(c->shape.size() <= shape.size(), kGemmName,
                        " input C rank exceeds output rank.");
    for (size_t i = 0; i < c->shape.size(); ++i) {
      EXT_ENFORCE_INVALID(c->shape[i] == 1 ||
                              c->shape[i] == shape[shape.size() - c->shape.size() + i],
                          kGemmName, " input C cannot broadcast to output.");
    }
  }
  return shape;
}

size_t ValidateConstantB(const Tensor &b, int64_t trans_b) {
  EXT_ENFORCE_INVALID(b.shape.size() == 2, kGemmName, " constant B must have rank 2.");
  EXT_ENFORCE_INVALID(trans_b == 0 || trans_b == 1, kGemmName, " transB must be 0 or 1.");
  EXT_ENFORCE_INVALID(tuning::IsSupportedElementType(b.data_type, kSupportedElementTypes),
                      kGemmName, " unsupported constant B type.");
  const int64_t count = b.shape.product(0, b.shape.size(), "Gemm constant B");
  const size_t bytes = PackedByteSize(b.data_type, count);
  EXT_ENFORCE_INVALID(b.size_bytes() == bytes && (bytes == 0 || b.bytes() != nullptr), kGemmName,
                      " constant B payload does not match its shape.");
  return bytes;
}

int64_t DivideRoundUp(int64_t value, int64_t divisor) {
  return value / divisor + static_cast<int64_t>(value % divisor != 0);
}

int64_t SaturatingMultiply(int64_t left, int64_t right) {
  if (left == 0 || right == 0) {
    return 0;
  }
  if (left > std::numeric_limits<int64_t>::max() / right) {
    return std::numeric_limits<int64_t>::max();
  }
  return left * right;
}

template <typename T> std::vector<T> PackB(const T *b, int64_t k, int64_t n, int64_t transB) {
  std::vector<T> packed(static_cast<size_t>(k * n));
  for (int64_t j = 0; j < n; ++j) {
    for (int64_t l = 0; l < k; ++l) {
      packed[static_cast<size_t>(j * k + l)] = transB ? b[j * k + l] : b[l * n + j];
    }
  }
  return packed;
}

/// Computes Y = alpha * op(A) * op(B) + beta * C into a caller-provided
/// result buffer.  ``op(X)`` transposes X when the corresponding
/// ``trans`` flag is non-zero.  ``result`` must point to storage large
/// enough to hold ``M * N`` elements.
///
/// A has effective shape (..., K); its leading dimensions are collapsed into M.
/// B has shape (K, N) when transB=0, (N, K) when transB≠0.
/// C (optional) is unidirectionally broadcastable to the original output shape.
template <typename T>
void GemmCompute(const Tensor &a, const Tensor &b, const Tensor *c, float alpha, float beta,
                 int64_t transA, int64_t transB, const tuning::GemmTuning &tuning, T *result,
                 const T *prepared_b = nullptr) {
  const Shape shape = GemmOutputShape(a.shape, b.shape, transA, transB);
  const size_t rank = a.shape.size();
  const bool transpose_a = transA && rank > 1;
  const int64_t m = shape.product(0, rank - 1, kGemmName);
  const int64_t k = a.shape[transpose_a ? rank - 2 : rank - 1];
  const int64_t matrix_m = rank > 1 ? shape[rank - 2] : 1;
  const int64_t n = transB ? b.shape[0] : b.shape[1];

  const T *pa = a.As<T>();
  const T *pb = b.As<T>();
  const bool pack_b = prepared_b != nullptr || b.element_count() >= tuning.pack_b_minimum_elements;
  const std::vector<T> packed_b =
      pack_b && prepared_b == nullptr ? PackB(pb, k, n, transB) : std::vector<T>{};
  const T *packed_data = prepared_b != nullptr ? prepared_b : packed_b.data();
  const T *pc = c != nullptr && beta != 0.0f ? c->As<T>() : nullptr;
  const int64_t c_rank = c != nullptr ? static_cast<int64_t>(c->shape.size()) : 0;

  const int64_t tile_m = m <= tuning.skinny_m_limit ? int64_t{1} : tuning.tile_m;
  const int64_t m_tiles = DivideRoundUp(m, tile_m);
  const int64_t n_tiles = DivideRoundUp(n, tuning.tile_n);
  const int64_t task_count = SaturatingMultiply(m_tiles, n_tiles);
  const int64_t tile_fmas = SaturatingMultiply(SaturatingMultiply(tile_m, tuning.tile_n), k);
  const int64_t task_grain = std::max<int64_t>(
      1, DivideRoundUp(tuning.parallel_fmas_per_work_unit, std::max<int64_t>(1, tile_fmas)));

  auto compute_tiles = [&](int64_t begin, int64_t end) {
    for (int64_t task = begin; task < end; ++task) {
      const int64_t i_begin = (task / n_tiles) * tile_m;
      const int64_t j_begin = (task % n_tiles) * tuning.tile_n;
      const int64_t i_end = i_begin + std::min(tile_m, m - i_begin);
      const int64_t j_end = j_begin + std::min(tuning.tile_n, n - j_begin);
      for (int64_t i = i_begin; i < i_end; ++i) {
        for (int64_t j = j_begin; j < j_end; ++j) {
          // A task owns complete output elements. Keep every K reduction on one
          // thread and in increasing index order so tuning cannot change rounding.
          T sum = T{0};
          for (int64_t l_begin = 0; l_begin < k; l_begin += tuning.tile_k) {
            const int64_t l_end = l_begin + std::min(tuning.tile_k, k - l_begin);
            for (int64_t l = l_begin; l < l_end; ++l) {
              const T a_val = transpose_a
                                  ? pa[(i / matrix_m) * matrix_m * k + l * matrix_m + i % matrix_m]
                                  : pa[i * k + l];
              const T b_val = pack_b ? packed_data[static_cast<size_t>(j * k + l)]
                                     : (transB ? pb[j * k + l] : pb[l * n + j]);
              sum += a_val * b_val;
            }
          }
          T value = static_cast<T>(alpha) * sum;
          if (pc != nullptr && beta != 0.0f) {
            T c_val;
            if (c_rank == 0) {
              c_val = pc[0];
            } else if (c_rank == 1) {
              c_val = (c->shape[0] == 1) ? pc[0] : pc[j];
            } else if (rank == 2) {
              const int64_t c_rows = c->shape[0];
              const int64_t c_cols = c->shape[1];
              const int64_t ci = (c_rows == 1) ? 0 : i;
              const int64_t cj = (c_cols == 1) ? 0 : j;
              c_val = pc[ci * c_cols + cj];
            } else {
              int64_t output_index = i * n + j;
              int64_t bias_index = 0;
              int64_t stride = 1;
              for (size_t axis = rank; axis-- > rank - c->shape.size();) {
                const size_t c_axis = axis - (rank - c->shape.size());
                const int64_t coordinate = output_index % shape[axis];
                output_index /= shape[axis];
                if (c->shape[c_axis] != 1) {
                  bias_index += coordinate * stride;
                }
                stride *= c->shape[c_axis];
              }
              c_val = pc[bias_index];
            }
            value += static_cast<T>(beta) * c_val;
          }
          result[static_cast<size_t>(i * n + j)] = value;
        }
      }
    }
  };

  if (DivideRoundUp(task_count, task_grain) < tuning.parallel_minimum_tasks) {
    compute_tiles(0, task_count);
  } else {
    ParallelFor(task_count, task_grain, compute_tiles);
  }
}

/// Allocates and returns the output tensor Y = alpha * op(A) * op(B) + beta * C.
template <typename T>
Tensor GemmAlloc(const Tensor &a, const Tensor &b, const Tensor *c, float alpha, float beta,
                 int64_t transA, int64_t transB, const tuning::GemmTuning &tuning,
                 RawBufferAllocator *allocator = nullptr) {
  const Shape shape = GemmOutputShape(a.shape, b.shape, transA, transB);
  const size_t n_bytes = PackedByteSize(a.data_type, shape.product(0, shape.size(), kGemmName));
  Tensor y = MakeOutputTensor(TensorElementType<T>::value, shape, n_bytes, allocator);
  GemmCompute<T>(a, b, c, alpha, beta, transA, transB, tuning, y.As<T>());
  return y;
}

/// Computes Y = alpha * op(A) * op(B) + beta * C into a preallocated output tensor.
/// Validates that @p output has the correct dtype and shape before writing.
template <typename T>
void GemmInPlace(const Tensor &a, const Tensor &b, const Tensor *c, float alpha, float beta,
                 int64_t transA, int64_t transB, const tuning::GemmTuning &tuning, Tensor &output) {
  const Shape shape = GemmOutputShape(a.shape, b.shape, transA, transB);
  EXT_ENFORCE_INVALID(output.data_type == a.data_type, kGemmName,
                      " preallocated output must have the same dtype as input A.");
  EXT_ENFORCE_INVALID(output.shape == shape, kGemmName, " preallocated output shape is invalid.");
  ValidateGemmTensor(output);
  GemmCompute<T>(a, b, c, alpha, beta, transA, transB, tuning, output.As<T>());
}

constexpr const char *kSupportedGemmTypesMsg =
    " only supports FLOAT, DOUBLE, FLOAT16 and BFLOAT16 inputs.";

/// Builds the portable Gemm parameter set with the selected parallel task threshold.
KernelTuningParameters MakeGemmParameters(const KernelTuningKey &key,
                                          int64_t parallel_minimum_tasks) {
  return {key, {{tuning::kGemmParallelMinimumTasks, parallel_minimum_tasks}}};
}

/// Builds calibration cases with a fixed N == tile_n and growing M == tile_m *
/// task_count, so ``task_count`` (the ParallelFor task-grid size at the
/// portable tile defaults) is both the case's ``problem_size`` and the unit
/// tested by the ``parallel.minimum_tasks`` threshold.
std::vector<KernelCalibrationCase> MakeGemmCalibrationCases(int32_t element_type, int64_t tile_m,
                                                            int64_t tile_n, int64_t k) {
  std::vector<KernelCalibrationCase> cases;
  for (int64_t task_count = 1; task_count <= 4096; task_count *= 2) {
    const int64_t m = tile_m * task_count;
    KernelCalibrationCase gemm_case;
    gemm_case.name = "gemm_tiles";
    gemm_case.problem_size = static_cast<uint64_t>(task_count);
    gemm_case.output_element_type = element_type;
    gemm_case.output_shape = {m, tile_n};
    gemm_case.inputs = {{element_type, {m, k}, 5}, {element_type, {k, tile_n}, 6}};
    cases.push_back(std::move(gemm_case));
  }
  return cases;
}

KernelTuningParameters CalibrateGemm(const KernelTuningKey &key,
                                     const CpuExecutionDescriptor &execution,
                                     const CalibrationOptions &options,
                                     CalibrationReporter &reporter) {
  const tuning::GemmTuning defaults;
  const KernelContext context{DefaultOpset(13)};
  Gemm reference{context};
  Gemm candidate{context};
  KernelCalibrationBenchmark benchmark;
  benchmark.portable_parameters = MakeGemmParameters(key, defaults.parallel_minimum_tasks);
  benchmark.parameter_name = tuning::kGemmParallelMinimumTasks;
  benchmark.serial_parameter_value = std::numeric_limits<int64_t>::max();
  benchmark.cases =
      MakeGemmCalibrationCases(key.element_type, defaults.tile_m, defaults.tile_n, int64_t{128});
  benchmark.same_execution_path = [](const KernelCalibrationCase &gemm_case, int64_t reference,
                                     int64_t candidate) {
    // These cases use the portable tile defaults and a task grain of one.
    const int64_t tasks = static_cast<int64_t>(gemm_case.problem_size);
    const auto is_parallel = [tasks](int64_t threshold) { return tasks > 1 && tasks >= threshold; };
    return is_parallel(reference) == is_parallel(candidate);
  };
  benchmark.default_maximum_duration_ms = 1000;
  benchmark.reference.configure = [&](int64_t value) {
    reference.Configure(MakeGemmParameters(key, value));
  };
  benchmark.reference.run = [&](std::span<const Tensor> inputs, Tensor &output) {
    reference(inputs[0], inputs[1], nullptr, 1.0f, 0.0f, 0, 0, output);
  };
  benchmark.candidate.configure = [&](int64_t value) {
    candidate.Configure(MakeGemmParameters(key, value));
  };
  benchmark.candidate.run = [&](std::span<const Tensor> inputs, Tensor &output) {
    candidate(inputs[0], inputs[1], nullptr, 1.0f, 0.0f, 0, 0, output);
  };
  return CalibrateKernelBenchmark(key, execution, options, reporter, benchmark);
}

} // namespace

struct PreparedGemmB::State {
  explicit State(ValueStore::BoundSlot bound_slot) : slot(bound_slot) {}

  ValueStore::BoundSlot slot;
  int32_t source_data_type = DataType::UNDEFINED;
  Shape shape;
  int64_t trans_b = 0;
};

bool PreparedGemmB::IsReady() const { return state_ != nullptr; }

Gemm::Gemm(const KernelContext &ctx) : KernelBase(ctx) {}

void Gemm::RegisterTuningSchemas() {
  tuning::RegisterGemmTuningSchemas(kSupportedElementTypes, kTuningAbi);
  for (int32_t element_type : kSupportedElementTypes) {
    const KernelTuningKey key = tuning::MakePortableTuningKey("Gemm", element_type, kTuningAbi);
    core::runtime::RegisterKernelCalibrationFunction(key, CalibrateGemm);
  }
}

KernelTuningKey Gemm::TuningKey(int32_t element_type) const {
  return tuning::IsSupportedElementType(element_type, kSupportedElementTypes)
             ? tuning::MakePortableTuningKey("Gemm", element_type, kTuningAbi)
             : KernelTuningKey{};
}

void Gemm::Configure(const KernelTuningParameters &parameters) {
  tuning::ConfigureGemmTuning(parameters, tuning_, kTuningAbi);
}

PreparedGemmB Gemm::PrepareConstantB(const std::string &source, const Tensor &b, int64_t transB,
                                     ValueStore &store) const {
  ValidateConstantB(b, transB);

  uint64_t digest = 14695981039346656037ULL;
  for (const uint8_t byte : std::span<const uint8_t>(b.bytes(), b.size_bytes())) {
    digest = (digest ^ byte) * 1099511628211ULL;
  }
  std::ostringstream key;
  key << "Gemm:B:column-major-k-v1:value=" << source << ":type=" << b.data_type
      << ":shape=" << b.shape[0] << 'x' << b.shape[1] << ":transB=" << transB
      << ":digest=" << digest;
  const auto slot = store.Bind(key.str());

  if (!store.IsReady(slot)) {
    const Tensor promoted = IsHalfPrecision(b.data_type) ? PromoteToFloat32(b) : Tensor{};
    const Tensor &source = IsHalfPrecision(b.data_type) ? promoted : b;
    const int32_t packed_data_type = IsHalfPrecision(b.data_type) ? DataType::FLOAT : b.data_type;
    Tensor packed = store.AllocateTensor(packed_data_type, b.shape, source.size_bytes());
    const int64_t k = transB ? b.shape[1] : b.shape[0];
    const int64_t n = transB ? b.shape[0] : b.shape[1];
    const size_t element_size = source.element_size();
    for (int64_t j = 0; k != 0 && j < n; ++j) {
      for (int64_t l = 0; l < k; ++l) {
        const int64_t source_index = transB ? j * k + l : l * n + j;
        const int64_t target_index = j * k + l;
        std::memcpy(packed.mutable_bytes() + target_index * element_size,
                    source.bytes() + source_index * element_size, element_size);
      }
    }
    store.Publish(slot, RuntimeValue(std::move(packed)));
  }
  auto prepared = std::make_shared<PreparedGemmB::State>(store.BindForRead(slot));
  prepared->source_data_type = b.data_type;
  prepared->shape = b.shape;
  prepared->trans_b = transB;
  return PreparedGemmB(std::move(prepared));
}

bool Gemm::HasPreparations(const std::unordered_set<std::string> &immutable_inputs) const {
  return node_->input_size() >= 2 &&
         immutable_inputs.find(node_->input(1)) != immutable_inputs.end();
}

void Gemm::DeclarePreparations(const std::unordered_set<std::string> &immutable_inputs,
                               std::vector<KernelPreparation> &preparations) {
  if (!HasPreparations(immutable_inputs)) {
    return;
  }
  const std::string source = node_->input(1);
  const int64_t trans_b = GetAttributeIntOrDefault(*node_, "transB", 0);
  KernelPreparation preparation;
  preparation.info.source_inputs = {source};
  preparation.info.representation = "Gemm:B:column-major-k-v1";
  preparation.info.output_slots = {source + ":" + preparation.info.representation};
  preparation.estimate_memory = [source, trans_b](const RuntimeContext &rt) {
    const Tensor &b = rt.Get(source);
    const size_t source_bytes = ValidateConstantB(b, trans_b);
    const size_t packed_bytes = PackedByteSize(
        IsHalfPrecision(b.data_type) ? DataType::FLOAT : b.data_type, b.element_count());
    return KernelPreparationMemory{source_bytes, IsHalfPrecision(b.data_type) ? packed_bytes : 0,
                                   packed_bytes};
  };
  preparation.execute = [this, source, trans_b](RuntimeContext &rt) {
    prepared_b_ = PrepareConstantB(source, rt.Get(source), trans_b, rt.value_store());
  };
  preparations.push_back(std::move(preparation));
}

Tensor Gemm::operator()(const Tensor &a, const Tensor &b, const Tensor *c, float alpha, float beta,
                        int64_t transA, int64_t transB, RuntimeContext *rt) const {
  EXT_ENFORCE_INVALID(a.data_type == b.data_type, kGemmName,
                      " inputs A and B must share the same dtype.");
  ValidateGemmTensor(b);
  const Shape shape = ValidateGemmInputs(a, b.shape, c, transA, transB, ctx_.opset.version);
  const int64_t count = shape.product(0, shape.size(), kGemmName);
  switch (a.data_type) {
  case DataType::FLOAT: {
    if (rt == nullptr) {
      return GemmAlloc<float>(a, b, c, alpha, beta, transA, transB, tuning_);
    }

    Tensor output =
        rt->MakeOutputTensor(0, DataType::FLOAT, shape, PackedByteSize(DataType::FLOAT, count));
    GemmInPlace<float>(a, b, c, alpha, beta, transA, transB, tuning_, output);
    return output;
  }
  case DataType::DOUBLE: {
    if (rt == nullptr) {
      return GemmAlloc<double>(a, b, c, alpha, beta, transA, transB, tuning_);
    }
    Tensor output =
        rt->MakeOutputTensor(0, DataType::DOUBLE, shape, PackedByteSize(DataType::DOUBLE, count));
    GemmInPlace<double>(a, b, c, alpha, beta, transA, transB, tuning_, output);
    return output;
  }
  case DataType::FLOAT16:
  case DataType::BFLOAT16: {
    EXT_ENFORCE_INVALID(b.data_type == a.data_type, kGemmName,
                        " inputs A and B must share the same dtype.");
    const Tensor a_f = PromoteToFloat32(a, rt, tuning_.conversion_parallel_minimum_elements);
    const Tensor b_f = PromoteToFloat32(b, rt, tuning_.conversion_parallel_minimum_elements);
    Tensor c_f;
    const Tensor *c_ptr = nullptr;
    if (c != nullptr && beta != 0.0f) {
      EXT_ENFORCE_INVALID(c->data_type == a.data_type, kGemmName,
                          " input C must share dtype with A and B.");
      c_f = PromoteToFloat32(*c, rt, tuning_.conversion_parallel_minimum_elements);
      c_ptr = &c_f;
    }
    Tensor y =
        rt ? rt->MakeTemporaryTensor(DataType::FLOAT, shape, PackedByteSize(DataType::FLOAT, count))
           : MakeOutputTensor(DataType::FLOAT, shape, PackedByteSize(DataType::FLOAT, count),
                              nullptr);
    GemmInPlace<float>(a_f, b_f, c_ptr, alpha, beta, transA, transB, tuning_, y);
    return DemoteFromFloat32(y, a.data_type, rt, tuning_.conversion_parallel_minimum_elements);
  }
  default:
    EXT_THROW_INVALID(kGemmName, ": unsupported data type ", a.data_type, kSupportedGemmTypesMsg);
  }
}

Tensor Gemm::operator()(const Tensor &a, const PreparedGemmB &b, const Tensor *c, float alpha,
                        float beta, int64_t transA, RuntimeContext *rt) const {
  EXT_ENFORCE_INVALID(b.state_ != nullptr, kGemmName, " prepared B is empty.");
  EXT_ENFORCE_INVALID(a.data_type == b.state_->source_data_type, kGemmName,
                      " inputs A and prepared B must share the same dtype.");
  const RuntimeValue &prepared_value = b.state_->slot.Get();
  const Tensor &packed = prepared_value.tensor;
  const Shape shape =
      ValidateGemmInputs(a, b.state_->shape, c, transA, b.state_->trans_b, ctx_.opset.version);
  const int64_t count = shape.product(0, shape.size(), kGemmName);

  switch (a.data_type) {
  case DataType::FLOAT: {
    Tensor output =
        rt ? rt->MakeOutputTensor(0, DataType::FLOAT, shape, PackedByteSize(DataType::FLOAT, count))
           : MakeOutputTensor(DataType::FLOAT, shape, PackedByteSize(DataType::FLOAT, count),
                              nullptr);
    GemmCompute<float>(a, packed, c, alpha, beta, transA, b.state_->trans_b, tuning_,
                       output.As<float>(), packed.As<float>());
    return output;
  }
  case DataType::DOUBLE: {
    Tensor output = rt ? rt->MakeOutputTensor(0, DataType::DOUBLE, shape,
                                              PackedByteSize(DataType::DOUBLE, count))
                       : MakeOutputTensor(DataType::DOUBLE, shape,
                                          PackedByteSize(DataType::DOUBLE, count), nullptr);
    GemmCompute<double>(a, packed, c, alpha, beta, transA, b.state_->trans_b, tuning_,
                        output.As<double>(), packed.As<double>());
    return output;
  }
  case DataType::FLOAT16:
  case DataType::BFLOAT16: {
    const Tensor a_f = PromoteToFloat32(a, rt, tuning_.conversion_parallel_minimum_elements);
    Tensor c_f;
    const Tensor *c_ptr = nullptr;
    if (c != nullptr && beta != 0.0f) {
      EXT_ENFORCE_INVALID(c->data_type == a.data_type, kGemmName,
                          " input C must share dtype with A and prepared B.");
      c_f = PromoteToFloat32(*c, rt, tuning_.conversion_parallel_minimum_elements);
      c_ptr = &c_f;
    }
    Tensor y =
        rt ? rt->MakeTemporaryTensor(DataType::FLOAT, shape, PackedByteSize(DataType::FLOAT, count))
           : MakeOutputTensor(DataType::FLOAT, shape, PackedByteSize(DataType::FLOAT, count),
                              nullptr);
    GemmCompute<float>(a_f, packed, c_ptr, alpha, beta, transA, b.state_->trans_b, tuning_,
                       y.As<float>(), packed.As<float>());
    return DemoteFromFloat32(y, a.data_type, rt, tuning_.conversion_parallel_minimum_elements);
  }
  default:
    EXT_THROW_INVALID(kGemmName,
                      ": prepared B requires FLOAT, DOUBLE, FLOAT16 or BFLOAT16 input A.");
  }
}

void Gemm::operator()(const Tensor &a, const Tensor &b, const Tensor *c, float alpha, float beta,
                      int64_t transA, int64_t transB, Tensor &output) const {
  EXT_ENFORCE_INVALID(a.data_type == b.data_type, kGemmName,
                      " inputs A and B must share the same dtype.");
  ValidateGemmTensor(b);
  ValidateGemmInputs(a, b.shape, c, transA, transB, ctx_.opset.version);
  ValidateGemmTensor(output);
  switch (a.data_type) {
  case DataType::FLOAT:
    return GemmInPlace<float>(a, b, c, alpha, beta, transA, transB, tuning_, output);
  case DataType::DOUBLE:
    return GemmInPlace<double>(a, b, c, alpha, beta, transA, transB, tuning_, output);
  case DataType::FLOAT16:
  case DataType::BFLOAT16: {
    EXT_ENFORCE_INVALID(output.data_type == a.data_type, kGemmName,
                        " preallocated output must have the same dtype as input A.");
    Tensor y = (*this)(a, b, c, alpha, beta, transA, transB);
    EXT_ENFORCE_INVALID(output.shape == y.shape, kGemmName,
                        " preallocated output has an invalid shape.");
    EXT_ENFORCE_INVALID(output.size_bytes() == y.size_bytes(), kGemmName,
                        " preallocated output buffer size does not match its shape.");
    std::memcpy(output.mutable_bytes(), y.bytes(), y.size_bytes());
    return;
  }
  default:
    EXT_THROW_INVALID(kGemmName, ": unsupported data type ", a.data_type, kSupportedGemmTypesMsg);
  }
}

void Gemm::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  EXT_ENFORCE_INVALID(!(node.input_size() < 2 || node.input_size() > 3), "RunNode: op '",
                      node.op_type(), "' expects between 2 and 3 input(s), got ", node.input_size(),
                      ".");
  RequireOutputCount(node, 1);
  const Tensor &a = GetInput(node, 0, rt);
  const Tensor &b = GetInput(node, 1, rt);
  const Tensor *c = GetOptionalInput(node, 2, rt);
  const float alpha = GetAttributeFloatOrDefault(node, "alpha", 1.0f);
  const float beta = GetAttributeFloatOrDefault(node, "beta", 1.0f);
  const int64_t transA = GetAttributeIntOrDefault(node, "transA", 0);
  const int64_t transB = GetAttributeIntOrDefault(node, "transB", 0);
  if (ctx_.opset.version > 0 && ctx_.opset.version < 7 && c != nullptr &&
      GetAttributeIntOrDefault(node, "broadcast", 0) == 0) {
    EXT_ENFORCE_INVALID(c->shape == GemmOutputShape(a.shape, b.shape, transA, transB), kGemmName,
                        " input C must match the output shape when broadcast is disabled.");
  }
  if (prepared_b_.has_value() && prepared_b_->IsReady()) {
    SetOutput(node, 0, (*this)(a, *prepared_b_, c, alpha, beta, transA, &rt), rt);
  } else {
    SetOutput(node, 0, (*this)(a, b, c, alpha, beta, transA, transB, &rt), rt);
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
