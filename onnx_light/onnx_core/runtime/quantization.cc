// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/quantization.h"
#include "onnx_core/runtime/gguf.h"
#include "onnx_core/runtime/kernels/cast_float8.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <span>
#include <unordered_set>
#include <variant>

namespace ONNX_LIGHT_NAMESPACE::core::runtime {
namespace {

constexpr const char *kPrefix = "onnx_light.quantization.v1/";
constexpr const char *kFloatPrefix = "onnx_light.quantization.v2/";

int32_t ReconstructionType(std::string_view name) {
  EXT_ENFORCE_INVALID(name.starts_with(kPrefix) || name.starts_with(kFloatPrefix),
                      "Unsupported encoded quantization layout.");
  return name.starts_with(kFloatPrefix) ? TensorProto::FLOAT : TensorProto::DOUBLE;
}

std::string_view ProfileName(std::string_view name) {
  ReconstructionType(name);
  return name.substr(std::strlen(kPrefix));
}

void ValidatePrecision(const QuantizationPlan &plan) {
  EXT_ENFORCE_INVALID(plan.reconstruction_dtype == TensorProto::FLOAT ||
                          plan.reconstruction_dtype == TensorProto::DOUBLE,
                      "Reconstruction dtype must be FLOAT or DOUBLE.");
}

// Forces separate rounding even when the compiler permits multiply-add contraction.
float RoundFloat(float value) {
  volatile float rounded = value;
  EXT_ENFORCE_INVALID(std::isfinite(rounded), "FLOAT reconstruction overflow or nonfinite value.");
  return rounded;
}

template <typename T> T ReconstructionOperand(double value) {
  if constexpr (std::is_same_v<T, float>)
    return RoundFloat(static_cast<float>(value));
  else
    return value;
}

constexpr std::array<std::string_view, QuantizationFormats().size()> kFormatNames = {
    "int8",
    "int8_per_channel",
    "int4",
    "gptq",
    "awq",
    "eetq",
    "matmulnbits",
    "hqq",
    "exl2",
    "exl3",
    "nf4",
    "binary",
    "ternary",
    "bitnet",
    "paretoq",
    "tequila",
    "stq1_0",
    "aqlm",
    "quip_sharp",
    "spqr",
    "squeezellm",
    "log",
    "fp6_llm",
    "fp8_e4m3",
    "mxfp4",
    "mxfp6",
    "nvfp4",
    "quarot",
    "smoothquant",
    "tiled_float",
    "column_major",
    "ort_matmulnbits_int2",
    "ort_matmulnbits_int4",
    "ort_matmulnbits_int8",
    "mxfp8",
    "mxfp6_e2m3",
    "Q4_0",
    "Q8_0",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "Q2_K",
    "Q3_K",
    "IQ4_NL",
    "IQ1_S",
    "TQ1_0",
    "TQ2_0"};
static_assert(static_cast<size_t>(QuantizationFormat::kTq20) + 1 == kFormatNames.size());

constexpr uint32_t OrtBits(QuantizationFormat format) {
  switch (format) {
  case QuantizationFormat::kOrtMatmulnbitsInt2:
    return 2;
  case QuantizationFormat::kOrtMatmulnbitsInt4:
    return 4;
  case QuantizationFormat::kOrtMatmulnbitsInt8:
    return 8;
  default:
    return 0;
  }
}

void ValidateOrtDimensions(uint64_t k, uint64_t n, uint64_t block_size) {
  EXT_ENFORCE_INVALID(k > 0 && n > 0 && k <= std::numeric_limits<int64_t>::max() &&
                          n <= std::numeric_limits<int64_t>::max(),
                      "ORT MatMulNBits requires positive K and N dimensions.");
  EXT_ENFORCE_INVALID(block_size >= 16 && block_size <= std::numeric_limits<uint32_t>::max() &&
                          (block_size & (block_size - 1)) == 0,
                      "ORT MatMulNBits block_size must be a power of two in [16, UINT32_MAX].");
}

constexpr double kNf4[] = {-1,
                           -0.6961928009986877,
                           -0.5250730514526367,
                           -0.39491748809814453,
                           -0.28444138169288635,
                           -0.18477343022823334,
                           -0.09105003625154495,
                           0,
                           0.07958029955625534,
                           0.16093020141124725,
                           0.24611230194568634,
                           0.33791524171829224,
                           0.44070982933044434,
                           0.5626170039176941,
                           0.7229568362236023,
                           1};
constexpr double kBinary[] = {-1, 1};
constexpr double kTernary[] = {-1, 0, 1};
constexpr double kLog[] = {0, 0.125, -0.125, 0.25, -0.25, 0.5, -0.5, 1, -1, 2, -2, 4, -4, 8, -8};

constexpr size_t Product(uint64_t a, uint64_t b) {
  EXT_ENFORCE_INVALID(b == 0 || a <= std::numeric_limits<size_t>::max() / b,
                      "Quantization size overflow.");
  return static_cast<size_t>(a * b);
}

constexpr size_t CeilDiv(size_t n, size_t d) { return n / d + (n % d != 0); }

constexpr bool Floating(int32_t type) {
  return type == TensorProto::FLOAT || type == TensorProto::DOUBLE ||
         type == TensorProto::FLOAT16 || type == TensorProto::BFLOAT16;
}

constexpr size_t FloatBytes(int32_t type) {
  EXT_ENFORCE_INVALID(Floating(type), "Quantization requires FLOAT, DOUBLE, FLOAT16 or BFLOAT16.");
  return type == TensorProto::DOUBLE ? 8 : type == TensorProto::FLOAT ? 4 : 2;
}

template <typename T> T Load(const uint8_t *data) {
  T value;
  std::memcpy(&value, data, sizeof(T));
  return value;
}

double ReadFloat(const Tensor &tensor, size_t index) {
  const auto *p = tensor.bytes() + index * FloatBytes(tensor.data_type);
  switch (tensor.data_type) {
  case TensorProto::DOUBLE:
    return Load<double>(p);
  case TensorProto::FLOAT:
    return Load<float>(p);
  case TensorProto::FLOAT16:
    return Float16BitsToFloat(Load<uint16_t>(p));
  default:
    return Bfloat16BitsToFloat(Load<uint16_t>(p));
  }
}

void WriteFloat(uint8_t *p, int32_t type, double value) {
  EXT_ENFORCE_INVALID(std::isfinite(value), "Dequantization produced a nonfinite value.");
  if (type == TensorProto::DOUBLE) {
    std::memcpy(p, &value, sizeof(value));
  } else if (type == TensorProto::FLOAT) {
    const float f = static_cast<float>(value);
    EXT_ENFORCE_INVALID(std::isfinite(f), "Dequantization output dtype overflow.");
    std::memcpy(p, &f, sizeof(f));
  } else {
    const uint16_t bits = type == TensorProto::FLOAT16
                              ? FloatToFloat16Bits(static_cast<float>(value))
                              : FloatToBfloat16Bits(static_cast<float>(value));
    EXT_ENFORCE_INVALID(std::isfinite(type == TensorProto::FLOAT16 ? Float16BitsToFloat(bits)
                                                                   : Bfloat16BitsToFloat(bits)),
                        "Dequantization output dtype overflow.");
    std::memcpy(p, &bits, sizeof(bits));
  }
}

struct ByteWriter {
  std::span<uint8_t> data;
  size_t position = 0;

  explicit ByteWriter(std::span<uint8_t> target) : data(target) {}

  ByteWriter(utils::ByteSpan &target, size_t size) {
    target.resize(size);
    data = {target.data(), target.size()};
  }

  void Put(uint64_t value, size_t width) {
    EXT_ENFORCE_INVALID(position <= data.size() && width <= data.size() - position,
                        "Quantization payload size exceeded.");
    for (size_t i = 0; i < width; ++i)
      data[position++] = static_cast<uint8_t>((value >> (8 * i)) & 255);
  }
  void PutDouble(double value) { Put(std::bit_cast<uint64_t>(value), 8); }
  void Finish() const {
    EXT_ENFORCE_INVALID(position == data.size(), "Quantization payload size mismatch.");
  }
};

struct ByteReader {
  std::span<const uint8_t> data;
  size_t position = 0;

  uint64_t Get(size_t width) {
    EXT_ENFORCE_INVALID(position <= data.size() && width <= data.size() - position,
                        "Truncated quantization payload.");
    uint64_t value = 0;
    for (size_t i = 0; i < width; ++i)
      value |= uint64_t(static_cast<uint8_t>(data[position++])) << (8 * i);
    return value;
  }
  double GetDouble() { return std::bit_cast<double>(Get(8)); }
};

constexpr size_t CodeCount(const QuantizationBlockLayout &block) {
  return block.method == QuantizationMethod::kCodebook
             ? Product(CeilDiv(block.count, block.vector_size), block.books)
             : block.count;
}

constexpr size_t CodeBytes(const QuantizationBlockLayout &block) {
  if (block.method == QuantizationMethod::kCast)
    return Product(block.count, FloatBytes(block.cast_type));
  if (block.base3)
    return CeilDiv(CodeCount(block), 5);
  return CeilDiv(Product(CodeCount(block), block.bits), 8);
}

constexpr size_t TableSize(const QuantizationBlockLayout &block) {
  return block.method == QuantizationMethod::kCodebook
             ? Product(Product(block.books, block.entries), block.vector_size)
             : 0;
}

constexpr size_t PayloadBytes(const QuantizationPlan &plan) {
  size_t size = 1;
  const auto add = [&size](size_t bytes) {
    EXT_ENFORCE_INVALID(bytes <= std::numeric_limits<size_t>::max() - size,
                        "Quantization size overflow.");
    size += bytes;
  };
  for (size_t count : {plan.permutation.size(), plan.forward.size(), plan.inverse.size(),
                       plan.outliers.size(), plan.outliers.size()})
    add(Product(count, sizeof(double)));
  for (const auto &run : plan.runs) {
    add(Product(run.blocks.size(), 3 * sizeof(double)));
    add(Product(run.blocks.size(), Product(TableSize(run.layout), sizeof(double))));
    add(Product(run.blocks.size(), CodeBytes(run.layout)));
  }
  return size;
}

void ValidateBlock(const QuantizationBlockLayout &layout,
                   const QuantizationBlockParameters &block) {
  EXT_ENFORCE_INVALID(layout.count <= std::numeric_limits<uint32_t>::max(),
                      "A quantization block may contain at most UINT32_MAX elements.");
  EXT_ENFORCE_INVALID(layout.method == QuantizationMethod::kAffine ||
                          layout.method == QuantizationMethod::kCodebook ||
                          layout.method == QuantizationMethod::kCast,
                      "Unknown quantization method.");
  EXT_ENFORCE_INVALID(Floating(layout.cast_type),
                      "Quantization cast_type must be FLOAT, DOUBLE, FLOAT16 or BFLOAT16.");
  EXT_ENFORCE_INVALID(std::isfinite(block.scale) && block.scale > 0,
                      "Quantization scale must be finite and positive.");
  EXT_ENFORCE_INVALID(std::isfinite(block.zero_point), "Nonfinite quantization zero point.");
  EXT_ENFORCE_INVALID(std::isfinite(block.offset), "Nonfinite quantization offset.");
  EXT_ENFORCE_INVALID(layout.method == QuantizationMethod::kAffine || block.offset == 0,
                      "Only affine quantization accepts an offset.");
  EXT_ENFORCE_INVALID(layout.bits >= 1 && layout.bits <= 16,
                      "Quantization index width must be between 1 and 16.");
  if (layout.method == QuantizationMethod::kCodebook) {
    EXT_ENFORCE_INVALID(layout.books > 0 && layout.entries > 0 && layout.vector_size > 0 &&
                            layout.entries <= (uint64_t{1} << layout.bits),
                        "Invalid codebook dimensions or index width.");
    EXT_ENFORCE_INVALID(block.codebook.size() == TableSize(layout),
                        "Supplied codebook must have books * entries * vector_size values.");
    for (double v : block.codebook)
      EXT_ENFORCE_INVALID(std::isfinite(v), "Codebooks must contain finite values.");
    EXT_ENFORCE_INVALID(block.zero_point == 0, "Codebook zero_point must be zero.");
  } else {
    EXT_ENFORCE_INVALID(block.codebook.empty(), "Only codebook quantization accepts a table.");
  }
  if (layout.method == QuantizationMethod::kAffine) {
    const double lo = layout.signed_codes ? -double(uint64_t{1} << (layout.bits - 1)) : 0;
    const double hi = lo + double(uint64_t{1} << layout.bits) - 1;
    EXT_ENFORCE_INVALID(std::trunc(block.zero_point) == block.zero_point &&
                            block.zero_point >= lo && block.zero_point <= hi,
                        "Affine zero point must be an integer in the code range.");
  }
  EXT_ENFORCE_INVALID(!layout.base3 ||
                          (layout.method == QuantizationMethod::kCodebook && layout.entries == 3 &&
                           layout.books == 1 && layout.vector_size == 1),
                      "Base-3 packing requires a single three-entry scalar codebook.");
  if (layout.method == QuantizationMethod::kCast) {
    EXT_ENFORCE_INVALID(block.zero_point == 0, "Cast zero_point must be zero.");
  }
  CodeBytes(layout);
}

void ValidatePlan(const QuantizationPlan &plan, size_t count) {
  ValidatePrecision(plan);
  QuantizationFormatName(plan.format);
  EXT_ENFORCE_INVALID(!IsGgufQuantizationFormat(plan.format),
                      "GGML formats require native block storage, not a portable block plan.");
  EXT_ENFORCE_INVALID(plan.format != QuantizationFormat::kMxfp8,
                      "MXFP8 requires its dedicated versioned weight schema.");
  EXT_ENFORCE_INVALID(plan.format != QuantizationFormat::kMxfp6E2m3,
                      "MXFP6 E2M3 requires its dedicated versioned weight schema.");
  EXT_ENFORCE_INVALID(plan.matrix_shape.empty(),
                      "Only ORT MatMulNBits profiles accept a matrix_shape.");
  size_t consumed = 0;
  for (const auto &run : plan.runs) {
    EXT_ENFORCE_INVALID(!run.blocks.empty() && run.layout.count > 0,
                        "Quantization runs must contain nonempty blocks.");
    EXT_ENFORCE_INVALID(run.layout.count <= (count - consumed) / run.blocks.size(),
                        "Quantization blocks exceed tensor size.");
    for (const auto &block : run.blocks)
      ValidateBlock(run.layout, block);
    consumed += Product(run.layout.count, run.blocks.size());
  }
  EXT_ENFORCE_INVALID(consumed == count, "Quantization blocks must cover the tensor exactly.");
  EXT_ENFORCE_INVALID(plan.permutation.empty() || plan.permutation.size() == count,
                      "Quantization permutation must cover the tensor.");
  std::unordered_set<int64_t> seen;
  for (int64_t index : plan.permutation)
    EXT_ENFORCE_INVALID(index >= 0 && uint64_t(index) < count && seen.insert(index).second,
                        "Invalid or duplicate permutation index.");
  seen.clear();
  for (int64_t index : plan.outliers)
    EXT_ENFORCE_INVALID(index >= 0 && uint64_t(index) < count && seen.insert(index).second,
                        "Invalid or duplicate outlier index.");
  const size_t n = plan.transform_size;
  EXT_ENFORCE_INVALID(plan.forward.size() == Product(n, n) &&
                          plan.inverse.size() == Product(n, n) && (n == 0 || count % n == 0),
                      "Transform matrices must be square and divide the tensor size.");
  for (double v : plan.forward)
    EXT_ENFORCE_INVALID(std::isfinite(v), "Nonfinite forward transform.");
  for (double v : plan.inverse)
    EXT_ENFORCE_INVALID(std::isfinite(v), "Nonfinite inverse transform.");
  for (size_t i = 0; i < n; ++i)
    for (size_t j = 0; j < n; ++j) {
      long double sum = 0;
      for (size_t k = 0; k < n; ++k)
        sum += static_cast<long double>(plan.forward[i * n + k]) * plan.inverse[k * n + j];
      EXT_ENFORCE_INVALID(std::abs(sum - (i == j ? 1.L : 0.L)) <= 1e-6L,
                          "Quantization transforms must be inverse matrices.");
    }
  if (plan.format == QuantizationFormat::kQuarot || plan.format == QuantizationFormat::kQuipSharp ||
      plan.format == QuantizationFormat::kSmoothquant)
    EXT_ENFORCE_INVALID(n != 0, "This profile requires explicit forward/inverse transforms.");
}

void Transform(std::vector<double> &values, const std::vector<double> &matrix, size_t n) {
  if (n == 0)
    return;
  std::vector<double> row(n);
  for (size_t offset = 0; offset < values.size(); offset += n) {
    for (size_t j = 0; j < n; ++j) {
      long double sum = 0;
      for (size_t k = 0; k < n; ++k)
        sum += static_cast<long double>(values[offset + k]) * matrix[k * n + j];
      row[j] = static_cast<double>(sum);
      EXT_ENFORCE_INVALID(std::isfinite(row[j]), "Quantization transform overflow.");
    }
    std::copy(row.begin(), row.end(), values.begin() + offset);
  }
}

void Transform(std::vector<float> &values, const std::vector<double> &matrix, size_t n) {
  if (n == 0)
    return;
  std::vector<float> row(n);
  for (size_t offset = 0; offset < values.size(); offset += n) {
    for (size_t j = 0; j < n; ++j) {
      float sum = 0;
      for (size_t k = 0; k < n; ++k)
        sum = RoundFloat(
            sum + RoundFloat(values[offset + k] * ReconstructionOperand<float>(matrix[k * n + j])));
      row[j] = sum;
    }
    std::copy(row.begin(), row.end(), values.begin() + offset);
  }
}

using Field = StructTypeProto::Structure::Field;

Field *AddField(StructTypeProto &type, const std::string &name) {
  auto *field = type.mutable_structure()->add_field();
  field->set_name(name);
  return field;
}

void Array(StructTypeProto &type, const std::string &name, int32_t dtype,
           const std::vector<int64_t> &shape) {
  auto *tensor = AddField(type, name)->mutable_type()->mutable_tensor_type();
  tensor->set_elem_type(dtype);
  tensor->mutable_shape();
  for (int64_t dim : shape)
    tensor->mutable_shape()->add_dim()->set_dim_value(dim);
}

constexpr std::array<int64_t, 9> BlockHeader(const QuantizationBlockLayout &block) {
  return {int64_t(block.count),        int64_t(block.method), int64_t(block.bits),
          int64_t(block.signed_codes), int64_t(block.books),  int64_t(block.entries),
          int64_t(block.vector_size),  int64_t(block.base3),  int64_t(block.cast_type)};
}

static_assert(Product(7, 4) == 28 && CeilDiv(7, 4) == 2);
static_assert(Floating(TensorProto::FLOAT16) && !Floating(TensorProto::INT8));
static_assert(FloatBytes(TensorProto::DOUBLE) == 8 && FloatBytes(TensorProto::FLOAT) == 4 &&
              FloatBytes(TensorProto::BFLOAT16) == 2);
static_assert([] {
  QuantizationBlockLayout block;
  block.count = 7;
  if (CodeCount(block) != 7 || CodeBytes(block) != 4 || TableSize(block) != 0 ||
      BlockHeader(block)[0] != 7)
    return false;
  block.method = QuantizationMethod::kCodebook;
  block.entries = 3;
  block.base3 = true;
  if (CodeBytes(block) != 2 || TableSize(block) != 3)
    return false;
  block.base3 = false;
  block.books = 2;
  block.vector_size = 4;
  if (CodeCount(block) != 4 || TableSize(block) != 24)
    return false;
  block.method = QuantizationMethod::kCast;
  return CodeBytes(block) == 14;
}());

StructTypeProto Schema(const QuantizationPlan &plan) {
  ValidatePrecision(plan);
  StructTypeProto root;
  root.set_name(
      std::string(plan.reconstruction_dtype == TensorProto::FLOAT ? kFloatPrefix : kPrefix) +
      std::string(QuantizationFormatName(plan.format)));
  Array(root, "reserved", TensorProto::UINT8, {1});
  Array(root, "permutation", TensorProto::INT64, {int64_t(plan.permutation.size())});
  Array(root, "forward", TensorProto::DOUBLE, {plan.transform_size, plan.transform_size});
  Array(root, "inverse", TensorProto::DOUBLE, {plan.transform_size, plan.transform_size});
  Array(root, "outlier_indices", TensorProto::INT64, {int64_t(plan.outliers.size())});
  Array(root, "outlier_values", TensorProto::DOUBLE, {int64_t(plan.outliers.size())});
  auto *blocks = AddField(root, "blocks")->mutable_type()->mutable_struct_type();
  auto *block_count = AddField(*blocks, "count")->mutable_constant();
  block_count->set_data_type(TensorProto::INT64);
  size_t total_blocks = 0;
  for (const auto &run : plan.runs) {
    EXT_ENFORCE_INVALID(run.blocks.size() <=
                            static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) -
                                total_blocks,
                        "Quantization block count overflow.");
    total_blocks += run.blocks.size();
  }
  block_count->add_int64_data(static_cast<int64_t>(total_blocks));
  size_t first_block = 0;
  for (size_t i = 0; i < plan.runs.size();) {
    const auto &block = plan.runs[i].layout;
    size_t dimension = plan.runs[i].blocks.size();
    size_t end = i + 1;
    while (end < plan.runs.size() && BlockHeader(plan.runs[end].layout) == BlockHeader(block)) {
      dimension += plan.runs[end].blocks.size();
      ++end;
    }
    auto *run = AddField(*blocks, "run_" + std::to_string(first_block))
                    ->mutable_type()
                    ->mutable_struct_type()
                    ->mutable_array();
    run->set_dimension(dimension);
    auto *item = run->mutable_element_type()->mutable_struct_type();
    auto *parameters = AddField(*item, "parameters")->mutable_constant();
    parameters->set_data_type(TensorProto::INT64);
    parameters->add_dims(9);
    for (int64_t p : BlockHeader(block))
      parameters->add_int64_data(p);
    Array(*item, "scale", TensorProto::DOUBLE, {});
    Array(*item, "zero_point", TensorProto::DOUBLE, {});
    Array(*item, "offset", TensorProto::DOUBLE, {});
    Array(*item, "codebook", TensorProto::DOUBLE, {int64_t(TableSize(block))});
    Array(*item, "codes", TensorProto::UINT8, {int64_t(CodeBytes(block))});
    first_block += dimension;
    i = end;
  }
  return root;
}

double NearestEven(double value) {
  const double low = std::floor(value);
  const double fraction = value - low;
  return fraction < 0.5 || (fraction == 0.5 && std::fmod(low, 2) == 0) ? low : low + 1;
}

void Pack(ByteWriter &payload, const std::vector<uint32_t> &codes, uint32_t bits, bool base3) {
  if (base3) {
    for (size_t i = 0; i < codes.size(); i += 5) {
      uint32_t value = 0, multiplier = 1;
      for (size_t j = i; j < std::min(i + 5, codes.size()); ++j, multiplier *= 3)
        value += multiplier * codes[j];
      payload.Put(value, 1);
    }
    return;
  }
  uint64_t buffer = 0;
  uint32_t available = 0;
  for (uint32_t code : codes) {
    buffer |= uint64_t(code) << available;
    available += bits;
    while (available >= 8) {
      payload.Put(buffer & 255, 1);
      buffer >>= 8;
      available -= 8;
    }
  }
  if (available)
    payload.Put(buffer, 1);
}

std::vector<uint32_t> Unpack(ByteReader &payload, size_t count, uint32_t bits, bool base3) {
  std::vector<uint32_t> codes(count);
  if (base3) {
    for (size_t i = 0; i < count; i += 5) {
      uint32_t value = static_cast<uint32_t>(payload.Get(1));
      EXT_ENFORCE_INVALID(value < 243, "Invalid base-3 byte.");
      for (size_t j = i; j < std::min(i + 5, count); ++j) {
        codes[j] = value % 3;
        value /= 3;
      }
      EXT_ENFORCE_INVALID(value == 0, "Nonzero base-3 padding.");
    }
    return codes;
  }
  uint64_t buffer = 0;
  uint32_t available = 0;
  for (auto &code : codes) {
    while (available < bits) {
      buffer |= payload.Get(1) << available;
      available += 8;
    }
    code = static_cast<uint32_t>(buffer & ((uint64_t{1} << bits) - 1));
    buffer >>= bits;
    available -= bits;
  }
  EXT_ENFORCE_INVALID(buffer == 0, "Nonzero quantization code padding.");
  return codes;
}

void WriteBlockParameters(ByteWriter &payload, const QuantizationBlockParameters &block) {
  payload.PutDouble(block.scale);
  payload.PutDouble(block.zero_point);
  payload.PutDouble(block.offset);
  for (double value : block.codebook)
    payload.PutDouble(value);
}

void EncodeBlock(ByteWriter &payload, const QuantizationBlockLayout &layout,
                 const QuantizationBlockParameters &block, const std::vector<double> &values,
                 size_t offset) {
  WriteBlockParameters(payload, block);
  if (layout.method == QuantizationMethod::kCast) {
    for (size_t i = 0; i < layout.count; ++i) {
      const double value = values[offset + i] / block.scale;
      EXT_ENFORCE_INVALID(std::isfinite(value), "Quantization scaling overflow.");
      if (layout.cast_type == TensorProto::DOUBLE)
        payload.PutDouble(value);
      else {
        const float converted = static_cast<float>(value);
        EXT_ENFORCE_INVALID(std::isfinite(converted), "Quantization cast overflow.");
        if (layout.cast_type == TensorProto::FLOAT) {
          payload.Put(std::bit_cast<uint32_t>(converted), 4);
        } else {
          const auto bits = layout.cast_type == TensorProto::FLOAT16
                                ? FloatToFloat16Bits(converted)
                                : FloatToBfloat16Bits(converted);
          EXT_ENFORCE_INVALID(std::isfinite(layout.cast_type == TensorProto::FLOAT16
                                                ? Float16BitsToFloat(bits)
                                                : Bfloat16BitsToFloat(bits)),
                              "Quantization cast overflow.");
          payload.Put(bits, 2);
        }
      }
    }
    return;
  }
  std::vector<uint32_t> codes;
  codes.reserve(CodeCount(layout));
  if (layout.method == QuantizationMethod::kAffine) {
    const int64_t lo = layout.signed_codes ? -(int64_t{1} << (layout.bits - 1)) : 0;
    const int64_t hi = lo + (int64_t{1} << layout.bits) - 1;
    for (size_t i = 0; i < layout.count; ++i) {
      const long double normalized =
          (static_cast<long double>(values[offset + i]) - block.offset) / block.scale +
          block.zero_point;
      const double value = static_cast<double>(
          std::clamp(normalized, static_cast<long double>(lo), static_cast<long double>(hi)));
      const int64_t code = static_cast<int64_t>(NearestEven(value));
      codes.push_back(static_cast<uint32_t>(code) & ((uint32_t{1} << layout.bits) - 1));
    }
  } else {
    std::vector<double> residual(layout.vector_size);
    for (size_t i = 0; i < layout.count; i += layout.vector_size) {
      const size_t width = std::min<size_t>(layout.vector_size, layout.count - i);
      for (size_t j = 0; j < width; ++j) {
        residual[j] = values[offset + i + j] / block.scale;
        EXT_ENFORCE_INVALID(std::isfinite(residual[j]), "Quantization scaling overflow.");
      }
      for (size_t book = 0; book < layout.books; ++book) {
        uint32_t best = 0;
        long double best_error = std::numeric_limits<long double>::infinity();
        const size_t base = book * layout.entries * layout.vector_size;
        for (uint32_t entry = 0; entry < layout.entries; ++entry) {
          const size_t entry_offset = Product(entry, layout.vector_size);
          long double error = 0;
          for (size_t j = 0; j < width; ++j) {
            const long double diff =
                static_cast<long double>(residual[j]) - block.codebook[base + entry_offset + j];
            error += diff * diff;
          }
          if (error < best_error) {
            best_error = error;
            best = entry;
          }
        }
        EXT_ENFORCE_INVALID(std::isfinite(best_error), "Codebook distance overflow.");
        codes.push_back(best);
        const size_t best_offset = Product(best, layout.vector_size);
        for (size_t j = 0; j < width; ++j) {
          residual[j] -= block.codebook[base + best_offset + j];
          EXT_ENFORCE_INVALID(std::isfinite(residual[j]), "Codebook residual overflow.");
        }
      }
    }
  }
  Pack(payload, codes, layout.bits, layout.base3);
}

template <typename T>
void DecodeBlock(ByteReader &payload, const QuantizationBlockLayout &layout,
                 const QuantizationBlockParameters &block, std::vector<T> &values) {
  const T scale = ReconstructionOperand<T>(block.scale);
  if (layout.method == QuantizationMethod::kCast) {
    for (size_t i = 0; i < layout.count; ++i) {
      double value;
      if (layout.cast_type == TensorProto::DOUBLE)
        value = payload.GetDouble();
      else if (layout.cast_type == TensorProto::FLOAT)
        value = std::bit_cast<float>(static_cast<uint32_t>(payload.Get(4)));
      else {
        const auto code = static_cast<uint16_t>(payload.Get(2));
        value = layout.cast_type == TensorProto::FLOAT16 ? Float16BitsToFloat(code)
                                                         : Bfloat16BitsToFloat(code);
      }
      if constexpr (std::is_same_v<T, float>)
        values.push_back(RoundFloat(ReconstructionOperand<T>(value) * scale));
      else
        values.push_back(value * scale);
    }
    return;
  }
  const auto codes = Unpack(payload, CodeCount(layout), layout.bits, layout.base3);
  if (layout.method == QuantizationMethod::kAffine) {
    for (uint32_t code : codes) {
      int64_t signed_code = code;
      if (layout.signed_codes && (code & (uint32_t{1} << (layout.bits - 1))))
        signed_code -= int64_t{1} << layout.bits;
      if constexpr (std::is_same_v<T, float>) {
        const float centered = RoundFloat(static_cast<float>(signed_code) -
                                          ReconstructionOperand<T>(block.zero_point));
        values.push_back(
            RoundFloat(RoundFloat(centered * scale) + ReconstructionOperand<T>(block.offset)));
      } else {
        values.push_back((signed_code - block.zero_point) * scale + block.offset);
      }
    }
  } else {
    for (size_t i = 0, group = 0; i < layout.count; i += layout.vector_size, ++group) {
      for (size_t j = 0; j < std::min<size_t>(layout.vector_size, layout.count - i); ++j) {
        T sum = 0;
        for (size_t book = 0; book < layout.books; ++book) {
          const uint32_t entry = codes[group * layout.books + book];
          EXT_ENFORCE_INVALID(entry < layout.entries, "Quantization codebook index out of range.");
          const T operand = ReconstructionOperand<T>(
              block.codebook[(book * layout.entries + entry) * layout.vector_size + j]);
          if constexpr (std::is_same_v<T, float>)
            sum = RoundFloat(sum + operand);
          else
            sum += operand;
        }
        if constexpr (std::is_same_v<T, float>)
          values.push_back(RoundFloat(sum * scale));
        else
          values.push_back(sum * scale);
      }
    }
  }
}

template <typename T>
void RestoreValues(std::vector<T> &values, const QuantizationPlan &plan,
                   const std::vector<double> &exceptions) {
  Transform(values, plan.inverse, plan.transform_size);
  if (!plan.permutation.empty()) {
    const auto reordered = values;
    for (size_t i = 0; i < values.size(); ++i)
      values[plan.permutation[i]] = reordered[i];
  }
  for (size_t i = 0; i < plan.outliers.size(); ++i)
    values[plan.outliers[i]] = ReconstructionOperand<T>(exceptions[i]);
}

const Field &GetField(const StructTypeProto &type, size_t index, const char *name) {
  EXT_ENFORCE_INVALID(type.has_structure() && index < type.structure().field().size(),
                      "Invalid quantization structure.");
  const auto &field = type.structure().field(index);
  EXT_ENFORCE_INVALID(field.name() == name, "Unexpected quantization field: ", name);
  return field;
}

size_t Extent(const Field &field, int32_t dtype, size_t rank, size_t axis = 0) {
  EXT_ENFORCE_INVALID(field.has_type() && field.type().has_tensor_type(),
                      "Expected tensor field in quantization layout.");
  const auto &type = field.type().tensor_type();
  EXT_ENFORCE_INVALID(type.elem_type() == dtype && type.has_shape() &&
                          type.shape().dim().size() == rank && axis < rank &&
                          type.shape().dim(axis).has_dim_value() &&
                          type.shape().dim(axis).dim_value() >= 0,
                      "Invalid quantization field dtype or dimensions.");
  return static_cast<size_t>(type.shape().dim(axis).dim_value());
}

QuantizationBlockLayout BlockParameters(const StructTypeProto &type) {
  const auto &field = GetField(type, 0, "parameters");
  EXT_ENFORCE_INVALID(field.has_constant(), "Missing quantization parameters.");
  const auto &p = field.constant();
  EXT_ENFORCE_INVALID(p.data_type() == TensorProto::INT64 && p.int64_data().size() == 9 &&
                          p.dims().size() == 1 && p.dims(0) == 9 && !p.has_raw_data(),
                      "Invalid quantization parameters.");
  for (int64_t v : p.int64_data())
    EXT_ENFORCE_INVALID(v >= 0 && uint64_t(v) <= std::numeric_limits<uint32_t>::max(),
                        "Quantization block parameters exceed supported bounds.");
  EXT_ENFORCE_INVALID(p.int64_data(3) <= 1 && p.int64_data(7) <= 1,
                      "Invalid quantization boolean parameter.");
  QuantizationBlockLayout block;
  block.count = p.int64_data(0);
  block.method = static_cast<QuantizationMethod>(p.int64_data(1));
  block.bits = static_cast<uint32_t>(p.int64_data(2));
  block.signed_codes = p.int64_data(3) != 0;
  block.books = static_cast<uint32_t>(p.int64_data(4));
  block.entries = static_cast<uint32_t>(p.int64_data(5));
  block.vector_size = static_cast<uint32_t>(p.int64_data(6));
  block.base3 = p.int64_data(7) != 0;
  block.cast_type = static_cast<int32_t>(p.int64_data(8));
  return block;
}

std::vector<double> ReadDoubles(ByteReader &payload, size_t count) {
  EXT_ENFORCE_INVALID(count <= (payload.data.size() - payload.position) / 8,
                      "Truncated quantization parameter array.");
  std::vector<double> values(count);
  for (double &value : values)
    value = payload.GetDouble();
  return values;
}

std::vector<int64_t> ReadIndices(ByteReader &payload, size_t count) {
  EXT_ENFORCE_INVALID(count <= (payload.data.size() - payload.position) / 8,
                      "Truncated quantization index array.");
  std::vector<int64_t> values(count);
  for (int64_t &value : values)
    value = std::bit_cast<int64_t>(payload.Get(8));
  return values;
}

void SetTable(QuantizationBlockLayout &layout, QuantizationBlockParameters &block,
              std::span<const double> values, uint32_t bits) {
  layout.method = QuantizationMethod::kCodebook;
  layout.signed_codes = false;
  layout.bits = bits;
  layout.entries = static_cast<uint32_t>(values.size());
  block.codebook.assign(values.begin(), values.end());
}

} // namespace

std::string_view QuantizationFormatName(QuantizationFormat format) {
  const size_t index = static_cast<size_t>(format);
  EXT_ENFORCE_INVALID(index < kFormatNames.size(), "Unknown quantization format: ", index);
  return kFormatNames[index];
}

QuantizationFormat ParseQuantizationFormat(std::string_view name) {
  const auto it = std::find(kFormatNames.begin(), kFormatNames.end(), name);
  EXT_ENFORCE_INVALID(it != kFormatNames.end(), "Unknown quantization format: ", std::string(name));
  return static_cast<QuantizationFormat>(it - kFormatNames.begin());
}

QuantizationPlan MakeQuantizationPlan(QuantizationFormat format, uint64_t count,
                                      uint64_t block_size) {
  QuantizationFormatName(format);
  EXT_ENFORCE_INVALID(!IsGgufQuantizationFormat(format),
                      "GGML floating-point quantization is not implemented; import native blocks.");
  EXT_ENFORCE_INVALID(OrtBits(format) == 0,
                      "Use MakeMatMulNBitsPlan with K and N for ORT MatMulNBits profiles.");
  EXT_ENFORCE_INVALID(block_size > 0 && block_size <= std::numeric_limits<uint32_t>::max(),
                      "Invalid quantization block size.");
  QuantizationPlan plan;
  plan.format = format;
  QuantizationBlockLayout layout;
  QuantizationBlockParameters block;
  if (format == QuantizationFormat::kMxfp8 || format == QuantizationFormat::kMxfp6E2m3) {
    const char *profile = format == QuantizationFormat::kMxfp8 ? "MXFP8" : "MXFP6 E2M3";
    EXT_ENFORCE_INVALID(count > 0 && count % 32 == 0 && (block_size == 128 || block_size == 32),
                        profile, " requires complete fixed-32 groups.");
    EXT_ENFORCE_INVALID(count <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) &&
                            count <= std::numeric_limits<size_t>::max() / sizeof(float),
                        profile, " element count overflow.");
    plan.reconstruction_dtype = TensorProto::FLOAT;
    layout.count = 32;
    layout.method = QuantizationMethod::kCast;
    layout.bits = format == QuantizationFormat::kMxfp8 ? 8 : 6;
    layout.cast_type =
        format == QuantizationFormat::kMxfp8 ? TensorProto::FLOAT8E4M3FN : TensorProto::FLOAT6E2M3;
    plan.runs.push_back(
        {layout, std::vector<QuantizationBlockParameters>(Product(count / 32, 1), block)});
    return plan;
  }
  if (format == QuantizationFormat::kInt8 || format == QuantizationFormat::kInt8PerChannel ||
      format == QuantizationFormat::kEetq || format == QuantizationFormat::kSmoothquant)
    layout.bits = 8;
  if (format == QuantizationFormat::kGptq || format == QuantizationFormat::kAwq ||
      format == QuantizationFormat::kMatmulnbits) {
    layout.signed_codes = false;
    block.zero_point = 8;
  }
  if (format == QuantizationFormat::kNf4)
    SetTable(layout, block, kNf4, 4);
  if (format == QuantizationFormat::kBinary)
    SetTable(layout, block, kBinary, 1);
  if (format == QuantizationFormat::kTernary || format == QuantizationFormat::kBitnet ||
      format == QuantizationFormat::kParetoq || format == QuantizationFormat::kTequila) {
    SetTable(layout, block, kTernary, 2);
    layout.base3 = true;
  }
  if (format == QuantizationFormat::kStq10 || format == QuantizationFormat::kAqlm ||
      format == QuantizationFormat::kQuipSharp) {
    layout.method = QuantizationMethod::kCodebook;
    layout.bits = format == QuantizationFormat::kStq10 ? 5 : 8;
    layout.entries = uint32_t{1} << layout.bits;
    layout.vector_size = format == QuantizationFormat::kStq10 ? 4 : 8;
    layout.books = format == QuantizationFormat::kAqlm ? 2 : 1;
  }
  if (format == QuantizationFormat::kSqueezellm) {
    layout.method = QuantizationMethod::kCodebook;
    layout.entries = 16;
  }
  if (format == QuantizationFormat::kMxfp4 || format == QuantizationFormat::kNvfp4 ||
      format == QuantizationFormat::kMxfp6 || format == QuantizationFormat::kFp6Llm ||
      format == QuantizationFormat::kFp8E4m3) {
    const uint32_t bits =
        format == QuantizationFormat::kFp8E4m3                                          ? 8
        : format == QuantizationFormat::kMxfp6 || format == QuantizationFormat::kFp6Llm ? 6
                                                                                        : 4;
    std::vector<double> table;
    for (uint32_t code = 0; code < (uint32_t{1} << bits); ++code) {
      const double value = bits == 4 ? Float4E2M1NibbleToFloat(static_cast<uint8_t>(code))
                           : bits == 6
                               ? Float6BitsToFloat(static_cast<uint8_t>(code), DataType::FLOAT6E3M2)
                               : Float8E4M3FNBitsToFloat(static_cast<uint8_t>(code));
      if (std::isfinite(value))
        table.push_back(value);
    }
    SetTable(layout, block, table, bits);
  }
  if (format == QuantizationFormat::kLog)
    SetTable(layout, block, kLog, 4);
  if (format == QuantizationFormat::kTiledFloat || format == QuantizationFormat::kColumnMajor) {
    layout.method = QuantizationMethod::kCast;
    layout.cast_type = TensorProto::FLOAT;
  }
  if (count >= block_size) {
    layout.count = block_size;
    plan.runs.push_back(
        {layout, std::vector<QuantizationBlockParameters>(Product(count / block_size, 1), block)});
    count %= block_size;
  }
  if (count != 0) {
    layout.count = std::min(count, block_size);
    plan.runs.push_back({layout, {block}});
  }
  return plan;
}

QuantizationPlan MakeMatMulNBitsPlan(QuantizationFormat format, uint64_t k, uint64_t n,
                                     uint64_t block_size) {
  const uint32_t bits = OrtBits(format);
  EXT_ENFORCE_INVALID(bits != 0, "Expected an ORT MatMulNBits quantization format.");
  ValidateOrtDimensions(k, n, block_size);
  const size_t groups = CeilDiv(k, block_size);
  auto plan = MakeQuantizationPlan(QuantizationFormat::kMatmulnbits,
                                   Product(Product(n, groups), block_size), block_size);
  plan.format = format;
  plan.matrix_shape = {int64_t(k), int64_t(n)};
  plan.runs[0].layout.bits = bits;
  for (auto &block : plan.runs[0].blocks)
    block.zero_point = uint32_t{1} << (bits - 1);
  return plan;
}

namespace {

struct OrtStorage {
  uint64_t k, n, block_size;
  uint32_t bits;
  int32_t type, zero_type;
  size_t groups, blob_size, weight_bytes, scale_bytes, zero_bytes, total_bytes;

  OrtStorage(const Shape &shape, int32_t dtype, QuantizationFormat format, uint64_t size,
             int32_t zero_dtype)
      : block_size(size), bits(OrtBits(format)), type(dtype), zero_type(zero_dtype) {
    EXT_ENFORCE_INVALID(shape.size() == 2 && shape[0] > 0 && shape[1] > 0,
                        "ORT MatMulNBits requires a nonempty rank-two [K,N] tensor.");
    k = shape[0];
    n = shape[1];
    ValidateOrtDimensions(k, n, block_size);
    EXT_ENFORCE_INVALID(bits != 0, "Expected an ORT MatMulNBits quantization format.");
    EXT_ENFORCE_INVALID(type == TensorProto::FLOAT || type == TensorProto::FLOAT16 ||
                            type == TensorProto::BFLOAT16,
                        "ORT MatMulNBits requires FLOAT, FLOAT16 or BFLOAT16 weights.");
    EXT_ENFORCE_INVALID(zero_type == TensorProto::UNDEFINED || zero_type == TensorProto::UINT8 ||
                            zero_type == type,
                        "Invalid ORT MatMulNBits zero-point dtype.");
    groups = CeilDiv(k, block_size);
    blob_size = Product(block_size, bits) / 8;
    weight_bytes = Product(Product(n, groups), blob_size);
    scale_bytes = Product(Product(n, groups), FloatBytes(type));
    zero_bytes = zero_type == TensorProto::UNDEFINED ? 0
                 : zero_type == TensorProto::UINT8   ? Product(n, CeilDiv(groups, 8 / bits))
                                                     : scale_bytes;
    EXT_ENFORCE_INVALID(weight_bytes <= std::numeric_limits<size_t>::max() - scale_bytes &&
                            weight_bytes + scale_bytes <=
                                std::numeric_limits<size_t>::max() - zero_bytes,
                        "ORT MatMulNBits payload size overflow.");
    total_bytes = weight_bytes + scale_bytes + zero_bytes;
  }
};

StructTypeProto OrtSchema(const OrtStorage &storage, QuantizationFormat format) {
  StructTypeProto root;
  root.set_name(std::string(kPrefix) + std::string(QuantizationFormatName(format)));
  auto *parameters = AddField(root, "parameters")->mutable_constant();
  parameters->set_data_type(TensorProto::INT64);
  parameters->add_dims(2);
  parameters->add_int64_data(storage.bits);
  parameters->add_int64_data(storage.block_size);
  Array(root, "B", TensorProto::UINT8,
        {int64_t(storage.n), int64_t(storage.groups), int64_t(storage.blob_size)});
  Array(root, "scales", storage.type, {int64_t(storage.n), int64_t(storage.groups)});
  if (storage.zero_type != TensorProto::UNDEFINED)
    Array(root, "zero_points", storage.zero_type,
          {int64_t(storage.n), int64_t(storage.zero_type == TensorProto::UINT8
                                           ? CeilDiv(storage.groups, 8 / storage.bits)
                                           : storage.groups)});
  return root;
}

double RoundFloat(double value, int32_t type) {
  std::array<uint8_t, sizeof(double)> bytes;
  WriteFloat(bytes.data(), type, value);
  if (type == TensorProto::FLOAT)
    return Load<float>(bytes.data());
  if (type == TensorProto::FLOAT16)
    return Float16BitsToFloat(Load<uint16_t>(bytes.data()));
  return Bfloat16BitsToFloat(Load<uint16_t>(bytes.data()));
}

void PutFloat(ByteWriter &payload, double value, int32_t type) {
  std::array<uint8_t, sizeof(double)> bytes;
  WriteFloat(bytes.data(), type, value);
  const size_t width = FloatBytes(type);
  if (width == 8)
    payload.Put(Load<uint64_t>(bytes.data()), 8);
  else if (width == 4)
    payload.Put(Load<uint32_t>(bytes.data()), 4);
  else
    payload.Put(Load<uint16_t>(bytes.data()), 2);
}

double PackedFloat(std::span<const uint8_t> bytes, int32_t type, size_t index) {
  ByteReader reader{bytes, Product(index, FloatBytes(type))};
  if (type == TensorProto::FLOAT)
    return std::bit_cast<float>(static_cast<uint32_t>(reader.Get(4)));
  const auto code = static_cast<uint16_t>(reader.Get(2));
  return type == TensorProto::FLOAT16 ? Float16BitsToFloat(code) : Bfloat16BitsToFloat(code);
}

void SetLogicalTensor(EncodedValueProto &result, const Tensor &tensor) {
  result.set_name(tensor.name);
  auto *logical = result.mutable_logical_type()->mutable_tensor_type();
  logical->set_elem_type(tensor.data_type);
  logical->mutable_shape();
  for (int64_t dim : tensor.shape)
    logical->mutable_shape()->add_dim()->set_dim_value(dim);
  StructTypeCatalogue{}.ValidateEncodedValue(result);
}

struct OrtParameters {
  OrtStorage storage;
  std::vector<double> scales, zeros;
};

OrtParameters PrepareOrtParameters(const Shape &shape, int32_t type, const QuantizationPlan &plan) {
  ValidatePrecision(plan);
  EXT_ENFORCE_INVALID(plan.reconstruction_dtype == TensorProto::DOUBLE,
                      "ORT MatMulNBits requires its v1 DOUBLE reconstruction contract.");
  EXT_ENFORCE_INVALID(shape == plan.matrix_shape,
                      "ORT MatMulNBits source shape must match the plan's [K,N].");
  EXT_ENFORCE_INVALID(plan.runs.size() == 1, "ORT MatMulNBits requires one shared block layout.");
  EXT_ENFORCE_INVALID(plan.permutation.empty() && plan.transform_size == 0 &&
                          plan.forward.empty() && plan.inverse.empty() && plan.outliers.empty(),
                      "ORT MatMulNBits does not support permutations, transforms or outliers.");
  const auto &run = plan.runs[0];
  const OrtStorage geometry(shape, type, plan.format, run.layout.count, TensorProto::UNDEFINED);
  QuantizationBlockLayout expected;
  expected.count = geometry.block_size;
  expected.bits = geometry.bits;
  expected.signed_codes = false;
  EXT_ENFORCE_INVALID(BlockHeader(run.layout) == BlockHeader(expected),
                      "ORT MatMulNBits requires a uniform unsigned affine layout.");
  EXT_ENFORCE_INVALID(run.blocks.size() == Product(geometry.n, geometry.groups),
                      "ORT MatMulNBits requires N * ceil(K/block_size) parameter blocks.");
  std::vector<double> scales, zeros;
  scales.reserve(run.blocks.size());
  zeros.reserve(run.blocks.size());
  const uint32_t midpoint = uint32_t{1} << (geometry.bits - 1);
  const uint32_t maximum = (uint32_t{1} << geometry.bits) - 1;
  bool implicit = true, packed = true;
  for (const auto &block : run.blocks) {
    EXT_ENFORCE_INVALID(block.offset == 0 && block.codebook.empty(),
                        "ORT MatMulNBits does not support offsets or codebooks.");
    const double scale = RoundFloat(block.scale, geometry.type);
    const double zero = RoundFloat(block.zero_point, geometry.type);
    EXT_ENFORCE_INVALID(scale != 0 || block.scale == 0,
                        "ORT MatMulNBits scale underflows the input dtype.");
    scales.push_back(scale);
    zeros.push_back(zero);
    implicit &= zero == midpoint;
    packed &= zero >= 0 && zero <= maximum && std::trunc(zero) == zero;
  }
  const int32_t zero_type = implicit ? TensorProto::UNDEFINED
                            : packed ? TensorProto::UINT8
                                     : geometry.type;
  return {OrtStorage(shape, type, plan.format, run.layout.count, zero_type), std::move(scales),
          std::move(zeros)};
}

void WriteOrtParameters(ByteWriter &payload, const OrtParameters &parameters) {
  const auto &storage = parameters.storage;
  for (double scale : parameters.scales)
    PutFloat(payload, scale, storage.type);
  if (storage.zero_type == TensorProto::UINT8) {
    std::vector<uint32_t> codes(storage.groups);
    for (size_t column = 0; column < storage.n; ++column) {
      for (size_t group = 0; group < storage.groups; ++group)
        codes[group] = static_cast<uint32_t>(parameters.zeros[column * storage.groups + group]);
      Pack(payload, codes, storage.bits, false);
    }
  } else if (storage.zero_type != TensorProto::UNDEFINED) {
    for (double zero : parameters.zeros)
      PutFloat(payload, zero, storage.type);
  }
}

EncodedValueProto EncodeOrtTensor(const Tensor &tensor, const QuantizationPlan &plan) {
  const auto parameters = PrepareOrtParameters(tensor.shape, tensor.data_type, plan);
  const auto &storage = parameters.storage;
  const auto &scales = parameters.scales;
  const auto &zeros = parameters.zeros;
  const uint32_t maximum = (uint32_t{1} << storage.bits) - 1;
  EncodedValueProto result;
  ByteWriter payload(*result.mutable_raw_data(), storage.total_bytes);
  std::vector<uint32_t> codes(storage.block_size);
  for (size_t column = 0; column < storage.n; ++column) {
    for (size_t group = 0; group < storage.groups; ++group) {
      const size_t index = column * storage.groups + group;
      for (size_t j = 0; j < storage.block_size; ++j) {
        const size_t row = group * storage.block_size + j;
        codes[j] = 0;
        if (row >= storage.k)
          continue;
        const double value = ReadFloat(tensor, row * storage.n + column);
        EXT_ENFORCE_INVALID(std::isfinite(value), "Quantization input must be finite.");
        EXT_ENFORCE_INVALID(scales[index] != 0 || value == 0,
                            "ORT MatMulNBits zero scale requires an all-zero source block.");
        const long double normalized =
            scales[index] == 0 ? zeros[index]
                               : static_cast<long double>(value) / scales[index] + zeros[index];
        codes[j] = static_cast<uint32_t>(NearestEven(
            static_cast<double>(std::clamp(normalized, 0.L, static_cast<long double>(maximum)))));
        RoundFloat((codes[j] - zeros[index]) * scales[index], storage.type);
      }
      Pack(payload, codes, storage.bits, false);
    }
  }
  WriteOrtParameters(payload, parameters);
  payload.Finish();
  *result.mutable_struct_type() = OrtSchema(storage, plan.format);
  SetLogicalTensor(result, tensor);
  return result;
}

void WritePortableParameters(ByteWriter &payload, const QuantizationPlan &plan) {
  payload.Put(0, 1);
  for (int64_t index : plan.permutation)
    payload.Put(static_cast<uint64_t>(index), 8);
  for (double value : plan.forward)
    payload.PutDouble(value);
  for (double value : plan.inverse)
    payload.PutDouble(value);
  for (int64_t index : plan.outliers)
    payload.Put(static_cast<uint64_t>(index), 8);
}

template <typename T>
void CheckReconstruction(ByteReader payload, const QuantizationPlan &plan,
                         const std::vector<double> &exceptions, int32_t output_type,
                         std::vector<T> &values) {
  values.clear();
  for (const auto &run : plan.runs)
    for (const auto &block : run.blocks) {
      payload.position += 24 + Product(block.codebook.size(), sizeof(double));
      DecodeBlock(payload, run.layout, block, values);
    }
  RestoreValues(values, plan, exceptions);
  std::array<uint8_t, sizeof(double)> scratch;
  for (T value : values)
    WriteFloat(scratch.data(), output_type, value);
}

EncodedValueProto EncodeTensor(const Tensor &tensor, const QuantizationPlan &plan) {
  if (plan.format == QuantizationFormat::kMxfp8 || plan.format == QuantizationFormat::kMxfp6E2m3) {
    const bool e2m3 = plan.format == QuantizationFormat::kMxfp6E2m3;
    const char *profile = e2m3 ? "MXFP6 E2M3" : "MXFP8";
    EXT_ENFORCE_INVALID(tensor.shape.size() == 2, profile, " source must be a matrix.");
    EXT_ENFORCE_INVALID(tensor.shape[0] > 0 && tensor.shape[1] > 0 && tensor.shape[1] % 32 == 0,
                        profile, " requires positive dimensions and complete fixed-32 groups.");
    const size_t count = Product(tensor.shape[0], tensor.shape[1]);
    EXT_ENFORCE_INVALID(
        plan.matrix_shape.empty() && plan.permutation.empty() && plan.transform_size == 0 &&
            plan.forward.empty() && plan.inverse.empty() && plan.outliers.empty() &&
            plan.reconstruction_dtype == TensorProto::FLOAT && plan.runs.size() == 1,
        profile, " requires an unaltered automatic-scale plan.");
    const auto &run = plan.runs[0];
    const auto &layout = run.layout;
    QuantizationBlockLayout defaults;
    defaults.count = 32;
    defaults.method = QuantizationMethod::kCast;
    defaults.bits = e2m3 ? 6 : 8;
    defaults.cast_type = e2m3 ? TensorProto::FLOAT6E2M3 : TensorProto::FLOAT8E4M3FN;
    EXT_ENFORCE_INVALID(
        layout.count == defaults.count && layout.method == defaults.method &&
            layout.bits == defaults.bits && layout.signed_codes == defaults.signed_codes &&
            layout.books == defaults.books && layout.entries == defaults.entries &&
            layout.vector_size == defaults.vector_size && layout.base3 == defaults.base3 &&
            layout.cast_type == defaults.cast_type && run.blocks.size() == count / 32,
        profile, " requires an unaltered fixed-32 layout.");
    for (const auto &block : run.blocks)
      EXT_ENFORCE_INVALID(block.scale == 1 && block.zero_point == 0 && block.offset == 0 &&
                              block.codebook.empty(),
                          profile, " does not accept supplied block parameters.");
    return e2m3 ? QuantizeMxfp6E2m3Weights(tensor) : QuantizeMxfp8Weights(tensor);
  }
  size_t count = 1;
  for (int64_t dim : tensor.shape) {
    EXT_ENFORCE_INVALID(dim >= 0, "Quantization input shape must be concrete.");
    count = Product(count, dim);
  }
  EXT_ENFORCE_INVALID(tensor.size_bytes() == Product(count, FloatBytes(tensor.data_type)) &&
                          (count == 0 || tensor.bytes() != nullptr),
                      "Invalid quantization source tensor storage.");
  if (OrtBits(plan.format) != 0)
    return EncodeOrtTensor(tensor, plan);
  ValidatePlan(plan, count);
  std::vector<double> values(count), exceptions;
  for (size_t i = 0; i < count; ++i) {
    values[i] = ReadFloat(tensor, i);
    EXT_ENFORCE_INVALID(std::isfinite(values[i]), "Quantization input must be finite.");
  }
  for (int64_t index : plan.outliers) {
    exceptions.push_back(values[index]);
    values[index] = 0;
  }
  if (!plan.permutation.empty()) {
    const auto original = values;
    for (size_t i = 0; i < count; ++i)
      values[i] = original[plan.permutation[i]];
  }
  Transform(values, plan.forward, plan.transform_size);
  EncodedValueProto result;
  ByteWriter payload(*result.mutable_raw_data(), PayloadBytes(plan));
  WritePortableParameters(payload, plan);
  for (double value : exceptions)
    payload.PutDouble(value);
  const size_t blocks_start = payload.position;
  size_t offset = 0;
  for (const auto &run : plan.runs)
    for (const auto &block : run.blocks) {
      EncodeBlock(payload, run.layout, block, values, offset);
      offset += run.layout.count;
    }
  payload.Finish();
  ByteReader reconstruction{payload.data, blocks_start};
  if (plan.reconstruction_dtype == TensorProto::FLOAT) {
    std::vector<double>().swap(values);
    std::vector<float> float_values;
    CheckReconstruction(reconstruction, plan, exceptions, tensor.data_type, float_values);
  } else {
    CheckReconstruction(reconstruction, plan, exceptions, tensor.data_type, values);
  }
  *result.mutable_struct_type() = Schema(plan);
  SetLogicalTensor(result, tensor);
  return result;
}

struct DecodedValues {
  Shape shape;
  int32_t type;
  std::variant<std::vector<float>, std::vector<double>> values;
};

constexpr const char *kNvfp4WeightsName = "onnx_light.nvfp4_weights.v1";
constexpr std::array<float, 8> kNvfp4Levels = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
constexpr const char *kMxfp4WeightsName = "onnx_light.mxfp4_weights.v1";
constexpr std::array<float, 8> kMxfp4Levels = {0, .5f, 1, 1.5f, 2, 3, 4, 6};

struct Nvfp4Geometry {
  int64_t rows, cols;
  size_t count, packed_bytes, scale_bytes, total_bytes;

  Nvfp4Geometry(int64_t r, int64_t c) : rows(r), cols(c) {
    EXT_ENFORCE_INVALID(r > 0 && c > 0 && c % 16 == 0,
                        "NVFP4 WEIGHT requires positive [rows,cols] with cols divisible by 16.");
    count = Product(r, c);
    EXT_ENFORCE_INVALID(count <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                        "NVFP4 WEIGHT element count exceeds INT64.");
    Product(count, sizeof(float));
    packed_bytes = count / 2;
    scale_bytes = count / 16;
    EXT_ENFORCE_INVALID(packed_bytes <= std::numeric_limits<size_t>::max() - scale_bytes - 4,
                        "NVFP4 WEIGHT payload size overflow.");
    total_bytes = packed_bytes + scale_bytes + 4;
  }
};

StructTypeProto Nvfp4Schema(const Nvfp4Geometry &geometry) {
  StructTypeProto root;
  root.set_name(kNvfp4WeightsName);
  auto constant = [&](const char *name, int64_t value) {
    auto *tensor = AddField(root, name)->mutable_constant();
    tensor->set_data_type(TensorProto::INT64);
    tensor->add_int64_data(value);
  };
  constant("group_size", 16);
  constant("axis", 1);
  constant("reconstruction_dtype", TensorProto::FLOAT);
  constant("fp32_local_div_global_rne_e2m1_low_first", 1);
  Array(root, "weight_packed", TensorProto::UINT8, {geometry.rows, geometry.cols / 2});
  Array(root, "weight_scale", TensorProto::FLOAT8E4M3FN, {geometry.rows, geometry.cols / 16});
  Array(root, "weight_global_scale", TensorProto::FLOAT, {});
  return root;
}

EncodedValueProto MakeNvfp4Value(const Nvfp4Geometry &geometry, float global) {
  EncodedValueProto result;
  ByteWriter payload(*result.mutable_raw_data(), geometry.total_bytes);
  payload.position = geometry.packed_bytes + geometry.scale_bytes;
  payload.Put(std::bit_cast<uint32_t>(global), 4);
  payload.Finish();
  *result.mutable_struct_type() = Nvfp4Schema(geometry);
  auto *logical = result.mutable_logical_type()->mutable_tensor_type();
  logical->set_elem_type(TensorProto::FLOAT);
  logical->mutable_shape()->add_dim()->set_dim_value(geometry.rows);
  logical->mutable_shape()->add_dim()->set_dim_value(geometry.cols);
  StructTypeCatalogue{}.ValidateEncodedValue(result);
  return result;
}

void ValidateNvfp4Tensor(const Tensor &tensor, int32_t dtype, const Shape &shape, size_t bytes) {
  EXT_ENFORCE_INVALID(tensor.data_type == dtype && tensor.shape == shape &&
                          tensor.size_bytes() == bytes && tensor.bytes() != nullptr,
                      "Invalid NVFP4 WEIGHT tensor type, shape or storage.");
}

void ValidateMxfp4Tensor(const Tensor &tensor, int32_t dtype, const Shape &shape, size_t bytes) {
  EXT_ENFORCE_INVALID(tensor.data_type == dtype && tensor.shape == shape &&
                          tensor.size_bytes() == bytes && tensor.bytes() != nullptr,
                      "Invalid MXFP4 WEIGHT tensor type, shape or storage.");
}

float Nvfp4EffectiveScale(uint8_t local, float global, size_t group) {
  const float scale = Float8E4M3FNBitsToFloat(local);
  EXT_ENFORCE_INVALID(std::isfinite(global) && global > 0 && std::isfinite(scale) && scale > 0,
                      "NVFP4 WEIGHT scales must be positive and finite in group ", group, ".");
  volatile float effective = scale / global;
  EXT_ENFORCE_INVALID(std::isfinite(effective),
                      "NVFP4 WEIGHT effective scale overflow or nonfinite value in group ", group,
                      ".");
  EXT_ENFORCE_INVALID(effective > 0, "NVFP4 WEIGHT effective scale rounds to zero in group ", group,
                      ".");
  return effective;
}

float Nvfp4Reconstruct(uint8_t code, float effective, size_t group, size_t element) {
  const float level = code & 8 ? -kNvfp4Levels[code & 7] : kNvfp4Levels[code & 7];
  volatile float reconstructed = level * effective;
  EXT_ENFORCE_INVALID(std::isfinite(reconstructed),
                      "NVFP4 WEIGHT reconstruction overflow or nonfinite value in group ", group,
                      ", element ", element, ".");
  return reconstructed;
}

struct Nvfp4PackedValue {
  Nvfp4Geometry geometry;
  std::span<const uint8_t> packed, scales;
  float global;
};

void ValidateNvfp4Reconstruction(const Nvfp4PackedValue &value) {
  for (size_t group = 0; group < value.geometry.scale_bytes; ++group) {
    const float effective = Nvfp4EffectiveScale(value.scales[group], value.global, group);
    for (size_t j = 0; j < 8; ++j) {
      const uint8_t byte = value.packed[group * 8 + j];
      Nvfp4Reconstruct(byte & 15, effective, group, j * 2);
      Nvfp4Reconstruct(byte >> 4, effective, group, j * 2 + 1);
    }
  }
}

Nvfp4PackedValue ParseNvfp4Value(const EncodedValueProto &encoded,
                                 const StructTypeCatalogue &catalogue) {
  EXT_ENFORCE_INVALID(!encoded.has_parameter_ref(),
                      "NVFP4 WEIGHT does not support shared parameters.");
  const auto layout = catalogue.ValidateEncodedValue(encoded);
  EXT_ENFORCE_INVALID(!layout.external && layout.root && layout.record_count == 1,
                      "Expected one loaded NVFP4 WEIGHT record.");
  EXT_ENFORCE_INVALID(encoded.has_logical_type() && encoded.logical_type().has_tensor_type(),
                      "NVFP4 WEIGHT requires a logical FLOAT matrix.");
  const auto &logical = encoded.logical_type().tensor_type();
  EXT_ENFORCE_INVALID(logical.elem_type() == TensorProto::FLOAT && logical.has_shape() &&
                          logical.shape().dim().size() == 2 &&
                          logical.shape().dim(0).has_dim_value() &&
                          logical.shape().dim(1).has_dim_value(),
                      "NVFP4 WEIGHT requires a concrete logical FLOAT matrix.");
  Nvfp4Geometry geometry(logical.shape().dim(0).dim_value(), logical.shape().dim(1).dim_value());
  StructTypeProto actual = *layout.root;
  actual.clear_type_id();
  std::string difference;
  EXT_ENFORCE_INVALID(actual.Equals(Nvfp4Schema(geometry), &difference),
                      "NVFP4 WEIGHT descriptor does not match its versioned schema: ", difference);
  EXT_ENFORCE_INVALID(encoded.raw_data().size() == geometry.total_bytes,
                      "NVFP4 WEIGHT payload size mismatch.");
  const std::span<const uint8_t> bytes{encoded.raw_data().data(), encoded.raw_data().size()};
  ByteReader reader{bytes, geometry.packed_bytes + geometry.scale_bytes};
  Nvfp4PackedValue result{geometry, bytes.first(geometry.packed_bytes),
                          bytes.subspan(geometry.packed_bytes, geometry.scale_bytes),
                          std::bit_cast<float>(static_cast<uint32_t>(reader.Get(4)))};
  ValidateNvfp4Reconstruction(result);
  return result;
}

uint8_t Nvfp4Code(float value, float effective) {
  volatile float normalized = value / effective;
  const float magnitude = std::min(std::abs(normalized), 6.f);
  uint8_t best = 0;
  float error = magnitude;
  for (uint8_t code = 1; code < kNvfp4Levels.size(); ++code) {
    const float next = std::abs(magnitude - kNvfp4Levels[code]);
    if (next < error || (next == error && code % 2 == 0)) {
      best = code;
      error = next;
    }
  }
  return best | (normalized < 0 ? 8 : 0);
}

struct Mxfp4Geometry {
  int64_t rows, cols;
  size_t count, packed_bytes, scale_bytes, total_bytes;

  Mxfp4Geometry(int64_t r, int64_t c) : rows(r), cols(c) {
    EXT_ENFORCE_INVALID(r > 0 && c > 0 && c % 32 == 0,
                        "MXFP4 WEIGHT requires positive [rows,cols] with cols divisible by 32.");
    count = Product(r, c);
    EXT_ENFORCE_INVALID(count <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                        "MXFP4 WEIGHT element count exceeds INT64.");
    Product(count, sizeof(float));
    packed_bytes = count / 2;
    scale_bytes = count / 32;
    EXT_ENFORCE_INVALID(packed_bytes <= std::numeric_limits<size_t>::max() - scale_bytes,
                        "MXFP4 WEIGHT payload size overflow.");
    total_bytes = packed_bytes + scale_bytes;
  }
};

StructTypeProto Mxfp4Schema(const Mxfp4Geometry &geometry) {
  StructTypeProto root;
  root.set_name(kMxfp4WeightsName);
  auto constant = [&](const char *name, int64_t value) {
    auto *tensor = AddField(root, name)->mutable_constant();
    tensor->set_data_type(TensorProto::INT64);
    tensor->add_int64_data(value);
  };
  constant("group_size", 32);
  constant("axis", 1);
  constant("reconstruction_dtype", TensorProto::FLOAT);
  constant("e8m0_bias127_round_power2_max_abs_offset2_clamp125", 1);
  constant("e2m1_low_nibble_first_nearest_even_saturate6", 1);
  constant("reject_incomplete_groups_and_nonfinite_inputs", 1);
  Array(root, "weight_packed", TensorProto::UINT8, {geometry.rows, geometry.cols / 2});
  Array(root, "weight_scale", TensorProto::UINT8, {geometry.rows, geometry.cols / 32});
  return root;
}

EncodedValueProto MakeMxfp4Value(const Mxfp4Geometry &geometry) {
  EncodedValueProto result;
  result.mutable_raw_data()->resize(geometry.total_bytes);
  *result.mutable_struct_type() = Mxfp4Schema(geometry);
  auto *logical = result.mutable_logical_type()->mutable_tensor_type();
  logical->set_elem_type(TensorProto::FLOAT);
  logical->mutable_shape()->add_dim()->set_dim_value(geometry.rows);
  logical->mutable_shape()->add_dim()->set_dim_value(geometry.cols);
  StructTypeCatalogue{}.ValidateEncodedValue(result);
  return result;
}

float Mxfp4Scale(uint8_t exponent, size_t group) {
  EXT_ENFORCE_INVALID(exponent != 0xff, "MXFP4 WEIGHT E8M0 scale is NaN in group ", group, ".");
  return std::ldexp(1.f, static_cast<int>(exponent) - 127);
}

float Mxfp4Reconstruct(uint8_t code, float scale, size_t group, size_t element) {
  const float level = code & 8 ? -kMxfp4Levels[code & 7] : kMxfp4Levels[code & 7];
  volatile float reconstructed = level * scale;
  EXT_ENFORCE_INVALID(std::isfinite(reconstructed),
                      "MXFP4 WEIGHT reconstruction overflow or nonfinite value in group ", group,
                      ", element ", element, ".");
  return reconstructed;
}

struct Mxfp4PackedValue {
  Mxfp4Geometry geometry;
  std::span<const uint8_t> packed, scales;
};

void ValidateMxfp4Reconstruction(const Mxfp4PackedValue &value) {
  for (size_t group = 0; group < value.geometry.scale_bytes; ++group) {
    const float scale = Mxfp4Scale(value.scales[group], group);
    for (size_t j = 0; j < 16; ++j) {
      const uint8_t byte = value.packed[group * 16 + j];
      Mxfp4Reconstruct(byte & 15, scale, group, j * 2);
      Mxfp4Reconstruct(byte >> 4, scale, group, j * 2 + 1);
    }
  }
}

Mxfp4PackedValue ParseMxfp4Value(const EncodedValueProto &encoded,
                                 const StructTypeCatalogue &catalogue) {
  EXT_ENFORCE_INVALID(!encoded.has_parameter_ref(),
                      "MXFP4 WEIGHT does not support shared parameters.");
  const auto layout = catalogue.ValidateEncodedValue(encoded);
  EXT_ENFORCE_INVALID(!layout.external && layout.root && layout.record_count == 1,
                      "Expected one loaded MXFP4 WEIGHT record.");
  EXT_ENFORCE_INVALID(encoded.has_logical_type() && encoded.logical_type().has_tensor_type(),
                      "MXFP4 WEIGHT requires a logical FLOAT matrix.");
  const auto &logical = encoded.logical_type().tensor_type();
  EXT_ENFORCE_INVALID(logical.elem_type() == TensorProto::FLOAT && logical.has_shape() &&
                          logical.shape().dim().size() == 2 &&
                          logical.shape().dim(0).has_dim_value() &&
                          logical.shape().dim(1).has_dim_value(),
                      "MXFP4 WEIGHT requires a concrete logical FLOAT matrix.");
  Mxfp4Geometry geometry(logical.shape().dim(0).dim_value(), logical.shape().dim(1).dim_value());
  StructTypeProto actual = *layout.root;
  actual.clear_type_id();
  std::string difference;
  EXT_ENFORCE_INVALID(actual.Equals(Mxfp4Schema(geometry), &difference),
                      "MXFP4 WEIGHT descriptor does not match its versioned schema: ", difference);
  EXT_ENFORCE_INVALID(encoded.raw_data().size() == geometry.total_bytes,
                      "MXFP4 WEIGHT payload size mismatch.");
  const std::span<const uint8_t> bytes{encoded.raw_data().data(), encoded.raw_data().size()};
  Mxfp4PackedValue result{geometry, bytes.first(geometry.packed_bytes),
                          bytes.subspan(geometry.packed_bytes, geometry.scale_bytes)};
  ValidateMxfp4Reconstruction(result);
  return result;
}

uint8_t Mxfp4Code(float value, float scale) {
  volatile float normalized = value / scale;
  const float magnitude = std::min(std::abs(normalized), 6.f);
  uint8_t best = 0;
  float error = magnitude;
  for (uint8_t code = 1; code < kMxfp4Levels.size(); ++code) {
    const float next = std::abs(magnitude - kMxfp4Levels[code]);
    if (next < error || (next == error && code % 2 == 0)) {
      best = code;
      error = next;
    }
  }
  return best | (normalized < 0 ? 8 : 0);
}

constexpr const char *kMxfp8WeightsName = "onnx_light.mxfp8_weights.v1";

struct Mxfp8Geometry {
  int64_t rows, cols;
  size_t count, scale_bytes, total_bytes;

  Mxfp8Geometry(int64_t r, int64_t c) : rows(r), cols(c) {
    EXT_ENFORCE_INVALID(r > 0 && c > 0 && c % 32 == 0,
                        "MXFP8 requires positive [rows,cols] with cols divisible by 32.");
    count = Product(r, c);
    EXT_ENFORCE_INVALID(count <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                        "MXFP8 element count exceeds INT64.");
    Product(count, sizeof(float));
    scale_bytes = count / 32;
    EXT_ENFORCE_INVALID(count <= std::numeric_limits<size_t>::max() - scale_bytes,
                        "MXFP8 payload size overflow.");
    total_bytes = count + scale_bytes;
  }
};

StructTypeProto Mxfp8Schema(const Mxfp8Geometry &geometry) {
  StructTypeProto root;
  root.set_name(kMxfp8WeightsName);
  auto constant = [&](const char *name, int64_t value) {
    auto *tensor = AddField(root, name)->mutable_constant();
    tensor->set_data_type(TensorProto::INT64);
    tensor->add_int64_data(value);
  };
  constant("group_size", 32);
  constant("axis", 1);
  constant("reconstruction_dtype", TensorProto::FLOAT);
  constant("e8m0_bias127_round_power2_max_abs_offset8_clamp_minus127_119", 1);
  constant("zero_block_scale_one", 1);
  constant("e4m3fn_nearest_even_saturate448_fp32_divide_multiply", 1);
  constant("reject_incomplete_groups_nonfinite_inputs_nan_codes_scales_and_reconstruction", 1);
  Array(root, "weight", TensorProto::FLOAT8E4M3FN, {geometry.rows, geometry.cols});
  Array(root, "weight_scale", TensorProto::UINT8, {geometry.rows, geometry.cols / 32});
  return root;
}

EncodedValueProto MakeMxfp8Value(const Mxfp8Geometry &geometry) {
  EncodedValueProto result;
  result.mutable_raw_data()->resize(geometry.total_bytes);
  *result.mutable_struct_type() = Mxfp8Schema(geometry);
  auto *logical = result.mutable_logical_type()->mutable_tensor_type();
  logical->set_elem_type(TensorProto::FLOAT);
  logical->mutable_shape()->add_dim()->set_dim_value(geometry.rows);
  logical->mutable_shape()->add_dim()->set_dim_value(geometry.cols);
  StructTypeCatalogue{}.ValidateEncodedValue(result);
  return result;
}

void ValidateMxTensor(const Tensor &tensor, int32_t dtype, const Shape &shape, size_t bytes) {
  EXT_ENFORCE_INVALID(tensor.data_type == dtype && tensor.shape == shape &&
                          tensor.size_bytes() == bytes && tensor.bytes() != nullptr,
                      "Invalid MX tensor type, shape or storage.");
}

float Mxfp8Scale(uint8_t exponent) {
  EXT_ENFORCE_INVALID(exponent != 255, "MXFP8 E8M0 scale must not be NaN.");
  // E8M0 byte zero denotes 2^-127, not IEEE binary32 zero.
  return exponent == 0 ? 0x1p-127f : Float8E8M0BitsToFloat(exponent);
}

float Mxfp8Reconstruct(uint8_t code, float scale) {
  const float level = Float8E4M3FNBitsToFloat(code);
  EXT_ENFORCE_INVALID(std::isfinite(level), "MXFP8 E4M3FN weight must not be NaN.");
  return RoundFloat(level * scale);
}

struct Mxfp8PackedValue {
  Mxfp8Geometry geometry;
  std::span<const uint8_t> weights, scales;
};

void ValidateMxfp8Reconstruction(const Mxfp8PackedValue &value) {
  for (size_t group = 0; group < value.geometry.scale_bytes; ++group) {
    const float scale = Mxfp8Scale(value.scales[group]);
    for (size_t j = 0; j < 32; ++j)
      Mxfp8Reconstruct(value.weights[group * 32 + j], scale);
  }
}

Mxfp8PackedValue ParseMxfp8Value(const EncodedValueProto &encoded,
                                 const StructTypeCatalogue &catalogue) {
  EXT_ENFORCE_INVALID(!encoded.has_parameter_ref(), "MXFP8 does not support shared parameters.");
  const auto layout = catalogue.ValidateEncodedValue(encoded);
  EXT_ENFORCE_INVALID(!layout.external && layout.root && layout.record_count == 1,
                      "Expected one loaded MXFP8 record.");
  EXT_ENFORCE_INVALID(encoded.has_logical_type() && encoded.logical_type().has_tensor_type(),
                      "MXFP8 requires a logical FLOAT matrix.");
  const auto &logical = encoded.logical_type().tensor_type();
  EXT_ENFORCE_INVALID(logical.elem_type() == TensorProto::FLOAT && logical.has_shape() &&
                          logical.shape().dim().size() == 2 &&
                          logical.shape().dim(0).has_dim_value() &&
                          logical.shape().dim(1).has_dim_value(),
                      "MXFP8 requires a concrete logical FLOAT matrix.");
  const Mxfp8Geometry geometry(logical.shape().dim(0).dim_value(),
                               logical.shape().dim(1).dim_value());
  StructTypeProto actual = *layout.root;
  actual.clear_type_id();
  std::string difference;
  EXT_ENFORCE_INVALID(actual.Equals(Mxfp8Schema(geometry), &difference),
                      "MXFP8 descriptor does not match its versioned schema: ", difference);
  EXT_ENFORCE_INVALID(encoded.raw_data().size() == geometry.total_bytes,
                      "MXFP8 payload size mismatch.");
  const std::span<const uint8_t> bytes{encoded.raw_data().data(), encoded.raw_data().size()};
  Mxfp8PackedValue result{geometry, bytes.first(geometry.count),
                          bytes.subspan(geometry.count, geometry.scale_bytes)};
  ValidateMxfp8Reconstruction(result);
  return result;
}

constexpr const char *kMxfp6E2m3WeightsName = "onnx_light.mxfp6_e2m3_weights.v1";

struct Mxfp6E2m3Geometry {
  int64_t rows, cols;
  size_t count, packed_bytes, scale_bytes, total_bytes;

  Mxfp6E2m3Geometry(int64_t r, int64_t c) : rows(r), cols(c) {
    EXT_ENFORCE_INVALID(r > 0 && c > 0 && c % 32 == 0,
                        "MXFP6 E2M3 requires positive [rows,cols] with cols divisible by 32.");
    count = Product(r, c);
    EXT_ENFORCE_INVALID(count <= static_cast<size_t>(std::numeric_limits<int64_t>::max()),
                        "MXFP6 E2M3 element count exceeds INT64.");
    Product(count, sizeof(float));
    packed_bytes = Product(count / 4, 3);
    scale_bytes = count / 32;
    EXT_ENFORCE_INVALID(packed_bytes <= std::numeric_limits<size_t>::max() - scale_bytes,
                        "MXFP6 E2M3 payload size overflow.");
    total_bytes = packed_bytes + scale_bytes;
  }
};

StructTypeProto Mxfp6E2m3Schema(const Mxfp6E2m3Geometry &geometry) {
  StructTypeProto root;
  root.set_name(kMxfp6E2m3WeightsName);
  auto constant = [&](const char *name, int64_t value) {
    auto *tensor = AddField(root, name)->mutable_constant();
    tensor->set_data_type(TensorProto::INT64);
    tensor->add_int64_data(value);
  };
  constant("group_size", 32);
  constant("axis", 1);
  constant("reconstruction_dtype", TensorProto::FLOAT);
  constant("e8m0_bias127_round_power2_max_abs_offset2_clamp_minus127_125", 1);
  constant("zero_block_scale_byte_zero", 1);
  constant("e2m3_sign5_exponent4_3_mantissa2_0_lsb_first_four_codes_three_bytes", 1);
  constant("e2m3_nearest_even_saturate7_5_fp32_divide_multiply", 1);
  constant("reject_incomplete_groups_nonfinite_inputs_nan_scales_and_reconstruction", 1);
  Array(root, "weight_packed", TensorProto::UINT8, {geometry.rows, geometry.cols / 4 * 3});
  Array(root, "weight_scale", TensorProto::UINT8, {geometry.rows, geometry.cols / 32});
  return root;
}

EncodedValueProto MakeMxfp6E2m3Value(const Mxfp6E2m3Geometry &geometry) {
  EncodedValueProto result;
  result.mutable_raw_data()->resize(geometry.total_bytes);
  *result.mutable_struct_type() = Mxfp6E2m3Schema(geometry);
  auto *logical = result.mutable_logical_type()->mutable_tensor_type();
  logical->set_elem_type(TensorProto::FLOAT);
  logical->mutable_shape()->add_dim()->set_dim_value(geometry.rows);
  logical->mutable_shape()->add_dim()->set_dim_value(geometry.cols);
  StructTypeCatalogue{}.ValidateEncodedValue(result);
  return result;
}

float Mxfp6E2m3Scale(uint8_t exponent) {
  EXT_ENFORCE_INVALID(exponent != 255, "MXFP6 E2M3 E8M0 scale byte 255 is invalid.");
  return std::ldexp(1.f, static_cast<int>(exponent) - 127);
}

float Mxfp6E2m3Reconstruct(uint8_t code, float scale) {
  return RoundFloat(Float6BitsToFloat(code, DataType::FLOAT6E2M3) * scale);
}

struct Mxfp6E2m3PackedValue {
  Mxfp6E2m3Geometry geometry;
  std::span<const uint8_t> weights, scales;
};

void ValidateMxfp6E2m3Reconstruction(const Mxfp6E2m3PackedValue &value) {
  for (size_t group = 0; group < value.geometry.scale_bytes; ++group) {
    const float scale = Mxfp6E2m3Scale(value.scales[group]);
    for (size_t j = 0; j < 32; ++j)
      Mxfp6E2m3Reconstruct(Read6BitElement(value.weights.data() + group * 24, j), scale);
  }
}

Mxfp6E2m3PackedValue ParseMxfp6E2m3Value(const EncodedValueProto &encoded,
                                         const StructTypeCatalogue &catalogue) {
  EXT_ENFORCE_INVALID(!encoded.has_parameter_ref(),
                      "MXFP6 E2M3 does not support shared parameters.");
  const auto layout = catalogue.ValidateEncodedValue(encoded);
  EXT_ENFORCE_INVALID(!layout.external && layout.root && layout.record_count == 1,
                      "Expected one loaded MXFP6 E2M3 record.");
  EXT_ENFORCE_INVALID(encoded.has_logical_type() && encoded.logical_type().has_tensor_type(),
                      "MXFP6 E2M3 requires a logical FLOAT matrix.");
  const auto &logical = encoded.logical_type().tensor_type();
  EXT_ENFORCE_INVALID(logical.elem_type() == TensorProto::FLOAT && logical.has_shape() &&
                          logical.shape().dim().size() == 2 &&
                          logical.shape().dim(0).has_dim_value() &&
                          logical.shape().dim(1).has_dim_value(),
                      "MXFP6 E2M3 requires a concrete logical FLOAT matrix.");
  const Mxfp6E2m3Geometry geometry(logical.shape().dim(0).dim_value(),
                                   logical.shape().dim(1).dim_value());
  StructTypeProto actual = *layout.root;
  actual.clear_type_id();
  std::string difference;
  EXT_ENFORCE_INVALID(actual.Equals(Mxfp6E2m3Schema(geometry), &difference),
                      "MXFP6 E2M3 descriptor does not match its versioned schema: ", difference);
  EXT_ENFORCE_INVALID(encoded.raw_data().size() == geometry.total_bytes,
                      "MXFP6 E2M3 payload size mismatch.");
  const std::span<const uint8_t> bytes{encoded.raw_data().data(), encoded.raw_data().size()};
  Mxfp6E2m3PackedValue result{geometry, bytes.first(geometry.packed_bytes),
                              bytes.subspan(geometry.packed_bytes, geometry.scale_bytes)};
  ValidateMxfp6E2m3Reconstruction(result);
  return result;
}

struct QuantizationHeader {
  const StructTypeProto *root;
  QuantizationFormat format;
  Shape shape;
  int32_t type;
  size_t count;
};

QuantizationHeader ReadQuantizationHeader(const EncodedValueProto &encoded,
                                          const StructTypeCatalogue &catalogue) {
  const auto layout = catalogue.ValidateEncodedValue(encoded);
  EXT_ENFORCE_INVALID(!layout.external && layout.root && layout.record_count == 1,
                      "Expected one loaded structured quantization record.");
  const auto &root = *layout.root;
  const std::string name = root.name().value();
  ReconstructionType(name);
  EXT_ENFORCE_INVALID(encoded.has_logical_type() && encoded.logical_type().has_tensor_type(),
                      "Quantization logical type must be a concrete floating-point tensor.");
  const auto &logical = encoded.logical_type().tensor_type();
  FloatBytes(logical.elem_type());
  EXT_ENFORCE_INVALID(logical.has_shape(), "Missing quantization logical shape.");
  Shape shape;
  size_t count = 1;
  for (const auto &dim : logical.shape().dim()) {
    EXT_ENFORCE_INVALID(dim.has_dim_value() && dim.dim_value() >= 0,
                        "Quantization logical shape must be concrete.");
    shape.push_back(dim.dim_value());
    count = Product(count, dim.dim_value());
  }
  const auto format = ParseQuantizationFormat(ProfileName(name));
  EXT_ENFORCE_INVALID(!IsGgufQuantizationFormat(format),
                      "GGML formats require their native schema, not portable v1/v2 storage.");
  EXT_ENFORCE_INVALID(format != QuantizationFormat::kMxfp8,
                      "MXFP8 requires its dedicated versioned weight schema.");
  EXT_ENFORCE_INVALID(format != QuantizationFormat::kMxfp6E2m3,
                      "MXFP6 E2M3 requires its dedicated versioned weight schema.");
  return {&root, format, std::move(shape), logical.elem_type(), count};
}

struct OrtPackedValue {
  OrtStorage storage;
  std::span<const uint8_t> weights, scales, zeros;

  double ZeroPoint(size_t column, size_t group) const {
    if (storage.zero_type == TensorProto::UNDEFINED)
      return uint32_t{1} << (storage.bits - 1);
    if (storage.zero_type != TensorProto::UINT8)
      return PackedFloat(zeros, storage.type, column * storage.groups + group);
    const size_t per_byte = 8 / storage.bits;
    const uint8_t byte = zeros[column * CeilDiv(storage.groups, per_byte) + group / per_byte];
    return (byte >> ((group % per_byte) * storage.bits)) & ((1u << storage.bits) - 1);
  }
};

OrtPackedValue ParseOrtValue(const EncodedValueProto &encoded, const QuantizationHeader &header) {
  EXT_ENFORCE_INVALID(OrtBits(header.format) != 0, "Expected an ORT MatMulNBits encoded value.");
  const auto &root = *header.root;
  const auto &parameters = GetField(root, 0, "parameters");
  EXT_ENFORCE_INVALID(parameters.has_constant() && parameters.constant().int64_data().size() == 2 &&
                          parameters.constant().int64_data(0) == OrtBits(header.format),
                      "Invalid ORT MatMulNBits layout parameters.");
  int32_t zero_type = TensorProto::UNDEFINED;
  if (root.structure().field().size() > 3) {
    const auto &zero = GetField(root, 3, "zero_points");
    EXT_ENFORCE_INVALID(zero.has_type() && zero.type().has_tensor_type(),
                        "Invalid ORT MatMulNBits zero-point field.");
    zero_type = zero.type().tensor_type().elem_type();
  }
  OrtStorage storage(header.shape, header.type, header.format, parameters.constant().int64_data(1),
                     zero_type);
  StructTypeProto actual = root;
  actual.clear_type_id();
  std::string difference;
  EXT_ENFORCE_INVALID(
      actual.Equals(OrtSchema(storage, header.format), &difference),
      "ORT MatMulNBits descriptor does not match its versioned schema: ", difference);
  EXT_ENFORCE_INVALID(encoded.raw_data().size() == storage.total_bytes,
                      "ORT MatMulNBits payload size mismatch.");
  const std::span<const uint8_t> data{encoded.raw_data().data(), encoded.raw_data().size()};
  OrtPackedValue value{storage, data.first(storage.weight_bytes),
                       data.subspan(storage.weight_bytes, storage.scale_bytes),
                       data.subspan(storage.weight_bytes + storage.scale_bytes)};
  const size_t per_byte = 8 / storage.bits;
  const size_t tail_codes = storage.k % storage.block_size;
  for (size_t column = 0; column < storage.n; ++column) {
    if (tail_codes != 0) {
      const auto tail = value.weights.subspan(
          ((column + 1) * storage.groups - 1) * storage.blob_size, storage.blob_size);
      for (size_t byte = tail_codes / per_byte; byte < tail.size(); ++byte) {
        const size_t used_bits =
            byte == tail_codes / per_byte ? (tail_codes % per_byte) * storage.bits : 0;
        EXT_ENFORCE_INVALID((tail[byte] >> used_bits) == 0,
                            "Nonzero ORT MatMulNBits weight padding.");
      }
    }
    if (storage.zero_type == TensorProto::UINT8 && storage.groups % per_byte != 0) {
      const uint8_t last = value.zeros[(column + 1) * CeilDiv(storage.groups, per_byte) - 1];
      EXT_ENFORCE_INVALID((last >> ((storage.groups % per_byte) * storage.bits)) == 0,
                          "Nonzero ORT MatMulNBits zero-point padding.");
    }
    for (size_t group = 0; group < storage.groups; ++group) {
      EXT_ENFORCE_INVALID(
          std::isfinite(PackedFloat(value.scales, storage.type, column * storage.groups + group)),
          "Nonfinite ORT MatMulNBits scale.");
      EXT_ENFORCE_INVALID(std::isfinite(value.ZeroPoint(column, group)),
                          "Nonfinite ORT MatMulNBits zero point.");
    }
  }
  return value;
}

template <typename T>
DecodedValues DecodeValues(const EncodedValueProto &encoded, QuantizationHeader header) {
  if (OrtBits(header.format) != 0) {
    const auto packed = ParseOrtValue(encoded, header);
    const auto &storage = packed.storage;
    std::vector<double> values(header.count);
    for (size_t column = 0; column < storage.n; ++column)
      for (size_t row = 0; row < storage.k; ++row) {
        const size_t group = row / storage.block_size;
        const size_t within = row % storage.block_size;
        const size_t index = column * storage.groups + group;
        const uint8_t byte =
            packed.weights[index * storage.blob_size + within / (8 / storage.bits)];
        const uint32_t code =
            (byte >> ((within % (8 / storage.bits)) * storage.bits)) & ((1u << storage.bits) - 1);
        values[row * storage.n + column] = (code - packed.ZeroPoint(column, group)) *
                                           PackedFloat(packed.scales, storage.type, index);
      }
    return {std::move(header.shape), header.type, std::move(values)};
  }
  const auto &root = *header.root;
  const size_t count = header.count;
  QuantizationPlan plan;
  plan.format = header.format;
  plan.reconstruction_dtype = ReconstructionType(root.name().value());
  ByteReader payload{{encoded.raw_data().data(), encoded.raw_data().size()}};
  EXT_ENFORCE_INVALID(payload.Get(1) == 0, "Nonzero quantization reserved byte.");
  const size_t permutation_size = Extent(GetField(root, 1, "permutation"), TensorProto::INT64, 1);
  EXT_ENFORCE_INVALID(permutation_size == 0 || permutation_size == count,
                      "Invalid quantization permutation size.");
  plan.permutation = ReadIndices(payload, permutation_size);
  const size_t matrix_size = Extent(GetField(root, 2, "forward"), TensorProto::DOUBLE, 2);
  EXT_ENFORCE_INVALID(matrix_size <= std::numeric_limits<uint32_t>::max(),
                      "Quantization transform is too large.");
  plan.transform_size = static_cast<uint32_t>(matrix_size);
  plan.forward = ReadDoubles(payload, Product(matrix_size, matrix_size));
  plan.inverse = ReadDoubles(payload, Product(matrix_size, matrix_size));
  const size_t outlier_count = Extent(GetField(root, 4, "outlier_indices"), TensorProto::INT64, 1);
  EXT_ENFORCE_INVALID(outlier_count <= count, "Too many quantization outliers.");
  plan.outliers = ReadIndices(payload, outlier_count);
  const auto exceptions = ReadDoubles(payload, outlier_count);
  const auto &blocks_field = GetField(root, 6, "blocks");
  EXT_ENFORCE_INVALID(blocks_field.has_type() && blocks_field.type().has_struct_type() &&
                          blocks_field.type().struct_type().has_structure(),
                      "Invalid quantization block list.");
  std::vector<T> values;
  const auto &block_fields = blocks_field.type().struct_type().structure().field();
  GetField(blocks_field.type().struct_type(), 0, "count");
  for (size_t block_index = 1; block_index < block_fields.size(); ++block_index) {
    const auto &field = block_fields[block_index];
    EXT_ENFORCE_INVALID(field.has_type() && field.type().has_struct_type() &&
                            field.type().struct_type().has_array(),
                        "Invalid quantization block run.");
    const auto &run = field.type().struct_type().array();
    EXT_ENFORCE_INVALID(run.dimension() > 0 &&
                            run.dimension() <= (payload.data.size() - payload.position) / 24 &&
                            run.element_type().has_struct_type(),
                        "Invalid quantization block run length or element type.");
    QuantizationRun decoded_run;
    decoded_run.layout = BlockParameters(run.element_type().struct_type());
    const auto &parameters = decoded_run.layout;
    EXT_ENFORCE_INVALID(parameters.count > 0 &&
                            parameters.count <= (count - values.size()) / run.dimension(),
                        "Quantization blocks exceed logical size.");
    decoded_run.blocks.reserve(run.dimension());
    for (uint64_t repeat = 0; repeat < run.dimension(); ++repeat) {
      QuantizationBlockParameters block;
      block.scale = payload.GetDouble();
      block.zero_point = payload.GetDouble();
      block.offset = payload.GetDouble();
      block.codebook = ReadDoubles(payload, TableSize(parameters));
      ValidateBlock(parameters, block);
      EXT_ENFORCE_INVALID(CodeBytes(parameters) <= payload.data.size() - payload.position,
                          "Truncated quantization codes.");
      DecodeBlock(payload, parameters, block, values);
      decoded_run.blocks.push_back(std::move(block));
    }
    plan.runs.push_back(std::move(decoded_run));
  }
  ValidatePlan(plan, count);
  auto expected = Schema(plan);
  StructTypeProto actual = root;
  actual.clear_type_id();
  std::string difference;
  EXT_ENFORCE_INVALID(actual.Equals(expected, &difference),
                      "Quantization descriptor does not match its versioned schema: ", difference);
  EXT_ENFORCE_INVALID(payload.position == payload.data.size(), "Trailing quantization payload.");
  RestoreValues(values, plan, exceptions);
  return {std::move(header.shape), header.type, std::move(values)};
}

DecodedValues DecodeValues(const EncodedValueProto &encoded, const StructTypeCatalogue &catalogue) {
  EXT_ENFORCE_INVALID(
      !encoded.has_struct_type() || catalogue.Resolve(encoded.struct_type()).name().value() !=
                                        "onnx_light.paroquant_weights.v1",
      "ParoQuant includes activation scaling and rotations; use ApplyParoQuantLinear instead "
      "of generic dequantization. ReconstructParoQuantWeights returns transformed-basis weights "
      "only.");
  if (encoded.has_struct_type() && catalogue.Resolve(encoded.struct_type()).name().value() ==
                                       "onnx_light.gptqmodel_fp8_weights.v1") {
    const auto tensor = ReconstructGptqModelFp8Weights(encoded, size_t{1} << 30, catalogue);
    std::vector<float> values(tensor.size_bytes() / sizeof(float));
    if constexpr (std::endian::native == std::endian::little)
      std::memcpy(values.data(), tensor.bytes(), tensor.size_bytes());
    else
      for (size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<float>(
            PackedFloat({tensor.bytes(), tensor.size_bytes()}, TensorProto::FLOAT, i));
    return {tensor.shape, TensorProto::FLOAT, std::move(values)};
  }
  if (encoded.has_struct_type() && catalogue.Resolve(encoded.struct_type()).name().value() ==
                                       "onnx_light.bitsandbytes_weights.v1") {
    const auto tensor = ReconstructBitsAndBytesWeights(encoded, size_t{1} << 30, catalogue);
    std::vector<float> values(tensor.size_bytes() / sizeof(float));
    if constexpr (std::endian::native == std::endian::little)
      std::memcpy(values.data(), tensor.bytes(), tensor.size_bytes());
    else
      for (size_t i = 0; i < values.size(); ++i)
        values[i] = static_cast<float>(
            PackedFloat({tensor.bytes(), tensor.size_bytes()}, TensorProto::FLOAT, i));
    return {tensor.shape, TensorProto::FLOAT, std::move(values)};
  }
  if (encoded.has_struct_type() &&
      catalogue.Resolve(encoded.struct_type()).name().value() == "onnx_light.bitblas_weights.v1") {
    const auto tensor = ReconstructBitblasWeights(encoded, size_t{1} << 30, catalogue);
    std::vector<float> values(tensor.size_bytes() / sizeof(float));
    if (!values.empty())
      std::memcpy(values.data(), tensor.bytes(), tensor.size_bytes());
    return {tensor.shape, TensorProto::FLOAT, std::move(values)};
  }
  if (encoded.has_struct_type() &&
      catalogue.Resolve(encoded.struct_type()).name().value() == "onnx_light.gptq_weights.v1") {
    const auto tensor = ReconstructGptqWeights(encoded, size_t{1} << 30, catalogue);
    std::vector<float> values(tensor.size_bytes() / sizeof(float));
    if (!values.empty())
      std::memcpy(values.data(), tensor.bytes(), tensor.size_bytes());
    return {tensor.shape, TensorProto::FLOAT, std::move(values)};
  }
  if (encoded.has_struct_type() &&
      catalogue.Resolve(encoded.struct_type()).name().value() == "onnx_light.qqq_weights.v1") {
    const auto tensor = ReconstructQqqWeights(encoded, size_t{1} << 30, catalogue);
    std::vector<float> values(tensor.size_bytes() / sizeof(float));
    std::memcpy(values.data(), tensor.bytes(), tensor.size_bytes());
    return {tensor.shape, TensorProto::FLOAT, std::move(values)};
  }
  if (encoded.has_struct_type() &&
      catalogue.Resolve(encoded.struct_type()).name().value() == "onnx_light.awq_weights.v1") {
    const auto tensor = ReconstructAwqWeights(encoded, size_t{1} << 30, catalogue);
    std::vector<float> values(tensor.size_bytes() / sizeof(float));
    std::memcpy(values.data(), tensor.bytes(), tensor.size_bytes());
    return {tensor.shape, TensorProto::FLOAT, std::move(values)};
  }
  if (encoded.has_struct_type() &&
      catalogue.Resolve(encoded.struct_type()).name().value() == "onnx_light.vptq_weights.v1") {
    const auto tensor = ReconstructVptqWeights(encoded, size_t{1} << 30, catalogue);
    std::vector<float> values(tensor.size_bytes() / sizeof(float));
    std::memcpy(values.data(), tensor.bytes(), tensor.size_bytes());
    return {tensor.shape, TensorProto::FLOAT, std::move(values)};
  }
  if (encoded.has_struct_type() &&
      catalogue.Resolve(encoded.struct_type()).name().value() == "onnx_light.exl3_weights.v1") {
    const auto tensor = ReconstructExl3Weights(encoded, size_t{1} << 30, catalogue);
    std::vector<float> values(tensor.size_bytes() / sizeof(float));
    std::memcpy(values.data(), tensor.bytes(), tensor.size_bytes());
    return {tensor.shape, TensorProto::FLOAT, std::move(values)};
  }
  if (encoded.has_struct_type() &&
      catalogue.Resolve(encoded.struct_type()).name().value().starts_with(kGgufTypePrefix)) {
    const auto tensor = DequantizeGgufTensorPayload(encoded, kGgufDefaultMaxBytes, catalogue);
    std::vector<float> values(tensor.size_bytes() / sizeof(float));
    std::memcpy(values.data(), tensor.bytes(), tensor.size_bytes());
    return {tensor.shape, TensorProto::FLOAT, std::move(values)};
  }
  if (encoded.has_struct_type() &&
      catalogue.Resolve(encoded.struct_type()).name().value() == kMxfp6E2m3WeightsName) {
    const auto packed = ParseMxfp6E2m3Value(encoded, catalogue);
    std::vector<float> values(packed.geometry.count);
    for (size_t group = 0; group < packed.geometry.scale_bytes; ++group) {
      const float scale = Mxfp6E2m3Scale(packed.scales[group]);
      for (size_t j = 0; j < 32; ++j)
        values[group * 32 + j] =
            Mxfp6E2m3Reconstruct(Read6BitElement(packed.weights.data() + group * 24, j), scale);
    }
    return {{packed.geometry.rows, packed.geometry.cols}, TensorProto::FLOAT, std::move(values)};
  }
  if (encoded.has_struct_type() &&
      catalogue.Resolve(encoded.struct_type()).name().value() == kMxfp8WeightsName) {
    const auto packed = ParseMxfp8Value(encoded, catalogue);
    std::vector<float> values(packed.geometry.count);
    for (size_t group = 0; group < packed.geometry.scale_bytes; ++group) {
      const float scale = Mxfp8Scale(packed.scales[group]);
      for (size_t j = 0; j < 32; ++j)
        values[group * 32 + j] = Mxfp8Reconstruct(packed.weights[group * 32 + j], scale);
    }
    return {{packed.geometry.rows, packed.geometry.cols}, TensorProto::FLOAT, std::move(values)};
  }
  if (encoded.has_struct_type() &&
      catalogue.Resolve(encoded.struct_type()).name().value() == kMxfp4WeightsName) {
    const auto packed = ParseMxfp4Value(encoded, catalogue);
    std::vector<float> values(packed.geometry.count);
    for (size_t group = 0; group < packed.geometry.scale_bytes; ++group) {
      const float scale = Mxfp4Scale(packed.scales[group], group);
      for (size_t j = 0; j < 16; ++j) {
        const uint8_t byte = packed.packed[group * 16 + j];
        values[group * 32 + j * 2] = Mxfp4Reconstruct(byte & 15, scale, group, j * 2);
        values[group * 32 + j * 2 + 1] = Mxfp4Reconstruct(byte >> 4, scale, group, j * 2 + 1);
      }
    }
    return {{packed.geometry.rows, packed.geometry.cols}, TensorProto::FLOAT, std::move(values)};
  }
  if (encoded.has_struct_type() &&
      catalogue.Resolve(encoded.struct_type()).name().value() == kNvfp4WeightsName) {
    const auto packed = ParseNvfp4Value(encoded, catalogue);
    std::vector<float> values(packed.geometry.count);
    for (size_t group = 0; group < packed.geometry.scale_bytes; ++group) {
      const float effective = Nvfp4EffectiveScale(packed.scales[group], packed.global, group);
      for (size_t j = 0; j < 8; ++j) {
        const uint8_t byte = packed.packed[group * 8 + j];
        values[group * 16 + j * 2] = Nvfp4Reconstruct(byte & 15, effective, group, j * 2);
        values[group * 16 + j * 2 + 1] = Nvfp4Reconstruct(byte >> 4, effective, group, j * 2 + 1);
      }
    }
    return {{packed.geometry.rows, packed.geometry.cols}, TensorProto::FLOAT, std::move(values)};
  }
  auto header = ReadQuantizationHeader(encoded, catalogue);
  if (ReconstructionType(header.root->name().value()) == TensorProto::FLOAT) {
    EXT_ENFORCE_INVALID(OrtBits(header.format) == 0,
                        "ORT MatMulNBits does not define a v2 FLOAT reconstruction contract.");
    return DecodeValues<float>(encoded, std::move(header));
  }
  return DecodeValues<double>(encoded, std::move(header));
}

} // namespace

EncodedValueProto ImportNvfp4Weights(const Nvfp4Weights &weights) {
  EXT_ENFORCE_INVALID(weights.weight_packed.shape.size() == 2,
                      "NVFP4 WEIGHT packed weights must be a matrix.");
  const int64_t packed_cols = weights.weight_packed.shape[1];
  EXT_ENFORCE_INVALID(packed_cols > 0 && packed_cols <= std::numeric_limits<int64_t>::max() / 2,
                      "NVFP4 WEIGHT packed columns overflow.");
  const Nvfp4Geometry geometry(weights.weight_packed.shape[0], packed_cols * 2);
  ValidateNvfp4Tensor(weights.weight_packed, TensorProto::UINT8, {geometry.rows, packed_cols},
                      geometry.packed_bytes);
  ValidateNvfp4Tensor(weights.weight_scale, TensorProto::FLOAT8E4M3FN,
                      {geometry.rows, geometry.cols / 16}, geometry.scale_bytes);
  ValidateNvfp4Reconstruction({geometry,
                               {weights.weight_packed.bytes(), geometry.packed_bytes},
                               {weights.weight_scale.bytes(), geometry.scale_bytes},
                               weights.weight_global_scale});
  auto result = MakeNvfp4Value(geometry, weights.weight_global_scale);
  auto *bytes = result.mutable_raw_data()->data();
  std::memcpy(bytes, weights.weight_packed.bytes(), geometry.packed_bytes);
  std::memcpy(bytes + geometry.packed_bytes, weights.weight_scale.bytes(), geometry.scale_bytes);
  return result;
}

Nvfp4Weights ExportNvfp4Weights(const EncodedValueProto &value,
                                const StructTypeCatalogue &catalogue) {
  const auto packed = ParseNvfp4Value(value, catalogue);
  auto copy = [](const char *name, int32_t dtype, const Shape &shape,
                 std::span<const uint8_t> bytes) {
    Tensor tensor = MakeOutputTensor(dtype, shape, bytes.size(), nullptr);
    tensor.name = name;
    std::memcpy(tensor.mutable_bytes(), bytes.data(), bytes.size());
    return tensor;
  };
  return {copy("weight_packed", TensorProto::UINT8,
               {packed.geometry.rows, packed.geometry.cols / 2}, packed.packed),
          copy("weight_scale", TensorProto::FLOAT8E4M3FN,
               {packed.geometry.rows, packed.geometry.cols / 16}, packed.scales),
          packed.global};
}

EncodedValueProto QuantizeNvfp4Weights(const Tensor &tensor, const Tensor &local_scales,
                                       float global_scale) {
  EXT_ENFORCE_INVALID(tensor.shape.size() == 2, "NVFP4 WEIGHT source must be a matrix.");
  const Nvfp4Geometry geometry(tensor.shape[0], tensor.shape[1]);
  ValidateNvfp4Tensor(tensor, TensorProto::FLOAT, tensor.shape,
                      Product(geometry.count, sizeof(float)));
  EXT_ENFORCE_INVALID(local_scales.data_type == TensorProto::FLOAT ||
                          local_scales.data_type == TensorProto::FLOAT8E4M3FN,
                      "NVFP4 WEIGHT local scales must be FLOAT or FLOAT8E4M3FN.");
  const bool float_scales = local_scales.data_type == TensorProto::FLOAT;
  ValidateNvfp4Tensor(local_scales, local_scales.data_type, {geometry.rows, geometry.cols / 16},
                      Product(geometry.scale_bytes, float_scales ? sizeof(float) : 1));
  EXT_ENFORCE_INVALID(std::isfinite(global_scale) && global_scale > 0,
                      "NVFP4 WEIGHT global scale must be positive and finite.");
  auto result = MakeNvfp4Value(geometry, global_scale);
  auto *packed = result.mutable_raw_data()->data();
  auto *scales = packed + geometry.packed_bytes;
  for (size_t group = 0; group < geometry.scale_bytes; ++group) {
    uint8_t scale;
    if (float_scales) {
      const float raw = Load<float>(local_scales.bytes() + group * sizeof(float));
      EXT_ENFORCE_INVALID(std::isfinite(raw) && raw > 0,
                          "NVFP4 WEIGHT local scales must be positive and finite.");
      scale = FloatToFloat8E4M3FNBits(raw);
      const float rounded = Float8E4M3FNBitsToFloat(scale);
      EXT_ENFORCE_INVALID(std::isfinite(rounded) && rounded > 0,
                          "NVFP4 WEIGHT local scale rounds to zero or a nonfinite value after FP8 "
                          "rounding in group ",
                          group, ".");
    } else {
      scale = local_scales.bytes()[group];
    }
    const float effective = Nvfp4EffectiveScale(scale, global_scale, group);
    volatile float largest_reconstruction = kNvfp4Levels.back() * effective;
    const bool check_codes = !std::isfinite(largest_reconstruction);
    scales[group] = scale;
    for (size_t j = 0; j < 8; ++j) {
      const size_t index = group * 16 + j * 2;
      const float low = Load<float>(tensor.bytes() + index * sizeof(float));
      const float high = Load<float>(tensor.bytes() + (index + 1) * sizeof(float));
      EXT_ENFORCE_INVALID(std::isfinite(low) && std::isfinite(high),
                          "NVFP4 WEIGHT source must be finite.");
      const uint8_t low_code = Nvfp4Code(low, effective);
      const uint8_t high_code = Nvfp4Code(high, effective);
      if (check_codes) {
        Nvfp4Reconstruct(low_code, effective, group, j * 2);
        Nvfp4Reconstruct(high_code, effective, group, j * 2 + 1);
      }
      packed[group * 8 + j] = low_code | (high_code << 4);
    }
  }
  result.set_name(tensor.name);
  return result;
}

EncodedValueProto ImportMxfp4Weights(const Mxfp4Weights &weights) {
  EXT_ENFORCE_INVALID(weights.weight_packed.shape.size() == 2,
                      "MXFP4 WEIGHT packed weights must be a matrix.");
  const int64_t packed_cols = weights.weight_packed.shape[1];
  EXT_ENFORCE_INVALID(packed_cols > 0 && packed_cols <= std::numeric_limits<int64_t>::max() / 2,
                      "MXFP4 WEIGHT packed columns overflow.");
  const Mxfp4Geometry geometry(weights.weight_packed.shape[0], packed_cols * 2);
  ValidateMxfp4Tensor(weights.weight_packed, TensorProto::UINT8, {geometry.rows, geometry.cols / 2},
                      geometry.packed_bytes);
  ValidateMxfp4Tensor(weights.weight_scale, TensorProto::UINT8, {geometry.rows, geometry.cols / 32},
                      geometry.scale_bytes);
  ValidateMxfp4Reconstruction({geometry,
                               {weights.weight_packed.bytes(), geometry.packed_bytes},
                               {weights.weight_scale.bytes(), geometry.scale_bytes}});
  auto result = MakeMxfp4Value(geometry);
  auto *bytes = result.mutable_raw_data()->data();
  std::memcpy(bytes, weights.weight_packed.bytes(), geometry.packed_bytes);
  std::memcpy(bytes + geometry.packed_bytes, weights.weight_scale.bytes(), geometry.scale_bytes);
  return result;
}

EncodedValueProto ImportMxfp8Weights(const Mxfp8Weights &weights) {
  EXT_ENFORCE_INVALID(weights.weight.shape.size() == 2, "MXFP8 weights must be a matrix.");
  const Mxfp8Geometry geometry(weights.weight.shape[0], weights.weight.shape[1]);
  ValidateMxTensor(weights.weight, TensorProto::FLOAT8E4M3FN, {geometry.rows, geometry.cols},
                   geometry.count);
  ValidateMxTensor(weights.weight_scale, TensorProto::UINT8, {geometry.rows, geometry.cols / 32},
                   geometry.scale_bytes);
  ValidateMxfp8Reconstruction({geometry,
                               {weights.weight.bytes(), geometry.count},
                               {weights.weight_scale.bytes(), geometry.scale_bytes}});
  auto result = MakeMxfp8Value(geometry);
  std::memcpy(result.mutable_raw_data()->data(), weights.weight.bytes(), geometry.count);
  std::memcpy(result.mutable_raw_data()->data() + geometry.count, weights.weight_scale.bytes(),
              geometry.scale_bytes);
  return result;
}

Mxfp8Weights ExportMxfp8Weights(const EncodedValueProto &value,
                                const StructTypeCatalogue &catalogue) {
  const auto packed = ParseMxfp8Value(value, catalogue);
  auto copy = [](const char *name, int32_t dtype, const Shape &shape,
                 std::span<const uint8_t> bytes) {
    Tensor tensor = MakeOutputTensor(dtype, shape, bytes.size(), nullptr);
    tensor.name = name;
    std::memcpy(tensor.mutable_bytes(), bytes.data(), bytes.size());
    return tensor;
  };
  return {copy("weight", TensorProto::FLOAT8E4M3FN, {packed.geometry.rows, packed.geometry.cols},
               packed.weights),
          copy("weight_scale", TensorProto::UINT8,
               {packed.geometry.rows, packed.geometry.cols / 32}, packed.scales)};
}

EncodedValueProto QuantizeMxfp8Weights(const Tensor &tensor) {
  EXT_ENFORCE_INVALID(tensor.shape.size() == 2, "MXFP8 source must be a matrix.");
  const Mxfp8Geometry geometry(tensor.shape[0], tensor.shape[1]);
  ValidateMxTensor(tensor, TensorProto::FLOAT, tensor.shape,
                   Product(geometry.count, sizeof(float)));
  auto result = MakeMxfp8Value(geometry);
  auto *bytes = reinterpret_cast<uint8_t *>(result.mutable_raw_data()->data());
  for (size_t group = 0; group < geometry.scale_bytes; ++group) {
    float maximum = 0;
    for (size_t j = 0; j < 32; ++j) {
      const float value = Load<float>(tensor.bytes() + (group * 32 + j) * sizeof(float));
      EXT_ENFORCE_INVALID(std::isfinite(value), "MXFP8 source must be finite.");
      maximum = std::max(maximum, std::abs(value));
    }
    // Upstream num_bits=8 deliberately uses the FP4 mantissa-one rounding threshold.
    const uint32_t rounded = (std::bit_cast<uint32_t>(maximum) + (1u << 21)) & 0x7f800000;
    const int exponent =
        maximum == 0 ? 0 : std::clamp(static_cast<int>(rounded >> 23) - 127 - 8, -127, 119);
    const uint8_t encoded_scale = FloatToFloat8E8M0Bits(std::ldexp(1.f, exponent));
    bytes[geometry.count + group] = encoded_scale;
    const float scale = Mxfp8Scale(encoded_scale);
    for (size_t j = 0; j < 32; ++j) {
      const size_t index = group * 32 + j;
      const float value = Load<float>(tensor.bytes() + index * sizeof(float));
      volatile float normalized = value / scale;
      bytes[index] = FloatToFloat8E4M3FNBits(normalized);
    }
  }
  result.set_name(tensor.name);
  return result;
}

EncodedValueProto ImportMxfp6E2m3Weights(const Mxfp6E2m3Weights &weights) {
  EXT_ENFORCE_INVALID(weights.weight_packed.shape.size() == 2,
                      "MXFP6 E2M3 packed weights must be a matrix.");
  const int64_t packed_cols = weights.weight_packed.shape[1];
  EXT_ENFORCE_INVALID(packed_cols > 0 && packed_cols % 3 == 0 &&
                          packed_cols / 3 <= std::numeric_limits<int64_t>::max() / 4,
                      "Invalid MXFP6 E2M3 packed columns.");
  const Mxfp6E2m3Geometry geometry(weights.weight_packed.shape[0], packed_cols / 3 * 4);
  ValidateMxTensor(weights.weight_packed, TensorProto::UINT8, {geometry.rows, packed_cols},
                   geometry.packed_bytes);
  ValidateMxTensor(weights.weight_scale, TensorProto::UINT8, {geometry.rows, geometry.cols / 32},
                   geometry.scale_bytes);
  ValidateMxfp6E2m3Reconstruction({geometry,
                                   {weights.weight_packed.bytes(), geometry.packed_bytes},
                                   {weights.weight_scale.bytes(), geometry.scale_bytes}});
  auto result = MakeMxfp6E2m3Value(geometry);
  std::memcpy(result.mutable_raw_data()->data(), weights.weight_packed.bytes(),
              geometry.packed_bytes);
  std::memcpy(result.mutable_raw_data()->data() + geometry.packed_bytes,
              weights.weight_scale.bytes(), geometry.scale_bytes);
  return result;
}

Mxfp6E2m3Weights ExportMxfp6E2m3Weights(const EncodedValueProto &value,
                                        const StructTypeCatalogue &catalogue) {
  const auto packed = ParseMxfp6E2m3Value(value, catalogue);
  auto copy = [](const char *name, const Shape &shape, std::span<const uint8_t> bytes) {
    Tensor tensor = MakeOutputTensor(TensorProto::UINT8, shape, bytes.size(), nullptr);
    tensor.name = name;
    std::memcpy(tensor.mutable_bytes(), bytes.data(), bytes.size());
    return tensor;
  };
  return {
      copy("weight_packed", {packed.geometry.rows, packed.geometry.cols / 4 * 3}, packed.weights),
      copy("weight_scale", {packed.geometry.rows, packed.geometry.cols / 32}, packed.scales)};
}

EncodedValueProto QuantizeMxfp6E2m3Weights(const Tensor &tensor) {
  EXT_ENFORCE_INVALID(tensor.shape.size() == 2, "MXFP6 E2M3 source must be a matrix.");
  const Mxfp6E2m3Geometry geometry(tensor.shape[0], tensor.shape[1]);
  ValidateMxTensor(tensor, TensorProto::FLOAT, tensor.shape,
                   Product(geometry.count, sizeof(float)));
  auto result = MakeMxfp6E2m3Value(geometry);
  auto *bytes = reinterpret_cast<uint8_t *>(result.mutable_raw_data()->data());
  std::memset(bytes, 0, geometry.total_bytes);
  for (size_t group = 0; group < geometry.scale_bytes; ++group) {
    float maximum = 0;
    for (size_t j = 0; j < 32; ++j) {
      const float value = Load<float>(tensor.bytes() + (group * 32 + j) * sizeof(float));
      EXT_ENFORCE_INVALID(std::isfinite(value), "MXFP6 E2M3 source must be finite.");
      maximum = std::max(maximum, std::abs(value));
    }
    const uint32_t rounded = (std::bit_cast<uint32_t>(maximum) + (1u << 19)) & 0x7f800000;
    const int exponent = std::clamp(static_cast<int>(rounded >> 23) - 127 - 2, -127, 125);
    const uint8_t encoded_scale = static_cast<uint8_t>(exponent + 127);
    bytes[geometry.packed_bytes + group] = encoded_scale;
    const float scale = Mxfp6E2m3Scale(encoded_scale);
    for (size_t j = 0; j < 32; ++j) {
      const float value = Load<float>(tensor.bytes() + (group * 32 + j) * sizeof(float));
      volatile float normalized = value / scale;
      Write6BitElement(bytes + group * 24, j, FloatToFloat6Bits(normalized, DataType::FLOAT6E2M3));
    }
  }
  result.set_name(tensor.name);
  return result;
}

Mxfp4Weights ExportMxfp4Weights(const EncodedValueProto &value,
                                const StructTypeCatalogue &catalogue) {
  const auto packed = ParseMxfp4Value(value, catalogue);
  auto copy = [](const char *name, const Shape &shape, std::span<const uint8_t> bytes) {
    Tensor tensor = MakeOutputTensor(TensorProto::UINT8, shape, bytes.size(), nullptr);
    tensor.name = name;
    std::memcpy(tensor.mutable_bytes(), bytes.data(), bytes.size());
    return tensor;
  };
  return {copy("weight_packed", {packed.geometry.rows, packed.geometry.cols / 2}, packed.packed),
          copy("weight_scale", {packed.geometry.rows, packed.geometry.cols / 32}, packed.scales)};
}

static int Mxfp4ScaleExponent(float maximum) {
  if (maximum == 0)
    return 0;
  constexpr int kFloat32MantissaBits = 23;
  constexpr int kE2m1MantissaBits = 1;
  constexpr uint32_t kExponentMask = 0x7f800000;
  constexpr uint32_t kRoundingOffset = 1u << (kFloat32MantissaBits - kE2m1MantissaBits - 1);
  const uint32_t rounded = (std::bit_cast<uint32_t>(maximum) + kRoundingOffset) & kExponentMask;
  const int exponent = static_cast<int>(rounded >> 23) - 129;
  return std::clamp(exponent, -127, 125);
}

EncodedValueProto QuantizeMxfp4Weights(const Tensor &tensor) {
  EXT_ENFORCE_INVALID(tensor.shape.size() == 2, "MXFP4 WEIGHT source must be a matrix.");
  const Mxfp4Geometry geometry(tensor.shape[0], tensor.shape[1]);
  ValidateMxfp4Tensor(tensor, TensorProto::FLOAT, tensor.shape,
                      Product(geometry.count, sizeof(float)));
  auto result = MakeMxfp4Value(geometry);
  auto *packed = result.mutable_raw_data()->data();
  auto *scales = packed + geometry.packed_bytes;
  for (size_t group = 0; group < geometry.scale_bytes; ++group) {
    float maximum = 0;
    for (size_t j = 0; j < 32; ++j) {
      const float value = Load<float>(tensor.bytes() + (group * 32 + j) * sizeof(float));
      EXT_ENFORCE_INVALID(std::isfinite(value), "MXFP4 WEIGHT source must be finite.");
      maximum = std::max(maximum, std::abs(value));
    }
    const int e8m0_exponent = Mxfp4ScaleExponent(maximum);
    scales[group] = static_cast<uint8_t>(e8m0_exponent + 127);
    const float scale = Mxfp4Scale(scales[group], group);
    for (size_t j = 0; j < 16; ++j) {
      const size_t index = group * 32 + j * 2;
      const float low = Load<float>(tensor.bytes() + index * sizeof(float));
      const float high = Load<float>(tensor.bytes() + (index + 1) * sizeof(float));
      const uint8_t low_code = Mxfp4Code(low, scale);
      const uint8_t high_code = Mxfp4Code(high, scale);
      packed[group * 16 + j] = low_code | (high_code << 4);
    }
  }
  result.set_name(tensor.name);
  return result;
}

MatMulNBitsInputs ExportMatMulNBitsInputs(const EncodedValueProto &value,
                                          const StructTypeCatalogue &catalogue) {
  const auto packed = ParseOrtValue(value, ReadQuantizationHeader(value, catalogue));
  const auto &storage = packed.storage;
  MatMulNBitsInputs result;
  result.k = storage.k;
  result.n = storage.n;
  result.bits = storage.bits;
  result.block_size = storage.block_size;
  const auto tensor = [](const char *name, int32_t type, const Shape &shape,
                         std::span<const uint8_t> bytes) {
    TensorProto output;
    output.set_name(name);
    output.set_data_type(type);
    for (int64_t dim : shape)
      output.add_dims(dim);
    auto *raw = output.mutable_raw_data();
    raw->resize(bytes.size());
    std::memcpy(raw->data(), bytes.data(), bytes.size());
    return output;
  };
  result.weights = tensor("B", TensorProto::UINT8,
                          {int64_t(storage.n), int64_t(storage.groups), int64_t(storage.blob_size)},
                          packed.weights);
  result.scales =
      tensor("scales", storage.type, {int64_t(storage.n), int64_t(storage.groups)}, packed.scales);
  if (storage.zero_type != TensorProto::UNDEFINED)
    result.zero_points =
        tensor("zero_points", storage.zero_type,
               {int64_t(storage.n), int64_t(storage.zero_type == TensorProto::UINT8
                                                ? CeilDiv(storage.groups, 8 / storage.bits)
                                                : storage.groups)},
               packed.zeros);
  return result;
}

RuntimeValue QuantizeTensor(const Tensor &tensor, const QuantizationPlan &plan) {
  return RuntimeValue(EncodeTensor(tensor, plan));
}

StructTypeProto MakeQuantizationType(const QuantizationPlan &plan) {
  EXT_ENFORCE_INVALID(OrtBits(plan.format) == 0 && plan.format != QuantizationFormat::kMxfp8 &&
                          plan.format != QuantizationFormat::kMxfp6E2m3 &&
                          !IsGgufQuantizationFormat(plan.format),
                      "MakeQuantizationType requires a portable block plan.");
  return Schema(plan);
}

StructTypeProto MakeSharedQuantizationType(const StructTypeProto &type) {
  const std::string name = type.name().value();
  const auto format = ParseQuantizationFormat(ProfileName(name));
  EXT_ENFORCE_INVALID(!IsGgufQuantizationFormat(format),
                      "GGML formats do not accept portable shared parameters.");
  size_t size = 1;
  auto add = [&](size_t bytes) {
    EXT_ENFORCE_INVALID(bytes <= size_t(std::numeric_limits<int64_t>::max()) - size,
                        "Shared quantization payload size overflow.");
    size += bytes;
  };
  if (OrtBits(format)) {
    const auto &weights = GetField(type, 1, "B");
    EXT_ENFORCE_INVALID(weights.has_type() && weights.type().has_tensor_type() &&
                            weights.type().tensor_type().elem_type() == TensorProto::UINT8,
                        "Invalid ORT shared weight storage.");
    size_t count = 1;
    for (const auto &dim : weights.type().tensor_type().shape().dim()) {
      EXT_ENFORCE_INVALID(dim.has_dim_value() && dim.dim_value() >= 0,
                          "Shared weight storage requires concrete dimensions.");
      count = Product(count, dim.dim_value());
    }
    add(count);
  } else {
    add(Product(Extent(GetField(type, 4, "outlier_indices"), TensorProto::INT64, 1), 8));
    const auto &fields = GetField(type, 6, "blocks").type().struct_type().structure().field();
    for (size_t i = 1; i < fields.size(); ++i) {
      const auto &array = fields[i].type().struct_type().array();
      add(Product(array.dimension(),
                  CodeBytes(BlockParameters(array.element_type().struct_type()))));
    }
  }
  StructTypeProto result;
  result.set_name("onnx_light.quantization.shared.v1");
  Array(result, "local", TensorProto::UINT8, {static_cast<int64_t>(size)});
  return result;
}

namespace {

std::vector<double> FloatingValues(const Tensor &tensor) {
  size_t count = 1;
  for (int64_t dim : tensor.shape) {
    EXT_ENFORCE_INVALID(dim >= 0, "Quantization tensor dimensions must be nonnegative.");
    count = Product(count, dim);
  }
  EXT_ENFORCE_INVALID(tensor.size_bytes() == Product(count, FloatBytes(tensor.data_type)) &&
                          (count == 0 || tensor.bytes() != nullptr),
                      "Invalid quantization tensor storage.");
  std::vector<double> values(count);
  for (size_t i = 0; i < count; ++i) {
    values[i] = ReadFloat(tensor, i);
    EXT_ENFORCE_INVALID(std::isfinite(values[i]), "Quantization inputs must be finite.");
  }
  return values;
}

std::vector<double> OptionalValues(const Tensor *tensor) {
  return tensor ? FloatingValues(*tensor) : std::vector<double>{};
}

void CheckTransformShape(const Tensor *tensor, size_t dimension, const char *name) {
  EXT_ENFORCE_INVALID(!tensor || (tensor->shape.size() == 2 &&
                                  tensor->shape[0] == static_cast<int64_t>(dimension) &&
                                  tensor->shape[1] == static_cast<int64_t>(dimension)),
                      "Quantize ", name, " must have shape [", dimension, ", ", dimension, "].");
}

std::vector<int64_t> IndexValues(const Tensor *tensor, size_t count, const char *name) {
  EXT_ENFORCE_INVALID(tensor != nullptr || count == 0, "Quantize requires explicit ", name, ".");
  if (!tensor)
    return {};
  EXT_ENFORCE_INVALID(tensor->data_type == TensorProto::INT64 && tensor->shape.size() == 1 &&
                          tensor->shape[0] == static_cast<int64_t>(count) &&
                          tensor->size_bytes() == Product(count, sizeof(int64_t)) &&
                          (count == 0 || tensor->bytes() != nullptr),
                      "Invalid Quantize ", name, " tensor.");
  std::vector<int64_t> result(count);
  for (size_t i = 0; i < count; ++i)
    result[i] = Load<int64_t>(tensor->bytes() + i * sizeof(int64_t));
  return result;
}

void CheckParameterCount(const Tensor *tensor, const std::vector<double> &values, size_t count,
                         const char *name) {
  EXT_ENFORCE_INVALID(
      !tensor || (tensor->shape.size() <= 1 && (values.size() == 1 || values.size() == count)),
      "Quantize ", name, " must be scalar or have one value per block.");
}

double CalibratedScale(std::span<const double> values, const QuantizationBlockLayout &layout,
                       const QuantizationBlockParameters &block) {
  if (layout.method == QuantizationMethod::kCast)
    return 1;
  double low, high;
  if (layout.method == QuantizationMethod::kAffine) {
    const int64_t minimum = layout.signed_codes ? -(int64_t{1} << (layout.bits - 1)) : 0;
    const int64_t maximum = (int64_t{1} << (layout.bits - (layout.signed_codes ? 1 : 0))) - 1;
    low = minimum - block.zero_point;
    high = maximum - block.zero_point;
  } else {
    EXT_ENFORCE_INVALID(layout.books == 1 && layout.vector_size == 1,
                        "Quantize requires explicit scales for vector/additive codebooks.");
    low = *std::min_element(block.codebook.begin(), block.codebook.end());
    high = *std::max_element(block.codebook.begin(), block.codebook.end());
  }
  double scale = 0;
  for (double value : values) {
    const double centered = value - block.offset;
    EXT_ENFORCE_INVALID(std::isfinite(centered), "Quantize calibration offset overflow.");
    if (centered > 0 && high > 0)
      scale = std::max(scale, centered / high);
    if (centered < 0 && low < 0)
      scale = std::max(scale, centered / low);
  }
  EXT_ENFORCE_INVALID(std::isfinite(scale), "Quantize calibration scale overflow.");
  return scale == 0 ? 1 : scale;
}

QuantizationPlan PlanFromParameters(const Shape &shape, size_t value_count,
                                    const StructTypeProto &root,
                                    const QuantizationParameters &parameters) {
  const std::string name = root.name().value();
  QuantizationPlan plan;
  plan.reconstruction_dtype = ReconstructionType(name);
  plan.format = ParseQuantizationFormat(ProfileName(name));
  EXT_ENFORCE_INVALID(!IsGgufQuantizationFormat(plan.format),
                      "GGML formats require native block storage, not portable parameters.");
  const bool ort = OrtBits(plan.format) != 0;
  if (ort) {
    const auto &field = GetField(root, 0, "parameters");
    EXT_ENFORCE_INVALID(field.has_constant() && field.constant().int64_data().size() == 2 &&
                            field.constant().int64_data(1) > 0 && shape.size() == 2,
                        "Invalid ORT Quantize parameters.");
    plan = MakeMatMulNBitsPlan(plan.format, shape[0], shape[1], field.constant().int64_data(1));
    EXT_ENFORCE_INVALID(ReconstructionType(name) == TensorProto::DOUBLE,
                        "ORT MatMulNBits does not define a v2 FLOAT reconstruction contract.");
    EXT_ENFORCE_INVALID(!parameters.codebooks && !parameters.permutation && !parameters.forward &&
                            !parameters.inverse && !parameters.outliers && !parameters.offsets,
                        "ORT Quantize does not accept codebooks, transforms, outliers or offsets.");
  } else {
    plan.permutation =
        IndexValues(parameters.permutation,
                    Extent(GetField(root, 1, "permutation"), TensorProto::INT64, 1), "permutation");
    const size_t n = Extent(GetField(root, 2, "forward"), TensorProto::DOUBLE, 2);
    EXT_ENFORCE_INVALID(n <= std::numeric_limits<uint32_t>::max(),
                        "Quantize transform is too large.");
    plan.transform_size = static_cast<uint32_t>(n);
    CheckTransformShape(parameters.forward, n, "forward");
    CheckTransformShape(parameters.inverse, n, "inverse");
    plan.forward = OptionalValues(parameters.forward);
    plan.inverse = OptionalValues(parameters.inverse);
    plan.outliers = IndexValues(parameters.outliers,
                                Extent(GetField(root, 4, "outlier_indices"), TensorProto::INT64, 1),
                                "outliers");
    const auto &blocks = GetField(root, 6, "blocks");
    EXT_ENFORCE_INVALID(blocks.has_type() && blocks.type().has_struct_type() &&
                            blocks.type().struct_type().has_structure(),
                        "Invalid Quantize block structure.");
    const auto &fields = blocks.type().struct_type().structure().field();
    size_t count = 0;
    for (size_t i = 1; i < fields.size(); ++i) {
      const auto &field = fields[i];
      EXT_ENFORCE_INVALID(field.has_type() && field.type().has_struct_type() &&
                              field.type().struct_type().has_array(),
                          "Invalid Quantize block run.");
      const auto &array = field.type().struct_type().array();
      EXT_ENFORCE_INVALID(array.element_type().has_struct_type() && array.dimension() > 0,
                          "Invalid Quantize block array.");
      auto layout = BlockParameters(array.element_type().struct_type());
      EXT_ENFORCE_INVALID(layout.bits >= 1 && layout.bits <= 16,
                          "Quantize block bits must be between 1 and 16.");
      EXT_ENFORCE_INVALID(layout.count > 0 &&
                              layout.count <= (value_count - count) / array.dimension(),
                          "Quantize blocks exceed the input size.");
      auto defaults = MakeQuantizationPlan(plan.format, layout.count, layout.count);
      auto block = defaults.runs[0].blocks[0];
      if (layout.method != QuantizationMethod::kCodebook)
        block.codebook.clear();
      block.zero_point = 0;
      if (layout.method == QuantizationMethod::kAffine)
        block.zero_point = layout.signed_codes ? 0 : double(uint32_t{1} << (layout.bits - 1));
      plan.runs.push_back(
          {layout, std::vector<QuantizationBlockParameters>(array.dimension(), block)});
      count += Product(layout.count, array.dimension());
    }
    EXT_ENFORCE_INVALID(count == value_count, "Quantize blocks must cover the input exactly.");
  }

  size_t block_count = 0, table_count = 0;
  for (const auto &run : plan.runs) {
    block_count += run.blocks.size();
    const size_t size = Product(run.blocks.size(), TableSize(run.layout));
    EXT_ENFORCE_INVALID(size <= std::numeric_limits<size_t>::max() - table_count,
                        "Quantize codebook size overflow.");
    table_count += size;
  }
  const auto scales = OptionalValues(parameters.scales);
  const auto zeros = OptionalValues(parameters.zero_points);
  const auto offsets = OptionalValues(parameters.offsets);
  const auto tables = OptionalValues(parameters.codebooks);
  CheckParameterCount(parameters.scales, scales, block_count, "scales");
  CheckParameterCount(parameters.zero_points, zeros, block_count, "zero_points");
  CheckParameterCount(parameters.offsets, offsets, block_count, "offsets");
  EXT_ENFORCE_INVALID(!parameters.codebooks || tables.size() == table_count,
                      "Quantize codebooks must cover every codebook block.");
  size_t index = 0, table_index = 0;
  for (auto &run : plan.runs)
    for (auto &block : run.blocks) {
      if (parameters.scales)
        block.scale = scales[scales.size() == 1 ? 0 : index];
      if (parameters.zero_points)
        block.zero_point = zeros[zeros.size() == 1 ? 0 : index];
      if (parameters.offsets)
        block.offset = offsets[offsets.size() == 1 ? 0 : index];
      const size_t size = TableSize(run.layout);
      if (parameters.codebooks)
        block.codebook.assign(tables.begin() + table_index, tables.begin() + table_index + size);
      EXT_ENFORCE_INVALID(block.codebook.size() == size,
                          "Quantize requires explicit codebooks for this layout.");
      if (!ort)
        ValidateBlock(run.layout, block);
      table_index += size;
      ++index;
    }
  if (!ort) {
    ValidatePlan(plan, value_count);
    std::string difference;
    EXT_ENFORCE_INVALID(root.Equals(Schema(plan), &difference),
                        "Quantize type does not match its versioned schema: ", difference);
  }
  return plan;
}

QuantizationPlan CalibratePlan(const Tensor &tensor, const StructTypeProto &root,
                               const QuantizationParameters &parameters) {
  auto values = FloatingValues(tensor);
  auto plan = PlanFromParameters(tensor.shape, values.size(), root, parameters);
  const bool ort = OrtBits(plan.format) != 0;
  if (!ort) {
    for (int64_t outlier : plan.outliers)
      values[outlier] = 0;
    if (!plan.permutation.empty()) {
      const auto original = values;
      for (size_t i = 0; i < values.size(); ++i)
        values[i] = original[plan.permutation[i]];
    }
    Transform(values, plan.forward, plan.transform_size);
  }
  if (!parameters.scales) {
    size_t position = 0;
    for (auto &run : plan.runs)
      for (auto &block : run.blocks) {
        if (ort) {
          const size_t groups = CeilDiv(tensor.shape[0], run.layout.count);
          const size_t column = position / groups, first = (position % groups) * run.layout.count;
          std::vector<double> group;
          for (size_t row = first;
               row < std::min<uint64_t>(first + run.layout.count, tensor.shape[0]); ++row)
            group.push_back(values[row * tensor.shape[1] + column]);
          block.scale = CalibratedScale(group, run.layout, block);
          ++position;
        } else {
          block.scale =
              CalibratedScale(std::span<const double>(values).subspan(position, run.layout.count),
                              run.layout, block);
          position += run.layout.count;
        }
      }
  }
  return plan;
}

} // namespace

RuntimeValue QuantizeTensor(const Tensor &tensor, const StructTypeProto &type,
                            const QuantizationParameters &parameters,
                            const StructTypeCatalogue &catalogue) {
  TypeProto declared;
  *declared.mutable_struct_type() = type;
  catalogue.ValidateType(declared);
  StructTypeProto root = catalogue.Resolve(type);
  root.clear_type_id();
  auto result = EncodeTensor(tensor, CalibratePlan(tensor, root, parameters));
  std::string difference;
  EXT_ENFORCE_INVALID(root.Equals(result.struct_type(), &difference),
                      "Quantize parameters do not match the requested storage type: ", difference);
  *result.mutable_struct_type() = type;
  catalogue.ValidateEncodedValue(result);
  return RuntimeValue(std::move(result));
}

const QuantizationParameterCatalogue::Entry &
QuantizationParameterCatalogue::Get(const std::string &name) const {
  auto found = entries_.find(name);
  EXT_ENFORCE_INVALID(found != entries_.end(), "Missing quantization parameter_ref: ", name);
  return found->second;
}

namespace {

template <typename Visitor>
void VisitSharedQuantizationParameters(const ModelProto &model, Visitor visit) {
  constexpr std::string_view prefix = "onnx_light.quantization.parameters:";
  bool has_parameters = false;
  for (const auto &annotation : model.graph().quantization_annotation())
    has_parameters |= annotation.tensor_name().value().starts_with(prefix);
  if (!has_parameters)
    return;
  StructTypeCatalogue types;
  types.Build(model);
  std::unordered_map<std::string, const TensorProto *> initializers;
  for (const auto &tensor : model.graph().initializer())
    EXT_ENFORCE_INVALID(initializers.emplace(tensor.name().value(), &tensor).second,
                        "Duplicate root initializer.");
  std::unordered_set<std::string> references;
  for (const auto &annotation : model.graph().quantization_annotation()) {
    const std::string name = annotation.tensor_name().value();
    if (!name.starts_with(prefix))
      continue;
    const std::string reference = name.substr(prefix.size());
    EXT_ENFORCE_INVALID(!reference.empty() && references.insert(reference).second,
                        "Empty or duplicate quantization parameter set.");
    std::unordered_map<std::string, const TensorProto *> tensors;
    for (const auto &mapping : annotation.quant_parameter_tensor_names()) {
      const std::string key = mapping.key().value();
      const auto found = initializers.find(mapping.value().value());
      EXT_ENFORCE_INVALID(found != initializers.end(),
                          "Missing shared parameter initializer: ", mapping.value().value());
      EXT_ENFORCE_INVALID(tensors.emplace(key, found->second).second,
                          "Duplicate shared parameter role: ", key);
      EXT_ENFORCE_INVALID(key == "storage_type" || key == "logical_type" || key == "scales" ||
                              key == "zero_points" || key == "offsets" || key == "codebooks" ||
                              key == "permutation" || key == "forward" || key == "inverse" ||
                              key == "outliers",
                          "Unknown shared parameter role: ", key);
    }
    EXT_ENFORCE_INVALID(tensors.contains("scales"), "Shared quantization requires fixed scales.");
    auto descriptor = [&](const char *role) {
      EXT_ENFORCE_INVALID(tensors.contains(role), "Missing shared parameter ", role);
      const auto &proto = *tensors.at(role);
      EXT_ENFORCE_INVALID(proto.data_location() != TensorProto::EXTERNAL,
                          "Shared descriptors must have inline storage.");
      auto tensor = TensorFromProto(proto);
      EXT_ENFORCE_INVALID(tensor.data_type == TensorProto::UINT8 && tensor.shape.size() == 1 &&
                              tensor.shape[0] == static_cast<int64_t>(tensor.size_bytes()),
                          "Shared descriptor must be a rank-one UINT8 tensor.");
      return std::string(reinterpret_cast<const char *>(tensor.bytes()), tensor.size_bytes());
    };
    QuantizationParameterCatalogue::Entry entry;
    EXT_ENFORCE_INVALID(entry.storage_type.ParseFromString(descriptor("storage_type")),
                        "Invalid shared storage_type descriptor.");
    EXT_ENFORCE_INVALID(entry.logical_type.ParseFromString(descriptor("logical_type")),
                        "Invalid shared logical_type descriptor.");
    TypeProto declared;
    *declared.mutable_struct_type() = entry.storage_type;
    types.ValidateType(declared);
    StructTypeProto resolved;
    resolved.ParseFromString(types.Resolve(entry.storage_type).SerializeAsString());
    entry.storage_type = std::move(resolved);
    entry.storage_type.clear_type_id();
    EXT_ENFORCE_INVALID(entry.logical_type.has_tensor_type() &&
                            entry.logical_type.tensor_type().has_shape(),
                        "Shared quantization requires a concrete tensor logical type.");
    const auto &logical = entry.logical_type.tensor_type();
    Shape shape;
    size_t count = 1;
    for (const auto &dim : logical.shape().dim()) {
      EXT_ENFORCE_INVALID(dim.has_dim_value() && dim.dim_value() >= 0,
                          "Shared quantization requires concrete dimensions.");
      shape.push_back(dim.dim_value());
      count = Product(count, dim.dim_value());
    }
    Product(count, FloatBytes(logical.elem_type()));
    visit(reference, entry, tensors, shape, count);
  }
}

size_t AddQuantizationBytes(size_t left, size_t right) {
  EXT_ENFORCE_INVALID(right <= std::numeric_limits<size_t>::max() - left,
                      "Shared quantization memory size overflow.");
  return left + right;
}

} // namespace

QuantizationParameterCatalogue::MemoryEstimate
QuantizationParameterCatalogue::EstimateMemory(const ModelProto &model) {
  MemoryEstimate estimate;
  VisitSharedQuantizationParameters(model, [&](const std::string &, Entry &entry,
                                               const auto &tensors, const Shape &shape,
                                               size_t value_count) {
    MemoryEstimate current;
    size_t indices = 0, numerical = 0;
    for (const auto &[role, tensor] : tensors) {
      if (role == "storage_type" || role == "logical_type")
        continue;
      size_t count = 1;
      for (int64_t dim : tensor->dims()) {
        EXT_ENFORCE_INVALID(dim >= 0, "Negative shared parameter dimension.");
        count = Product(count, dim);
      }
      // Owned tensors coexist with their double/int64 conversions.
      current.temporary_bytes =
          AddQuantizationBytes(current.temporary_bytes, Product(count, 2 * sizeof(double)));
      if (role == "permutation" || role == "outliers") {
        indices = std::max(indices, count);
        numerical = AddQuantizationBytes(numerical, Product(count, sizeof(int64_t)));
      } else if (role == "forward" || role == "inverse") {
        numerical = AddQuantizationBytes(numerical, Product(count, sizeof(double)));
      }
    }
    const auto &root = entry.storage_type;
    const std::string name = root.name().value();
    const auto format = ParseQuantizationFormat(ProfileName(name));
    EXT_ENFORCE_INVALID(!IsGgufQuantizationFormat(format),
                        "GGML formats do not accept portable shared parameters.");
    size_t blocks = 0, runs = 0, tables = 0, common = 0;
    if (OrtBits(format)) {
      const auto &parameters = GetField(root, 0, "parameters");
      EXT_ENFORCE_INVALID(parameters.has_constant() &&
                              parameters.constant().int64_data().size() == 2 &&
                              parameters.constant().int64_data(1) > 0,
                          "Invalid ORT Quantize parameters.");
      const OrtStorage storage(shape, entry.logical_type.tensor_type().elem_type(), format,
                               parameters.constant().int64_data(1),
                               entry.logical_type.tensor_type().elem_type());
      blocks = Product(storage.n, storage.groups);
      runs = 1;
      common = AddQuantizationBytes(storage.scale_bytes, storage.zero_bytes);
      current.temporary_bytes = AddQuantizationBytes(
          current.temporary_bytes, AddQuantizationBytes(Product(blocks, 2 * sizeof(double)),
                                                        Product(storage.groups, sizeof(uint32_t))));
      current.retained_bytes = 2 * sizeof(int64_t);
    } else {
      const auto &field = GetField(root, 6, "blocks");
      EXT_ENFORCE_INVALID(field.has_type() && field.type().has_struct_type() &&
                              field.type().struct_type().has_structure(),
                          "Invalid Quantize block structure.");
      const auto &fields = field.type().struct_type().structure().field();
      // Only one profile-default block is constructed, never the expanded run.
      const auto defaults = MakeQuantizationPlan(format, 1, 1);
      const size_t default_table = defaults.runs[0].blocks[0].codebook.size();
      size_t consumed = 0, largest_table = default_table;
      for (size_t i = 1; i < fields.size(); ++i) {
        const auto &run = fields[i];
        EXT_ENFORCE_INVALID(run.has_type() && run.type().has_struct_type() &&
                                run.type().struct_type().has_array(),
                            "Invalid Quantize block run.");
        const auto &array = run.type().struct_type().array();
        EXT_ENFORCE_INVALID(array.element_type().has_struct_type() && array.dimension() > 0,
                            "Invalid Quantize block array.");
        const auto layout = BlockParameters(array.element_type().struct_type());
        EXT_ENFORCE_INVALID(layout.count > 0 &&
                                layout.count <= (value_count - consumed) / array.dimension(),
                            "Quantize blocks exceed the input size.");
        consumed += Product(layout.count, array.dimension());
        blocks = AddQuantizationBytes(blocks, array.dimension());
        const size_t table = TableSize(layout);
        largest_table = std::max(largest_table, table);
        tables = AddQuantizationBytes(
            tables,
            Product(array.dimension(),
                    std::max(table, layout.method == QuantizationMethod::kCodebook ? default_table
                                                                                   : size_t{0})));
        ++runs;
      }
      EXT_ENFORCE_INVALID(consumed == value_count, "Quantize blocks must cover the input exactly.");
      common = AddQuantizationBytes(
          1, AddQuantizationBytes(numerical, Product(blocks, 3 * sizeof(double))));
      common = AddQuantizationBytes(common, Product(tables, sizeof(double)));
      // Validation sets, profile defaults and a replaced codebook can coexist.
      current.temporary_bytes = AddQuantizationBytes(
          current.temporary_bytes,
          AddQuantizationBytes(
              AddQuantizationBytes(Product(indices, 8 * sizeof(size_t)),
                                   sizeof(QuantizationRun) + sizeof(QuantizationBlockParameters)),
              Product(AddQuantizationBytes(2 * default_table, largest_table), sizeof(double))));
    }
    current.retained_bytes = AddQuantizationBytes(
        current.retained_bytes,
        AddQuantizationBytes(common,
                             AddQuantizationBytes(numerical, Product(tables, 2 * sizeof(double)))));
    current.retained_bytes = AddQuantizationBytes(
        current.retained_bytes, Product(blocks, sizeof(QuantizationBlockParameters)));
    current.retained_bytes =
        AddQuantizationBytes(current.retained_bytes, Product(runs, 2 * sizeof(QuantizationRun)));
    current.retained_bytes =
        AddQuantizationBytes(current.retained_bytes,
                             Product(OrtBits(format) ? size_t{1} : AddQuantizationBytes(blocks, 1),
                                     2 * sizeof(std::pair<size_t, size_t>)));
    estimate.retained_bytes = AddQuantizationBytes(estimate.retained_bytes, current.retained_bytes);
    estimate.temporary_bytes = std::max(estimate.temporary_bytes, current.temporary_bytes);
  });
  return estimate;
}

std::shared_ptr<const QuantizationParameterCatalogue>
QuantizationParameterCatalogue::Build(const ModelProto &model) {
  auto result = std::make_shared<QuantizationParameterCatalogue>();
  VisitSharedQuantizationParameters(model, [&](const std::string &reference, Entry &entry,
                                               const auto &tensors, const Shape &shape,
                                               size_t count) {
    const auto &logical = entry.logical_type.tensor_type();
    std::unordered_map<std::string, Tensor> owned;
    for (const auto &[key, proto] : tensors) {
      if (key == "storage_type" || key == "logical_type")
        continue;
      EXT_ENFORCE_INVALID(proto->data_location() != TensorProto::EXTERNAL || proto->is_raw_data(),
                          "Load external shared numerical parameters before execution.");
      owned.emplace(key, TensorFromProto(*proto));
    }
    auto optional = [&](const char *key) -> const Tensor * {
      auto found = owned.find(key);
      return found == owned.end() ? nullptr : &found->second;
    };
    QuantizationParameters parameters{optional("scales"),      optional("zero_points"),
                                      optional("offsets"),     optional("codebooks"),
                                      optional("permutation"), optional("forward"),
                                      optional("inverse"),     optional("outliers")};
    entry.plan = PlanFromParameters(shape, count, entry.storage_type, parameters);
    entry.local_type = MakeSharedQuantizationType(entry.storage_type);
    if (OrtBits(entry.plan.format)) {
      const auto packed = PrepareOrtParameters(shape, logical.elem_type(), entry.plan);
      const auto &storage = packed.storage;
      EXT_ENFORCE_INVALID(OrtSchema(storage, entry.plan.format).Equals(entry.storage_type),
                          "Shared parameters do not match the requested storage type.");
      entry.full_size = storage.total_bytes;
      entry.local_ranges.emplace_back(0, storage.weight_bytes);
      entry.common.resize(storage.total_bytes - storage.weight_bytes);
      ByteWriter common(entry.common);
      WriteOrtParameters(common, packed);
      common.Finish();
    } else {
      const auto &plan = entry.plan;
      entry.full_size = PayloadBytes(plan);
      size_t common_size = entry.full_size;
      auto local = [&](size_t offset, size_t size) {
        EXT_ENFORCE_INVALID(offset <= entry.full_size && size <= entry.full_size - offset &&
                                size <= common_size,
                            "Invalid shared payload geometry.");
        entry.local_ranges.emplace_back(offset, size);
        common_size -= size;
      };
      size_t offset = 1 + Product(plan.permutation.size(), 8) +
                      Product(plan.forward.size() + plan.inverse.size(), 8) +
                      Product(plan.outliers.size(), 8);
      local(offset, Product(plan.outliers.size(), 8));
      offset += Product(plan.outliers.size(), 8);
      for (const auto &run : plan.runs)
        for (const auto &block : run.blocks) {
          offset += 24 + Product(block.codebook.size(), 8);
          local(offset, CodeBytes(run.layout));
          offset += CodeBytes(run.layout);
        }
      EXT_ENFORCE_INVALID(offset == entry.full_size, "Invalid shared payload geometry.");
      entry.common.resize(common_size);
      ByteWriter common(entry.common);
      WritePortableParameters(common, plan);
      for (const auto &run : plan.runs)
        for (const auto &block : run.blocks)
          WriteBlockParameters(common, block);
      common.Finish();
    }
    result->entries_.emplace(reference, std::move(entry));
  });
  return result;
}

RuntimeValue QuantizeTensorShared(const Tensor &tensor, const StructTypeProto &type,
                                  const std::string &parameter_ref,
                                  std::shared_ptr<const QuantizationParameterCatalogue> parameters,
                                  const StructTypeCatalogue &catalogue) {
  EXT_ENFORCE_INVALID(parameters != nullptr, "Missing shared quantization parameter catalogue.");
  const auto &entry = parameters->Get(parameter_ref);
  TypeProto declared;
  *declared.mutable_struct_type() = type;
  catalogue.ValidateType(declared);
  StructTypeProto requested = catalogue.Resolve(type);
  requested.clear_type_id();
  EXT_ENFORCE_INVALID(requested.Equals(entry.storage_type),
                      "Quantize type is incompatible with shared parameters.");
  const auto &logical = entry.logical_type.tensor_type();
  EXT_ENFORCE_INVALID(tensor.data_type == logical.elem_type() &&
                          tensor.shape.size() == logical.shape().dim().size(),
                      "Quantize dtype or shape is incompatible with shared parameters.");
  for (size_t i = 0; i < tensor.shape.size(); ++i)
    EXT_ENFORCE_INVALID(tensor.shape[i] == logical.shape().dim(i).dim_value(),
                        "Quantize shape is incompatible with shared parameters.");
  auto full = EncodeTensor(tensor, entry.plan);
  EncodedValueProto compact;
  compact.set_name(tensor.name);
  compact.set_parameter_ref(parameter_ref);
  *compact.mutable_logical_type() = entry.logical_type;
  *compact.mutable_struct_type() = entry.local_type;
  auto &bytes = *compact.mutable_raw_data();
  bytes.resize(1 + entry.full_size - entry.common.size());
  bytes[0] = 0;
  size_t offset = 1;
  for (auto [first, size] : entry.local_ranges) {
    std::memcpy(bytes.data() + offset, full.raw_data().data() + first, size);
    offset += size;
  }
  catalogue.ValidateEncodedValue(compact);
  RuntimeValue result(std::move(compact));
  result.quantization_parameters = std::move(parameters);
  return result;
}

const QuantizationParameterCatalogue::Entry &
QuantizationParameterCatalogue::Validate(const EncodedValueProto &value,
                                         const StructTypeCatalogue &catalogue) const {
  catalogue.ValidateEncodedValue(value);
  EXT_ENFORCE_INVALID(value.has_parameter_ref(), "Missing shared quantization parameter_ref.");
  const auto &entry = Get(value.parameter_ref().value());
  StructTypeProto local_type;
  if (value.has_struct_type()) {
    local_type = catalogue.Resolve(value.struct_type());
    local_type.clear_type_id();
  }
  EXT_ENFORCE_INVALID(value.has_struct_type() && local_type.Equals(entry.local_type) &&
                          value.logical_type().Equals(entry.logical_type) &&
                          value.raw_data().size() == 1 + entry.full_size - entry.common.size() &&
                          value.raw_data()[0] == 0,
                      "Shared encoded value has incompatible type, shape, dtype or payload.");
  return entry;
}

EncodedValueProto MaterializeQuantizedValue(const EncodedValueProto &value,
                                            const QuantizationParameterCatalogue *parameters,
                                            const StructTypeCatalogue &catalogue) {
  EncodedValueProto result;
  if (!value.has_parameter_ref()) {
    catalogue.ValidateEncodedValue(value);
    result.ParseFromString(value.SerializeAsString());
    if (result.has_struct_type()) {
      *result.mutable_struct_type() = catalogue.Resolve(value.struct_type());
      result.mutable_struct_type()->clear_type_id();
    }
    return result;
  }
  EXT_ENFORCE_INVALID(parameters != nullptr, "Missing shared quantization parameter catalogue.");
  const auto &entry = parameters->Validate(value, catalogue);
  if (value.has_name())
    result.set_name(value.name().value());
  if (value.has_doc_string())
    result.set_doc_string(value.doc_string().value());
  *result.mutable_logical_type() = entry.logical_type;
  *result.mutable_struct_type() = entry.storage_type;
  auto &bytes = *result.mutable_raw_data();
  bytes.resize(entry.full_size);
  size_t full_offset = 0, common_offset = 0, local_offset = 1;
  for (auto [first, size] : entry.local_ranges) {
    const size_t common_size = first - full_offset;
    std::memcpy(bytes.data() + full_offset, entry.common.data() + common_offset, common_size);
    std::memcpy(bytes.data() + first, value.raw_data().data() + local_offset, size);
    common_offset += common_size;
    local_offset += size;
    full_offset = first + size;
  }
  std::memcpy(bytes.data() + full_offset, entry.common.data() + common_offset,
              entry.full_size - full_offset);
  catalogue.ValidateEncodedValue(result);
  return result;
}

EncodedValueProto MaterializeQuantizedValue(const RuntimeValue &value,
                                            const StructTypeCatalogue &catalogue) {
  return MaterializeQuantizedValue(value.Encoded(), value.quantization_parameters.get(), catalogue);
}

Tensor DequantizeTensor(const EncodedValueProto &value, const StructTypeCatalogue &catalogue,
                        RawBufferAllocator *allocator, int32_t output_dtype) {
  EXT_ENFORCE_INVALID(!value.has_parameter_ref(),
                      "Materialize shared parameters before decoding an EncodedValueProto.");
  if ((output_dtype == TensorProto::UNDEFINED || output_dtype == TensorProto::FLOAT) &&
      value.has_struct_type() &&
      catalogue.Resolve(value.struct_type()).name().value().starts_with(kGgufTypePrefix))
    return DequantizeGgufTensorPayload(value, kGgufDefaultMaxBytes, catalogue, allocator);
  const auto decoded = DecodeValues(value, catalogue);
  const int32_t type = output_dtype == TensorProto::UNDEFINED ? decoded.type : output_dtype;
  const size_t width = FloatBytes(type);
  Tensor result = MakeOutputTensor(
      type, decoded.shape,
      Product(std::visit([](const auto &values) { return values.size(); }, decoded.values), width),
      allocator);
  result.name = value.name().value();
  std::visit(
      [&](const auto &values) {
        for (size_t i = 0; i < values.size(); ++i) {
          auto *output = result.mutable_bytes() + i * width;
          WriteFloat(output, type, values[i]);
          if constexpr (std::endian::native == std::endian::big)
            std::reverse(output, output + width);
        }
      },
      decoded.values);
  return result;
}

Tensor DequantizeTensor(const RuntimeValue &value, const StructTypeCatalogue &catalogue,
                        RawBufferAllocator *allocator) {
  EXT_ENFORCE_INVALID(value.kind == RuntimeValue::Kind::kEncoded,
                      "Dequantization requires an encoded RuntimeValue.");
  if (value.Encoded().has_parameter_ref())
    return DequantizeTensor(MaterializeQuantizedValue(value, catalogue), {}, allocator);
  return DequantizeTensor(value.Encoded(), catalogue, allocator);
}

EncodedValueProto QuantizeTensorProto(const TensorProto &tensor, const QuantizationPlan &plan) {
  EXT_ENFORCE_INVALID(tensor.data_location() != TensorProto::EXTERNAL || tensor.is_raw_data(),
                      "Load external TensorProto data before quantization.");
  EncodedValueProto result = EncodeTensor(TensorFromProto(tensor), plan);
  if (!tensor.has_name())
    result.clear_name();
  if (tensor.has_doc_string())
    result.set_doc_string(tensor.doc_string().value());
  return result;
}

TensorProto DequantizeTensorProto(const EncodedValueProto &value,
                                  const StructTypeCatalogue &catalogue) {
  if (value.has_struct_type() &&
      catalogue.Resolve(value.struct_type()).name().value().starts_with(kGgufTypePrefix)) {
    const auto tensor = DequantizeGgufTensorPayload(value, kGgufDefaultMaxBytes, catalogue);
    TensorProto result;
    if (value.has_name())
      result.set_name(value.name().value());
    if (value.has_doc_string())
      result.set_doc_string(value.doc_string().value());
    result.set_data_type(TensorProto::FLOAT);
    for (const auto dim : tensor.shape)
      result.add_dims(dim);
    if constexpr (std::endian::native == std::endian::little) {
      result.set_raw_data(tensor.bytes(), tensor.size_bytes());
    } else {
      ByteWriter payload(*result.mutable_raw_data(), tensor.size_bytes());
      for (size_t i = 0; i < tensor.size_bytes(); i += sizeof(float))
        PutFloat(payload, Load<float>(tensor.bytes() + i), TensorProto::FLOAT);
      payload.Finish();
    }
    return result;
  }
  const auto decoded = DecodeValues(value, catalogue);
  TensorProto result;
  if (value.has_name())
    result.set_name(value.name().value());
  if (value.has_doc_string())
    result.set_doc_string(value.doc_string().value());
  result.set_data_type(decoded.type);
  for (int64_t dim : decoded.shape)
    result.add_dims(dim);
  const size_t width = FloatBytes(decoded.type);
  std::visit(
      [&](const auto &values) {
        ByteWriter payload(*result.mutable_raw_data(), Product(values.size(), width));
        for (auto number : values)
          PutFloat(payload, number, decoded.type);
        payload.Finish();
      },
      decoded.values);
  return result;
}

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
