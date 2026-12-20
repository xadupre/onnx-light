// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/tensor/include_tensor_kernels.h"

#include "onnx_core/runtime/kernels/cast_float8.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/cast_sub_byte.h"

#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/kernels/parallel_for.h"
#include "onnx_core/runtime/runtime_context.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {

namespace {

constexpr uint32_t kTuningAbi = 1;
constexpr int64_t kPortableParallelMinimum = core::runtime::kParallelForGrainSize;
constexpr std::array<int32_t, 28> kSupportedElementTypes = {
    static_cast<int32_t>(DataType::FLOAT),        static_cast<int32_t>(DataType::DOUBLE),
    static_cast<int32_t>(DataType::INT32),        static_cast<int32_t>(DataType::INT64),
    static_cast<int32_t>(DataType::INT8),         static_cast<int32_t>(DataType::UINT8),
    static_cast<int32_t>(DataType::INT16),        static_cast<int32_t>(DataType::UINT16),
    static_cast<int32_t>(DataType::BOOL),         static_cast<int32_t>(DataType::FLOAT16),
    static_cast<int32_t>(DataType::BFLOAT16),     static_cast<int32_t>(DataType::STRING),
    static_cast<int32_t>(DataType::FLOAT8E4M3FN), static_cast<int32_t>(DataType::FLOAT8E4M3FNUZ),
    static_cast<int32_t>(DataType::FLOAT8E5M2),   static_cast<int32_t>(DataType::FLOAT8E5M2FNUZ),
    static_cast<int32_t>(DataType::FLOAT8E8M0),   static_cast<int32_t>(DataType::INT4),
    static_cast<int32_t>(DataType::UINT4),        static_cast<int32_t>(DataType::INT2),
    static_cast<int32_t>(DataType::UINT2),        static_cast<int32_t>(DataType::FLOAT4E2M1),
    static_cast<int32_t>(DataType::FLOAT6E2M3),   static_cast<int32_t>(DataType::FLOAT6E3M2),
    static_cast<int32_t>(DataType::COMPLEX64),    static_cast<int32_t>(DataType::COMPLEX128),
    static_cast<int32_t>(DataType::UINT32),       static_cast<int32_t>(DataType::UINT64),
};
// Returns true when ``dtype`` is one of the numeric (non-STRING) element
// types supported by ``Cast``. Element bytes for these types live in
// ``Tensor::data``; their fixed element size is given by
// ``onnx_kernels::ElementSize``.
bool IsSupportedNumericCastDtype(int32_t dtype) {
  switch (static_cast<DataType>(dtype)) {
  case DataType::FLOAT:
  case DataType::DOUBLE:
  case DataType::INT32:
  case DataType::INT64:
  case DataType::INT8:
  case DataType::UINT8:
  case DataType::INT16:
  case DataType::UINT16:
  case DataType::UINT32:
  case DataType::BOOL:
  case DataType::FLOAT16:
  case DataType::BFLOAT16:
  case DataType::COMPLEX64:
  case DataType::COMPLEX128:
    return true;
  default:
    return false;
  }
}

// Float8 element types currently supported by ``kernel::Cast``. These types
// only round-trip against ``FLOAT`` / ``FLOAT16`` / ``BFLOAT16`` (matching
// what the upstream ONNX ``test_cast_<FROM>_to_<TO>`` node tests exercise
// for the floating-point 8-bit variants).
bool IsFloat8CastDtype(int32_t dtype) {
  switch (static_cast<DataType>(dtype)) {
  case DataType::FLOAT8E4M3FN:
  case DataType::FLOAT8E4M3FNUZ:
  case DataType::FLOAT8E5M2:
  case DataType::FLOAT8E5M2FNUZ:
  case DataType::FLOAT8E8M0:
    return true;
  default:
    return false;
  }
}

// Packed sub-byte dtypes currently supported by ``kernel::Cast``. INT4 / UINT4
// and the 4-bit floating-point variant FLOAT4E2M1 pack two elements per byte,
// INT2 / UINT2 four. Each type only round-trips against its supported
// partners (see :ref:`IsSupportedSubBytePair`), mirroring the upstream ONNX
// ``test_cast_<FROM>_to_<TO>`` coverage for these dtypes.
bool IsInt4CastDtype(int32_t dtype) {
  return static_cast<DataType>(dtype) == DataType::INT4 ||
         static_cast<DataType>(dtype) == DataType::UINT4;
}

bool IsInt2CastDtype(int32_t dtype) {
  return static_cast<DataType>(dtype) == DataType::INT2 ||
         static_cast<DataType>(dtype) == DataType::UINT2;
}

bool IsFloat4CastDtype(int32_t dtype) {
  return static_cast<DataType>(dtype) == DataType::FLOAT4E2M1;
}

bool IsFloat6CastDtype(int32_t dtype) {
  return static_cast<DataType>(dtype) == DataType::FLOAT6E2M3 ||
         static_cast<DataType>(dtype) == DataType::FLOAT6E3M2;
}

bool IsSubByteCastDtype(int32_t dtype) {
  return IsInt4CastDtype(dtype) || IsInt2CastDtype(dtype) || IsFloat4CastDtype(dtype) ||
         IsFloat6CastDtype(dtype);
}

bool IsSupportedCastDtype(int32_t dtype) {
  if (IsSupportedNumericCastDtype(dtype))
    return true;
  if (IsFloat8CastDtype(dtype))
    return true;
  if (IsSubByteCastDtype(dtype))
    return true;
  return static_cast<DataType>(dtype) == DataType::STRING;
}

// Float ↔ float8 round-trip. When ``saturate`` is true (default Cast
// attribute), overflow maps to the largest finite magnitude. When false,
// overflow maps to NaN (FN/FNUZ types) or infinity (E5M2).
std::uint8_t FloatToFloat8Bits(float v, int32_t to, bool saturate) {
  if (saturate) {
    switch (static_cast<DataType>(to)) {
    case DataType::FLOAT8E4M3FN:
      return FloatToFloat8E4M3FNBits(v);
    case DataType::FLOAT8E4M3FNUZ:
      return FloatToFloat8E4M3FNUZBits(v);
    case DataType::FLOAT8E5M2:
      return FloatToFloat8E5M2Bits(v);
    case DataType::FLOAT8E5M2FNUZ:
      return FloatToFloat8E5M2FNUZBits(v);
    case DataType::FLOAT8E8M0:
      return FloatToFloat8E8M0Bits(v);
    default:
      EXT_THROW_INVALID("kernel::Cast: unsupported float8 'to' dtype.");
    }
  } else {
    switch (static_cast<DataType>(to)) {
    case DataType::FLOAT8E4M3FN:
      return FloatToFloat8E4M3FNBitsNoSaturate(v);
    case DataType::FLOAT8E4M3FNUZ:
      return FloatToFloat8E4M3FNUZBitsNoSaturate(v);
    case DataType::FLOAT8E5M2:
      return FloatToFloat8E5M2BitsNoSaturate(v);
    case DataType::FLOAT8E5M2FNUZ:
      return FloatToFloat8E5M2FNUZBitsNoSaturate(v);
    case DataType::FLOAT8E8M0:
      return FloatToFloat8E8M0Bits(v); // E8M0 has no non-saturate variant
    default:
      EXT_THROW_INVALID("kernel::Cast: unsupported float8 'to' dtype.");
    }
  }
}

float Float8BitsToFloat(std::uint8_t bits, int32_t from) {
  switch (static_cast<DataType>(from)) {
  case DataType::FLOAT8E4M3FN:
    return Float8E4M3FNBitsToFloat(bits);
  case DataType::FLOAT8E4M3FNUZ:
    return Float8E4M3FNUZBitsToFloat(bits);
  case DataType::FLOAT8E5M2:
    return Float8E5M2BitsToFloat(bits);
  case DataType::FLOAT8E5M2FNUZ:
    return Float8E5M2FNUZBitsToFloat(bits);
  case DataType::FLOAT8E8M0:
    return Float8E8M0BitsToFloat(bits);
  default:
    EXT_THROW_INVALID("kernel::Cast: unsupported float8 'from' dtype.");
  }
}

// Returns true when ``(from, to)`` matches one of the supported sub-byte
// cast pairs: FLOAT/FLOAT16/BFLOAT16 ↔ {INT4,UINT4,INT2,UINT2,FLOAT4E2M1}
// and INT4 ↔ INT8 / UINT4 ↔ UINT8 / INT2 ↔ INT8 / UINT2 ↔ UINT8.
// FLOAT4E2M1 only round-trips against the floating-point partners.
bool IsSupportedSubBytePair(int32_t from, int32_t to) {
  const bool from_sub = IsSubByteCastDtype(from);
  const bool to_sub = IsSubByteCastDtype(to);
  if (!from_sub && !to_sub)
    return false;
  const auto sub = from_sub ? from : to;
  const auto other = from_sub ? to : from;
  const auto sub_dt = static_cast<DataType>(sub);
  const auto other_dt = static_cast<DataType>(other);
  if (other_dt == DataType::FLOAT || other_dt == DataType::FLOAT16 ||
      other_dt == DataType::BFLOAT16)
    return true;
  switch (sub_dt) {
  case DataType::INT4:
  case DataType::INT2:
    return other_dt == DataType::INT8;
  case DataType::UINT4:
  case DataType::UINT2:
    return other_dt == DataType::UINT8;
  default:
    return false;
  }
}

// Returns true for FLOAT, FLOAT16 and BFLOAT16 — the floating-point partner
// dtypes accepted by the FLOAT8* and sub-byte round-trip code paths.
bool IsAnyFloat(int32_t dtype) {
  switch (static_cast<DataType>(dtype)) {
  case DataType::FLOAT:
  case DataType::FLOAT16:
  case DataType::BFLOAT16:
    return true;
  default:
    return false;
  }
}

bool IsIntegerCastDtype(int32_t dtype) {
  switch (static_cast<DataType>(dtype)) {
  case DataType::INT8:
  case DataType::UINT8:
  case DataType::INT16:
  case DataType::UINT16:
  case DataType::INT32:
  case DataType::UINT32:
  case DataType::INT64:
  case DataType::BOOL:
    return true;
  default:
    return false;
  }
}

int64_t LoadAsInt64(const Tensor &x, int64_t i) {
  switch (static_cast<DataType>(x.data_type)) {
  case DataType::INT8:
    return x.AsInt8()[i];
  case DataType::UINT8:
    return x.AsUint8()[i];
  case DataType::INT16:
    return x.AsInt16()[i];
  case DataType::UINT16:
    return x.AsUint16()[i];
  case DataType::INT32:
    return x.AsInt32()[i];
  case DataType::UINT32:
    return x.AsUint32()[i];
  case DataType::INT64:
    return x.AsInt64()[i];
  case DataType::BOOL:
    return x.AsBool()[i] != 0 ? 1 : 0;
  default:
    EXT_THROW_INVALID("kernel::Cast: unsupported input dtype for integer load.");
  }
}

// Returns one numeric element of ``x`` (at flat index ``i``) converted to
// ``double``. Integer casts that need the low bits bypass this helper.
double LoadAsDouble(const Tensor &x, int64_t i) {
  switch (static_cast<DataType>(x.data_type)) {
  case DataType::FLOAT:
    return static_cast<double>(x.AsFloat()[i]);
  case DataType::DOUBLE:
    return x.AsDouble()[i];
  case DataType::INT32:
    return static_cast<double>(x.AsInt32()[i]);
  case DataType::INT64:
    return static_cast<double>(x.AsInt64()[i]);
  case DataType::INT8:
    return static_cast<double>(x.AsInt8()[i]);
  case DataType::UINT8:
    return static_cast<double>(x.AsUint8()[i]);
  case DataType::INT16:
    return static_cast<double>(x.AsInt16()[i]);
  case DataType::UINT16:
    return static_cast<double>(x.AsUint16()[i]);
  case DataType::UINT32:
    return static_cast<double>(x.AsUint32()[i]);
  case DataType::BOOL:
    return x.AsBool()[i] != 0 ? 1.0 : 0.0;
  case DataType::FLOAT16: {
    std::uint16_t bits;
    std::memcpy(&bits, x.bytes() + static_cast<size_t>(i) * sizeof(std::uint16_t), sizeof(bits));
    return static_cast<double>(Float16BitsToFloat(bits));
  }
  case DataType::BFLOAT16: {
    std::uint16_t bits;
    std::memcpy(&bits, x.bytes() + static_cast<size_t>(i) * sizeof(std::uint16_t), sizeof(bits));
    return static_cast<double>(Bfloat16BitsToFloat(bits));
  }
  case DataType::COMPLEX64: {
    float real;
    std::memcpy(&real, x.bytes() + static_cast<size_t>(i) * 2 * sizeof(real), sizeof(real));
    return static_cast<double>(real);
  }
  case DataType::COMPLEX128: {
    double real;
    std::memcpy(&real, x.bytes() + static_cast<size_t>(i) * 2 * sizeof(real), sizeof(real));
    return real;
  }
  default:
    EXT_THROW_INVALID("kernel::Cast: unsupported input dtype for numeric load.");
  }
}

// Rounds the integer significand directly to avoid a spurious tie through float32.
template <typename T> std::uint16_t IntegerToBfloat16Bits(T value) {
  const bool negative = value < T{0};
  // Use unsigned arithmetic so the magnitude of INT64_MIN is representable.
  const uint64_t bits = static_cast<uint64_t>(value);
  const uint64_t magnitude = negative ? uint64_t{0} - bits : bits;
  if (magnitude == 0)
    return 0;

  const int exponent = static_cast<int>(std::bit_width(magnitude)) - 1;
  uint64_t significand;
  if (exponent <= 7) {
    significand = magnitude << (7 - exponent);
  } else {
    const int shift = exponent - 7;
    significand = magnitude >> shift;
    const uint64_t half = uint64_t{1} << (shift - 1);
    const uint64_t remainder = magnitude - (significand << shift);
    significand += remainder > half || (remainder == half && (significand & 1) != 0);
  }
  // Subtract the implicit bit; a rounding carry then increments the exponent.
  return static_cast<std::uint16_t>((negative ? 0x8000 : 0) + ((exponent + 127) << 7) +
                                    (significand - 128));
}

// Writes the integer or floating-point value ``v`` into the numeric output
// buffer at flat index ``i``. For ``BOOL``, follows ONNX
// reference semantics: the value is true iff ``v`` is not zero (including
// NaN, which compares unequal to 0.0 and therefore maps to true).
//
// Narrowing casts to integer types route through ``int64_t`` so that
// out-of-range values (notably negative ``v`` cast to an unsigned target)
// produce a well-defined modular result on every supported platform. The
// raw ``static_cast<unsigned>(negative double)`` form is undefined
// behaviour in C++ and gives different results across compilers (e.g.
// gcc on Linux clamps to 0, while clang on macOS wraps), which previously
// caused mismatches against the ONNX runtime reference behaviour.
template <typename T> void StoreFromValue(Tensor &output, int64_t i, T v) {
  switch (static_cast<DataType>(output.data_type)) {
  case DataType::FLOAT:
    output.AsFloat()[i] = static_cast<float>(v);
    return;
  case DataType::DOUBLE:
    output.AsDouble()[i] = v;
    return;
  case DataType::INT32:
    output.AsInt32()[i] = static_cast<int32_t>(static_cast<int64_t>(v));
    return;
  case DataType::INT64:
    output.AsInt64()[i] = static_cast<int64_t>(v);
    return;
  case DataType::INT8:
    output.AsInt8()[i] = static_cast<int8_t>(static_cast<int64_t>(v));
    return;
  case DataType::UINT8:
    output.AsUint8()[i] = static_cast<uint8_t>(static_cast<int64_t>(v));
    return;
  case DataType::INT16:
    output.AsInt16()[i] = static_cast<int16_t>(static_cast<int64_t>(v));
    return;
  case DataType::UINT16:
    output.AsUint16()[i] = static_cast<uint16_t>(static_cast<int64_t>(v));
    return;
  case DataType::UINT32:
    output.AsUint32()[i] = static_cast<uint32_t>(static_cast<int64_t>(v));
    return;
  case DataType::BOOL:
    output.AsBool()[i] = (v != 0) ? uint8_t{1} : uint8_t{0};
    return;
  case DataType::FLOAT16: {
    // Float32 represents every integer in the finite float16 range exactly.
    const std::uint16_t bits = FloatToFloat16Bits(static_cast<float>(v));
    std::memcpy(output.mutable_bytes() + static_cast<size_t>(i) * sizeof(std::uint16_t), &bits,
                sizeof(bits));
    return;
  }
  case DataType::BFLOAT16: {
    std::uint16_t bits;
    if constexpr (std::is_integral_v<T>) {
      bits = IntegerToBfloat16Bits(v);
    } else {
      bits = FloatToBfloat16Bits(static_cast<float>(v));
    }
    std::memcpy(output.mutable_bytes() + static_cast<size_t>(i) * sizeof(std::uint16_t), &bits,
                sizeof(bits));
    return;
  }
  case DataType::COMPLEX64: {
    const float parts[2] = {static_cast<float>(v), 0.0f};
    std::memcpy(output.mutable_bytes() + static_cast<size_t>(i) * sizeof(parts), parts,
                sizeof(parts));
    return;
  }
  case DataType::COMPLEX128: {
    const double parts[2] = {static_cast<double>(v), 0.0};
    std::memcpy(output.mutable_bytes() + static_cast<size_t>(i) * sizeof(parts), parts,
                sizeof(parts));
    return;
  }
  default:
    EXT_THROW_INVALID("kernel::Cast: unsupported output dtype for numeric store.");
  }
}

// Formats a finite floating-point value using the ``%.8g`` printf format
// (8 significant digits, matching NumPy's default and onnxruntime's
// ``CastToString`` behaviour). NaN and +/-infinity follow onnxruntime's
// uppercase ``NaN`` / ``INF`` / ``-INF`` spellings so cast-to-string
// round-trips through external reference implementations.
std::string FloatToOrtString(double v) {
  if (std::isnan(v)) {
    return "NaN";
  }
  if (std::isinf(v)) {
    return v < 0.0 ? "-INF" : "INF";
  }
  char buffer[64];
  std::snprintf(buffer, sizeof(buffer), "%.8g", v);
  return std::string(buffer);
}

// Converts one numeric element of ``x`` to its canonical decimal string
// representation. Floating-point values use ``%.8g`` (NumPy default /
// onnxruntime-compatible) with ``NaN``/``INF``/``-INF`` for the
// non-finite cases; ``BOOL`` becomes "1" or "0" so it round-trips
// through the numeric parse path.
std::string ElementToString(const Tensor &x, int64_t i) {
  switch (static_cast<DataType>(x.data_type)) {
  case DataType::FLOAT:
    return FloatToOrtString(static_cast<double>(x.AsFloat()[i]));
  case DataType::DOUBLE:
    return FloatToOrtString(x.AsDouble()[i]);
  case DataType::INT32:
    return std::to_string(x.AsInt32()[i]);
  case DataType::INT64:
    return std::to_string(x.AsInt64()[i]);
  case DataType::INT8:
    return std::to_string(static_cast<int32_t>(x.AsInt8()[i]));
  case DataType::UINT8:
    return std::to_string(static_cast<uint32_t>(x.AsUint8()[i]));
  case DataType::INT16:
    return std::to_string(static_cast<int32_t>(x.AsInt16()[i]));
  case DataType::UINT16:
    return std::to_string(static_cast<uint32_t>(x.AsUint16()[i]));
  case DataType::UINT32:
    return std::to_string(x.AsUint32()[i]);
  case DataType::BOOL:
    return x.AsBool()[i] != 0 ? std::string("1") : std::string("0");
  case DataType::FLOAT16:
  case DataType::BFLOAT16:
    return FloatToOrtString(LoadAsDouble(x, i));
  default:
    EXT_THROW_INVALID("kernel::Cast: unsupported input dtype for string conversion.");
  }
}

// Parses ``s`` using the same accepted grammar and prefix semantics as the
// previous ``std::stod`` implementation, but without exceptions in the probing
// path. ``std::strtod`` keeps the historic behaviour we need here: it skips
// leading whitespace, accepts prefix parses with trailing text, and recognises
// hexadecimal floats, ``inf``/``infinity`` spellings, and ``nan(payload)``.
// This intentionally remains locale-sensitive because forcing a C-locale parse
// would change the old ``std::stod`` contract for callers that rely on the
// process locale.
bool TryParseAsDouble(const std::string &text, double &value) {
  const char *const begin = text.c_str();
  char *end = nullptr;
  errno = 0;
  value = std::strtod(begin, &end);
  if (end == begin) {
    return false;
  }
  return errno != ERANGE;
}

double ParseAsDouble(const std::string &s) {
  double value = 0.0;
  if (!TryParseAsDouble(s, value)) {
    EXT_THROW_INVALID("kernel::Cast: cannot parse string '", s, "' as a numeric value.");
  }
  return value;
}

} // namespace

Cast::Cast(const KernelContext &ctx)
    : ParallelTunableKernel(ctx, "Cast", kSupportedElementTypes, kPortableParallelMinimum,
                            kTuningAbi) {}

ONNX_LIGHT_REGISTER_PARALLEL_TUNING_SCHEMA(Cast)

Tensor Cast::operator()(const Tensor &x, int32_t to, RuntimeContext *rt) const {
  return (*this)(x, to, true, rt);
}

Tensor Cast::operator()(const Tensor &x, int32_t to, bool saturate, RuntimeContext *rt) const {
  EXT_ENFORCE_INVALID(
      IsSupportedCastDtype(to), "kernel::Cast: unsupported 'to' dtype ", std::to_string(to),
      " (supported: FLOAT, DOUBLE, INT32, INT64, INT8, UINT8, "
      "INT16, UINT16, UINT32, BOOL, STRING, FLOAT16, BFLOAT16, FLOAT8E4M3FN, FLOAT8E4M3FNUZ, "
      "FLOAT8E5M2, FLOAT8E5M2FNUZ, FLOAT8E8M0, FLOAT4E2M1, FLOAT6E2M3, FLOAT6E3M2, "
      "INT4, UINT4, INT2, UINT2, COMPLEX64, COMPLEX128).");
  if (x.is_device_resident()) {
    EXT_ENFORCE_INVALID(x.data_type == to,
                        "kernel::Cast: conversion requires element access on device '",
                        core::symbolic::DeviceName(x.device()), "'.");
    Tensor out = x.BorrowView();
    out.name.clear();
    return out;
  }
  if (static_cast<DataType>(to) == DataType::STRING) {
    // ``STRING`` elements live in ``string_data`` rather than the raw byte
    // buffer, so the allocator-backed buffer carries zero bytes; routing it
    // through ``MakeOutputTensor`` keeps the returned tensor allocator-backed
    // for consistency with the numeric path below.
    Tensor out = (rt ? rt->MakeHostOutputTensor(0, to, x.shape, /*n_bytes=*/0)
                     : MakeOutputTensor(to, x.shape, /*n_bytes=*/0, nullptr));
    out.string_data.assign(static_cast<size_t>(x.element_count()), std::string());
    (*this)(x, to, saturate, out);
    return out;
  }
  const size_t out_bytes = PackedByteSize(to, x.element_count());
  const size_t out_n_bytes = out_bytes;
  Tensor out = (rt ? rt->MakeHostOutputTensor(0, to, x.shape, out_n_bytes)
                   : MakeOutputTensor(to, x.shape, out_n_bytes, nullptr));
  (*this)(x, to, saturate, out);
  return out;
}

void Cast::operator()(const Tensor &x, int32_t to, Tensor &output) const {
  (*this)(x, to, true, output);
}

void Cast::operator()(const Tensor &x, int32_t to, bool saturate, Tensor &output) const {
  const bool from_uint64 = x.data_type == DataType::UINT64;
  const bool to_float = IsAnyFloat(to);
  EXT_ENFORCE_INVALID(
      IsSupportedCastDtype(x.data_type) || (from_uint64 && to_float),
      "kernel::Cast: unsupported input dtype ", std::to_string(x.data_type),
      " (supported: FLOAT, DOUBLE, INT32, INT64, INT8, UINT8, "
      "INT16, UINT16, UINT32, BOOL, STRING, FLOAT16, BFLOAT16, FLOAT8E4M3FN, FLOAT8E4M3FNUZ, "
      "FLOAT8E5M2, FLOAT8E5M2FNUZ, FLOAT8E8M0, FLOAT4E2M1, FLOAT6E2M3, FLOAT6E3M2, "
      "INT4, UINT4, INT2, UINT2, COMPLEX64, COMPLEX128; UINT64 only to FLOAT, FLOAT16, "
      "or BFLOAT16).");
  EXT_ENFORCE_INVALID(
      IsSupportedCastDtype(to), "kernel::Cast: unsupported 'to' dtype ", std::to_string(to),
      " (supported: FLOAT, DOUBLE, INT32, INT64, INT8, UINT8, "
      "INT16, UINT16, UINT32, BOOL, STRING, FLOAT16, BFLOAT16, FLOAT8E4M3FN, FLOAT8E4M3FNUZ, "
      "FLOAT8E5M2, FLOAT8E5M2FNUZ, FLOAT8E8M0, FLOAT4E2M1, FLOAT6E2M3, FLOAT6E3M2, "
      "INT4, UINT4, INT2, UINT2, COMPLEX64, COMPLEX128).");
  EXT_ENFORCE_INVALID(output.data_type == to,
                      "kernel::Cast preallocated output dtype must match 'to'.");
  EXT_ENFORCE_INVALID(output.shape == x.shape,
                      "kernel::Cast preallocated output shape must match input shape.");
  const int64_t n = x.element_count();

  const bool to_string = static_cast<DataType>(to) == DataType::STRING;
  const bool from_string = static_cast<DataType>(x.data_type) == DataType::STRING;
  const bool to_float8 = IsFloat8CastDtype(to);
  const bool from_float8 = IsFloat8CastDtype(x.data_type);
  const bool to_sub_byte = IsSubByteCastDtype(to);
  const bool from_sub_byte = IsSubByteCastDtype(x.data_type);
  const bool to_complex = to == DataType::COMPLEX64 || to == DataType::COMPLEX128;
  const bool from_complex =
      x.data_type == DataType::COMPLEX64 || x.data_type == DataType::COMPLEX128;
  EXT_ENFORCE_INVALID(!(from_complex || to_complex) ||
                          (!from_string && !to_string && !from_float8 && !to_float8 &&
                           !from_sub_byte && !to_sub_byte),
                      "kernel::Cast: unsupported complex cast pair.");

  if (x.data_type == to && (to_sub_byte || to_float8)) {
    const size_t expected_bytes = PackedByteSize(to, n);
    EXT_ENFORCE_INVALID(output.size_bytes() == expected_bytes && x.size_bytes() == expected_bytes,
                        "kernel::Cast preallocated output buffer has unexpected size in bytes.");
    if (expected_bytes > 0)
      std::memcpy(output.mutable_bytes(), x.bytes(), expected_bytes);
    return;
  }

  // Sub-byte (INT4 / UINT4 / INT2 / UINT2) dtypes only round-trip against
  // ``FLOAT`` and their companion whole-byte integer (``INT8`` for the
  // signed variants, ``UINT8`` for the unsigned variants). Cross-casting
  // against any other dtype is rejected up front rather than silently
  // routed through ``double``.
  if (from_sub_byte || to_sub_byte) {
    EXT_ENFORCE_INVALID(IsSupportedSubBytePair(x.data_type, to),
                        "kernel::Cast: unsupported sub-byte cast pair.");
    const size_t expected_bytes = PackedByteSize(to, n);
    EXT_ENFORCE_INVALID(output.size_bytes() == expected_bytes,
                        "kernel::Cast preallocated output buffer has unexpected size in bytes.");
    if (to_sub_byte) {
      // Adjacent elements share destination bytes, so per-element parallel writes would race.
      // Reset trailing padding bytes so the unused nibble / bit-pair stays
      // zero regardless of the previous buffer contents. Allocator-backed
      // tensors keep their bytes outside ``output.data``, so drive the clear
      // off ``size_bytes()`` / ``mutable_bytes()`` rather than ``data``.
      if (output.size_bytes() > 0) {
        std::memset(output.mutable_bytes(), 0, output.size_bytes());
      }
      const auto to_dt = static_cast<DataType>(to);
      uint8_t *dst = output.mutable_bytes();
      const auto from_dt_ = static_cast<DataType>(x.data_type);
      if (from_dt_ == DataType::FLOAT || from_dt_ == DataType::FLOAT16 ||
          from_dt_ == DataType::BFLOAT16) {
        for (int64_t i = 0; i < n; ++i) {
          const float src_v = static_cast<float>(LoadAsDouble(x, i));
          std::uint8_t v = 0;
          switch (to_dt) {
          case DataType::INT4:
            v = FloatToInt4Nibble(src_v);
            Write4BitElement(dst, i, v);
            break;
          case DataType::UINT4:
            v = FloatToUint4Nibble(src_v);
            Write4BitElement(dst, i, v);
            break;
          case DataType::INT2:
            v = FloatToInt2Bits(src_v);
            Write2BitElement(dst, i, v);
            break;
          case DataType::UINT2:
            v = FloatToUint2Bits(src_v);
            Write2BitElement(dst, i, v);
            break;
          case DataType::FLOAT4E2M1:
            v = FloatRoundToFloat4E2M1Nibble(src_v);
            Write4BitElement(dst, i, v);
            break;
          case DataType::FLOAT6E2M3:
          case DataType::FLOAT6E3M2:
            v = FloatToFloat6Bits(src_v, to_dt);
            Write6BitElement(dst, i, v);
            break;
          default:
            EXT_THROW_INVALID("kernel::Cast: unsupported sub-byte 'to' dtype.");
          }
        }
      } else if (from_dt_ == DataType::INT8) {
        const int8_t *src = x.AsInt8();
        for (int64_t i = 0; i < n; ++i) {
          if (to_dt == DataType::INT4) {
            const int v = std::max(-8, std::min(7, static_cast<int>(src[i])));
            Write4BitElement(dst, i, static_cast<std::uint8_t>(v & 0x0F));
          } else if (to_dt == DataType::INT2) {
            const int v = std::max(-2, std::min(1, static_cast<int>(src[i])));
            Write2BitElement(dst, i, static_cast<std::uint8_t>(v & 0x03));
          } else {
            EXT_THROW_INVALID("kernel::Cast: unsupported sub-byte 'to' dtype from INT8.");
          }
        }
      } else if (static_cast<DataType>(x.data_type) == DataType::UINT8) {
        const uint8_t *src = x.AsUint8();
        for (int64_t i = 0; i < n; ++i) {
          if (to_dt == DataType::UINT4) {
            const unsigned v = std::min(15u, static_cast<unsigned>(src[i]));
            Write4BitElement(dst, i, static_cast<std::uint8_t>(v & 0x0Fu));
          } else if (to_dt == DataType::UINT2) {
            const unsigned v = std::min(3u, static_cast<unsigned>(src[i]));
            Write2BitElement(dst, i, static_cast<std::uint8_t>(v & 0x03u));
          } else {
            EXT_THROW_INVALID("kernel::Cast: unsupported sub-byte 'to' dtype from UINT8.");
          }
        }
      } else {
        EXT_THROW_INVALID("kernel::Cast: unsupported sub-byte 'from' dtype.");
      }
    } else {
      const uint8_t *src = x.bytes();
      const auto from_dt = static_cast<DataType>(x.data_type);
      const auto to_dt = static_cast<DataType>(to);
      // FLOAT4E2M1 decodes to a non-integer real value; route through a
      // separate float path so 0.5/1.5/etc. survive the conversion.
      if (from_dt == DataType::FLOAT4E2M1 || IsFloat6CastDtype(x.data_type)) {
        ParallelFor(
            n, tuning().parallel_minimum_elements,
            [&](int64_t begin, int64_t end) {
              for (int64_t i = begin; i < end; ++i) {
                const float fv = from_dt == DataType::FLOAT4E2M1
                                     ? Float4E2M1NibbleToFloat(Read4BitElement(src, i))
                                     : Float6BitsToFloat(Read6BitElement(src, i), from_dt);
                switch (to_dt) {
                case DataType::FLOAT:
                  output.AsFloat()[i] = fv;
                  break;
                case DataType::FLOAT16:
                case DataType::BFLOAT16:
                  StoreFromValue(output, i, static_cast<double>(fv));
                  break;
                default:
                  EXT_THROW_INVALID("kernel::Cast: unsupported 'to' dtype from FLOAT4E2M1.");
                }
              }
            },
            "Cast");
        return;
      }
      ParallelFor(
          n, tuning().parallel_minimum_elements,
          [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
              // Read the unpacked sub-byte value (sign-extended into ``int``).
              int value = 0;
              switch (from_dt) {
              case DataType::INT4:
                value = static_cast<int>(Int4NibbleToInt8(Read4BitElement(src, i)));
                break;
              case DataType::UINT4:
                value = static_cast<int>(Uint4NibbleToUint8(Read4BitElement(src, i)));
                break;
              case DataType::INT2:
                value = static_cast<int>(Int2BitsToInt8(Read2BitElement(src, i)));
                break;
              case DataType::UINT2:
                value = static_cast<int>(Uint2BitsToUint8(Read2BitElement(src, i)));
                break;
              default:
                EXT_THROW_INVALID("kernel::Cast: unsupported sub-byte 'from' dtype.");
              }
              switch (to_dt) {
              case DataType::FLOAT:
                output.AsFloat()[i] = static_cast<float>(value);
                break;
              case DataType::FLOAT16:
              case DataType::BFLOAT16:
                StoreFromValue(output, i, static_cast<double>(value));
                break;
              case DataType::INT8:
                output.AsInt8()[i] = static_cast<int8_t>(value);
                break;
              case DataType::UINT8:
                output.AsUint8()[i] = static_cast<uint8_t>(value);
                break;
              default:
                EXT_THROW_INVALID("kernel::Cast: unsupported sub-byte 'to' dtype.");
              }
            }
          },
          "Cast");
    }
    return;
  }

  // Float8 dtypes round-trip against ``FLOAT`` and the half-precision
  // floating-point dtypes (``FLOAT16`` / ``BFLOAT16``) in this reference
  // kernel (matching the upstream ONNX ``test_cast`` coverage that
  // ``kernel::Cast`` mirrors). FLOAT8E8M0 also accepts DOUBLE input to
  // preserve exponent-boundary precision. Other pairs are rejected up front.
  if (from_float8 || to_float8) {
    EXT_ENFORCE_INVALID(
        (from_float8 && IsAnyFloat(to)) ||
            (to_float8 &&
             (IsAnyFloat(x.data_type) || (to == static_cast<int32_t>(DataType::FLOAT8E8M0) &&
                                          x.data_type == static_cast<int32_t>(DataType::DOUBLE)))),
        "kernel::Cast: FLOAT8* dtypes only round-trip against FLOAT, FLOAT16 "
        "or BFLOAT16 (DOUBLE is supported for FLOAT8E8M0 output).");
    const size_t expected_bytes =
        static_cast<size_t>(n) * (to_float8 ? size_t{1} : ElementSize(to));
    EXT_ENFORCE_INVALID(output.size_bytes() == expected_bytes,
                        "kernel::Cast preallocated output buffer has unexpected size in bytes.");
    if (to_float8) {
      uint8_t *dst = output.mutable_bytes();
      ParallelFor(
          n, tuning().parallel_minimum_elements,
          [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
              if (to == static_cast<int32_t>(DataType::FLOAT8E8M0) &&
                  x.data_type == static_cast<int32_t>(DataType::DOUBLE)) {
                dst[i] = FloatToFloat8E8M0Bits(x.AsDouble()[i]);
              } else {
                const float v = static_cast<float>(LoadAsDouble(x, i));
                dst[i] = FloatToFloat8Bits(v, to, saturate);
              }
            }
          },
          "Cast");
    } else {
      const uint8_t *src = x.bytes();
      ParallelFor(
          n, tuning().parallel_minimum_elements,
          [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
              const float v = Float8BitsToFloat(src[i], x.data_type);
              StoreFromValue(output, i, static_cast<double>(v));
            }
          },
          "Cast");
    }
    return;
  }

  if (to_string) {
    EXT_ENFORCE_INVALID(static_cast<int64_t>(output.string_data.size()) == n,
                        "kernel::Cast preallocated STRING output must have one entry per element.");
    if (from_string) {
      output.string_data = x.string_data;
      return;
    }
    ParallelFor(
        n, tuning().parallel_minimum_elements,
        [&](int64_t begin, int64_t end) {
          for (int64_t i = begin; i < end; ++i) {
            output.string_data[static_cast<size_t>(i)] = ElementToString(x, i);
          }
        },
        "Cast");
    return;
  }

  const size_t out_elem = ElementSize(to);
  const size_t expected_bytes = static_cast<size_t>(n) * out_elem;
  EXT_ENFORCE_INVALID(output.size_bytes() == expected_bytes,
                      "kernel::Cast preallocated output buffer has unexpected size in bytes.");

  if (from_string) {
    EXT_ENFORCE_INVALID(static_cast<int64_t>(x.string_data.size()) == n,
                        "kernel::Cast STRING input must have one entry per element.");
    if (n < tuning().parallel_minimum_elements || n == 1) {
      for (int64_t i = 0; i < n; ++i) {
        StoreFromValue(output, i, ParseAsDouble(x.string_data[static_cast<size_t>(i)]));
      }
    } else {
      std::atomic<int64_t> first_invalid{n};
      ParallelFor(
          n, tuning().parallel_minimum_elements,
          [&](int64_t begin, int64_t end) {
            for (int64_t i = begin; i < end; ++i) {
              double value = 0.0;
              if (TryParseAsDouble(x.string_data[static_cast<size_t>(i)], value)) {
                StoreFromValue(output, i, value);
              } else {
                int64_t previous = first_invalid.load(std::memory_order_relaxed);
                while (i < previous && !first_invalid.compare_exchange_weak(
                                           previous, i, std::memory_order_relaxed)) {
                }
              }
            }
          },
          "Cast");
      if (const int64_t invalid = first_invalid.load(std::memory_order_relaxed); invalid < n)
        EXT_THROW_INVALID("kernel::Cast: cannot parse string '",
                          x.string_data[static_cast<size_t>(invalid)], "' as a numeric value.");
    }
    return;
  }

  // Fast path: identity cast — bitwise copy when input and output dtypes
  // match. This matches the ONNX semantics for ``to == input dtype`` and
  // avoids a needless double round-trip.
  if (x.data_type == to) {
    if (x.size_bytes() > 0) {
      std::memcpy(output.mutable_bytes(), x.bytes(), x.size_bytes());
    }
    return;
  }

  if (from_complex && to_complex) {
    const size_t input_part_size = ElementSize(x.data_type) / 2;
    const size_t output_part_size = ElementSize(to) / 2;
    ParallelFor(
        n, tuning().parallel_minimum_elements,
        [&](int64_t begin, int64_t end) {
          for (int64_t i = begin; i < end; ++i) {
            for (size_t part = 0; part < 2; ++part) {
              double value;
              if (x.data_type == DataType::COMPLEX64) {
                float source;
                std::memcpy(&source,
                            x.bytes() + (static_cast<size_t>(i) * 2 + part) * input_part_size,
                            input_part_size);
                value = source;
              } else {
                std::memcpy(&value,
                            x.bytes() + (static_cast<size_t>(i) * 2 + part) * input_part_size,
                            input_part_size);
              }
              if (to == DataType::COMPLEX64) {
                const float target = static_cast<float>(value);
                std::memcpy(output.mutable_bytes() +
                                (static_cast<size_t>(i) * 2 + part) * output_part_size,
                            &target, output_part_size);
              } else {
                std::memcpy(output.mutable_bytes() +
                                (static_cast<size_t>(i) * 2 + part) * output_part_size,
                            &value, output_part_size);
              }
            }
          }
        },
        "Cast");
    return;
  }

  if (from_uint64) {
    EXT_ENFORCE_INVALID(x.size_bytes() == PackedByteSize(x.data_type, n) &&
                            output.size_bytes() == PackedByteSize(to, n),
                        "kernel::Cast: unexpected buffer size in bytes.");
  }
  const bool integer_cast = IsIntegerCastDtype(x.data_type) && (IsIntegerCastDtype(to) || to_float);
  ParallelFor(
      n, tuning().parallel_minimum_elements,
      [&](int64_t begin, int64_t end) {
        for (int64_t i = begin; i < end; ++i) {
          if (from_uint64) {
            StoreFromValue(output, i, x.AsUint64()[i]);
          } else if (integer_cast) {
            StoreFromValue(output, i, LoadAsInt64(x, i));
          } else {
            StoreFromValue(output, i, LoadAsDouble(x, i));
          }
        }
      },
      "Cast");
}

void Cast::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputCount(node, 1);
  RequireOutputCount(node, 1);
  const Tensor &x = GetInput(node, 0, rt);
  const int32_t to = static_cast<int32_t>(GetAttributeIntOrDefault(node, "to", -1));
  EXT_ENFORCE_INVALID(!(to < 0), "RunNode: Cast requires INT attribute 'to'.");
  const bool saturate = GetAttributeIntOrDefault(node, "saturate", 1) != 0;
  SetOutput(node, 0, (*this)(x, to, saturate, &rt), rt);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
