// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/kernels/cast_float8.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/parallel_for.h"
#include "onnx_extensions/kernels/kernel_run_helpers.h"
#include "onnx_extensions/kernels/kernels/quantization/include_quantization_kernels.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <limits>

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel {
namespace {

using Method = BlockQuantizationScaleMethod;
using Real = long double;

template <typename T> T Load(const Tensor &tensor, int64_t i) {
  T value;
  std::memcpy(&value, tensor.bytes() + i * sizeof(T), sizeof(T));
  return value;
}

template <typename T> void Store(Tensor &tensor, int64_t i, T value) {
  std::memcpy(tensor.mutable_bytes() + i * sizeof(T), &value, sizeof(T));
}

double Read(const Tensor &tensor, int64_t i) {
  switch (tensor.data_type) {
  case TensorProto::FLOAT:
    return Load<float>(tensor, i);
  case TensorProto::DOUBLE:
    return Load<double>(tensor, i);
  case TensorProto::FLOAT16:
    return Float16BitsToFloat(Load<uint16_t>(tensor, i));
  case TensorProto::BFLOAT16:
    return Bfloat16BitsToFloat(Load<uint16_t>(tensor, i));
  default:
    EXT_THROW_INVALID("Expected a floating-point block quantization input.");
  }
}

void CheckStorage(const Tensor &tensor) {
  const auto count = tensor.shape.product(0, tensor.shape.size(), "block quantization");
  EXT_ENFORCE_INVALID(!tensor.is_device_resident() &&
                          tensor.size_bytes() == PackedByteSize(tensor.data_type, count),
                      "Block quantization requires valid host tensor storage.");
}

void CheckFloatInput(const Tensor &tensor) {
  EXT_ENFORCE_INVALID(IsBlockQuantizationInput(tensor.data_type),
                      "Block quantization requires FLOAT, DOUBLE, FLOAT16 or BFLOAT16 inputs.");
  CheckStorage(tensor);
}

int64_t Product(int64_t a, int64_t b) {
  EXT_ENFORCE_INVALID(a >= 0 && b >= 0 && (a == 0 || b <= std::numeric_limits<int64_t>::max() / a),
                      "Block quantization shape is too large.");
  return a * b;
}

bool HasOutput(const NodeProto &node, int index) {
  return node.output_size() > index && !node.output(index).empty();
}

int RoundCode(Real value, int maximum) {
  const double v = static_cast<double>(std::clamp(value, Real{0}, static_cast<Real>(maximum)));
  const int low = static_cast<int>(v);
  return low + (v - low > 0.5 || (v - low == 0.5 && low % 2));
}

// Rounds the exact real value / scale + zero half to even, then clamps it. Scales have at most
// 24 significant bits, so the tie product is exact and the residual sign decides the rounding
// on every platform, independently of long double precision.
int ExactRoundCode(double value, double scale, int zero, int maximum) {
  const double approx = std::clamp(value / scale + zero, -1.0, maximum + 1.0);
  const double low = std::floor(approx);
  const double residual = value - (low + 0.5 - zero) * scale;
  const double side = scale > 0 ? residual : -residual;
  const bool odd = static_cast<int64_t>(low) % 2 != 0;
  const int code = static_cast<int>(low) + (side > 0 || (side == 0 && odd));
  return std::clamp(code, 0, maximum);
}

std::vector<double> FloatCodes(int32_t type) {
  std::vector<double> codes{0};
  const int end = type == TensorProto::FLOAT4E2M1 ? 8 : 128;
  for (int i = 1; i < end; ++i) {
    float value = 0;
    switch (type) {
    case TensorProto::FLOAT4E2M1:
      value = Float4E2M1NibbleToFloat(i);
      break;
    case TensorProto::FLOAT8E4M3FN:
      value = Float8E4M3FNBitsToFloat(i);
      break;
    case TensorProto::FLOAT8E4M3FNUZ:
      value = Float8E4M3FNUZBitsToFloat(i);
      break;
    case TensorProto::FLOAT8E5M2:
      value = Float8E5M2BitsToFloat(i);
      break;
    case TensorProto::FLOAT8E5M2FNUZ:
      value = Float8E5M2FNUZBitsToFloat(i);
      break;
    }
    if (std::isfinite(value))
      codes.push_back(value);
  }
  return codes;
}

// Positive finite encodings in every supported scale type are consecutive and ordered.
struct ScaleEncoding {
  int32_t type;

  uint32_t Max() const {
    switch (type) {
    case TensorProto::FLOAT16:
      return 0x7bff;
    case TensorProto::BFLOAT16:
      return 0x7f7f;
    case TensorProto::FLOAT8E4M3FN:
      return 0x7e;
    case TensorProto::FLOAT8E8M0:
      return 0xfe;
    default:
      return 0x7f7fffff;
    }
  }

  uint32_t Min() const { return type == TensorProto::FLOAT8E8M0 ? 0 : 1; }

  double Decode(uint32_t code) const {
    switch (type) {
    case TensorProto::FLOAT16:
      return Float16BitsToFloat(code);
    case TensorProto::BFLOAT16:
      return Bfloat16BitsToFloat(code);
    case TensorProto::FLOAT8E4M3FN:
      return Float8E4M3FNBitsToFloat(code);
    case TensorProto::FLOAT8E8M0:
      return Float8E8M0BitsToFloat(code);
    default:
      return std::bit_cast<float>(code);
    }
  }

  uint32_t Encode(Real value) const {
    const auto f = static_cast<float>(std::clamp(value, Real{0}, Real{Decode(Max())}));
    uint32_t code;
    switch (type) {
    case TensorProto::FLOAT16:
      code = FloatToFloat16Bits(f);
      break;
    case TensorProto::BFLOAT16:
      code = FloatToBfloat16Bits(f);
      break;
    case TensorProto::FLOAT8E4M3FN:
      code = FloatToFloat8E4M3FNBits(f);
      break;
    case TensorProto::FLOAT8E8M0:
      code = FloatToFloat8E8M0Bits(f);
      break;
    default:
      code = std::bit_cast<uint32_t>(f);
    }
    return std::clamp(code, Min(), Max());
  }

  void Write(Tensor &tensor, int64_t index, uint32_t code, int sign) const {
    switch (type) {
    case TensorProto::FLOAT16:
    case TensorProto::BFLOAT16:
      Store<uint16_t>(tensor, index, code | (sign < 0 ? 0x8000 : 0));
      break;
    case TensorProto::FLOAT8E4M3FN:
    case TensorProto::FLOAT8E8M0:
      Store<uint8_t>(tensor, index, code);
      break;
    default:
      Store<uint32_t>(tensor, index, code | (sign < 0 ? 0x80000000u : 0u));
      break;
    }
  }
};

struct Sample {
  Real value;
  Real weight;
  double raw;
};

struct SweepEvent {
  Real scale;
  size_t sample;
  size_t code;
  int step;
  bool operator<(const SweepEvent &other) const {
    if (scale != other.scale)
      return scale < other.scale;
    return sample < other.sample;
  }
};

// Per-chunk buffers reserved before the block loop so the search never allocates.
struct BlockScratch {
  std::vector<Sample> samples;
  std::vector<SweepEvent> events;
  std::vector<double> codes;

  BlockScratch(int64_t block_length, size_t code_count) {
    samples.reserve(block_length);
    // Each popped event pushes at most one successor, so the heap never exceeds the samples.
    events.reserve(block_length);
    codes.reserve(code_count);
  }
};

struct Candidate {
  uint32_t code;
  int zero;
  int sign = 1;
};

struct BlockSearch {
  const BlockQuantizationOptions &o;
  const ScaleEncoding encoding;
  const std::vector<double> &float_codes;
  std::vector<Sample> &samples;
  std::vector<SweepEvent> &events;
  std::vector<double> &code_buffer;
  Real magnitude;
  float global_divisor;
  bool double_source;
  Real peak;
  Real lo;
  Real hi;
  const int maximum = o.bits ? (1 << o.bits) - 1 : 0;
  const int midpoint = o.bits ? (1 << (o.bits - 1)) : 0;
  Candidate best{};
  Real best_error = std::numeric_limits<Real>::infinity();
  // Largest weighted normalized magnitude: an ignored outlier must not underflow the loss.
  Real loss_unit = 1;

  double EffectiveScale(Candidate c) const {
    const double local = encoding.Decode(c.code);
    return o.global_scale ? static_cast<float>(local) / global_divisor : local;
  }

  Real NormalizedScale(Candidate c) const { return (Real{EffectiveScale(c)} / magnitude) * c.sign; }

  double SampleCode(const Sample &sample, int zero, Real scale, float effective) const {
    if (o.bits)
      return RoundCode(sample.value / scale + zero, maximum) - zero;
    const float ratio = o.global_scale && !double_source
                            ? static_cast<float>(sample.raw) / effective
                            : static_cast<float>(sample.raw / static_cast<double>(effective));
    switch (o.element_type) {
    case TensorProto::FLOAT4E2M1:
      return Float4E2M1NibbleToFloat(FloatRoundToFloat4E2M1Nibble(ratio));
    case TensorProto::FLOAT8E4M3FN:
      return Float8E4M3FNBitsToFloat(FloatToFloat8E4M3FNBits(ratio));
    case TensorProto::FLOAT8E4M3FNUZ:
      return Float8E4M3FNUZBitsToFloat(FloatToFloat8E4M3FNUZBits(ratio));
    case TensorProto::FLOAT8E5M2:
      return Float8E5M2BitsToFloat(FloatToFloat8E5M2Bits(ratio));
    default:
      return Float8E5M2FNUZBitsToFloat(FloatToFloat8E5M2FNUZBits(ratio));
    }
  }

  Real FloatTransition(const Sample &sample, double from, Real estimate) const {
    const auto transitioned = [&](uint32_t code) {
      return std::abs(SampleCode(sample, 0, 0, static_cast<float>(encoding.Decode(code)))) <
             std::abs(from);
    };
    const uint32_t first = encoding.Min(), end = encoding.Max() + 1;
    const auto guess = Make(estimate, 0).code;
    const bool past = transitioned(guess);
    uint32_t lo = past ? first : guess + 1, hi = past ? guess : end;
    if (past && (guess == first || !transitioned(guess - 1)))
      lo = guess;
    else if (!past && (lo == end || transitioned(lo)))
      hi = lo;
    while (lo < hi) {
      const auto mid = lo + (hi - lo) / 2;
      if (transitioned(mid))
        hi = mid;
      else
        lo = mid + 1;
    }
    if (lo == first)
      return 0;
    if (lo == end)
      return std::numeric_limits<Real>::infinity();
    // Split between the two encoded scales so ties use the same code as packing.
    return ((Real{encoding.Decode(lo - 1)} + encoding.Decode(lo)) / 2) / magnitude;
  }

  Real Error(Candidate c) const {
    const double effective = EffectiveScale(c);
    const Real scale = (Real{effective} / magnitude) * c.sign;
    Real sum = 0;
    for (const auto &sample : samples) {
      if (sample.weight == 0)
        continue;
      const Real code = SampleCode(sample, c.zero, scale, static_cast<float>(effective));
      const Real error = (code == 0 ? sample.value : sample.value - scale * code) / loss_unit;
      sum += sample.weight * error * error;
    }
    return sum;
  }

  Candidate Consider(Candidate c) {
    const Real error = Error(c);
    if (error < best_error) {
      best = c;
      best_error = error;
    }
    return c;
  }

  Candidate Make(Real normalized, int zero, int sign = 1) const {
    return {encoding.Encode(normalized * magnitude * global_divisor), zero, sign};
  }

  Candidate Refine(Candidate c) {
    const double effective = EffectiveScale(c);
    const Real scale = (Real{effective} / magnitude) * c.sign;
    Real sum_w = 0, sum_q = 0, sum_x = 0, sum_wq = 0, sum_qq = 0;
    for (const auto &sample : samples) {
      const Real q = SampleCode(sample, c.zero, scale, static_cast<float>(effective)) +
                     (o.symmetric ? 0 : c.zero);
      sum_w += sample.weight;
      sum_q += sample.weight * q;
      sum_x += sample.weight * sample.value;
      sum_wq += sample.weight * sample.value * q;
      sum_qq += sample.weight * q * q;
    }
    if (sum_w == 0)
      return c;
    if (!o.symmetric) {
      sum_wq -= sum_x * (sum_q / sum_w);
      sum_qq -= sum_q * (sum_q / sum_w);
      if (sum_qq <= 0 || sum_wq <= 0)
        return c;
      const Real refined = sum_wq / sum_qq;
      const int zero = RoundCode((sum_q - sum_x / refined) / sum_w, maximum);
      return Consider(Make(refined, zero));
    }
    if (sum_qq == 0 || sum_wq <= 0)
      return c;
    return Consider(Make(sum_wq / sum_qq, c.zero));
  }

  void Sweep(const std::vector<double> &codes, int zero, int sign) {
    events.clear();
    Real a = 0, b = 0;
    const auto add_event = [&](size_t i, size_t index, int step) {
      const auto next = index + step;
      if (next < codes.size()) {
        const Real boundary = (Real{codes[index]} + codes[next]) / 2;
        const auto &sample = samples[i];
        const Real estimate = sign * sample.value / boundary;
        const Real scale = o.bits ? estimate : FloatTransition(sample, codes[next], estimate);
        events.push_back({scale, i, index, step});
        std::push_heap(events.begin(), events.end());
      }
    };
    const auto zero_index =
        static_cast<size_t>(std::lower_bound(codes.begin(), codes.end(), 0.0) - codes.begin());
    // Sweep from zero toward saturation so the quadratic coefficients only grow.
    for (size_t i = 0; i < samples.size(); ++i) {
      const auto &s = samples[i];
      if (s.weight == 0 || s.value == 0)
        continue;
      add_event(i, zero_index, sign * s.value > 0 ? 1 : -1);
    }

    // On each interval the improvement over zero reconstruction is 2*b*s - a*s*s.
    // Only the two encodings bracketing the clamped minimizer can win.
    Candidate candidate = best;
    Real best_gain = 0, high = std::numeric_limits<Real>::infinity();
    for (;;) {
      const Real low = events.empty() ? 0 : events.front().scale;
      if (a > 0 && high >= low) {
        const Real scale = std::clamp(b / a, low, high);
        const auto code = Make(scale, zero, sign).code;
        for (auto neighbor : {code > encoding.Min() ? code - 1 : code, code,
                              code < encoding.Max() ? code + 1 : code}) {
          const Real s = NormalizedScale({neighbor, zero, 1});
          if (s >= low && s <= high) {
            const Real gain = s * (2 * b - a * s);
            if (gain > best_gain) {
              best_gain = gain;
              candidate = {neighbor, zero, sign};
            }
          }
        }
      }
      if (events.empty())
        break;
      do {
        std::pop_heap(events.begin(), events.end());
        const auto event = events.back();
        events.pop_back();
        const auto &s = samples[event.sample];
        const auto next = event.code + event.step;
        const Real q0 = codes[event.code], q1 = codes[next];
        a += s.weight * (q1 - q0) * (q1 + q0);
        b += s.weight * (q1 - q0) * s.value * sign;
        add_event(event.sample, next, event.step);
      } while (!events.empty() && events.front().scale == low);
      high = low;
    }
    Consider(candidate);
  }

  Candidate Run() {
    if (magnitude == 0)
      return {o.scale_type == TensorProto::FLOAT8E8M0 ? encoding.Min() : encoding.Encode(1),
              midpoint};
    if (o.scale_type == TensorProto::FLOAT8E8M0) {
      Real smallest = 1, largest = 0;
      for (const auto &sample : samples) {
        const Real value = std::abs(sample.value);
        if (sample.weight > 0 && value > 0) {
          smallest = std::min(smallest, value);
          largest = std::max(largest, value);
        }
      }
      if (largest == 0)
        return {encoding.Min(), 0};
      // Below saturation of every weighted value the error can only decrease.
      // Above the widest zero-code interval every reconstruction is zero.
      const uint32_t first = Make(smallest / float_codes.back(), 0).code;
      const uint32_t last = Make(2 * largest / float_codes[1], 0).code;
      for (uint32_t exponent = first > encoding.Min() ? first - 1 : first; exponent <= last;
           ++exponent)
        Consider({exponent, 0});
      return best;
    }
    const auto absmax =
        o.symmetric ? Make(1 / (o.bits ? midpoint - 1 : float_codes.back()), midpoint)
                    : Make((hi - lo) / maximum, RoundCode(-lo * maximum / (hi - lo), maximum));
    if (o.method == Method::kAbsmaxFullRange && o.symmetric)
      return Make(Real{1} / midpoint, midpoint, peak > 0 ? -1 : 1);
    if (o.method == Method::kAbsmax || o.method == Method::kAbsmaxFullRange)
      return absmax;
    Consider(absmax);
    if (o.method == Method::kLeastSquares)
      Refine(absmax);
    if (o.method == Method::kAlternating) {
      auto current = absmax;
      for (int64_t i = 0; i < o.iterations; ++i)
        current = Refine(current);
    }
    if (o.method == Method::kGrid) {
      const Real initial = NormalizedScale(absmax);
      for (int64_t i = 0; i < o.grid_size; ++i) {
        const Real ratio = 1 - (1 - Real{o.grid_min_ratio}) * i / (o.grid_size - 1);
        Refine(Consider(Make(initial * ratio, absmax.zero)));
      }
    }
    if (o.method == Method::kExact) {
      if (o.global_scale) {
        for (auto code = encoding.Min(); code <= encoding.Max(); ++code)
          Consider({code, 0});
      } else if (o.bits) {
        auto &codes = code_buffer;
        codes.resize(maximum + 1);
        for (int zero = o.symmetric ? midpoint : 0; zero <= (o.symmetric ? midpoint : maximum);
             ++zero) {
          for (int i = 0; i <= maximum; ++i)
            codes[i] = i - zero;
          Sweep(codes, zero, 1);
          if (o.symmetric)
            Sweep(codes, zero, -1);
        }
      } else {
        auto &codes = code_buffer;
        codes.clear();
        for (auto it = float_codes.rbegin(); it != float_codes.rend() - 1; ++it)
          codes.push_back(-*it);
        codes.insert(codes.end(), float_codes.begin(), float_codes.end());
        Sweep(codes, 0, 1);
      }
    }
    return best;
  }
};

} // namespace

void BlockQuantizationScales::Run(RuntimeContext &rt) {
  const auto &node = *node_;
  RequireInputRange(node, 1, 2);
  EXT_ENFORCE_INVALID(HasOutput(node, 0) && node.output_size() <= 3,
                      "BlockQuantizationScales requires one to three outputs.");
  const auto o = ParseBlockQuantizationOptions(node);
  const bool zeros = HasOutput(node, 1), emit_global = HasOutput(node, 2);
  EXT_ENFORCE_INVALID((!zeros || !o.symmetric) && (!emit_global || o.global_scale),
                      "BlockQuantizationScales optional outputs require their corresponding mode.");
  const Tensor &w = GetInput(node, 0, rt);
  CheckFloatInput(w);
  const Tensor *importance = GetOptionalInput(node, 1, rt);
  if (importance) {
    CheckFloatInput(*importance);
    EXT_ENFORCE_INVALID(importance->shape == w.shape, "importance must have the same shape as W.");
  }
  EXT_ENFORCE_INVALID(w.shape.size() == 2, "BlockQuantizationScales requires a rank-2 W.");
  const auto n = w.shape[0], k = w.shape[1], groups = BlockCount(k, o.block_size);
  const auto count = Product(n, groups);
  const auto elements = Product(n, k);
  float global = 1;
  Real mag = 0;
  // Validate serially: ParallelFor callbacks must not throw.
  for (int64_t i = 0; i < elements; ++i) {
    const double value = Read(w, i);
    const double weight = importance ? Read(*importance, i) : 1;
    EXT_ENFORCE_INVALID(std::isfinite(value) && std::isfinite(weight) && weight >= 0,
                        "Block quantization expects finite weights and nonnegative importance.");
    mag = std::max(mag, Real{std::abs(value)});
  }
  if (o.global_scale) {
    if (mag > 0)
      global = static_cast<float>(std::clamp(mag / (6 * 448), Real{0x1p-127f}, Real{0x1p119f}));
  }
  // Keep the FLOAT reciprocal and every legal effective E4M3 scale finite and nonzero.
  const float global_divisor = 1.f / global;
  auto scales =
      rt.MakeOutputTensor(0, o.scale_type, {n, groups}, PackedByteSize(o.scale_type, count));
  Tensor zero_points;
  if (zeros)
    zero_points = rt.MakeOutputTensor(1, TensorProto::UINT8, {n, groups},
                                      PackedByteSize(TensorProto::UINT8, count));
  const auto codes = o.bits ? std::vector<double>{} : FloatCodes(o.element_type);
  const int64_t block_length = std::min(o.block_size, k);
  const size_t code_count = o.bits ? (size_t{1} << o.bits) : 2 * codes.size() - 1;
  ParallelFor(count, 1, [&](int64_t begin, int64_t end) {
    BlockScratch scratch(block_length, code_count);
    for (int64_t i = begin; i < end; ++i) {
      const int64_t col = (i % groups) * o.block_size, start = (i / groups) * k + col;
      const int64_t length = std::min(o.block_size, k - col);
      scratch.samples.clear();
      BlockSearch search{o,
                         {o.scale_type},
                         codes,
                         scratch.samples,
                         scratch.events,
                         scratch.codes,
                         0,
                         global_divisor,
                         w.data_type == TensorProto::DOUBLE,
                         0,
                         0,
                         0};
      Real max_weight = 0;
      for (int64_t j = 0; j < length; ++j) {
        const double value = Read(w, start + j);
        const double weight = importance ? Read(*importance, start + j) : 1;
        if (std::abs(value) > search.magnitude) {
          search.magnitude = std::abs(value);
          search.peak = value;
        }
        max_weight = std::max(max_weight, Real{weight});
        search.lo = std::min(search.lo, Real{value});
        search.hi = std::max(search.hi, Real{value});
        search.samples.push_back({value, weight, value});
      }
      if (search.magnitude > 0) {
        search.lo /= search.magnitude;
        search.hi /= search.magnitude;
        Real loss_unit = 0;
        for (auto &sample : search.samples) {
          sample.value /= search.magnitude;
          if (max_weight > 0)
            sample.weight /= max_weight;
          if (sample.weight > 0)
            loss_unit = std::max(loss_unit, std::abs(sample.value));
        }
        if (loss_unit > 0)
          search.loss_unit = loss_unit;
      }
      const auto best = search.Run();
      search.encoding.Write(scales, i, best.code, best.sign);
      if (zeros)
        Store<uint8_t>(zero_points, i, best.zero);
    }
  });
  SetOutput(node, 0, std::move(scales), rt);
  if (zeros)
    SetOutput(node, 1, std::move(zero_points), rt);
  if (emit_global) {
    auto output = rt.MakeOutputTensor(2, TensorProto::FLOAT, {}, sizeof(float));
    Store(output, 0, global);
    SetOutput(node, 2, std::move(output), rt);
  }
}

void PackMatMulNBits::Run(RuntimeContext &rt) {
  const auto &node = *node_;
  RequireInputRange(node, 2, 3);
  const auto o = ParseBlockQuantizationOptions(node);
  const auto &w = GetInput(node, 0, rt);
  const auto &scales = GetInput(node, 1, rt);
  const auto *zeros = GetOptionalInput(node, 2, rt);
  const bool emit_zeros = HasOutput(node, 1);
  EXT_ENFORCE_INVALID(HasOutput(node, 0) && node.output_size() <= 2 && (!emit_zeros || zeros),
                      "PackMatMulNBits requires B and, for packed zero points, an unpacked input.");
  CheckFloatInput(w);
  CheckFloatInput(scales);
  EXT_ENFORCE_INVALID(scales.data_type != TensorProto::DOUBLE && w.shape.size() == 2,
                      "PackMatMulNBits expects rank-2 W and FLOAT, FLOAT16 or BFLOAT16 scales.");
  const int64_t n = w.shape[0], k = w.shape[1], groups = BlockCount(k, o.block_size);
  const int per_byte = 8 / o.bits, maximum = (1 << o.bits) - 1;
  const int64_t bytes_per_block = o.block_size / per_byte;
  const int64_t bytes_per_zero_row = BlockCount(groups, per_byte);
  const Shape parameter_shape{n, groups};
  EXT_ENFORCE_INVALID(scales.shape == parameter_shape, "Invalid MatMulNBits scales shape.");
  if (zeros) {
    EXT_ENFORCE_INVALID(zeros->shape == parameter_shape && zeros->data_type == TensorProto::UINT8,
                        "MatMulNBits zero points must be UINT8 with the same shape as scales.");
    CheckStorage(*zeros);
  }
  const auto count = Product(n, groups);
  auto b = rt.MakeOutputTensor(0, TensorProto::UINT8, {n, groups, bytes_per_block},
                               PackedByteSize(TensorProto::UINT8, Product(count, bytes_per_block)));
  // Validate serially: ParallelFor callbacks must not throw.
  for (int64_t i = 0; i < count; ++i) {
    const double scale = Read(scales, i);
    EXT_ENFORCE_INVALID(std::isfinite(scale) && scale != 0 &&
                            (!zeros || Load<uint8_t>(*zeros, i) <= maximum),
                        "Invalid MatMulNBits scale or zero point.");
  }
  const auto elements = Product(n, k);
  for (int64_t i = 0; i < elements; ++i)
    EXT_ENFORCE_INVALID(std::isfinite(Read(w, i)), "MatMulNBits weights must be finite.");
  ParallelFor(count, 1, [&](int64_t begin, int64_t end) {
    for (int64_t i = begin; i < end; ++i) {
      const double scale = Read(scales, i);
      const int zero = zeros ? Load<uint8_t>(*zeros, i) : (maximum + 1) / 2;
      const int64_t col = (i % groups) * o.block_size, start = (i / groups) * k + col;
      const int64_t length = std::min(o.block_size, k - col);
      auto *out = b.mutable_bytes() + i * bytes_per_block;
      for (int64_t j = 0; j < bytes_per_block; ++j) {
        int byte = 0;
        for (int slot = 0; slot < per_byte; ++slot) {
          const int64_t offset = j * per_byte + slot;
          if (offset >= length)
            break;
          const auto value = Read(w, start + offset);
          byte |= ExactRoundCode(value, scale, zero, maximum) << (o.bits * slot);
        }
        out[j] = static_cast<uint8_t>(byte);
      }
    }
  });
  SetOutput(node, 0, std::move(b), rt);
  if (emit_zeros) {
    auto packed =
        rt.MakeOutputTensor(1, TensorProto::UINT8, {n, bytes_per_zero_row},
                            PackedByteSize(TensorProto::UINT8, Product(n, bytes_per_zero_row)));
    auto *out = packed.mutable_bytes();
    for (int64_t row = 0; row < n; ++row) {
      for (int64_t j = 0; j < bytes_per_zero_row; ++j) {
        int byte = 0;
        for (int slot = 0; slot < per_byte && j * per_byte + slot < groups; ++slot)
          byte |= Load<uint8_t>(*zeros, row * groups + j * per_byte + slot) << (o.bits * slot);
        out[row * bytes_per_zero_row + j] = static_cast<uint8_t>(byte);
      }
    }
    SetOutput(node, 1, std::move(packed), rt);
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel
