// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_op/operator_sets_math_doc.h"

#include <initializer_list>
#include <map>
#include <string_view>

namespace ONNX_LIGHT_NAMESPACE::onnx_op::math {
namespace {
const std::map<std::string, std::string> kUnaryMathOutputDescriptionMapping{
    {"Sin", "The sine of the input tensor computed element-wise"},
    {"Cos", "The cosine of the input tensor computed element-wise"},
    {"Erf",
     "The error function of the input tensor computed element-wise. It has the same shape and "
     "type of the input."},
    {"Exp", "The exponential of the input tensor computed element-wise"},
    {"Expm1", "The exponential of the input minus one, computed element-wise"},
    {"Log", "The natural log of the input tensor computed element-wise"},
    {"Log1p", "The natural logarithm of one plus the input, computed element-wise"},
    {"Sinh", "The hyperbolic sine values of the input tensor computed element-wise"},
    {"Cosh", "The hyperbolic cosine values of the input tensor computed element-wise"},
    {"Asin", "The arcsine of the input tensor computed element-wise"},
    {"Acos", "The arccosine of the input tensor computed element-wise"},
    {"Asinh", "The hyperbolic arcsine values of the input tensor computed element-wise"},
    {"Acosh", "The hyperbolic arccosine values of the input tensor computed element-wise"},
    {"Atan", "The arctangent of the input tensor computed element-wise"},
    {"Atanh", "The hyperbolic arctangent values of the input tensor computed element-wise"},
    {"Tan", "The tangent of the input tensor computed element-wise"},
    {"Tanh", "The hyperbolic tangent values of the input tensor computed element-wise"},
};
}

std::string MakeModDoc() {
  return R"DOC(
Performs an element-wise binary modulo operation.
The `fmod` attribute determines how the quotient is rounded. Its value must be
`0` (default) or `1`.

If `fmod` is `0`, the output is calculated as `A - floor(A / B) * B`.
The result has the same sign as `B`.
For floating-point inputs, the following special cases apply:
- If `x` is `±0` and `y` is nonzero, `±0` with the sign of `y` is returned.
- If `x` is `±∞` and `y` is not `NaN`, `NaN` is returned.
- If `y` is `±0` and `x` is not `NaN`, `NaN` is returned.
- If `y` is `±∞` and `x` is finite and nonzero, `x` is returned when `x` and
  `y` have the same sign; otherwise, `y` is returned.
- If either argument is `NaN`, `NaN` is returned.

If `fmod` is `1`, the output is calculated as `A - trunc(A / B) * B`.
The result has the same sign as `A`, except that either signed zero may be
returned when `A` is `-0` and `B` is positive. For floating-point inputs,
the following special cases apply:
- If `x` is `-0` and `y` is greater than zero, either `+0` or `-0` may be returned.
- If `x` is `±∞` and `y` is not `NaN`, `NaN` is returned.
- If `y` is `±0` and `x` is not `NaN`, `NaN` should be returned.
- If `y` is `±∞` and `x` is finite, `x` is returned.
- If either argument is `NaN`, `NaN` is returned.

This operator supports **multidirectional (i.e., NumPy-style) broadcasting**; for more details please check [the doc](Broadcasting.md).
)DOC";
}

std::string MakeElementwiseMathDoc(const char *op_type, int since_version) {
  std::map<std::string, std::string> mapping{
      {"Add", "addition"},
      {"Div", "division"},
      {"Mul", "multiplication"},
      {"Sub", "subtraction"},
  };
  std::string math_name = mapping[op_type];

  const std::string_view math_name_view(math_name);
  if (since_version <= 6) {
    std::string doc = "Performs element-wise binary ";
    doc += math_name;
    doc += R"DOC( (with limited broadcast support).
If necessary the right-hand-side argument will be broadcasted to match the
shape of left-hand-side argument. When broadcasting is specified, the second
tensor can either be of element size 1 (including a scalar tensor and any
tensor with rank equal to or smaller than the first tensor), or having its
shape as a contiguous subset of the first tensor's shape. The starting of the
mutually equal shape is specified by the argument "axis", and if it is not set,
suffix matching is assumed. 1-dim expansion doesn't work yet.

For example, the following tensor shapes are supported (with broadcast=1):

  shape(A) = (2, 3, 4, 5), shape(B) = (,), i.e. B is a scalar tensor
  shape(A) = (2, 3, 4, 5), shape(B) = (1, 1), i.e. B is an 1-element tensor
  shape(A) = (2, 3, 4, 5), shape(B) = (5,)
  shape(A) = (2, 3, 4, 5), shape(B) = (4, 5)
  shape(A) = (2, 3, 4, 5), shape(B) = (3, 4), with axis=1
  shape(A) = (2, 3, 4, 5), shape(B) = (2), with axis=0

Attribute `broadcast=1` needs to be passed to enable broadcasting.)DOC";
    if (since_version == 6 && math_name_view == "division") {
      doc += "\n\nFor integer inputs, the result is computed using truncating division "
             "(rounding toward zero). For example, `-11 / 3` yields `-3`.";
    }
    return doc;
  }

  std::string doc = "Performs element-wise binary ";
  doc += math_name;
  doc += R"DOC( (with Numpy-style broadcasting support).

This operator supports multidirectional (i.e., Numpy-style) broadcasting;
for more details please check the broadcasting behavior in ONNX.)DOC";
  if (math_name_view == "division") {
    doc += "\n\nFor integer inputs, the result is computed using truncating division "
           "(rounding toward zero). For example, `-11 / 3` yields `-3`.";
  }
  return doc;
}

std::string MakeUnaryMathDoc(const char *op_type) {
  if (std::string_view(op_type) == "Log1p") {
    return R"DOC(
Computes `y = ln(1 + x)` element-wise, where `ln` is the natural logarithm.
The output has the same shape and element type as the input, including for
scalar and empty inputs.

For finite `x > -1`, the result is a floating-point approximation of `ln(1 + x)`,
with `1 + x` evaluated as an exact real sum. Small nonzero results representable
in the output type must be preserved even when floating-point addition would
round `1 + x` to `1`. For example, a FLOAT input of `1e-8` produces approximately
`1e-8`.

Special values are defined element-wise as follows:

| Input `x` | Output `y` |
| --- | --- |
| Positive zero | Positive zero |
| Negative zero | Negative zero |
| `-1` | Negative infinity |
| Finite `x < -1` | NaN |
| Negative infinity | NaN |
| Positive infinity | Positive infinity |
| NaN | NaN |

The sign and payload of an output NaN are unspecified.
)DOC";
  }
  if (std::string_view(op_type) == "Expm1") {
    return R"DOC(
Computes `exp(x) - 1` element-wise, where `exp` is the exponential to base `e`.
The input may have any shape, including a scalar or an empty tensor. The output
has the same shape and element type as the input.

For finite nonzero `x`, the output is a floating-point approximation of the
real-valued function `exp(x) - 1` at the exact value represented by `x`.
The computation must preserve nonzero results representable in the output type
when an intermediate floating-point `exp(x)` would round to `1`. For example,
a FLOAT input `1e-8` produces a result approximately equal to `1e-8`, rather
than zero.

Special values are defined element-wise as follows:

| Input `x` | Output `y` |
| --- | --- |
| Positive zero | Positive zero |
| Negative zero | Negative zero |
| Negative infinity | `-1` |
| Positive infinity | Positive infinity |
| NaN | NaN |

The sign and payload of an output NaN are unspecified. Finite positive inputs
whose results overflow the output type produce positive infinity.

)DOC";
  }
  return "Computes the " + std::string(op_type) + " value of the input tensor element-wise.";
}

std::string MakeBlackmanWindowDoc() {
  return "Generates a Blackman window as described in the paper "
         "https://ieeexplore.ieee.org/document/1455106.";
}

std::string MakeHannWindowDoc() {
  return "Generates a Hann window as described in the paper "
         "https://ieeexplore.ieee.org/document/1455106.";
}

std::string MakeHammingWindowDoc() {
  return "Generates a Hamming window as described in the paper "
         "https://ieeexplore.ieee.org/document/1455106.";
}

std::string MakeMelWeightMatrixDoc() {
  return R"DOC(
Generate a MelWeightMatrix that can be used to re-weight a Tensor containing a linearly sampled frequency spectra (from DFT or STFT) into num_mel_bins frequency information based on the [lower_edge_hertz, upper_edge_hertz] range on the mel scale.
This function defines the mel scale in terms of a frequency in hertz according to the following formula:

    mel(f) = 2595 * log10(1 + f/700)

In the returned matrix, all the triangles (filterbanks) have a peak value of 1.0.

The returned MelWeightMatrix can be used to right-multiply a spectrogram S of shape [frames, num_spectrogram_bins] of linear scale spectrum values (e.g. STFT magnitudes) to generate a "mel spectrogram" M of shape [frames, num_mel_bins].
)DOC";
}

std::string MakePowDoc() { return "Performs element-wise exponentiation."; }

std::string MakeMatMulDoc() {
  return R"DOC(
Both inputs must have rank at least 1. The inputs and output have the same element type `T`.

For two-dimensional inputs with shapes `(M, K)` and `(K, N)`, the output has shape `(M, N)` and is computed as:

```text
Y[i, j] = sum(A[i, k] * B[k, j] for k in range(K))
```

For inputs with rank greater than 2, the last two dimensions are matrix dimensions and the preceding dimensions are batch dimensions. The batch dimensions are aligned from right to left and broadcast: corresponding dimensions must be equal or one of them must be 1. When one dimension is 1, the other determines the output dimension. Missing leading dimensions are treated as 1. The output has the broadcast batch dimensions followed by `(M, N)`. The contracting dimensions `K` must match and are not broadcast.

One-dimensional inputs are promoted to matrices before applying these rules: a leading dimension of 1 is inserted for `A` with shape `(K,)`, giving `(1, K)`, and a trailing dimension of 1 is inserted for `B` with shape `(K,)`, giving `(K, 1)`. After multiplication, the corresponding inserted dimensions are removed from the output. Other dimensions of size 1 are preserved. Two one-dimensional inputs therefore produce a scalar tensor with shape `()`.

Examples of input and output shapes:

| Shape of A | Shape of B | Shape of Y |
| --- | --- | --- |
| `(2, 3)` | `(3, 4)` | `(2, 4)` |
| `(3,)` | `(3, 4)` | `(4,)` |
| `(2, 3)` | `(3,)` | `(2,)` |
| `(3,)` | `(3,)` | `()` |
| `(5, 2, 3)` | `(3, 4)` | `(5, 2, 4)` |
| `(2, 1, 3, 4)` | `(1, 5, 4, 6)` | `(2, 5, 3, 6)` |
| `(1, 3)` | `(3, 1)` | `(1, 1)` |
| `(2, 0)` | `(0, 3)` | `(2, 3)` |

A zero-sized contracting dimension (`K = 0`) produces zeros in the output. Inputs with rank 0, unequal contracting dimensions, or incompatible batch dimensions are invalid.
)DOC";
}

std::string MakeMatMulIntegerDoc() {
  return "\nMatrix product that behaves like "
         "[numpy.matmul](https://numpy.org/doc/stable/reference/generated/numpy.matmul.html).\n"
         "The production MUST never overflow. The accumulation may overflow if and only if in 32 "
         "bits.\n";
}

std::string MakeGemmDoc(int since_version) {
  if (since_version >= 29) {
    return R"DOC(Generalized matrix multiplication: Y = alpha * A' * B' + beta * C.
A has rank at least 1 and B has rank 2. transA swaps A's final two axes
and has no effect on vectors; transB transposes B. For A' of shape (..., K)
and B' of shape (K, N), Y has shape (..., N).
C is optional and must be unidirectionally broadcastable to Y.
If C is absent or beta is zero, its contribution and data read are skipped.
)DOC";
  }
  if (since_version <= 6) {
    return R"DOC(General Matrix multiplication:
https://en.wikipedia.org/wiki/Basic_Linear_Algebra_Subprograms#Level_3
Compute Y = alpha * A * B + beta * C, where input tensor A has
dimension (M X K), input tensor B has dimension (K X N), input tensor C and
output tensor Y have dimension (M X N).
If attribute broadcast is non-zero, input tensor C will be broadcasted to match
the dimension requirement. A will be transposed before doing the computation
if attribute transA is non-zero, same for B and transB.
)DOC";
  }
  return R"DOC(General Matrix multiplication:
https://en.wikipedia.org/wiki/Basic_Linear_Algebra_Subprograms#Level_3

A' = transpose(A) if transA else A

B' = transpose(B) if transB else B

Compute Y = alpha * A' * B' + beta * C, where input tensor A has shape (M, K) or (K, M),
input tensor B has shape (K, N) or (N, K), input tensor C is broadcastable to shape (M, N),
and output tensor Y has shape (M, N). A will be transposed before doing the
computation if attribute transA is non-zero, same for B and transB.
)DOC";
}

std::string MakeUnaryMathOutputDescription(const char *op_type) {
  const auto it = kUnaryMathOutputDescriptionMapping.find(op_type);
  if (it == kUnaryMathOutputDescriptionMapping.end()) {
    throw SchemaError("Unsupported unary math operator for output description: " +
                      std::string(op_type));
  }
  return it->second;
}

std::string MakeCumSumDoc() {
  return R"DOC(
Performs cumulative sum of the input elements along the given axis.
By default, it will do the sum inclusively meaning the first element is copied as is.
Through an `exclusive` attribute, this behavior can change to exclude the first element.
It can also perform summation in the opposite direction of the axis. For that, set `reverse` attribute to 1.

Example:
```
input_x = [1, 2, 3]
axis=0
output = [1, 3, 6]
exclusive=1
output = [0, 1, 3]
exclusive=0
reverse=1
output = [6, 5, 3]
exclusive=1
reverse=1
output = [5, 3, 0]
```
 )DOC";
}

std::string MakeCumProdDoc() {
  return R"DOC(
Performs cumulative product of the input elements along the given axis.
By default, it will do the product inclusively meaning the first element is copied as is.
Through an `exclusive` attribute, this behavior can change to exclude the first element.
It can also perform product in the opposite direction of the axis. For that, set `reverse` attribute to 1.

Example:
```
input_x = [1, 2, 3]
axis=0
output = [1, 2, 6]
exclusive=1
output = [1, 1, 2]
exclusive=0
reverse=1
output = [6, 6, 3]
exclusive=1
reverse=1
output = [6, 3, 1]
```
 )DOC";
}

std::string MakeTopKDoc(int since_version) {
  if (since_version >= 11) {
    return R"DOC(
Retrieve the top-K largest or smallest elements along a specified axis. Given an input tensor of
shape [a_0, a_1, ..., a_{n-1}] and integer argument k, return two outputs:

* Value tensor of shape [a_0, a_1, ..., a_{axis-1}, k, a_{axis+1}, ... a_{n-1}]
  which contains the values of the top k elements along the specified axis
* Index tensor of shape [a_0, a_1, ..., a_{axis-1}, k, a_{axis+1}, ... a_{n-1}] which
  contains the indices of the top k elements (original indices from the input
  tensor).

* If "largest" is 1 (the default) then the k largest elements are returned.
* If "sorted" is 1 (the default) then the resulting k elements will be sorted.
* If "sorted" is 0, order of returned 'Values' and 'Indices' are undefined.

Given two equivalent values, this operator uses the indices along the axis as
a tiebreaker. That is, the element with the lower index will appear first.
)DOC";
  }
  if (since_version >= 10) {
    return R"DOC(
Retrieve the top-K elements along a specified axis. Given an input tensor of
shape [a_0, a_1, ..., a_{n-1}] and integer argument k, return two outputs:
  -Value tensor of shape [a_0, a_1, ..., a_{axis-1}, k, a_{axis+1}, ... a_{n-1}]
    which contains the values of the top k elements along the specified axis
  -Index tensor of shape [a_0, a_1, ..., a_{axis-1}, k, a_{axis+1}, ... a_{n-1}] which
   contains the indices of the top k elements (original indices from the input
   tensor).

Given two equivalent values, this operator uses the indices along the axis  as
 a tiebreaker. That is, the element with the lower index will appear first.
)DOC";
  }
  return R"DOC(
Retrieve the top-K elements along a specified axis. Given an input tensor of
shape [a_0, a_1, ..., a_{n-1}] and integer argument k, return two outputs:
  -Value tensor of shape [a_0, a_1, ..., a_{axis-1}, k, a_{axis+1}, ... a_{n-1}]
    which contains the values of the top k elements along the specified axis
  -Index tensor of shape [a_0, a_1, ..., a_{axis-1}, k, a_{axis+1}, ... a_{n-1}] which
   contains the indices of the top k elements (original indices from the input
   tensor).
Given two equivalent values, this operator uses the indices along the axis  as
 a tiebreaker. That is, the element with the lower index will appear first.
)DOC";
}

std::string MakeSumDoc(int since_version) {
  if (since_version <= 6) {
    return R"DOC(Element-wise sum of each of the input tensors. All inputs and outputs must
have the same shape and data type.
)DOC";
  }
  return R"DOC(Element-wise sum of each of the input tensors (with Numpy-style broadcasting support).
All inputs and outputs must have the same data type.

This operator supports **multidirectional (i.e., Numpy-style) broadcasting**; for more details please check [the doc](Broadcasting.md).
)DOC";
}

std::string MakeMaxDoc(int since_version) {
  if (since_version <= 6) {
    return R"DOC(Element-wise max of each of the input tensors. All inputs and outputs must
have the same shape and data type.
)DOC";
  }
  return R"DOC(Element-wise max of each of the input tensors (with Numpy-style broadcasting support).
All inputs and outputs must have the same data type.

This operator supports **multidirectional (i.e., Numpy-style) broadcasting**; for more details please check [the doc](Broadcasting.md).
)DOC";
}

std::string MakeMinDoc(int since_version) {
  if (since_version <= 6) {
    return R"DOC(Element-wise min of each of the input tensors. All inputs and outputs must
have the same shape and data type.
)DOC";
  }
  return R"DOC(Element-wise min of each of the input tensors (with Numpy-style broadcasting support).
All inputs and outputs must have the same data type.

This operator supports **multidirectional (i.e., Numpy-style) broadcasting**; for more details please check [the doc](Broadcasting.md).
)DOC";
}

std::string MakeMeanDoc(int since_version) {
  if (since_version <= 6) {
    return R"DOC(Element-wise mean of each of the input tensors. All inputs and outputs must
have the same shape and data type.
)DOC";
  }
  return R"DOC(Element-wise mean of each of the input tensors (with Numpy-style broadcasting support).
All inputs and outputs must have the same data type.

This operator supports **multidirectional (i.e., Numpy-style) broadcasting**; for more details please check [the doc](Broadcasting.md).
)DOC";
}

std::string MakeEinsumDoc() {
  return R"DOC(
An einsum of the form `term1, term2 -> output-term` produces an output tensor using the following equation

```
output[output-term] = reduce-sum( input1[term1] * input2[term2] )
```

where the reduce-sum performs a summation over all the indices occurring in the input terms (term1, term2)
that do not occur in the output-term.

The Einsum operator evaluates algebraic tensor operations on a sequence of tensors, using the Einstein summation
convention. The equation string contains a comma-separated sequence of lower case letters and/or upper case letters.
Each term corresponds to an operand tensor, and the characters within the terms correspond to operands dimensions.
Lower case letters and upper case letters are treated as distinct symbols, that is, "a" and "A" refer to different
symbols.

This sequence may be followed by "->" to separate the left and right hand side of the equation.
If the equation contains "->" followed by the right-hand side, the explicit (not classical) form of the Einstein
summation is performed, and the right-hand side indices indicate output tensor dimensions. In other cases,
output indices are (implicitly) set to the sequence of indices appearing exactly once in the equation, sorted in
increasing order of their ASCII values (so that all upper case letters precede all lower case letters, e.g.,
"A" < "Z" < "a" < "z").

When a dimension character is repeated in the left-hand side, it represents summation along the dimension.

The equation may contain ellipsis ("...") to enable broadcasting. Ellipsis must indicate a fixed number of dimensions.
Specifically, every occurrence of ellipsis in the equation must represent the same number of dimensions.
The right-hand side may contain exactly one ellipsis. In implicit mode, the ellipsis dimensions are set to the
beginning of the output. The equation string may contain space (U+0020) character.
)DOC";
}

std::string MakeDFTDoc(int since_version) {
  if (since_version <= 17) {
    return R"DOC(Computes the discrete Fourier transform of input.)DOC";
  }
  return R"DOC(Computes the discrete Fourier Transform (DFT) of the input.

Assuming the input has shape `[M, N]`, where `N` is the dimension over which the
DFT is computed and `M` denotes the conceptual "all other dimensions,"
the DFT `y[m, k]` of shape `[M, N]` is defined as

$$y[m, k] = \sum_{n=0}^{N-1} e^{-2 \pi j \frac{k n}{N} } x[m, n] ,$$

and the inverse transform is defined as

$$x[m, n] = \frac{1}{N} \sum_{k=0}^{N-1} e^{2 \pi j \frac{k n}{N} } y[m, k] ,$$

where $j$ is the imaginary unit.

The actual shape of the output is specified in the "output" section.

Reference: https://docs.scipy.org/doc/scipy/tutorial/fft.html
)DOC";
}

std::string MakeSTFTDoc(int /*since_version*/) {
  return R"DOC(Computes the Short-time Fourier Transform of the signal.

The STFT is computed by sliding a window of length `frame_length` over the signal with a
step size of `frame_step`, computing a DFT of each windowed frame.

The number of frames in the output is computed as:

  `frames = floor((signal_length - frame_length) / frame_step) + 1`

Constraints on inputs:
- `frame_step` must be a scalar.
- `frame_length` must be a scalar. When omitted and `window` is provided, `frame_length`
  is inferred from `window.shape[0]`. When both `window` and `frame_length` are omitted,
  `frame_length` defaults to `signal_length`.
- `window` must be a 1-D tensor. When omitted, a rectangular (all-ones) window of length
  `frame_length` is used. When both `window` and `frame_length` are provided, the length
  of the `window` tensor must equal `frame_length`.
)DOC";
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_op::math
