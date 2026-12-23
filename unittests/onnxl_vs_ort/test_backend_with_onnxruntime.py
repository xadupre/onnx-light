import platform
import sys
import unittest
import numpy as np
from packaging.version import Version
import onnx_light.onnx.helper as oh
from onnx_light.onnx import TensorProto
from onnx_light.ext_test_case import import_or_skip, InferenceSessionAllTypes
from onnx_light.onnx_lib.backend.runtime_coverage import ort_max_ir_version, ort_max_opset_version

# The backend test registries are only available in the full build; skip this
# module on a reduced build (ONNX_LIGHT_BUILD_KERNELS=OFF).
make_test_class = import_or_skip("onnx_light.onnx.backend", "make_test_class")
onnxruntime = import_or_skip("onnxruntime")
_ort_errors = import_or_skip("onnxruntime.capi.onnxruntime_pybind11_state")


def _is_known_unsupported_ort_error(exc: Exception) -> bool:
    """Identifies specific unsupported types and kernels reported by ORT."""
    if isinstance(exc, _ort_errors.InvalidArgument):
        detail = str(exc).partition(" : INVALID_ARGUMENT : ")[2]
        return any(
            detail == f"Failed to load model with error: Invalid tensor data type {int(dtype)}."
            for dtype in (TensorProto.TIMESTAMP, TensorProto.DURATION)
        )
    if isinstance(exc, _ort_errors.Fail):
        detail = str(exc).partition(" : FAIL : ")[2]
        return any(
            detail == f"Exception during loading: MLDataType for: tensor({dtype}) "
            "is not currently registered or supported"
            for dtype in ("float6e2m3", "float6e3m2")
        )
    if isinstance(exc, _ort_errors.NotImplemented):
        detail = str(exc).partition(" : NOT_IMPLEMENTED : ")[2]
        return any(
            detail.startswith(
                (
                    f"Could not find an implementation for {operator} node with name ",
                    f"Failed to find kernel for {operator} (node:",
                )
            )
            for operator in ("Swish(24)", "OneHot(28)")
        )
    return False


def onnxruntime_backend(model, *inputs: np.ndarray) -> list[np.ndarray]:
    """
    Runs an ONNX model using ONNXRuntime with support for all dtypes.

    Args:
        model: The ONNX model (onnx_light.ModelProto) to run
        *inputs: Input arrays for the model

    Returns:
        List of output arrays from the model
    """
    max_ir_version = ort_max_ir_version()
    if model.ir_version > max_ir_version:
        raise unittest.SkipTest(
            f"model IR version {model.ir_version} exceeds onnxruntime maximum {max_ir_version}"
        )
    max_opset_version = ort_max_opset_version()
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx") and opset.version > max_opset_version:
            raise unittest.SkipTest(
                f"model opset version {opset.version} exceeds "
                f"onnxruntime maximum {max_opset_version}"
            )

    try:
        sess = InferenceSessionAllTypes(model)
    except (_ort_errors.InvalidArgument, _ort_errors.Fail, _ort_errors.NotImplemented) as exc:
        if not _is_known_unsupported_ort_error(exc):
            raise
        raise unittest.SkipTest(f"ONNX Runtime does not support this case: {exc}") from exc

    # Get input names and create feed dict
    input_names = [inp.name for inp in sess._sess.get_inputs()]
    input_dict = dict(zip(input_names, inputs))

    # Run inference
    outputs = sess.run(None, input_dict)
    return outputs


ORT_EXCLUDE_REGEX = [
    # ORT/reference parity mismatches in focused C++ cases.
    r"^test_cc_stft_complex_batched$",
    r"^test_cc_stft_default_frame_length$",
    r"^test_cc_image_decoder_",
    # ORT does not register complex Cast inputs or outputs.
    r"^test_cc_cast_(?:COMPLEX64|COMPLEX128)_to_",
    r"^test_cc_cast_.*_to_(?:COMPLEX64|COMPLEX128)$",
    # Preview ops/functions are not registered in ORT.
    r"^test_cc_flexattention_",
    # Light-only ai.rt ops are not registered in ORT.
    r"^test_cc_delayedinitializer_",
    r"^test_cc_(?:de)?quantize_",
    # frame.onnx ops read views stored as extended initializers, unknown to ORT.
    r"^test_cc_frame_",
    # ORT exposes different Attention intermediates than the ONNX reference.
    r"^test_cc_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask_causal$",
    r"^test_cc_attention_4d_with_past_and_present_qk_matmul_bias_4d_mask_causal$",
    r"^test_cc_attention_3d_with_past_and_present_qk_matmul_bias$",
    r"^test_cc_attention_4d_with_qk_matmul_bias$",
    r"^test_cc_attention_4d_with_past_and_present_qk_matmul_bias$",
    r"^test_cc_attention_4d_with_past_and_present_qk_matmul_bias_3d_mask$",
    r"^test_cc_attention_4d_with_past_and_present_qk_matmul_bias_4d_mask$",
    r"^test_cc_attention_4d_softcap_neginf_mask$",
    r"^test_cc_attention_4d_softcap_neginf_mask_poison$",
    r"^test_cc_attention_23_boolmask_fullymasked_row_nan_robustness$",
    r"^test_cc_attention_causal_boolmask_nan_robustness$",
    r"^test_cc_attention_23_fullymasked_qk_matmul_output_mode3_zero$",
    r"^test_cc_attention_24_fullymasked_qk_matmul_output_mode3_zero$",
    r"^test_cc_attention_4d_causal_nonpad_attn_mask_composition$",
    r"^test_cc_attention_4d_causal_nonpad_batch_prefill$",
    r"^test_cc_attention_4d_causal_nonpad_continued_prefill$",
    r"^test_cc_attention_4d_causal_nonpad_negative_offset_structural_empty$",
    r"^test_cc_attention_4d_gqa_causal_nonpad_decode$",
    r"^test_cc_attention_4d_gqa_causal_nonpad_decode_fp16$",
    # ORT does not yet implement the opset-24 offset-aware (bottom-right)
    # causal frontier for an external KV cache (``nonpad_kv_seqlen`` without
    # ``past_key``); see ONNX PR #8068.
    r"^test_cc_attention_4d_causal_nonpad_kv_continued_prefill$",
    # ORT 1.27 does not yet register the opset-25 local-window attributes.
    r"^test_cc_attention_(?:.*local_window.*|bidirectional_window)$",
    # Preview training ops are not registered in ORT.
    r"^test_cc_adam_",
    r"^test_adam$",
    r"^test_adam_multiple$",
    r"^test_adagrad$",
    r"^test_adagrad_multiple$",
    r"^test_momentum$",
    r"^test_momentum_multiple$",
    r"^test_nesterov_momentum$",
    # Random ops are missing or nondeterministic in ORT.
    r"^test_cc_bernoulli$",
    r"^test_cc_bernoulli_double$",
    r"^test_cc_bernoulli_seed$",
    r"^test_cc_multinomial$",
    r"^test_cc_multinomial_seeded$",
    r"^test_cc_multinomial_int64$",
    r"^test_cc_randomnormal$",
    r"^test_cc_randomnormal_double$",
    r"^test_cc_randomnormal_seeded$",
    r"^test_cc_randomnormallike$",
    r"^test_cc_randomnormallike_double$",
    r"^test_cc_randomnormallike_seeded$",
    r"^test_cc_randomuniform$",
    r"^test_cc_randomuniform_double$",
    r"^test_cc_randomuniform_seeded$",
    r"^test_cc_randomuniformlike$",
    r"^test_cc_randomuniformlike_double$",
    r"^test_cc_randomuniformlike_seeded$",
    r"^test_training_dropout$",
    r"^test_training_dropout_mask$",
    r"^test_training_dropout_default$",
    r"^test_training_dropout_default_mask$",
    # ORT only wires float kernels for these ai.onnx.ml cases.
    r"^test_cc_binarizer_int64$",
    r"^test_cc_scaler_int64$",
    # ORT's binary LinearClassifier Z output uses [1-z, z] instead of the spec's [-z, z].
    r"^test_cc_linearclassifier_int64_binary$",
    # ORT returns wrong labels for the binary TreeEnsembleClassifier test case.
    r"^test_cc_treeensembleclassifier_int64_binary$",
    # ORT divides by zero for SOFTMAX_ZERO zero-sum scores (NaN/Inf), whereas
    # onnx-light deliberately uses a uniform 1/n_targets robustness fallback.
    r"^test_cc_treeensemble_softmax_zero_sum_zero_(1|2|3|5)_(float|double)$",
    # ORT returns ZipMap outputs in a different carrier format.
    r"^test_cc_zipmap_",
    # ORT only supports scalar/1-element zero points for MatMulInteger.
    r"^test_cc_matmulinteger_per_col_b_zp$",
    r"^test_cc_matmulinteger_per_row_a_zp$",
    # ORT rounds this FLOAT16 QuantizeLinear regression incorrectly; see
    # microsoft/onnxruntime#32452.
    r"^test_quantizelinear_float16_rounding$",
    # ORT rejects FLOAT16 scales for QLinearMatMul.
    r"^test_cc_qlinearmatmul_2D_uint8_float16$",
    r"^test_cc_qlinearmatmul_2D_int8_float16$",
    r"^test_cc_qlinearmatmul_3D_uint8_float16$",
    r"^test_cc_qlinearmatmul_3D_int8_float16$",
    # ORT 1.27 still mishandles the opset-18 ceil_mode+count_include_pad
    # AveragePool tail windows tracked by microsoft/onnxruntime#29629.
    r"^test_cc_averagepool_18_ceil_count_include_pad_1d$",
    r"^test_cc_averagepool_18_ceil_count_include_pad_2d$",
    # ORT 1.27 ignores dilations when computing SAME_* output dimensions.
    r"^test_cc_averagepool_1d_dilations_same_(?:lower|upper)$",
    # ORT is missing kernels for these ops or dtypes.
    r"^test_cc_globallppool_",
    r"^test_cc_maxroipool_",
    # The backend harness cannot feed these map-typed inputs to ORT.
    r"^test_cc_dict_vectorizer_",
    r"^test_cc_cast_map_",
    # ORT rejects these mixed-dtype or batchwise sequence patterns.
    r"^test_cc_feature_vectorizer_mixed_dtypes$",
    # More single-op kernel gaps and focused parity checks.
    r"^test_bitshift_right_uint16$",
    r"^test_bitshift_left_uint16$",
    r"^test_bitcast_",
    r"^test_cc_top_k_uint64$",
    # TopK(sorted=0) is valid, but ORT may return the top-k set in a different
    # order because the schema leaves it undefined.
    r"^test_cc_top_k_not_sorted$",
    r"^test_pow_types_float32_uint32$",
    r"^test_pow_types_float32_uint64$",
    r"^test_max_int16$",
    r"^test_max_uint16$",
    r"^test_min_int16$",
    r"^test_min_uint16$",
    # dim0_offset < dim0_size was false. Invalid dim0_offset of 0. Dimension 0 is 0
    r"^test_cc_scan_zero_trip_count$",
    # ORT CPU does not register int16/int64 kernels for Relu(14).
    r"^test_cc_relu_int16$",
    r"^test_cc_relu_int64$",
    # ORT CPU does not register these bfloat16 kernels.
    r"^test_cc_(abs|add|ceil|div|elu|equal|erf|exp|floor|gelu_default|greater|greater_or_equal|isnan|less|less_or_equal|log|mul|neg|reciprocal|relu|sigmoid|sign|softplus|softsign|sqrt|sub|tanh)_bfloat16$",
    r"^test_cc_(greater_or_equal|less_or_equal)_bfloat16_2d$",
    r"^test_mod_mixed_sign_bfloat16$",
    r"^test_cc_mod_bfloat16_fmod$",
    r"^test_cc_pow_types_bfloat16_float32$",
    r"^test_cc_(reducel1|reduceprod|reducesum|cumprod)_.*_bfloat16$",
    # ORT has no CPU implementation for Mean(DOUBLE).
    r"^test_cc_mean_.*_double_opset_(8|13)$",
    # ORT restricts linear and cubic Resize to rank-2 through rank-5 inputs.
    r"^test_cc_resize_(crop_(fractional|singleton)_linear|pytorch_singleton_(linear|cubic))$",
    # ORT rejects Det(BFLOAT16) and has no CPU implementation for Det(DOUBLE).
    r"^test_cc_det_(bfloat16(?:_.*)?|double)$",
    # ORT IRFFT mishandles the ``inverse=1, onesided=1`` combination.
    r"^test_cc_dft_irfft(_opset19|_roundtrip|_roundtrip_opset19)?$",
    # ORT does not support Optional loop-carried state in this graph structure.
    r"^test_cc_loop16_seq_none$",
    # ORT does not support these Sequence/Optional graph patterns.
    r"^test_cc_identity_sequence$",
    r"^test_cc_identity_opt$",
    r"^test_cc_if_seq$",
    r"^test_cc_if_opt$",
    # ORT rejects the empty-name encoding of the optional ``axes`` input.
    r"^test_cc_squeeze_empty_axes_name$",
    # ORT does not support batchwise recurrent operations (layout == 1).
    r"^test_cc_gru_batchwise$",
    r"^test_cc_lstm_batchwise$",
    r"^test_cc_simple_rnn_batchwise$",
    # ...
    r"e2m1.*",
    r"e4m3.*",
    r"e5m2.*",
    r"float8.*",
    # ORT does not implement Cast(21) to FLOAT8E8M0 for these boundary cases.
    r"^test_cc_cast_e8m0_(?:FLOAT_subnormal|DOUBLE_boundary)$",
    r"quantizelinear_u?int2.*",
    r"quantizelinear_u?int4.*",
    # ...
    r"E2M1.*",
    r"E4M3.*",
    r"E5M2.*",
    r"FLOAT8.*",
    r"to_BFLOAT16.*",
    r"to_U?INT[24].*",
    r"castlike_U?INT[24].*",
    r"cast_U?INT[24].*",
    r"to_STRING",
    r"prelu_inf.*",
    r"sequence.*",
    # ONNX Runtime's Where kernel does not implement these dtypes.
    r"^test_cc_where_(bool|int8|int16|uint16|uint32|uint64)$",
    # ONNX Runtime's ReduceMax does not implement the empty-set reduction for
    # the bool type ("ReduceMax is not defined for empty set with bool type"),
    # whereas onnx-light follows the ONNX reference (onnx/onnx#8312).
    r"^test_reduce_max_empty_set_bool$",
]

# Exclusions that only apply on a given platform. On macOS/arm64 ONNX Runtime
# saturates out-of-range floating-point values when casting to ``UINT16`` (for
# example ``-1.5 -> 0``), whereas onnx-light — like ONNX Runtime on x86 —
# applies the modular wrap the reference kernel defines (``-1.5 -> 65535``).
# Out-of-range float-to-integer conversion is undefined behaviour, so these
# cases only agree with ONNX Runtime off macOS; keep the coverage everywhere
# else and drop just these here.
_MACOS_ORT_EXCLUDE_REGEX = [r"^test_cc_cast(like)?_(FLOAT|FLOAT16|BFLOAT16)_to_UINT16$"]
if sys.platform == "darwin":
    ORT_EXCLUDE_REGEX.extend(_MACOS_ORT_EXCLUDE_REGEX)

# On Apple silicon (arm64), ONNX Runtime saturates out-of-range float -> UINT16
# casts to 0 (the AArch64 ``fcvtzu`` instruction saturates), whereas onnx-light
# and ORT on x86-64 produce the well-defined modular result (e.g. ``-1.5`` casts
# to ``65535``). Converting an out-of-range floating-point value to an unsigned
# integer is undefined behaviour in C/C++ and ONNX leaves it unspecified, so
# exclude these float-family -> UINT16 parity checks on macOS only.
if platform.system() == "Darwin":
    ORT_EXCLUDE_REGEX.append(r"^test_cc_cast(like)?_(FLOAT|FLOAT16|BFLOAT16)_to_UINT16$")

# ORT computes Hann windows in float32 rather than the expected values' double
# precision. Allow one bfloat16 rounding step without relaxing native comparisons.
TestOrtBackend = make_test_class(
    onnxruntime_backend,
    exclude_regex=ORT_EXCLUDE_REGEX,
    rtols={"test_cc_hannwindow_bfloat16": 2**-7, "test_cc_hannwindow_bfloat16_symmetric": 2**-7},
)

# Keep these known ORT limitations executable: an unexpected success must fail
# so the marker is removed when ORT catches up with the ONNX reference.
_lp_normalization_failures = [
    f"lpnormalization_finite_extreme_p{p}_magnitude_{magnitude}_axis_{axis}"
    for p, magnitude in ((1, 127), (2, 127), (2, 99), (2, -100), (2, -149))
    for axis in (-1, 0, 1)
]
_where_bfloat16_failures = [
    f"where_bfloat16{broadcast}_opset_{version}"
    for broadcast in ("", "_bcast")
    for version in (16, 20)
]
_batchnorm_saved_var_failures = [
    "batchnorm_opset9_training_default_momentum",
    "batchnorm_opset9_training_explicit_momentum",
]
_expected_failure_cases = [
    # ORT 1.32 overflows or underflows intermediate Lp norms for these finite inputs.
    *_lp_normalization_failures,
    # ORT CPU has no BFLOAT16 Where kernel; the native backend still covers these cases.
    *_where_bfloat16_failures,
    # ORT CPU returns inverse standard deviation in the opset-9 saved_var output.
    *_batchnorm_saved_var_failures,
    # ORT 1.30 overflows intermediate sums despite finite ReduceMean outputs.
    # Keep the correct expectations executable and track separately from #5626
    # (xadupre/onnx-light#5636).
    "reducemean_finite_range_float_17",
    "reducemean_finite_range_float_18",
    "reducemean_finite_range_double_17",
    "reducemean_finite_range_double_18",
    # ORT omits ceil-tail padding from the dilated AveragePool divisor
    # (microsoft/onnxruntime#29629).
    "averagepool_3d_dilated_ceil_padding_divisor",
    "averagepool_3d_dilations_large_count_include_pad_is_1_ceil_mode_is_True",
    # ORT rejects four spatial dimensions with "Unsupported pooling size".
    "maxunpool_export_4d",
    # ORT returns -inf rather than NaN for part of this nonfinite input.
    "reference_logsoftmax_nonfinite",
    # ORT does not preserve tiny nonzero log-softmax probabilities and losses;
    # BFLOAT16 variants also use unsupported ReduceMax / NegativeLogLikelihoodLoss kernels.
    *[
        f"reference_logsoftmax_small_log_probability_{dtype}_axis_{axis}"
        for dtype in ("bfloat16", "float32", "float64")
        for axis in ("-1", "0", "1")
    ],
    *[
        f"reference_sce_small_loss_{dtype}_{reduction}{log_prob}"
        for dtype in ("bfloat16", "float32", "float64")
        for reduction in ("mean", "none", "sum")
        for log_prob in ("", "_log_prob")
    ],
    # These supported-dtype cases remain covered by the native runtime. ORT CPU
    # lacks the corresponding kernels, including primitives in schema functions.
    "logsoftmax_many_classes_bfloat16",
    "softmax_cross_entropy_loss_many_classes_bfloat16_mean",
    "softmax_cross_entropy_loss_many_classes_bfloat16_mean_log_prob",
    "softmax_cross_entropy_loss_many_classes_bfloat16_mean_weighted",
    "softmax_cross_entropy_loss_many_classes_bfloat16_mean_weighted_log_prob",
    "softmax_cross_entropy_loss_many_classes_bfloat16_none",
    "softmax_cross_entropy_loss_many_classes_bfloat16_none_log_prob",
    "softmax_cross_entropy_loss_many_classes_bfloat16_none_weighted",
    "softmax_cross_entropy_loss_many_classes_bfloat16_none_weighted_log_prob",
    "softmax_cross_entropy_loss_many_classes_bfloat16_sum",
    "softmax_cross_entropy_loss_many_classes_bfloat16_sum_log_prob",
    "softmax_cross_entropy_loss_many_classes_bfloat16_sum_weighted",
    "softmax_cross_entropy_loss_many_classes_bfloat16_sum_weighted_log_prob",
    "instancenorm_bfloat16_large_values",
    "lrn_bfloat16_large_values",
    "supported_dtype_Acos_BFLOAT16",
    "supported_dtype_Acosh_BFLOAT16",
    "supported_dtype_Asin_BFLOAT16",
    "supported_dtype_Asinh_BFLOAT16",
    "supported_dtype_Atan_BFLOAT16",
    "supported_dtype_Atanh_BFLOAT16",
    "supported_dtype_Conv_BFLOAT16",
    "supported_dtype_Cos_BFLOAT16",
    "supported_dtype_Cosh_BFLOAT16",
    "supported_dtype_Erf_DOUBLE",
    "supported_dtype_Gemm_BFLOAT16",
    "supported_dtype_GlobalLpPool_BFLOAT16",
    "supported_dtype_GlobalLpPool_DOUBLE",
    "supported_dtype_GlobalLpPool_FLOAT16",
    "supported_dtype_HardSwish_BFLOAT16",
    "supported_dtype_MatMul_BFLOAT16",
    "supported_dtype_Mish_BFLOAT16",
    "supported_dtype_Mish_DOUBLE",
    "supported_dtype_PRelu_BFLOAT16",
    "supported_dtype_PRelu_UINT64",
    "supported_dtype_ReduceMean_BFLOAT16",
    "supported_dtype_Round_BFLOAT16",
    "supported_dtype_Sin_BFLOAT16",
    "supported_dtype_Sinh_BFLOAT16",
    "supported_dtype_Softmax_BFLOAT16",
    "supported_dtype_Softplus_DOUBLE",
    "supported_dtype_Softsign_DOUBLE",
    "supported_dtype_SwiGLU_DOUBLE",
    "supported_dtype_Tan_BFLOAT16",
    # The schema expansion mixes FLOAT constants with DOUBLE inputs (#5611).
    "supported_dtype_MeanVarianceNormalization_DOUBLE",
]

# The negative-axis bug was fixed after ORT 1.31 (microsoft/onnxruntime#33232).
if Version(onnxruntime.__version__) < Version("1.32"):
    _expected_failure_cases.extend(
        [
            "reducemean_empty_negative_axis_keepdims",
            "reduceprod_empty_negative_axis_keepdims",
            "reducesum_empty_negative_axis_keepdims",
            "reducesum_empty_negative_axis_no_keepdims",
        ]
    )

for _case_name in _expected_failure_cases:
    _method_name = f"test_test_cc_{_case_name}"
    setattr(
        TestOrtBackend,
        _method_name,
        unittest.expectedFailure(getattr(TestOrtBackend, _method_name)),
    )


class TestOrtBackendErrorHandling(unittest.TestCase):
    def test_known_limitation_failures_have_expected_cause(self):
        for case_name in _lp_normalization_failures:
            with self.subTest(case=case_name):
                method = getattr(TestOrtBackend, f"test_test_cc_{case_name}")
                with self.assertRaisesRegex(
                    AssertionError, f"Output 0/0 mismatch for test 'test_cc_{case_name}'"
                ):
                    method(self)
        for case_name in _where_bfloat16_failures:
            with self.subTest(case=case_name):
                method = getattr(TestOrtBackend, f"test_test_cc_{case_name}")
                with self.assertRaisesRegex(
                    _ort_errors.NotImplemented,
                    r"Could not find an implementation for Where\(16\) node with name ",
                ):
                    method(self)
        for case_name in _batchnorm_saved_var_failures:
            with self.subTest(case=case_name):
                method = getattr(TestOrtBackend, f"test_test_cc_{case_name}")
                with self.assertRaisesRegex(
                    AssertionError, f"Output 0/4 mismatch for test 'test_cc_{case_name}'"
                ):
                    method(self)

    def test_only_specific_missing_capabilities_are_skipped(self):
        failures = [
            (
                _ort_errors.Fail(
                    "[ONNXRuntimeError] : 1 : FAIL : Exception during loading: MLDataType for: "
                    f"tensor({dtype}) is not currently registered or supported"
                ),
                True,
            )
            for dtype in ("float6e2m3", "float6e3m2")
        ]
        failures.extend(
            [
                (
                    _ort_errors.InvalidArgument(
                        "[ONNXRuntimeError] : 2 : INVALID_ARGUMENT : "
                        f"Failed to load model with error: Invalid tensor data type {dtype}."
                    ),
                    expected,
                )
                for dtype, expected in ((1001, True), (1002, True), (1003, False))
            ]
        )
        failures.extend(
            [
                (
                    _ort_errors.NotImplemented(
                        "[ONNXRuntimeError] : 9 : NOT_IMPLEMENTED : "
                        f"Could not find an implementation for {operator} node with name ''"
                    ),
                    True,
                )
                for operator in ("Swish(24)", "OneHot(28)")
            ]
        )
        failures.extend(
            [
                (
                    _ort_errors.NotImplemented(
                        "[ONNXRuntimeError] : 9 : NOT_IMPLEMENTED : "
                        "Failed to find kernel for Swish(24) (node:'' ep:'CPUExecutionProvider')"
                    ),
                    True,
                ),
                (_ort_errors.Fail("[ONNXRuntimeError] : 1 : FAIL : invalid model"), False),
                (
                    _ort_errors.Fail(
                        "[ONNXRuntimeError] : 1 : FAIL : invalid model: Exception during "
                        "loading: MLDataType for: tensor(float6e2m3) "
                        "is not currently registered or supported"
                    ),
                    False,
                ),
                (
                    _ort_errors.NotImplemented(
                        "[ONNXRuntimeError] : 9 : NOT_IMPLEMENTED : "
                        "Could not find an implementation for Abs(13) node with name "
                        "'Could not find an implementation for Swish(24) node with name '"
                    ),
                    False,
                ),
            ]
        )
        for exc, expected in failures:
            with self.subTest(error=str(exc)):
                self.assertEqual(_is_known_unsupported_ort_error(exc), expected)

    def test_invalid_graph_failure_is_not_skipped(self):
        graph = oh.make_graph(
            [oh.make_node("Identity", ["Y"], ["Y"])],
            "cycle",
            [],
            [oh.make_tensor_value_info("Y", TensorProto.FLOAT, [1])],
        )
        model = oh.make_model(
            graph, ir_version=ort_max_ir_version(), opset_imports=[oh.make_opsetid("", 18)]
        )
        with self.assertRaisesRegex(_ort_errors.Fail, "graph is not acyclic"):
            onnxruntime_backend(model)


if __name__ == "__main__":
    unittest.main(verbosity=2)
