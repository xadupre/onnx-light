import re
from typing import Pattern, Union

try:
    from ..onnx_py._onnxpybackend.backend_test import (  # type: ignore # noqa: F401
        TestCase,
        TestCaseKind,
        TestCaseTag,
        TestMode,
        collect_test_cases,
    )
except ImportError as exc:  # pragma: no cover - exercised only in reduced builds
    raise ImportError(
        "onnx-light was built without the backend-test extensions "
        "(ONNX_LIGHT_BUILD_KERNELS=OFF); install the full build to use the "
        "backend test cases."
    ) from exc
from ..onnx_lib.backend.test.case import collect_test_case, get_test_case, make_test_class  # type: ignore # noqa: F401


def make_qwen3_like_model(
    num_hidden_layers: int = 4,
    hidden_size: int = 1024,
    intermediate_size: int = 3072,
    num_attention_heads: int = 16,
    num_key_value_heads: int = 8,
    head_dim: int = 128,
    vocab_size: int = 32000,
):
    """Returns a fused Qwen3-like ONNX model for shape analysis.

    The weights are synthetic external references without tensor data, so the
    model cannot be executed until the weights are materialized. This produces
    the fused backend test architecture, not an exact Qwen3 export.

    Args:
        num_hidden_layers: Number of transformer layers.
        hidden_size: Residual stream width.
        intermediate_size: MLP intermediate width.
        num_attention_heads: Number of query heads.
        num_key_value_heads: Number of key/value heads; must divide query heads.
        head_dim: Width of each attention head; must be even.
        vocab_size: Vocabulary size.

    Returns:
        A ModelProto with symbolic batch and sequence dimensions.

    Raises:
        ValueError: If a dimension is non-positive, incompatible, or overflows.
    """
    from ..onnx_py._onnxpybackend import backend_test as _C  # type: ignore[attr-defined]

    return _C.make_qwen3_like_model(
        num_hidden_layers,
        hidden_size,
        intermediate_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        vocab_size,
    )


def collect_test_cases_by_name(
    pattern: Union[str, Pattern[str]],
    include_big: bool = False,
    mode: "TestMode | None" = None,
    generate_benchmark_expected_outputs: bool = False,
) -> list[TestCase]:
    """Returns the C++-implemented backend test cases whose name matches *pattern*.

    The actual filtering happens in C++
    (``onnx_kernels::CollectTestCasesByName``) using
    ``std::regex_search`` with ECMAScript syntax. A compiled
    :class:`re.Pattern` is accepted for convenience and is forwarded as
    its source string.

    Args:
        pattern: A regular expression (as a string or a pre-compiled
            :class:`re.Pattern`) matched against :attr:`TestCase.name`.
            Use ``"^...$"`` to require a full match.
        include_big: When ``True``, includes backend test cases whose name
            contains ``"_big_"``. Defaults to ``False``, which keeps these
            big cases excluded.
        mode: Selects the generation mode. ``TestMode.TEST`` (the default
            when ``None``) yields the standard correctness cases;
            ``TestMode.BENCHMARK`` yields large benchmark-sized cases where
            supported.

    Returns:
        The list of :class:`TestCase` instances (in their natural
        registration order) whose ``name`` matches *pattern*.

    Raises:
        TypeError: If *pattern* is neither a string nor a compiled
            regular expression.
        ValueError: If *pattern* is not a valid regular expression.
    """
    if isinstance(pattern, str):
        source = pattern
    elif isinstance(pattern, re.Pattern):
        source = pattern.pattern
    else:
        raise TypeError(
            "pattern must be a str or a compiled re.Pattern, got {type(pattern).__name__}."
        )
    from ..onnx_py._onnxpybackend import backend_test as _C  # type: ignore[attr-defined]

    if mode is None:
        mode = _C.TestMode.TEST
    return _C.collect_test_cases_by_name(
        source,
        include_big=include_big,
        mode=mode,
        generate_benchmark_expected_outputs=generate_benchmark_expected_outputs,
    )
