# source: https://github.com/onnx/onnx/blob/main/onnx/checker.py
"""Checker helpers for onnx_light."""

from __future__ import annotations

from ..onnx_py import _onnxpyprotoop as _P, _onnxpyprotolib as _C  # type: ignore

_checker = _C.checker  # type: ignore

#: Raised when a model or proto fails validation; ``code`` is a stable rule identifier or None.
ValidationError = _checker.ValidationError


def check_model(
    model: _C.ModelProto | str,  # type: ignore
    *,
    full_check: bool = False,
    skip_opset_compatibility_check: bool = False,
    check_custom_domain: bool = False,
    skip_external_data_location_check: bool = False,
    check_external_data_files: bool = True,
) -> None:
    """Checks a model and raises checker.ValidationError on invalid content.

    Validates the model's IR structure, including topological ordering of nodes,
    SSA form, schema compliance, and metadata consistency.

    A filesystem path may be provided to validate external tensors relative to
    the model file. When ``check_external_data_files`` is False, the checker
    validates external data references without accessing their files. When
    ``skip_external_data_location_check`` is True, location validation is
    skipped entirely; this is not recommended for untrusted models.

    Raises:
        ValidationError: If the model fails validation. Its ``code`` attribute names
            the failed rule, such as ``"input-not-defined"``, or is None for rules
            without a code. Codes are stable across releases; messages are not.
            See :doc:`/api/python/onnx/checker` for the error-code reference.
    """
    _checker.check_model(
        model,
        full_check=full_check,
        skip_opset_compatibility_check=skip_opset_compatibility_check,
        check_custom_domain=check_custom_domain,
        skip_external_data_location_check=skip_external_data_location_check,
        check_external_data_files=check_external_data_files,
    )


def check_attribute(attribute: _C.AttributeProto) -> None:  # type: ignore
    """Checks an attribute and raises checker.ValidationError on invalid content.

    Raises:
        ValidationError: If the attribute is invalid.
    """
    oneof = [
        attribute.has_f(),
        attribute.has_i(),
        attribute.has_s(),
        attribute.has_t(),
        attribute.has_sparse_tensor(),
        attribute.has_g(),
        attribute.has_tp(),
        attribute.has_floats(),
        attribute.has_ints(),
        attribute.has_strings(),
        attribute.has_tensors(),
        attribute.has_sparse_tensors(),
        attribute.has_graphs(),
        attribute.has_type_protos(),
    ]
    if not any(oneof):
        raise ValidationError(f"The attribute {attribute.name!r} has no value: {attribute}")
    if sum(oneof) != 1:
        raise ValidationError(
            f"The attribute {attribute.name!r} has more than one value: {attribute}"
        )


def check_sparse_tensor(sparse_tensor: _P.SparseTensorProto) -> None:  # type: ignore
    """Checks a sparse tensor and raises checker.ValidationError on invalid content.

    Raises:
        ValidationError: If the sparse tensor is invalid.
    """
    if len(sparse_tensor.dims) != 2:
        raise ValidationError(f"Only 2D sparse tensors are allowed: {tuple(sparse_tensor.dims)}")


def check_graph(graph: _P.GraphProto) -> None:  # type: ignore
    """Checks a graph and raises checker.ValidationError on invalid content.

    Raises:
        ValidationError: If the graph is invalid.
    """
    if not isinstance(graph, _P.GraphProto):  # type: ignore
        raise ValidationError(f"Expected a GraphProto, got {type(graph)}")
    try:
        _P._validate_graph_dim_ranges(graph)
    except ValueError as exc:
        raise ValidationError(str(exc)) from exc


def check_function_call_cycles(model: _P.ModelProto) -> None:  # type: ignore
    """Checks for cycles in model-local function call graph.

    Raises:
        ValidationError: If the model contains cyclic function references.
    """
    _checker.check_function_call_cycles(model)
