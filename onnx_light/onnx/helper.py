import json
import re
from typing import Any, NoReturn

from .. import onnx
from ..onnx_py import _onnxpyprotoop
from ..onnx_proto._helper import (  # noqa: F401
    get_attribute_value,
    make_attribute,
    make_attribute_ref,
    make_empty_tensor_value_info,
    make_function,
    make_graph,
    make_map,
    make_map_type_proto,
    make_model,
    make_node,
    make_operatorsetid,
    make_opsetid,
    make_optional,
    make_optional_type_proto,
    make_sequence,
    make_sequence_type_proto,
    make_sparse_tensor,
    make_sparse_tensor_type_proto,
    make_sparse_tensor_value_info,
    make_tensor,
    make_tensor_sequence_value_info,
    make_tensor_type_proto,
    make_tensor_value_info,
    make_value_info,
    np_dtype_to_tensor_dtype,
    set_metadata_props,
    set_model_props,
    tensor_dtype_to_np_dtype,
    tensor_dtype_to_storage_tensor_dtype,
)

_LINEAGE_KEY = "onnx.lineage"
_LINEAGE_SHA256 = re.compile(r"[0-9a-f]{64}")


def set_dim_range(
    scope: onnx.GraphProto | onnx.FunctionProto,
    name: str,
    *,
    min: int | None = None,
    max: int | None = None,
    hint_max: int | None = None,
) -> None:
    """Replaces a symbolic dimension's range metadata, removing omitted properties."""
    _onnxpyprotoop._set_dim_range(scope, name, min, max, hint_max)


def get_dim_ranges(
    scope: onnx.GraphProto | onnx.FunctionProto,
) -> dict[str, tuple[int, int | None, int | None]]:
    """Returns local declarations as ``name: (min, max, hint_max)``."""
    return _onnxpyprotoop._get_dim_ranges(scope)


def _lineage_prop(model: onnx.ModelProto) -> onnx.StringStringEntryProto | None:
    prop = None
    for candidate in model.metadata_props:
        if candidate.key == _LINEAGE_KEY:
            if prop is not None:
                raise ValueError(f"{_LINEAGE_KEY} occurs more than once")
            prop = candidate
    return prop


def _check_lineage_entry(entry: Any, index: int) -> None:
    prefix = f"lineage entry {index}"
    if not isinstance(entry, dict):
        raise ValueError(f"{prefix} must be a JSON object")
    for field in ("tool", "version", "action"):
        value = entry.get(field)
        if not isinstance(value, str) or not value:
            raise ValueError(f"{prefix} must have a non-empty string {field!r}")
    if "timestamp" in entry and not isinstance(entry["timestamp"], str):
        raise ValueError(f"{prefix}: 'timestamp' must be a string")
    if "details" in entry and not isinstance(entry["details"], dict):
        raise ValueError(f"{prefix}: 'details' must be a JSON object")
    if "input_sha256" in entry:
        digest = entry["input_sha256"]
        if not isinstance(digest, str) or not _LINEAGE_SHA256.fullmatch(digest):
            raise ValueError(f"{prefix}: 'input_sha256' must be 64 lowercase hexadecimal digits")


def _reject_json_constant(name: str) -> NoReturn:
    raise ValueError(f"{name} is not valid JSON")


def _parse_lineage(value: str) -> list[dict[str, Any]]:
    try:
        entries = json.loads(value, parse_constant=_reject_json_constant)
    except ValueError as exc:
        raise ValueError(f"{_LINEAGE_KEY} is not valid JSON: {exc}") from None
    except RecursionError:
        raise ValueError(f"{_LINEAGE_KEY} is nested too deeply") from None
    if not isinstance(entries, list):
        raise ValueError(f"{_LINEAGE_KEY} must be a JSON array")
    for index, entry in enumerate(entries):
        _check_lineage_entry(entry, index)
    return entries


def _check_lineage_strings(value: Any) -> None:
    if isinstance(value, str):
        str.encode(value, "utf-8")
    elif isinstance(value, dict):
        for key, child in value.items():
            if not isinstance(key, str):
                raise TypeError("lineage JSON object keys must be strings")
            str.encode(key, "utf-8")
            _check_lineage_strings(child)
    elif isinstance(value, (list, tuple)):
        for child in value:
            _check_lineage_strings(child)


def get_model_lineage(model: onnx.ModelProto) -> list[dict[str, Any]]:
    """Returns the model's tool lineage entries, oldest first.

    Returns:
        An empty list if the model does not have an ``onnx.lineage`` entry.

    Raises:
        ValueError: If the lineage is malformed or its metadata key is duplicated.
    """
    prop = _lineage_prop(model)
    return [] if prop is None else _parse_lineage(prop.value)


def append_model_lineage(
    model: onnx.ModelProto,
    tool: str,
    version: str,
    action: str,
    *,
    details: dict[str, Any] | None = None,
    timestamp: str | None = None,
    input_sha256: str | None = None,
    set_producer: bool = True,
) -> None:
    """Appends a tool entry to the model's ``onnx.lineage`` metadata in place.

    Args:
        model: The model to update.
        tool: Non-empty name of the tool.
        version: Non-empty version of the tool.
        action: Non-empty description of the operation, such as ``"optimize"``.
        details: Optional tool-defined JSON object. Do not include paths or personal data.
        timestamp: Optional time of processing, preferably in ISO 8601 UTC.
        input_sha256: Optional input model digest as 64 lowercase hexadecimal digits.
        set_producer: Whether to also set the model's producer name and version.

    Raises:
        ValueError: If the lineage or an argument is invalid.
        TypeError: If details cannot be serialized as a JSON object.
    """
    prop = _lineage_prop(model)
    previous = "[]" if prop is None else prop.value
    entries = [] if prop is None else _parse_lineage(previous)
    entry: dict[str, Any] = {"tool": tool, "version": version, "action": action}
    if details is not None:
        entry["details"] = details
    if timestamp is not None:
        entry["timestamp"] = timestamp
    if input_sha256 is not None:
        entry["input_sha256"] = input_sha256

    _check_lineage_entry(entry, len(entries))
    # Serialize first to reject non-finite floats, unsupported values and cycles.
    serialized = json.dumps(entry, allow_nan=False, separators=(",", ":"))
    try:
        _check_lineage_strings(entry)
    except UnicodeEncodeError:
        raise ValueError("lineage entry contains a string that is not valid UTF-8") from None
    update_producer = bool(set_producer)

    # Preserve the earlier JSON verbatim, including unknown fields and number precision.
    closing = previous.rfind("]")
    separator = "," if entries else ""
    value = f"{previous[:closing]}{separator}{serialized}{previous[closing:]}"
    if prop is None:
        prop = onnx.StringStringEntryProto()
        prop.key = _LINEAGE_KEY
        prop.value = value
        model.metadata_props.append(prop)
    else:
        prop.value = value
    if update_producer:
        model.producer_name = tool
        model.producer_version = version
