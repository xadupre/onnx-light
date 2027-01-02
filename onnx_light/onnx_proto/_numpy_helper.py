# source: https://github.com/onnx/onnx/blob/main/onnx/numpy_helper.py
from __future__ import annotations

import math
import os
import sys
from typing import TYPE_CHECKING, Any

import ml_dtypes as _ml_dtypes
import numpy as np
import numpy.typing as npt

from ..onnx_py._onnxpyprotoop import MapProto, OptionalProto, SequenceProto, TensorProto  # type: ignore
from . import _helper as helper

if TYPE_CHECKING:
    from collections.abc import Sequence

_VALID_OPTIONAL_DTYPES = frozenset(
    {
        int(OptionalProto.UNDEFINED),
        int(OptionalProto.TENSOR),
        int(OptionalProto.SPARSE_TENSOR),
        int(OptionalProto.SEQUENCE),
        int(OptionalProto.MAP),
        int(OptionalProto.OPTIONAL),
    }
)


def to_float8e8m0(x: np.ndarray, saturate: bool = True, round_mode: str = "up") -> np.ndarray:
    """Converts a float32 or float64 NumPy array to float8e8m0 representation.

    Inputs with other dtypes are cast to float32 first.

    Args:
        x: Input array to convert.
        saturate: Whether to saturate at max/min float8e8m0 value.
        round_mode: "nearest", "up", or "down".

    Returns:
        Array of ml_dtypes.float8_e8m0fnu values.
    """
    array = np.asarray(x)
    if array.dtype.kind != "f" or array.dtype.itemsize not in (4, 8):
        array = array.astype(np.float32)

    magnitude = np.abs(array)
    significand, binary_exponent = np.frexp(magnitude)
    exponent = binary_exponent.astype(np.int16) - 1
    exact_power_significand = 0.5
    nearest_rounding_threshold = 0.75
    min_exponent = -127
    max_exponent = 127

    if round_mode == "nearest":
        exponent += (significand >= nearest_rounding_threshold).astype(np.int16)
    elif round_mode == "up":
        exponent += (significand > exact_power_significand).astype(np.int16)
    elif round_mode != "down":
        raise ValueError(f"Unsupported rounding mode: {round_mode}")

    exponent = np.where(magnitude == 0, min_exponent, exponent)
    exponent = np.maximum(exponent, min_exponent)
    if saturate:
        exponent = np.minimum(exponent, max_exponent)

    normal_mask = np.isfinite(magnitude) & (exponent <= max_exponent)
    output = np.where(normal_mask, exponent - min_exponent, 0xFF).astype(np.uint8)

    return output.view(_ml_dtypes.float8_e8m0fnu)  # type: ignore[name-defined]


def _unpack_4bit(data: npt.NDArray[np.uint8], dims: Sequence[int]) -> npt.NDArray[np.uint8]:
    """Converts a packed uint4 array to unpacked uint4 array represented as uint8.

    Args:
        data: A numpy array.
        dims: The dimensions used to reshape the unpacked buffer.

    Returns:
        A numpy array of int8/uint8 reshaped to dims.
    """
    result = np.empty([data.size * 2], dtype=data.dtype)
    result[0::2] = data & np.uint8(0x0F)
    result[1::2] = data >> np.uint8(4)
    expected_elements = math.prod(dims)
    if result.size == expected_elements + 1:
        # handle single-element padding due to odd number of elements
        result = result[:-1]
    if expected_elements > result.size:
        raise ValueError(
            f"Packed 4-bit data ({data.size} bytes, {result.size} elements unpacked) "
            f"is too small for the declared shape {list(dims)} "
            f"({expected_elements} elements required)."
        )
    result.resize(dims, refcheck=False)
    return result


def _pack_4bitx2(array: np.ndarray) -> npt.NDArray[np.uint8]:
    """Converts a numpy array to flatten, packed int4/uint4.

    Elements must be in the correct range.
    """
    # Create a 1D copy
    array_flat = array.ravel().view(np.uint8).copy()
    size = array.size
    odd_sized = size % 2 == 1
    if odd_sized:
        array_flat.resize([size + 1], refcheck=False)
    array_flat &= 0x0F
    array_flat[1::2] <<= 4
    return array_flat[0::2] | array_flat[1::2]


def _unpack_2bit(data: npt.NDArray[np.uint8], dims: Sequence[int]) -> npt.NDArray[np.uint8]:
    """Converts a packed uint2 array to unpacked uint2 array represented as uint8.

    Args:
        data: A numpy array.
        dims: The dimensions used to reshape the unpacked buffer.

    Returns:
        A numpy array of int8/uint8 reshaped to dims.
    """
    result = np.empty([data.size * 4], dtype=data.dtype)
    result[0::4] = data & 0x03
    result[1::4] = (data >> 2) & 0x03
    result[2::4] = (data >> 4) & 0x03
    result[3::4] = (data >> 6) & 0x03
    expected_elements = math.prod(dims)
    if result.size > expected_elements:
        # handle padding due to non-multiple of 4 elements
        result = result[:expected_elements]
    if expected_elements > result.size:
        raise ValueError(
            f"Packed 2-bit data ({data.size} bytes, {result.size} elements unpacked) "
            f"is too small for the declared shape {list(dims)} "
            f"({expected_elements} elements required)."
        )
    result.resize(dims, refcheck=False)
    return result


def _pack_2bitx4(array: np.ndarray) -> npt.NDArray[np.uint8]:
    """Converts a numpy array to flatten, packed int2/uint2.

    Elements must be in the correct range.
    """
    # Create a 1D copy
    array_flat = array.ravel().view(np.uint8).copy()
    size = array.size
    pad_len = size % 4
    if pad_len:
        array_flat.resize([size + (4 - pad_len)], refcheck=False)
    array_flat &= 0x03
    array_flat[1::4] <<= 2
    array_flat[2::4] <<= 4
    array_flat[3::4] <<= 6
    return array_flat[0::4] | array_flat[1::4] | array_flat[2::4] | array_flat[3::4]


def _pack_6bit(values: np.ndarray) -> npt.NDArray[np.uint8]:
    """Packs 6-bit codes four at a time into three bytes in LSB-first order."""
    flat = values.astype(np.uint8, copy=False).ravel() & 0x3F
    packed_size = -(-flat.size * 6 // 8)
    pad = -flat.size % 4
    if pad:
        flat = np.concatenate([flat, np.zeros(pad, dtype=np.uint8)])
    v0, v1, v2, v3 = flat[0::4], flat[1::4], flat[2::4], flat[3::4]
    packed = np.empty((v0.size, 3), dtype=np.uint8)
    packed[:, 0] = v0 | ((v1 & 0x03) << 6)
    packed[:, 1] = (v1 >> 2) | ((v2 & 0x0F) << 4)
    packed[:, 2] = (v2 >> 4) | (v3 << 2)
    return packed.reshape(-1)[:packed_size]


def _unpack_6bit(data: np.ndarray, dims: Sequence[int]) -> npt.NDArray[np.uint8]:
    """Unpacks an LSB-first packed 6-bit buffer into an array with the requested shape."""
    original_size = math.prod(dims)
    num_groups = -(-original_size // 4)
    needed_bytes = num_groups * 3
    min_bytes = -(-original_size * 6 // 8)
    data = data.astype(np.uint8, copy=False)
    if data.size < min_bytes:
        raise ValueError(
            f"Packed 6-bit data ({data.size} bytes) is too small for the declared "
            f"shape {list(dims)} ({min_bytes} bytes required)."
        )
    bulk_bytes = min(data.size, needed_bytes) // 3 * 3
    bulk_groups = bulk_bytes // 3
    unpacked = np.empty((num_groups, 4), dtype=np.uint8)
    b0, b1, b2 = data[0:bulk_bytes:3], data[1:bulk_bytes:3], data[2:bulk_bytes:3]
    unpacked[:bulk_groups, 0] = b0 & 0x3F
    unpacked[:bulk_groups, 1] = ((b0 >> 6) & 0x03) | ((b1 & 0x0F) << 2)
    unpacked[:bulk_groups, 2] = ((b1 >> 4) & 0x0F) | ((b2 & 0x03) << 4)
    unpacked[:bulk_groups, 3] = (b2 >> 2) & 0x3F
    if bulk_groups < num_groups:
        tail = np.zeros(3, dtype=np.uint8)
        rest = data[bulk_bytes:]
        tail[: rest.size] = rest
        t0, t1, t2 = tail
        unpacked[bulk_groups, 0] = t0 & 0x3F
        unpacked[bulk_groups, 1] = ((t0 >> 6) & 0x03) | ((t1 & 0x0F) << 2)
        unpacked[bulk_groups, 2] = ((t1 >> 4) & 0x0F) | ((t2 & 0x03) << 4)
        unpacked[bulk_groups, 3] = (t2 >> 2) & 0x3F
    return unpacked.reshape(-1)[:original_size].reshape(dims)


def _reshape_or_raise(array: np.ndarray, dims: Sequence[int], tensor: TensorProto) -> np.ndarray:
    """Reshapes an array and explains when the bytes may represent another message type."""
    try:
        return array.reshape(dims)
    except ValueError as exc:
        raise ValueError(
            f"{exc} Failed to reshape tensor '{tensor.name}'. This can happen "
            "when the parsed bytes are not actually a TensorProto; protobuf "
            "does not encode message-type information, so a different message "
            "type (e.g. OptionalProto, SequenceProto, MapProto) can be "
            "silently misparsed as one."
        ) from exc


def _read_external_data_bytes(tensor: TensorProto, base_dir: str) -> bytes:
    """Reads external data bytes without mutating the tensor.

    Validates that the external data path does not escape *base_dir* via
    path traversal or symlink indirection before reading the file.
    Also validates that ``offset`` and ``length`` metadata values are
    non-negative and within the actual file size (GHSA-3jf9-582g-jjmq).

    Args:
        tensor: a TensorProto object whose external_data field describes the file.
        base_dir: directory that contains the external data file.

    Returns:
        The raw bytes read from the external data file.

    Raises:
        ValueError: If the location escapes the base directory, or if
            ``offset`` / ``length`` are negative or exceed the file size.
    """
    from ._path_security import validate_external_data_path

    location = ""
    offset: int | None = None
    length: int | None = None
    for entry in tensor.external_data:
        key = str(entry.key)
        value = str(entry.value)
        if key == "location":
            location = value
        elif key == "offset":
            offset = int(value)
        elif key == "length":
            length = int(value)

    if offset is not None and offset < 0:
        raise ValueError(
            f"External data offset must be non-negative, got {offset} "
            f"for tensor {tensor.name!r}."
        )
    if length is not None and length < 0:
        raise ValueError(
            f"External data length must be non-negative, got {length} "
            f"for tensor {tensor.name!r}."
        )

    data_path = validate_external_data_path(location, base_dir)
    with open(data_path, "rb") as data_file:
        file_size = os.fstat(data_file.fileno()).st_size
        read_start = offset if offset is not None else 0
        if offset is not None:
            if offset > file_size:
                raise ValueError(
                    f"External data offset ({offset}) exceeds file size "
                    f"({file_size}) for tensor {tensor.name!r}."
                )
            data_file.seek(offset)
        if length is not None:
            available = file_size - read_start
            if length > available:
                raise ValueError(
                    f"External data length ({length}) exceeds available data "
                    f"({available} bytes from offset {read_start}) "
                    f"for tensor {tensor.name!r}."
                )
            return data_file.read(length)
        return data_file.read()


def _load_external_data_for_tensor(tensor: TensorProto, base_dir: str) -> None:
    """Loads external data into raw_data and converts the tensor to in-memory storage.

    Replaces any existing raw_data, resets data_location to DEFAULT, and clears
    external_data after successfully reading the external file.

    Args:
        tensor: a TensorProto object whose external_data field describes the file.
        base_dir: directory that contains the external data file.
    """
    tensor.raw_data = _read_external_data_bytes(tensor, base_dir)
    tensor.data_location = TensorProto.DEFAULT
    tensor.external_data.clear()


def to_array(tensor: TensorProto, base_dir: str | None = None) -> np.ndarray:  # noqa: PLR0911
    """Converts a TensorProto object to a numpy array.

    This function uses ml_dtypes if the dtype is not a native numpy dtype.
    Deferred tensors must first be loaded explicitly; their materialized bytes
    are used without reopening the backing file.

    Args:
        tensor: a TensorProto object.
        base_dir: directory containing external tensor data. Required when reading
            external data from disk. Pass an empty string to use the current
            working directory intentionally.

    Returns:
        The converted numpy array.
    """
    if tensor.data_type == TensorProto.UNDEFINED:
        raise TypeError("The element type in the input tensor is UNDEFINED.")

    tensor_dtype = tensor.data_type
    np_dtype = helper.tensor_dtype_to_np_dtype(tensor_dtype)
    storage_np_dtype = helper.tensor_dtype_to_np_dtype(
        helper.tensor_dtype_to_storage_tensor_dtype(tensor_dtype)
    )
    storage_field = helper.tensor_dtype_to_field(tensor_dtype)
    dims = list(tensor.dims)

    if tensor.data_type == TensorProto.STRING:
        utf8_strings = getattr(tensor, storage_field)
        ss = [s.decode("utf-8") if isinstance(s, bytes) else str(s) for s in utf8_strings]
        # Build the object array directly: NumPy's fixed-width string dtype drops
        # trailing null characters.
        return _reshape_or_raise(np.array(ss, dtype=np_dtype), dims, tensor)

    # Read external bytes without changing the tensor's storage or metadata.
    external_raw_data = None
    deferred = isinstance(tensor, TensorProto) and tensor.has_deferred_weight()
    if deferred and not tensor.HasField("raw_data"):
        raise ValueError(
            f"Deferred tensor {tensor.name!r} is not loaded; call ModelProto.load_weight first."
        )
    if not deferred and int(tensor.data_location) == int(TensorProto.EXTERNAL):
        if base_dir is None:
            raise ValueError(
                "External tensor data requires an explicit base_dir; "
                "pass an empty string to use the current working directory."
            )
        external_raw_data = _read_external_data_bytes(tensor, base_dir)

    if external_raw_data is not None or len(tensor.raw_data) > 0:
        # Raw bytes support: using frombuffer.
        raw_data = external_raw_data if external_raw_data is not None else bytes(tensor.raw_data)
        if sys.byteorder == "big":
            # Convert endian from little to big
            raw_data = np.frombuffer(raw_data, dtype=np_dtype).byteswap().tobytes()

        if tensor_dtype in {TensorProto.INT4, TensorProto.UINT4, TensorProto.FLOAT4E2M1}:
            data = np.frombuffer(raw_data, dtype=np.uint8)
            return _unpack_4bit(data, dims).view(np_dtype)

        if tensor_dtype in {TensorProto.UINT2, TensorProto.INT2}:
            data = np.frombuffer(raw_data, dtype=np.uint8)
            return _unpack_2bit(data, dims).view(np_dtype)

        if tensor_dtype in {TensorProto.FLOAT6E2M3, TensorProto.FLOAT6E3M2}:
            data = np.frombuffer(raw_data, dtype=np.uint8)
            return _unpack_6bit(data, dims).view(np_dtype)

        return _reshape_or_raise(np.frombuffer(raw_data, dtype=np_dtype), dims, tensor)

    if tensor_dtype in {
        TensorProto.BFLOAT16,
        TensorProto.FLOAT16,
        TensorProto.INT16,
        TensorProto.UINT16,
    }:
        return _reshape_or_raise(
            np.array(tensor.int32_data, dtype=np.int32).view(np.uint32).astype(np.uint16),
            dims,
            tensor,
        ).view(np_dtype)

    if tensor_dtype in {
        TensorProto.FLOAT8E4M3FN,
        TensorProto.FLOAT8E4M3FNUZ,
        TensorProto.FLOAT8E5M2,
        TensorProto.FLOAT8E5M2FNUZ,
        TensorProto.FLOAT8E8M0,
        TensorProto.BOOL,
    }:
        return _reshape_or_raise(
            np.array(tensor.int32_data, dtype=np.int32)
            .view(np.uint32)
            .astype(np.uint8)
            .view(np_dtype),
            dims,
            tensor,
        )

    if tensor_dtype in {TensorProto.FLOAT6E2M3, TensorProto.FLOAT6E3M2}:
        return _reshape_or_raise(
            (
                np.array(tensor.int32_data, dtype=np.int32).view(np.uint32).astype(np.uint8)
                & 0x3F
            ).view(np_dtype),
            dims,
            tensor,
        )

    if tensor_dtype in {TensorProto.UINT4, TensorProto.INT4, TensorProto.FLOAT4E2M1}:
        data = np.array(tensor.int32_data, dtype=np.int32).view(np.uint32).astype(np.uint8)
        return _unpack_4bit(data, dims).view(np_dtype)

    if tensor_dtype in {TensorProto.UINT2, TensorProto.INT2}:
        data = np.array(tensor.int32_data, dtype=np.int32).view(np.uint32).astype(np.uint8)
        return _unpack_2bit(data, dims).view(np_dtype)

    data = getattr(tensor, storage_field)
    if tensor_dtype in (TensorProto.COMPLEX64, TensorProto.COMPLEX128):
        return _reshape_or_raise(
            np.array(data, dtype=storage_np_dtype).view(dtype=np_dtype), dims, tensor
        )

    return _reshape_or_raise(
        np.asarray(data, dtype=storage_np_dtype).astype(np_dtype), dims, tensor
    )


def tobytes_little_endian(array: np.ndarray) -> bytes:
    """Converts an array into bytes in little endian byte order.

    Args:
        array: a numpy array.

    Returns:
        Byte representation of passed array in little endian byte order.
    """
    if array.dtype.byteorder == ">" or (sys.byteorder == "big" and array.dtype.byteorder == "="):
        # Ensure that the bytes will be in little-endian byte-order.
        array = array.astype(array.dtype.newbyteorder("<"))

    return array.tobytes()


def from_array(array: np.ndarray, /, name: str | None = None) -> TensorProto:
    """Converts a numpy array into a TensorProto.

    Args:
        array: a numpy array.
        name: (optional) the name of the tensor.

    Returns:
        The converted TensorProto.
    """
    tensor = TensorProto()
    tensor.dims.extend(array.shape)
    if name:
        tensor.name = name
    if array.dtype.kind in "OSU":
        # Special care for strings.
        tensor.data_type = TensorProto.STRING
        flat_array = array.flatten()
        string_data = []
        for e in flat_array:
            if isinstance(e, str):
                string_data.append(e.encode("utf-8"))
            elif isinstance(e, bytes):
                string_data.append(e)
            else:
                raise NotImplementedError(
                    f"Unrecognized object in the object array, expect a string, or array of "
                    f"bytes: {type(e)}"
                )
        tensor.string_data = string_data
        return tensor

    dtype = helper.np_dtype_to_tensor_dtype(array.dtype)
    if dtype in {TensorProto.INT4, TensorProto.UINT4, TensorProto.FLOAT4E2M1}:
        # Pack the array into int4
        array = _pack_4bitx2(array)

    if dtype in {TensorProto.UINT2, TensorProto.INT2}:
        # Pack the array into int2
        array = _pack_2bitx4(array)

    if dtype in {TensorProto.FLOAT6E2M3, TensorProto.FLOAT6E3M2}:
        array = _pack_6bit(array.view(np.uint8))

    tensor.raw_data = tobytes_little_endian(array)
    tensor.data_type = dtype  # type: ignore[assignment]
    return tensor


def to_list(sequence: SequenceProto, base_dir: str | None = None) -> list[Any]:
    """Converts a SequenceProto to a Python list.

    Args:
        sequence: a SequenceProto object.
        base_dir: directory containing external tensor data.

    Returns:
        The converted list.
    """
    elem_type = sequence.elem_type
    if elem_type == SequenceProto.TENSOR:
        return [to_array(v, base_dir) for v in sequence.tensor_values]
    if elem_type == SequenceProto.SPARSE_TENSOR:
        return [to_array(v, base_dir) for v in sequence.sparse_tensor_values]  # type: ignore[arg-type]
    if elem_type == SequenceProto.SEQUENCE:
        return [to_list(v, base_dir) for v in sequence.sequence_values]
    if elem_type == SequenceProto.MAP:
        return [to_dict(v, base_dir) for v in sequence.map_values]
    raise TypeError("The element type in the input sequence is not supported.")


def from_list(lst: list[Any], name: str | None = None, dtype: int | None = None) -> SequenceProto:
    """Converts a Python list into a SequenceProto.

    Args:
        lst: a Python list.
        name: (optional) the name of the sequence.
        dtype: (optional) type of element in the input list, used for specifying
            sequence values when converting an empty list.

    Returns:
        The converted SequenceProto.
    """
    sequence = SequenceProto()
    if name:
        sequence.name = name

    if dtype is not None:
        elem_type = dtype
    elif len(lst) > 0:
        first_elem = lst[0]
        if isinstance(first_elem, dict):
            elem_type = SequenceProto.MAP
        elif isinstance(first_elem, list):
            elem_type = SequenceProto.SEQUENCE
        else:
            elem_type = SequenceProto.TENSOR
    else:
        # if empty input list and no dtype specified
        # choose sequence of tensors on default
        elem_type = SequenceProto.TENSOR
    sequence.elem_type = elem_type

    if (len(lst) > 0) and not all(isinstance(elem, type(lst[0])) for elem in lst):
        raise TypeError(
            "The element type in the input list is not the same "
            "for all elements and therefore is not supported as a sequence."
        )

    if elem_type == SequenceProto.TENSOR:
        for tensor in lst:
            sequence.tensor_values.extend([from_array(np.asarray(tensor))])
    elif elem_type == SequenceProto.SEQUENCE:
        for seq in lst:
            sequence.sequence_values.extend([from_list(seq)])
    elif elem_type == SequenceProto.MAP:
        for mapping in lst:
            sequence.map_values.extend([from_dict(mapping)])
    else:
        raise TypeError(
            "The element type in the input list is not a tensor, "
            "sequence, or map and is not supported."
        )
    return sequence


def to_dict(map_proto: MapProto, base_dir: str | None = None) -> dict[Any, Any]:
    """Converts a MapProto to a Python dictionary.

    Args:
        map_proto: a MapProto object.
        base_dir: directory containing external tensor data.

    Returns:
        The converted dictionary.
    """
    key_list: list[Any] = []
    if map_proto.key_type == TensorProto.STRING:
        key_list = [str(k) for k in map_proto.string_keys]
    else:
        key_list = list(map_proto.keys)

    value_list = to_list(map_proto.values, base_dir)
    if len(key_list) != len(value_list):
        raise IndexError(
            f"Length of keys and values for MapProto (map name: {map_proto.name}) are not the "
            f"same."
        )
    return dict(zip(key_list, value_list, strict=False))


def _map_key_type(key: Any) -> int:
    """Classifies a map key explicitly as an ONNX tensor element type."""
    if isinstance(key, (str, bytes)):
        return int(TensorProto.STRING)
    # bool is a subclass of int and np.timedelta64 is a subclass of np.integer,
    # but neither is a valid map key type.
    if isinstance(key, (bool, np.timedelta64)) or not isinstance(key, (int, np.integer)):
        raise TypeError(
            f"Unsupported map key type: {type(key).__name__} (key {key!r}). "
            "Map keys must be integers, str or bytes."
        )
    # Python ints have no fixed width; store them as INT64 on every platform.
    if isinstance(key, int):
        return int(TensorProto.INT64)
    return int(helper.np_dtype_to_tensor_dtype(np.result_type(key)))


def from_dict(dict_: dict[Any, Any], name: str | None = None) -> MapProto:
    """Converts a Python dictionary into a MapProto.

    Args:
        dict_: Python dictionary.
        name: (optional) the name of the map.

    Returns:
        The converted MapProto.
    """
    map_proto = MapProto()
    if name:
        map_proto.name = name
    if not dict_:
        raise ValueError("Cannot convert an empty dictionary to MapProto.")
    keys = list(dict_)
    key_type = _map_key_type(keys[0])

    valid_key_int_types = {
        TensorProto.INT8,
        TensorProto.INT16,
        TensorProto.INT32,
        TensorProto.INT64,
        TensorProto.UINT8,
        TensorProto.UINT16,
        TensorProto.UINT32,
        TensorProto.UINT64,
    }

    if not all(_map_key_type(key) == key_type for key in keys):
        raise TypeError(
            "The key type in the input dictionary is not the same "
            "for all keys and therefore is not valid as a map."
        )

    values = list(dict_.values())
    raw_value_type = np.result_type(values[0])
    # Unicode storage widths differ in NumPy, but all use ONNX STRING.
    if not all(
        np.result_type(val) == raw_value_type
        or (
            np.issubdtype(raw_value_type, np.str_) and np.issubdtype(np.result_type(val), np.str_)
        )
        for val in values
    ):
        raise TypeError(
            "The value type in the input dictionary is not the same "
            "for all values and therefore is not valid as a map."
        )

    value_seq = from_list(values)

    map_proto.key_type = key_type  # type: ignore[assignment]
    if key_type == TensorProto.STRING:
        string_keys = [key.encode("utf-8") if isinstance(key, str) else key for key in keys]
        if len(set(string_keys)) != len(string_keys):
            raise ValueError(
                "The keys in the input dictionary are not unique after "
                "encoding str keys as UTF-8 bytes and therefore are not "
                "valid as a map."
            )
        map_proto.string_keys.extend(string_keys)
    elif key_type in valid_key_int_types:
        map_proto.keys.extend(keys)
    else:
        raise TypeError(f"Unsupported map key type: {key_type}")
    map_proto.values.CopyFrom(value_seq)
    return map_proto


def to_optional(optional: OptionalProto, base_dir: str | None = None) -> Any | None:
    """Converts an OptionalProto to a Python optional.

    Args:
        optional: an OptionalProto object.
        base_dir: directory containing external tensor data.

    Returns:
        The converted optional value, or None when the value is absent.
    """
    elem_type = optional.elem_type
    if elem_type == OptionalProto.UNDEFINED:
        return None
    if elem_type == OptionalProto.TENSOR:
        return (
            to_array(optional.tensor_value, base_dir)
            if optional.HasField("tensor_value")
            else None
        )
    if elem_type == OptionalProto.SPARSE_TENSOR:
        return (
            to_array(optional.sparse_tensor_value, base_dir)  # type: ignore[arg-type]
            if optional.HasField("sparse_tensor_value")
            else None
        )
    if elem_type == OptionalProto.SEQUENCE:
        return (
            to_list(optional.sequence_value, base_dir)
            if optional.HasField("sequence_value")
            else None
        )
    if elem_type == OptionalProto.MAP:
        return to_dict(optional.map_value, base_dir) if optional.HasField("map_value") else None
    if elem_type == OptionalProto.OPTIONAL:
        return (
            to_optional(optional.optional_value, base_dir)
            if optional.HasField("optional_value")
            else None
        )
    raise TypeError("The element type in the input optional is not supported.")


def from_optional(
    opt: Any | None, name: str | None = None, dtype: int | None = None
) -> OptionalProto:
    """Converts an optional value into an OptionalProto.

    Args:
        opt: a Python optional.
        name: (optional) the name of the optional.
        dtype: (optional) type of element in the input, used for specifying optional values
            when converting empty None. dtype must be a valid OptionalProto.DataType value.

    Returns:
        The converted OptionalProto.
    """
    optional = OptionalProto()
    if name:
        optional.name = name

    if dtype is not None:
        if dtype not in _VALID_OPTIONAL_DTYPES:
            raise TypeError(f"{dtype} must be a valid OptionalProto.DataType.")
        elem_type = dtype
    elif isinstance(opt, dict):
        elem_type = OptionalProto.MAP
    elif isinstance(opt, list):
        elem_type = OptionalProto.SEQUENCE
    elif opt is None:
        elem_type = OptionalProto.UNDEFINED
    else:
        elem_type = OptionalProto.TENSOR

    optional.elem_type = elem_type

    if opt is not None:
        if elem_type == OptionalProto.TENSOR:
            optional.tensor_value.CopyFrom(from_array(opt))
        elif elem_type == OptionalProto.SEQUENCE:
            optional.sequence_value.CopyFrom(from_list(opt))
        elif elem_type == OptionalProto.MAP:
            optional.map_value.CopyFrom(from_dict(opt))
        else:
            raise TypeError(
                "The element type in the input is not a tensor, "
                "sequence, or map and is not supported."
            )
    return optional


def create_random_int(input_shape: tuple[int, ...], dtype: np.dtype, seed: int = 1) -> np.ndarray:
    """Creates a random integer array for backend test cases.

    Args:
        input_shape: The shape for the returned integer array.
        dtype: The NumPy data type for the returned integer array.
        seed: The seed for np.random.

    Returns:
        Random integer array.
    """
    np.random.seed(seed)
    if dtype in (
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
    ):
        # the range of np.random.randint is int32; set a fixed boundary if overflow
        end = min(np.iinfo(dtype).max, np.iinfo(np.int32).max)
        start = max(np.iinfo(dtype).min, np.iinfo(np.int32).min)
        return np.random.randint(start, end, size=input_shape).astype(dtype)
    raise TypeError(f"{dtype} is not supported by create_random_int.")


def saturate_cast(x: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Performs saturate-cast of a numpy array to the target dtype.

    Values outside the representable range of the target dtype are clamped to the
    maximum or minimum representable value of that dtype.

    Args:
        x: Input array.
        dtype: Target numpy dtype.

    Returns:
        The clamped and cast array.
    """
    if np.issubdtype(dtype, np.integer) or dtype in (
        _ml_dtypes.int4,  # type: ignore[name-defined]
        _ml_dtypes.uint4,  # type: ignore[name-defined]
        _ml_dtypes.int2,  # type: ignore[name-defined]
        _ml_dtypes.uint2,  # type: ignore[name-defined]
    ):
        info = _ml_dtypes.iinfo(dtype)  # type: ignore[name-defined]
        x = np.round(x)
    else:
        info = _ml_dtypes.finfo(dtype)  # type: ignore[name-defined,assignment]

    return np.clip(x, info.min, info.max).astype(dtype)  # type: ignore[no-any-return]
