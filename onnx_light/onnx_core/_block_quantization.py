"""Builds offline quantizer graphs and their optional standard ONNX fallbacks."""

import numpy as np

import onnx_light.onnx.helper as oh
import onnx_light.onnx.numpy_helper as onh
from onnx_light.onnx import TensorProto

_INT_BITS = {
    TensorProto.INT2: 2,
    TensorProto.UINT2: 2,
    TensorProto.INT4: 4,
    TensorProto.UINT4: 4,
    TensorProto.INT8: 8,
    TensorProto.UINT8: 8,
}
_FLOAT_MAX = {
    TensorProto.FLOAT4E2M1: 6,
    TensorProto.FLOAT8E4M3FN: 448,
    TensorProto.FLOAT8E4M3FNUZ: 240,
    TensorProto.FLOAT8E5M2: 57344,
    TensorProto.FLOAT8E5M2FNUZ: 57344,
}
_SCALE_BOUNDS = {
    TensorProto.FLOAT: (2.0**-149, float(np.finfo(np.float32).max)),
    TensorProto.FLOAT16: (2.0**-24, 65504.0),
    TensorProto.BFLOAT16: (2.0**-133, (2 - 2.0**-7) * 2.0**127),
    TensorProto.FLOAT8E4M3FN: (2.0**-9, 448.0),
    TensorProto.FLOAT8E8M0: (2.0**-127, 2.0**127),
}
_WEIGHT_TYPES = {TensorProto.FLOAT, TensorProto.DOUBLE, TensorProto.FLOAT16, TensorProto.BFLOAT16}
_INTEGER_OPSET = 18
_FLOAT_OPSET = 24
_DOMAIN = "ai.rt"


class _FunctionBody:
    def __init__(self):
        self.nodes = []
        self.constants = {}

    def op(self, op, *inputs, name=None, **attrs):
        name = f"v{len(self.nodes)}" if name is None else name
        self.nodes.append(oh.make_node(op, list(inputs), [name], **attrs))
        return name

    def constant(self, value, dtype=np.int64):
        key = (tuple(value) if isinstance(value, list) else value, dtype)
        if key not in self.constants:
            self.constants[key] = self.op(
                "Constant", value=onh.from_array(np.array(value, dtype))
            )
        return self.constants[key]

    def cast(self, value, dtype, **attrs):
        return self.op("Cast", value, to=dtype, **attrs)

    def unsqueeze(self, value, axis):
        return self.op("Unsqueeze", value, self.constant([axis]))

    def reduce(self, op, value, axis):
        return self.op(op, value, self.constant([axis]), keepdims=1)

    def positive(self, value):
        sign = self.cast(self.op("Sign", value), TensorProto.INT32)
        return self.op("Greater", sign, self.constant(0, np.int32))

    def below(self, left, right):
        return self.positive(self.op("Sub", right, left))

    def round_code(self, value, maximum):
        op, c = self.op, self.constant
        clipped = op("Clip", value, c(0.0, np.float64), c(float(maximum), np.float64))
        low = op("Floor", clipped)
        half = op("Sub", op("Sub", clipped, low), c(0.5, np.float64))
        odd = op("Mod", self.cast(low, TensorProto.INT64), c(2))
        sign = self.cast(op("Sign", half), TensorProto.INT64)
        up = op("Greater", op("Add", op("Mul", sign, c(2)), odd), c(0))
        return op("Add", low, self.cast(up, TensorProto.DOUBLE))

    def exact_round_code(self, w, scale, zero, maximum):
        """Rounds the exact real ``w / scale + zero`` half to even, then clips it."""
        op, c = self.op, self.constant
        approx = op("Add", op("Div", w, scale), zero)
        low = op("Floor", op("Clip", approx, c(-1.0, np.float64), c(maximum + 1.0, np.float64)))
        # Scales have at most 24 significant bits, so the tie product is exact and the
        # sign of the residual decides the rounding without double-rounding errors.
        tie = op("Mul", op("Sub", op("Add", low, c(0.5, np.float64)), zero), scale)
        side = op("Mul", op("Sign", op("Sub", w, tie)), op("Sign", scale))
        odd = op("Equal", op("Mod", self.cast(low, TensorProto.INT64), c(2)), c(1))
        up = op(
            "Or",
            op("Greater", side, c(0.0, np.float64)),
            op("And", op("Equal", side, c(0.0, np.float64)), odd),
        )
        code = op("Add", low, self.cast(up, TensorProto.DOUBLE))
        return op("Clip", code, c(0.0, np.float64), c(float(maximum), np.float64))

    def low_cast(self, value, dtype, name=None):
        if dtype in _FLOAT_MAX or dtype == TensorProto.FLOAT8E8M0:
            value = self.cast(value, TensorProto.FLOAT)
        return self.op("Cast", value, to=dtype, name=name)

    def to_double(self, value, dtype):
        if dtype in _FLOAT_MAX or dtype == TensorProto.FLOAT8E8M0:
            value = self.cast(value, TensorProto.FLOAT)
        return self.cast(value, TensorProto.DOUBLE)

    def nvfp4_divisor(self, global_scale):
        return self.op("Div", self.constant(1.0, np.float32), global_scale)

    def nvfp4_effective_scale(self, local, divisor):
        return self.op("Div", self.cast(local, TensorProto.FLOAT), divisor)

    def nvfp4_normalize(self, w, effective, weight_type):
        if weight_type == TensorProto.DOUBLE:
            return self.op("Div", w, self.cast(effective, TensorProto.DOUBLE))
        return self.op("Div", self.cast(w, TensorProto.FLOAT), effective)

    def round_scale(self, value, scale_type):
        lower, upper = (self.constant(bound, np.float64) for bound in _SCALE_BOUNDS[scale_type])
        clipped = self.op("Clip", value, lower, upper)
        return self.to_double(self.low_cast(clipped, scale_type), scale_type)

    def geometry(self, block_size):
        shape = self.op("Shape", "W")
        n = self.op("Gather", shape, self.constant([0]))
        k = self.op("Gather", shape, self.constant([1]))
        block = self.constant([block_size])
        groups = self.ceil_div(k, block)
        pad = self.op("Sub", self.op("Mul", groups, block), k)
        pads = self.op("Concat", self.constant([0]), pad, axis=0)
        dims = self.op("Concat", n, groups, block, axis=0)
        return n, k, groups, pads, dims

    def ceil_div(self, size, divisor):
        remainder = self.op("Mod", size, divisor)
        extra = self.cast(self.op("Greater", remainder, self.constant(0)), TensorProto.INT64)
        return self.op("Add", self.op("Div", size, divisor), extra)

    def blocks(self, value, pads, dims):
        padded = self.op("Pad", value, pads, "", self.constant([1]))
        return self.op("Reshape", padded, dims, allowzero=1)

    def function(self, op, inputs, outputs, attrs, opset):
        return oh.make_function(
            _DOMAIN,
            op,
            inputs,
            outputs,
            self.nodes,
            [oh.make_opsetid("", opset)],
            attributes=list(attrs),
        )


def _scale_function(inputs, outputs, attrs, weight_type):
    f = _FunctionBody()
    op, cast, c, reduce = f.op, f.cast, f.constant, f.reduce
    _, _, _, pads, dims = f.geometry(attrs["block_size"])
    w = f.blocks(cast("W", TensorProto.DOUBLE), pads, dims)
    bits = _INT_BITS.get(attrs["element_type"], 0)
    scale_type = attrs["scale_type"]
    method = attrs["method"]
    max_code = (1 << bits) - 1
    midpoint = (max_code + 1) // 2
    zero, one = c(0.0, np.float64), c(1.0, np.float64)
    abs_w = op("Abs", w)
    peak = reduce("ReduceMax", abs_w, 2)
    nonzero = f.positive(peak)
    peak_safe = op("Where", nonzero, peak, one)
    importance = (
        f.blocks(cast("importance", TensorProto.DOUBLE), pads, dims)
        if len(inputs) == 2
        else f.blocks(op("Expand", one, op("Shape", "W")), pads, dims)
    )
    weight_max = reduce("ReduceMax", importance, 2)
    weight = op("Div", importance, op("Where", f.positive(weight_max), weight_max, one))
    normalized = op("Div", w, peak_safe)
    divisor = None
    per_block = peak_safe
    if attrs["global_scale"]:
        peak_flat = op("Reshape", peak, c([-1]))
        max_weight = op(
            "ReduceMax", op("Concat", peak_flat, c([0.0], np.float64), axis=0), keepdims=0
        )
        global_scale = op("Div", max_weight, c(6.0 * 448, np.float64))
        global_scale = op("Clip", global_scale, c(2.0**-127, np.float64), c(2.0**119, np.float64))
        global_scale = op("Where", f.positive(max_weight), global_scale, one)
        global_scale = op("Cast", global_scale, to=TensorProto.FLOAT, name="global_scale")
        divisor = f.nvfp4_divisor(global_scale)
        per_block = op("Mul", peak_safe, cast(divisor, TensorProto.DOUBLE))
        op("Constant", name="unused_zero_points", value=onh.from_array(np.array(0, np.uint8)))

    def round_scale(scale, unit=one):
        rounded = f.round_scale(op("Mul", op("Abs", scale), unit), scale_type)
        return op("Mul", rounded, op("Sign", scale))

    def codes_and_scale(scale, zp):
        if divisor is None:
            effective = scale
            divided = op("Div", w, effective)
        else:
            effective = f.nvfp4_effective_scale(scale, divisor)
            divided = f.nvfp4_normalize(w, effective, weight_type)
            effective = cast(effective, TensorProto.DOUBLE)
        if bits:
            code = f.round_code(op("Add", divided, zp), max_code)
            return op("Sub", code, zp), effective
        code = f.to_double(f.low_cast(divided, attrs["element_type"]), attrs["element_type"])
        return code, effective

    if scale_type == TensorProto.FLOAT8E8M0 or method in (2, 3, 4):
        # Normalize by the values that contribute to the loss so an ignored outlier cannot
        # underflow every residual, and bound them when W is subnormal but its scale is not.
        contributes = f.positive(weight)
        loss_peak = reduce("ReduceMax", op("Where", contributes, abs_w, zero), 2)
        loss_unit = op("Max", loss_peak, c(2.0**-160, np.float64))
        loss_weights = op("Div", w, loss_unit)

    def error(scale, zp):
        code, effective = codes_and_scale(scale, zp)
        diff = op("Sub", loss_weights, op("Mul", op("Div", effective, loss_unit), code))
        # Ignored residuals may overflow when squared; 0 * inf would poison the sum.
        diff = op("Where", contributes, diff, zero)
        return reduce("ReduceSum", op("Mul", weight, op("Mul", diff, diff)), 2)

    if attrs["symmetric"]:
        zp = c(float(midpoint), np.float64)
        denom = midpoint - 1 if bits else _FLOAT_MAX[attrs["element_type"]]
        initial = c(1.0 / denom, np.float64)
        if method == 1:
            end = c(attrs["block_size"])
            indices = op("Range", c(0), end, c(1))
            is_peak = op("Not", f.below(abs_w, peak))
            argmax = reduce("ReduceMin", op("Where", is_peak, indices, end), 2)
            signed_peak = op("GatherElements", normalized, argmax, axis=2)
            initial = op(
                "Where", nonzero, op("Div", signed_peak, c(-float(midpoint), np.float64)), one
            )
    else:
        lo = op("Min", zero, reduce("ReduceMin", normalized, 2))
        hi = op("Max", zero, reduce("ReduceMax", normalized, 2))
        initial = op(
            "Where", nonzero, op("Div", op("Sub", hi, lo), c(float(max_code), np.float64)), one
        )
        zp = f.round_code(op("Div", op("Neg", lo), initial), max_code)
        zp = op("Where", nonzero, zp, c(float(midpoint), np.float64))
    initial = round_scale(initial, per_block)

    def refine(scale, zp):
        q, _ = codes_and_scale(scale, zp)
        centers = None
        if not attrs["symmetric"]:
            q = op("Add", q, zp)
            mass = reduce("ReduceSum", weight, 2)
            mass = op("Where", f.positive(mass), mass, one)
            q_avg = op("Div", reduce("ReduceSum", op("Mul", weight, q), 2), mass)
            w_avg = op("Div", reduce("ReduceSum", op("Mul", weight, normalized), 2), mass)
            q = op("Sub", q, q_avg)
            centers = q_avg, w_avg
        area = reduce("ReduceSum", op("Mul", weight, op("Mul", q, normalized)), 2)
        norm = reduce("ReduceSum", op("Mul", weight, op("Mul", q, q)), 2)
        valid = op("And", f.positive(area), f.positive(norm))
        ratio = op("Div", op("Where", valid, area, one), op("Where", valid, norm, one))
        if centers is not None:
            q_avg, w_avg = centers
            intercept = op("Sub", q_avg, op("Div", w_avg, ratio))
            candidate_zp = f.round_code(intercept, max_code)
            zp = op("Where", valid, candidate_zp, zp)
        return op("Where", valid, round_scale(ratio, per_block), scale), zp

    scale = initial
    if scale_type == TensorProto.FLOAT8E8M0:
        # A discrete search is necessary: weighted clipping can move the optimum far from ABSMAX.
        best, best_error = None, None
        for exponent in range(-127, 128):
            local = c(2.0**exponent, np.float64)
            cost = error(local, zp)
            if best is None:
                best, best_error = local, cost
            else:
                better = f.below(cost, best_error)
                best = op("Where", better, local, best)
                best_error = op("Where", better, cost, best_error)
        scale = best
    elif method in (2, 3, 4):
        initial_zp = zp
        best_error = error(scale, zp)

        def consider(candidate, candidate_zp):
            nonlocal scale, zp, best_error
            cost = error(candidate, candidate_zp)
            better = f.below(cost, best_error)
            scale = op("Where", better, candidate, scale)
            zp = op("Where", better, candidate_zp, zp)
            best_error = op("Where", better, cost, best_error)

        if method == 4:
            for i in range(attrs["grid_size"]):
                ratio = 1 - (1 - attrs["grid_min_ratio"]) * i / (attrs["grid_size"] - 1)
                candidate = round_scale(op("Mul", initial, c(ratio, np.float64)))
                consider(candidate, initial_zp)
                consider(*refine(candidate, initial_zp))
        else:
            candidate, candidate_zp = initial, zp
            for _ in range(1 if method == 2 else attrs["iterations"]):
                candidate, candidate_zp = refine(candidate, candidate_zp)
                consider(candidate, candidate_zp)
    empty_scale = _SCALE_BOUNDS[scale_type][0] if scale_type == TensorProto.FLOAT8E8M0 else 1.0
    scale = op("Where", nonzero, scale, c(empty_scale, np.float64))
    f.low_cast(op("Squeeze", scale, c([2])), scale_type, name="scales")
    if not attrs["symmetric"]:
        zp = op("Add", zp, op("Mul", peak, zero))
        op("Cast", op("Squeeze", zp, c([2])), to=TensorProto.UINT8, name="zero_points")
    return f.function(
        "BlockQuantizationScales",
        inputs,
        outputs,
        attrs,
        _INTEGER_OPSET if bits else _FLOAT_OPSET,
    )


def _pack_function(inputs, outputs, attrs):
    f = _FunctionBody()
    op, cast, c = f.op, f.cast, f.constant
    block_size = attrs["block_size"]
    bits = _INT_BITS[attrs["element_type"]]
    per_byte = 8 // bits
    n, _, groups, pads, dims = f.geometry(block_size)
    w = f.blocks(cast("W", TensorProto.DOUBLE), pads, dims)
    scales = f.unsqueeze(cast("scales", TensorProto.DOUBLE), 2)
    zp = (
        f.unsqueeze(cast("zero_points", TensorProto.DOUBLE), 2)
        if len(inputs) == 3
        else c(float(1 << (bits - 1)), np.float64)
    )
    code = f.exact_round_code(w, scales, zp, (1 << bits) - 1)
    valid = op("Expand", c(True, np.bool_), op("Shape", "W"))
    code = op("Where", f.blocks(valid, pads, dims), cast(code, TensorProto.INT64), c(0))
    multipliers = c([1 << (slot * bits) for slot in range(per_byte)])

    def pack(value, shape, output):
        grouped = op("Reshape", value, shape, allowzero=1)
        weighted = op("Mul", grouped, multipliers)
        op(
            "Cast",
            op("ReduceSum", weighted, c([-1]), keepdims=0),
            to=TensorProto.UINT8,
            name=output,
        )

    blob = c([block_size // per_byte])
    pack(code, op("Concat", n, groups, blob, c([per_byte]), axis=0), "B")
    if len(outputs) == 2:
        byte_count = f.ceil_div(groups, c([per_byte]))
        pad = op("Sub", op("Mul", byte_count, c([per_byte])), groups)
        padded_zp = op(
            "Pad",
            cast("zero_points", TensorProto.INT64),
            op("Concat", c([0]), pad, axis=0),
            "",
            c([1]),
        )
        pack(padded_zp, op("Concat", n, byte_count, c([per_byte]), axis=0), "packed_zero_points")
    return f.function("PackMatMulNBits", inputs, outputs, attrs, _INTEGER_OPSET)


def make_model(
    element_type,
    block_size,
    method,
    *,
    scale_type=TensorProto.FLOAT,
    weight_type=TensorProto.FLOAT,
    importance_type=None,
    symmetric=True,
    iterations=4,
    grid_size=16,
    grid_min_ratio=0.5,
    global_scale=False,
    portable=False,
):
    """Builds the graph once the public API has validated the method enum."""
    bits = _INT_BITS.get(element_type)
    if element_type not in _FLOAT_MAX and bits is None:
        raise ValueError(f"Unsupported quantized element type: {element_type}.")
    if not (16 if bits else 1) <= block_size <= 2**32 - 1 or block_size & (block_size - 1):
        raise ValueError("Invalid block quantization block_size.")
    if weight_type not in _WEIGHT_TYPES or (
        importance_type is not None and importance_type not in _WEIGHT_TYPES
    ):
        raise ValueError("Weights and importance must use floating-point input types.")
    if (
        scale_type not in _SCALE_BOUNDS
        or (scale_type == TensorProto.FLOAT8E8M0 and (bits or block_size != 32))
        or (
            scale_type == TensorProto.FLOAT8E4M3FN
            and (element_type != TensorProto.FLOAT4E2M1 or block_size != 16)
        )
    ):
        raise ValueError("Invalid scale_type or block_size for this quantization format.")
    if symmetric not in (False, True) or global_scale not in (False, True):
        raise ValueError("symmetric and global_scale must be boolean.")
    if not bits and (not symmetric or method == 1):
        raise ValueError("Asymmetric and full-range modes require integer weights.")
    if global_scale and scale_type != TensorProto.FLOAT8E4M3FN:
        raise ValueError("global_scale requires NVFP4 with FLOAT8E4M3FN scales.")
    if not (1 <= iterations <= 1024 and 2 <= grid_size <= 1024 and 0 < grid_min_ratio <= 1):
        raise ValueError("Invalid block quantization search parameters.")
    grid_min_ratio = float(np.float32(grid_min_ratio))
    if grid_min_ratio == 0:
        raise ValueError("grid_min_ratio must be positive in FLOAT precision.")
    if portable and method == 5:
        raise ValueError("EXACT requires a native BlockQuantizationScales kernel.")

    groups = f"(K+{block_size - 1})//{block_size}"
    attrs = dict(
        element_type=element_type,
        block_size=block_size,
        scale_type=scale_type,
        method=method,
        symmetric=int(symmetric),
        iterations=iterations,
        grid_size=grid_size,
        grid_min_ratio=grid_min_ratio,
        global_scale=int(global_scale),
    )
    vi = oh.make_tensor_value_info
    inputs = [vi("W", weight_type, ["N", "K"])]
    if importance_type is not None:
        inputs.append(vi("importance", importance_type, ["N", "K"]))
    input_names = [value.name for value in inputs]
    scale_outputs = ["scales"]
    if not symmetric:
        scale_outputs.append("zero_points")
    if global_scale:
        scale_outputs.extend(["", "global_scale"])
    nodes = [
        oh.make_node(
            "BlockQuantizationScales", input_names, scale_outputs, domain=_DOMAIN, **attrs
        )
    ]
    functions = []
    if portable:
        formals = [name or "unused_zero_points" for name in scale_outputs]
        functions.append(_scale_function(input_names, formals, attrs, weight_type))
    outputs = [vi("scales", scale_type, ["N", groups])]
    if bits:
        pack_inputs = ["W", "scales"] + ([] if symmetric else ["zero_points"])
        pack_outputs = ["B"] + ([] if symmetric else ["packed_zero_points"])
        pack_attrs = dict(element_type=element_type, block_size=block_size)
        nodes.append(
            oh.make_node(
                "PackMatMulNBits", pack_inputs, pack_outputs, domain=_DOMAIN, **pack_attrs
            )
        )
        if portable:
            functions.append(_pack_function(pack_inputs, pack_outputs, pack_attrs))
        outputs.insert(0, vi("B", TensorProto.UINT8, ["N", groups, block_size * bits // 8]))
        if not symmetric:
            per_byte = 8 // bits
            outputs.append(
                vi(
                    "packed_zero_points",
                    TensorProto.UINT8,
                    ["N", f"({groups}+{per_byte - 1})//{per_byte}"],
                )
            )
    else:
        f = _FunctionBody()
        n, k, blocks, pads, dims = f.geometry(block_size)
        w = f.blocks(f.cast("W", TensorProto.DOUBLE), pads, dims)
        scales = f.unsqueeze(f.to_double("scales", scale_type), 2)
        if global_scale:
            scales = f.nvfp4_effective_scale(scales, f.nvfp4_divisor("global_scale"))
            normalized = f.nvfp4_normalize(w, scales, weight_type)
        else:
            normalized = f.op("Div", w, scales)
        padded_k = f.op("Mul", blocks, f.constant([block_size]))
        flat = f.op("Reshape", normalized, f.op("Concat", n, padded_k, axis=0), allowzero=1)
        unpadded = f.op("Slice", flat, f.constant([0]), k, f.constant([1]))
        unpadded = f.cast(unpadded, TensorProto.FLOAT)
        if element_type == TensorProto.FLOAT4E2M1:
            # The MXFP4 and NVFP4 weight codecs canonicalize an exact negative zero.
            zero = f.constant(0.0, np.float32)
            unpadded = f.op("Where", f.op("Equal", unpadded, zero), zero, unpadded)
        f.op("Cast", unpadded, to=element_type, saturate=1, name="W_q")
        nodes.extend(f.nodes)
        outputs.insert(0, vi("W_q", element_type, ["N", "K"]))
        if global_scale:
            outputs.append(vi("global_scale", TensorProto.FLOAT, []))
    graph = oh.make_graph(nodes, "block_weight_quantizer", inputs, outputs)
    return oh.make_model(
        graph,
        opset_imports=[
            oh.make_opsetid("", _INTEGER_OPSET if bits else _FLOAT_OPSET),
            oh.make_opsetid(_DOMAIN, 1),
        ],
        functions=functions,
    )


def run_quantizer(weight, element_type, block_size, method, importance, options):
    """Runs the graph and exports the output tensors as initializers."""
    from onnx_light.onnx.reference import ReferenceEvaluator
    from onnx_light.onnx_py._onnxpykernels import runtime

    weight = np.asarray(weight)
    if weight.ndim != 2:
        raise ValueError("weight must have shape [N, K].")
    feeds = {"W": weight}
    if importance is not None:
        importance = np.asarray(importance)
        if importance.shape != weight.shape:
            raise ValueError("importance must have the same shape as weight.")
        feeds["importance"] = importance
    model = make_model(
        element_type,
        block_size,
        method,
        weight_type=oh.np_dtype_to_tensor_dtype(weight.dtype),
        importance_type=(
            None if importance is None else oh.np_dtype_to_tensor_dtype(importance.dtype)
        ),
        **options,
    )
    ev = ReferenceEvaluator(model)
    values = ev.run(None, feeds)
    tensors = [
        onh.from_array(value, name=info.name) for value, info in zip(values, model.graph.output)
    ]
    bits = _INT_BITS.get(element_type)
    if bits is not None:
        n, k = weight.shape
        if len(tensors) == 3:
            tensors[2].name = "zero_points"
        return runtime.MatMulNBitsInputs(k, n, block_size, bits, *tensors)
    return tuple(tensors)
