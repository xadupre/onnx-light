# Copyright (c) ONNX Project Contributors
#
# SPDX-License-Identifier: Apache-2.0
"""Tests persistent value state through the native bindings."""

import gc
import subprocess
import sys
import threading
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor

import numpy

from onnx_light import onnx
from onnx_light.ext_test_case import ExtTestCase, import_or_skip
import onnx_light.onnx.numpy_helper as onh
import onnx_light.onnx.helper as oh
from onnx_light.onnx_lib import parser
from onnx_light.onnx_proto import verify

runtime = import_or_skip("onnx_light.onnx_py._onnxpykernels", "runtime")


def make_model():
    """Returns an accumulator with graph-declared feedback."""
    model = parser.parse_model(
        '<ir_version: 10, opset_import: ["" : 18]>'
        "accumulate (float[2] delta, float[2] past) => (float[2] present) "
        "{ present = Add(delta, past) }"
    )
    add_binding(model, "past", "present")
    return model


def make_attention_model(data_type=onnx.TensorProto.FLOAT):
    """Returns Attention with graph-declared key/value feedback."""
    model = oh.make_model(
        oh.make_graph(
            [
                oh.make_node(
                    "Attention",
                    ["Q", "K", "V", "", "past_key", "past_value"],
                    ["Y", "present_key", "present_value"],
                    is_causal=1,
                )
            ],
            "attention_feedback",
            [oh.make_tensor_value_info(name, data_type, [1, 1, 1, 2]) for name in ("Q", "K", "V")]
            + [
                oh.make_tensor_value_info(name, data_type, [1, 1, None, 2])
                for name in ("past_key", "past_value")
            ],
            [oh.make_tensor_value_info("Y", data_type, [1, 1, 1, 2])]
            + [
                oh.make_tensor_value_info(name, data_type, [1, 1, None, 2])
                for name in ("present_key", "present_value")
            ],
        ),
        opset_imports=[oh.make_opsetid("", 23)],
        ir_version=10,
    )
    add_binding(model, "past_key", "present_key")
    add_binding(model, "past_value", "present_value")
    return model


def add_binding(model, input_name, output_name):
    """Declares a persistent input/output binding."""
    binding = model.graph.persistent_bindings.add()
    binding.input_name = input_name
    binding.output_name = output_name


def make_context():
    """Returns an independent runtime context."""
    return runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(18)))


def array(tensor):
    """Returns a zero-copy read-only view of a runtime tensor."""
    return numpy.from_dlpack(tensor)


class TestPersistentValueState(ExtTestCase):
    def test_session_owns_and_resets_persistent_state(self):
        session = runtime.RuntimeSession(
            make_model(), {"past": numpy.zeros(2, dtype=numpy.float32)}
        )
        context = make_context()
        feeds = {"delta": numpy.ones(2, dtype=numpy.float32)}
        first = session.run(context, feeds)
        second = session.run(context, feeds)
        numpy.testing.assert_array_equal(array(first["present"]), [1, 1])
        numpy.testing.assert_array_equal(array(second["present"]), [2, 2])
        kernels = session.used_kernels()
        session.reset({"past": numpy.full(2, 10, dtype=numpy.float32)})
        third = session.run(context, feeds)
        numpy.testing.assert_array_equal(array(third["present"]), [11, 11])
        numpy.testing.assert_array_equal(array(session.persistent_state.values["past"]), [11, 11])
        numpy.testing.assert_array_equal(array(first["present"]), [1, 1])
        self.assertEqual(session.used_kernels(), kernels)

    def test_cache_is_reconstructed_from_struct_fields(self):
        payload = numpy.ones((1, 1, 1, 2), dtype=numpy.float32)
        for blocks in (
            [],
            [payload],
            [
                {
                    "start": numpy.array(0, dtype=numpy.int64),
                    "length": numpy.array(1, dtype=numpy.int64),
                    "key": payload,
                    "value": payload,
                }
            ],
        ):
            with self.subTest(block_count=len(blocks)):
                element_type = oh.make_tensor_type_proto(onnx.TensorProto.FLOAT, [1, 1, 1, 2])
                cache_structure = not blocks or isinstance(blocks[0], dict)
                if cache_structure:
                    element_type = onnx.TypeProto(
                        struct_type=onnx.StructTypeProto(
                            structure=onnx.StructTypeProto.Structure(
                                field=[
                                    onnx.StructTypeProto.Structure.Field(
                                        name=name,
                                        type=(
                                            oh.make_tensor_type_proto(onnx.TensorProto.INT64, [])
                                            if name in ("start", "length")
                                            else element_type
                                        ),
                                    )
                                    for name in ("start", "length", "key", "value")
                                ]
                            )
                        )
                    )
                value_type = onnx.TypeProto(
                    struct_type=onnx.StructTypeProto(
                        structure=onnx.StructTypeProto.Structure(
                            field=[
                                onnx.StructTypeProto.Structure.Field(
                                    name="blocks", type=oh.make_sequence_type_proto(element_type)
                                )
                            ]
                        )
                    )
                )
                model = oh.make_model(
                    oh.make_graph(
                        [oh.make_node("Identity", ["past"], ["present"])],
                        "ordinary_blocks",
                        [oh.make_value_info("past", value_type)],
                        [oh.make_value_info("present", value_type)],
                    ),
                    opset_imports=[oh.make_opsetid("", 18)],
                    ir_version=10,
                )
                add_binding(model, "past", "present")
                state_session = runtime.RuntimeSession(model, {"past": {"blocks": blocks}})
                state = state_session.persistent_state
                context = make_context()
                output = state_session.run(context, {})["present"]
                if cache_structure:
                    self.assertIsInstance(output, onnx.PagedCacheProto)
                    self.assertEqual(len(output.blocks), len(blocks))
                else:
                    self.assertIsInstance(output, dict)
                    self.assertIsInstance(output["blocks"], list)
                    self.assertEqual(len(output["blocks"]), len(blocks))
                state.reset({"past": output})
                snapshot = state.values["past"]
                del state, state_session
                if blocks:
                    value = (
                        onh.to_array(snapshot.blocks[0].key)
                        if cache_structure
                        else array(snapshot["blocks"][0])
                    )
                    numpy.testing.assert_array_equal(value, payload)

    def test_root_list_feedback_uses_standard_sequence_kernel(self):
        tensor_type = oh.make_tensor_type_proto(onnx.TensorProto.FLOAT, [2])
        sequence_type = oh.make_sequence_type_proto(tensor_type)
        model = oh.make_model(
            oh.make_graph(
                [oh.make_node("SequenceInsert", ["past", "item"], ["present"])],
                "list_feedback",
                [
                    oh.make_value_info("past", sequence_type),
                    oh.make_value_info("item", tensor_type),
                ],
                [oh.make_value_info("present", sequence_type)],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
            ir_version=10,
        )
        add_binding(model, "past", "present")
        state_session = runtime.RuntimeSession(model, {"past": []})
        state = state_session.persistent_state
        context = make_context()
        item = numpy.ones(2, dtype=numpy.float32)
        first = state_session.run(context, {"item": item})["present"]
        second = state_session.run(context, {"item": item * 2})["present"]
        self.assertIsInstance(second, list)
        self.assertEqual(len(second), 2)
        numpy.testing.assert_array_equal(array(second[0]), item)
        numpy.testing.assert_array_equal(array(second[1]), item * 2)
        with self.assertRaises(ValueError):
            state.reset({"past": [numpy.ones(2, dtype=numpy.float64)]})
        state.reset({"past": first})
        self.assertEqual(len(state.values["past"]), 1)
        del state, state_session
        numpy.testing.assert_array_equal(array(second[1]), item * 2)

    def test_attention_persistent_tensor_initial_capacity(self):
        model = make_attention_model()
        initial_key = numpy.array([0.25, 0.5], dtype=numpy.float32).reshape(1, 1, 1, 2)
        bytes_per_token = 2 * initial_key.nbytes
        results = {}
        for capacity, allocated_capacities in ((0, (2, 3, 4, 5)), (4, (4, 0, 0, 8))):
            options = runtime.RuntimeSessionOptions(persistent_tensor_initial_capacity=capacity)
            state_session = runtime.RuntimeSession(
                model, {"past_key": initial_key, "past_value": -initial_key}, options
            )
            state = state_session.persistent_state
            context = runtime.RuntimeContext(
                runtime.KernelContext(runtime.default_opset(23)), events_enabled=True
            )
            expected_key = initial_key.copy()
            results[capacity] = []
            for step, allocated_capacity in enumerate(allocated_capacities, 1):
                with self.subTest(capacity=capacity, step=step):
                    token = numpy.array(
                        [step * 0.125, step * 0.125 + 0.25], dtype=numpy.float32
                    ).reshape(1, 1, 1, 2)
                    context.clear_events()
                    outputs = state_session.run(context, {"Q": token, "K": token, "V": -token})
                    snapshot = {name: array(value).copy() for name, value in outputs.items()}
                    # Returned views must be released before the next call can reuse capacity.
                    del outputs
                    results[capacity].append(snapshot)
                    expected_key = numpy.concatenate((expected_key, token), axis=2)
                    numpy.testing.assert_array_equal(snapshot["present_key"], expected_key)
                    numpy.testing.assert_array_equal(snapshot["present_value"], -expected_key)

                    storage_events = [
                        event
                        for event in context.events()
                        if event.action == runtime.RuntimeEventAction.kPersistentStorage
                    ]
                    self.assertTrue(storage_events)
                    expected = {
                        "storage_allocations": 2 if allocated_capacity else 0,
                        "storage_allocated_bytes": allocated_capacity * bytes_per_token,
                        "storage_prefix_copied_bytes": (
                            step * bytes_per_token if allocated_capacity else 0
                        ),
                        "storage_append_copied_bytes": bytes_per_token,
                        "storage_reuse_count": 0 if allocated_capacity else 2,
                    }
                    self.assertEqual(
                        {
                            field: sum(getattr(event, field) for event in storage_events)
                            for field in expected
                        },
                        expected,
                    )
            del state, state_session

        for disabled, enabled in zip(results[0], results[4]):
            self.assertEqual(set(disabled), set(enabled))
            for name in disabled:
                numpy.testing.assert_array_equal(disabled[name], enabled[name])

    def test_attention_decode_matches_graph_declared_stateless_feedback(self):
        model = make_attention_model()
        bindings = {
            binding.input_name: binding.output_name for binding in model.graph.persistent_bindings
        }
        initial = {name: numpy.empty((1, 1, 0, 2), dtype=numpy.float32) for name in bindings}
        state_session = runtime.RuntimeSession(
            model, initial, runtime.RuntimeSessionOptions(persistent_tensor_initial_capacity=4)
        )
        state = state_session.persistent_state
        stateless = runtime.RuntimeSession(model)
        state_context = runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(23)))
        manual = initial.copy()
        held = []
        for index in range(1, 5):
            token = numpy.array([index / 8, index / 4], dtype=numpy.float32).reshape(1, 1, 1, 2)
            feeds = {"Q": token, "K": token, "V": -token}
            context = runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(23)))
            for name, value in {**manual, **feeds}.items():
                context.put_value(name, value)
            stateless.run(context)
            actual = state_session.run(state_context, feeds)
            for name, source in bindings.items():
                expected = context.get_value(source)
                numpy.testing.assert_array_equal(array(actual[source]), array(expected))
                self.assertEqual(
                    array(actual[source]).ctypes.data, array(state.values[name]).ctypes.data
                )
                manual[name] = expected
            numpy.testing.assert_array_equal(array(actual["Y"]), array(context.get_value("Y")))
            held.append(actual["present_key"])
        del state, state_session
        for index, value in enumerate(held, 1):
            self.assertEqual(array(value).shape[2], index)
            numpy.testing.assert_array_equal(array(value)[0, 0, -1], [index / 8, index / 4])

    def test_attention_persistent_storage_events_are_opt_in(self):
        fields = (
            "storage_allocations",
            "storage_allocated_bytes",
            "storage_prefix_copied_bytes",
            "storage_append_copied_bytes",
            "storage_reuse_count",
        )
        for dtype, data_type in (
            (numpy.float32, onnx.TensorProto.FLOAT),
            (numpy.float16, onnx.TensorProto.FLOAT16),
        ):
            results = {}
            for enabled in (False, True):
                with self.subTest(dtype=dtype, events_enabled=enabled):
                    model = make_attention_model(data_type)
                    state_session = runtime.RuntimeSession(
                        model,
                        {
                            "past_key": numpy.array([0.25, 0.5], dtype=dtype).reshape(1, 1, 1, 2),
                            "past_value": numpy.array([-0.25, 0.5], dtype=dtype).reshape(
                                1, 1, 1, 2
                            ),
                        },
                    )
                    state = state_session.persistent_state
                    context = runtime.RuntimeContext(
                        runtime.KernelContext(runtime.default_opset(23)), events_enabled=enabled
                    )
                    self.assertEqual(context.events_enabled, enabled)
                    context.set(
                        "sentinel",
                        runtime.tensor_from_proto(
                            onh.from_array(numpy.ones(1, dtype=dtype), name="sentinel")
                        ),
                    )
                    previous = [event.as_dict() for event in context.events()]
                    results[enabled] = []
                    for step in range(1, 4):
                        token = numpy.array([step * 0.125, step * 0.125 + 0.25], dtype=dtype)
                        outputs = state_session.run(
                            context,
                            {
                                "Q": token.reshape(1, 1, 1, 2),
                                "K": token.reshape(1, 1, 1, 2),
                                "V": -token.reshape(1, 1, 1, 2),
                            },
                        )
                        results[enabled].append(
                            {name: array(value).copy() for name, value in outputs.items()}
                        )
                        del outputs
                        events = context.events()
                        if enabled:
                            self.assertGreater(len(events), len(previous))
                            self.assertEqual(
                                [event.as_dict() for event in events[: len(previous)]], previous
                            )
                            self.assertTrue(
                                any(
                                    event.action == runtime.RuntimeEventAction.kPersistentStorage
                                    for event in events[len(previous) :]
                                )
                            )
                        else:
                            self.assertEqual(events, [])
                        previous = [event.as_dict() for event in events]

                    if enabled:
                        storage_events = [
                            event
                            for event in events
                            if event.action == runtime.RuntimeEventAction.kPersistentStorage
                        ]
                        self.assertTrue(storage_events)
                        totals = dict.fromkeys(fields, 0)
                        for event in events:
                            record = event.as_dict()
                            self.assertNotIn("persistent_storage", record)
                            if event.action != runtime.RuntimeEventAction.kPersistentStorage:
                                for field in fields:
                                    self.assertNotIn(field, record)
                                    self.assertEqual(getattr(event, field), 0)
                                continue
                            self.assertEqual(record["action"], "persistent_storage")
                            self.assertEqual(
                                {key for key in record if key.startswith("storage_")}, set(fields)
                            )
                            for field in fields:
                                value = record[field]
                                self.assertIsInstance(value, int)
                                self.assertGreaterEqual(value, 0)
                                self.assertEqual(value, getattr(event, field))
                                totals[field] += value
                                with self.assertRaises(AttributeError):
                                    setattr(event, field, value)
                            self.assertGreaterEqual(event.allocated_bytes, 0)
                            self.assertGreaterEqual(event.peak_bytes, event.allocated_bytes)
                            self.assertEqual(record["allocated_bytes"], event.allocated_bytes)
                            self.assertEqual(record["peak_bytes"], event.peak_bytes)
                        self.assertGreater(totals["storage_allocations"], 0)
                        self.assertGreater(totals["storage_allocated_bytes"], 0)
                        self.assertGreater(totals["storage_prefix_copied_bytes"], 0)
                        self.assertGreater(totals["storage_append_copied_bytes"], 0)
                        if dtype == numpy.float32:
                            self.assertEqual(totals["storage_allocations"], 2)
                            self.assertEqual(totals["storage_prefix_copied_bytes"], 2 * 2 * 4)
                            self.assertEqual(totals["storage_append_copied_bytes"], 3 * 2 * 2 * 4)
                            self.assertEqual(totals["storage_reuse_count"], 4)
                    before_clear = {
                        name: array(value).copy() for name, value in state.values.items()
                    }
                    context.clear_events()
                    self.assertEqual(context.events(), [])
                    self.assertEqual(context.events_enabled, enabled)
                    self.assertTrue(context.has("sentinel"))
                    for name, value in state.values.items():
                        numpy.testing.assert_array_equal(array(value), before_clear[name])
                    del state, state_session
            for disabled, enabled in zip(results[False], results[True]):
                self.assertEqual(set(disabled), set(enabled))
                for name in disabled:
                    numpy.testing.assert_array_equal(disabled[name], enabled[name])

    def test_attention_persistent_storage_events_survive_failure(self):
        model = make_attention_model()
        model.graph.input.append(
            oh.make_tensor_value_info("target_shape", onnx.TensorProto.INT64, [1])
        )
        model.graph.node.append(
            oh.make_node("Reshape", ["present_key", "target_shape"], ["invalid"])
        )
        model.graph.output.append(
            oh.make_tensor_value_info("invalid", onnx.TensorProto.FLOAT, [None])
        )
        for enabled in (False, True):
            with self.subTest(events_enabled=enabled):
                state_session = runtime.RuntimeSession(
                    model,
                    {
                        name: numpy.empty((1, 1, 0, 2), dtype=numpy.float32)
                        for name in ("past_key", "past_value")
                    },
                )
                state = state_session.persistent_state
                context = runtime.RuntimeContext(
                    runtime.KernelContext(runtime.default_opset(23)), events_enabled=enabled
                )
                context.set(
                    "sentinel",
                    runtime.tensor_from_proto(onh.from_array(numpy.ones(1, dtype=numpy.float32))),
                )
                previous = [event.as_dict() for event in context.events()]
                feeds = {
                    name: numpy.ones((1, 1, 1, 2), dtype=numpy.float32)
                    for name in ("Q", "K", "V")
                }
                feeds["target_shape"] = numpy.array([3], dtype=numpy.int64)
                with self.assertRaisesRegex((ValueError, RuntimeError), "Reshape|reshape"):
                    state_session.run(context, feeds)
                events = context.events()
                if enabled:
                    self.assertEqual(
                        [event.as_dict() for event in events[: len(previous)]], previous
                    )
                    self.assertTrue(
                        any(
                            event.action == runtime.RuntimeEventAction.kPersistentStorage
                            for event in events[len(previous) :]
                        )
                    )
                else:
                    self.assertEqual(events, [])
                for value in state.values.values():
                    self.assertEqual(array(value).shape, (1, 1, 0, 2))
                context.clear_events()
                self.assertEqual(context.events(), [])
                del state, state_session

    def test_loop_uses_normal_runtime_with_selected_result(self):
        body = oh.make_graph(
            [oh.make_node("Add", ["state", "one"], ["next"])],
            "body",
            [
                oh.make_tensor_value_info("iteration", onnx.TensorProto.INT64, []),
                oh.make_tensor_value_info("keep", onnx.TensorProto.BOOL, []),
                oh.make_tensor_value_info("state", onnx.TensorProto.FLOAT, [2]),
            ],
            [
                oh.make_tensor_value_info("keep", onnx.TensorProto.BOOL, []),
                oh.make_tensor_value_info("next", onnx.TensorProto.FLOAT, [2]),
            ],
            [oh.make_tensor("one", onnx.TensorProto.FLOAT, [2], [1.0, 1.0])],
        )
        model = oh.make_model(
            oh.make_graph(
                [oh.make_node("Loop", ["count", "condition", "past"], ["present"], body=body)],
                "loop",
                [oh.make_tensor_value_info("past", onnx.TensorProto.FLOAT, [2])],
                [oh.make_tensor_value_info("present", onnx.TensorProto.FLOAT, [2])],
                [
                    oh.make_tensor("count", onnx.TensorProto.INT64, [], [2]),
                    oh.make_tensor("condition", onnx.TensorProto.BOOL, [], [True]),
                ],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
        )
        add_binding(model, "past", "present")
        state_session = runtime.RuntimeSession(
            model, {"past": numpy.zeros(2, dtype=numpy.float32)}
        )
        state = state_session.persistent_state
        context = make_context()
        for expected in (2, 4):
            output = state_session.run(context, {})
            numpy.testing.assert_array_equal(array(output["present"]), [expected, expected])
            self.assertEqual(
                array(output["present"]).ctypes.data, array(state.values["past"]).ctypes.data
            )

    def test_scan_keeps_nonpersistent_output_ordinary(self):
        body = oh.make_graph(
            [
                oh.make_node("Add", ["state", "item"], ["next"]),
                oh.make_node("Identity", ["next"], ["trace"]),
            ],
            "body",
            [
                oh.make_tensor_value_info("state", onnx.TensorProto.FLOAT, [2]),
                oh.make_tensor_value_info("item", onnx.TensorProto.FLOAT, [2]),
            ],
            [
                oh.make_tensor_value_info("next", onnx.TensorProto.FLOAT, [2]),
                oh.make_tensor_value_info("trace", onnx.TensorProto.FLOAT, [2]),
            ],
        )
        model = oh.make_model(
            oh.make_graph(
                [
                    oh.make_node(
                        "Scan",
                        ["past", "items"],
                        ["present", "traces"],
                        body=body,
                        num_scan_inputs=1,
                    )
                ],
                "scan",
                [
                    oh.make_tensor_value_info("past", onnx.TensorProto.FLOAT, [2]),
                    oh.make_tensor_value_info("items", onnx.TensorProto.FLOAT, [3, 2]),
                ],
                [
                    oh.make_tensor_value_info("present", onnx.TensorProto.FLOAT, [2]),
                    oh.make_tensor_value_info("traces", onnx.TensorProto.FLOAT, [3, 2]),
                ],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
        )
        add_binding(model, "past", "present")
        state_session = runtime.RuntimeSession(
            model, {"past": numpy.zeros(2, dtype=numpy.float32)}
        )
        state = state_session.persistent_state
        context = make_context()
        outputs = []
        for expected in (3, 6):
            output = state_session.run(
                context, {"items": numpy.ones((3, 2), dtype=numpy.float32)}
            )
            numpy.testing.assert_array_equal(array(output["present"]), [expected, expected])
            outputs.append(output)
        del state, state_session
        numpy.testing.assert_array_equal(array(outputs[0]["traces"]), [[1, 1], [2, 2], [3, 3]])

    def test_ordinary_strings_cross_sequence_and_if(self):
        branch = oh.make_graph(
            [oh.make_node("SequenceAt", ["sequence", "index"], ["result"])],
            "branch",
            [],
            [oh.make_tensor_value_info("result", onnx.TensorProto.STRING, [2])],
            [oh.make_tensor("index", onnx.TensorProto.INT64, [], [0])],
        )
        model = oh.make_model(
            oh.make_graph(
                [
                    oh.make_node("Add", ["past", "delta"], ["present"]),
                    oh.make_node("SequenceConstruct", ["text"], ["sequence"]),
                    oh.make_node(
                        "If", ["condition"], ["text_out"], then_branch=branch, else_branch=branch
                    ),
                ],
                "string_sequence",
                [
                    oh.make_tensor_value_info("past", onnx.TensorProto.FLOAT, [2]),
                    oh.make_tensor_value_info("delta", onnx.TensorProto.FLOAT, [2]),
                    oh.make_tensor_value_info("text", onnx.TensorProto.STRING, [2]),
                    oh.make_tensor_value_info("condition", onnx.TensorProto.BOOL, []),
                ],
                [
                    oh.make_tensor_value_info("present", onnx.TensorProto.FLOAT, [2]),
                    oh.make_tensor_value_info("text_out", onnx.TensorProto.STRING, [2]),
                ],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
        )
        add_binding(model, "past", "present")
        text = runtime.tensor_from_proto(onh.from_array(numpy.array(["a", "b"], dtype=object)))
        state_session = runtime.RuntimeSession(
            model, {"past": numpy.zeros(2, dtype=numpy.float32)}
        )
        state = state_session.persistent_state
        context = make_context()
        for expected, condition in enumerate((True, False), 1):
            output = state_session.run(
                context,
                {
                    "condition": numpy.array(condition),
                    "delta": numpy.ones(2, dtype=numpy.float32),
                    "text": text,
                },
            )
            numpy.testing.assert_array_equal(
                onh.to_array(runtime.tensor_to_proto(output["text_out"])), ["a", "b"]
            )
            numpy.testing.assert_array_equal(array(state.values["past"]), [expected, expected])
            self.assertEqual(set(state.values), {"past"})

    def test_context_retention_is_bounded(self):
        state_session = runtime.RuntimeSession(
            make_model(), {"past": numpy.zeros(2, dtype=numpy.float32)}
        )
        context = make_context()
        feeds = {"delta": numpy.ones(2, dtype=numpy.float32)}
        state_session.run(context, feeds)
        references = sys.getrefcount(context)
        for _ in range(100):
            state_session.run(context, feeds)
        self.assertEqual(sys.getrefcount(context), references)

    def test_persistent_strings_rejected(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 20]>'
            "strings (string[2] past, string[2] suffix) => (string[2] present)"
            "{ present = StringConcat(past, suffix) }"
        )
        add_binding(model, "past", "present")
        initial = runtime.tensor_from_proto(onh.from_array(numpy.array(["a", "b"], dtype=object)))
        with self.assertRaisesRegex(ValueError, "String tensors cannot be persistent"):
            runtime.PersistentValueState(model, {"past": initial})

    def test_ordinary_string_computation_with_numeric_state(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 20]>'
            "mixed (float[2] past, float[2] delta, string[2] text, string[2] suffix)"
            " => (float[2] present, string[2] text_out)"
            "{ present = Add(past, delta) text_out = StringConcat(text, suffix) }"
        )
        add_binding(model, "past", "present")
        state_session = runtime.RuntimeSession(
            model, {"past": numpy.zeros(2, dtype=numpy.float32)}
        )
        state = state_session.persistent_state
        context = runtime.RuntimeContext(runtime.KernelContext(runtime.default_opset(20)))
        for expected in (1, 2):
            feeds = {
                "text": runtime.tensor_from_proto(
                    onh.from_array(numpy.array(["a", "b"], dtype=object))
                ),
                "suffix": runtime.tensor_from_proto(
                    onh.from_array(numpy.array(["!", "?"], dtype=object))
                ),
                "delta": numpy.ones(2, dtype=numpy.float32),
            }
            result = state_session.run(context, feeds)
            del feeds
            numpy.testing.assert_array_equal(
                onh.to_array(runtime.tensor_to_proto(result["text_out"])), ["a!", "b?"]
            )
            numpy.testing.assert_array_equal(array(result["present"]), [expected, expected])
            self.assertEqual(set(state.values), {"past"})

    def test_global_callback_interpreter_shutdown(self):
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "from onnx_light.onnx_py._onnxpykernels import runtime; "
                    "runtime.register_custom_kernel('feedback.test', 'Shutdown', "
                    "lambda n, c: None)"
                ),
            ],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_matches_manual_loop_and_reset(self):
        model = make_model()
        initial = numpy.zeros(2, dtype=numpy.float32)
        state_session = runtime.RuntimeSession(model, {"past": initial})
        state = state_session.persistent_state
        context = make_context()
        manual = runtime.tensor_from_proto(onh.from_array(initial, name="past"))
        for index in range(4):
            delta = numpy.array([index, 1], dtype=numpy.float32)
            expected = runtime.run_model(
                model,
                [
                    ("delta", runtime.tensor_from_proto(onh.from_array(delta, name="delta"))),
                    ("past", manual),
                ],
            )[0]
            actual = state_session.run(context, {"delta": delta})["present"]
            numpy.testing.assert_array_equal(array(expected), array(actual))
            manual = expected
        state.reset({"past": initial})
        numpy.testing.assert_array_equal(array(state.values["past"]), initial)
        output = state_session.run(context, {"delta": initial})
        numpy.testing.assert_array_equal(array(output["present"]), initial * 2)

    def test_ownership_and_request_isolation(self):
        model = make_model()
        initial = numpy.ones(2, dtype=numpy.float32)
        first_session = runtime.RuntimeSession(model, {"past": initial})
        first = first_session.persistent_state
        second = runtime.PersistentValueState(model, {"past": initial})
        self.assertEqual(array(first.values["past"]).ctypes.data, initial.ctypes.data)
        self.assertEqual(array(second.values["past"]).ctypes.data, initial.ctypes.data)
        del model
        gc.collect()
        output = first_session.run(make_context(), {"delta": numpy.ones(2, dtype=numpy.float32)})
        self.assertEqual(
            array(output["present"]).ctypes.data, array(first.values["past"]).ctypes.data
        )
        output["present"].shape = [1, 2]
        snapshot = first.values
        snapshot["past"].data_type = int(onnx.TensorProto.INT32)
        numpy.testing.assert_array_equal(array(first.values["past"]), [2, 2])
        numpy.testing.assert_array_equal(array(second.values["past"]), [1, 1])
        del first, first_session
        numpy.testing.assert_array_equal(array(output["present"]), [[2, 2]])

    def test_validation_and_rewrites(self):
        initial = numpy.zeros(2, dtype=numpy.float32)
        model = make_model()
        model.graph.persistent_bindings[0].input_name = "absent"
        with self.assertRaises(ValueError):
            runtime.PersistentValueState(model, {"absent": initial})
        model = make_model()
        with self.assertRaises(ValueError):
            runtime.PersistentValueState(model, {})
        with self.assertRaises(ValueError):
            runtime.PersistentValueState(model, {"past": numpy.zeros(3, dtype=numpy.float32)})
        state_session = runtime.RuntimeSession(model, {"past": initial})
        with self.assertRaises(ValueError):
            state_session.run(make_context(), {})
        with self.assertRaises(ValueError):
            state_session.run(make_context(), {"past": initial, "delta": initial})
        rewritten = make_model()
        rewritten.graph.output[0].name = "rewritten"
        with self.assertRaises(ValueError):
            runtime.PersistentValueState(rewritten, {"past": initial})

    def test_cancelled_call_preserves_state(self):
        state_session = runtime.RuntimeSession(
            make_model(), {"past": numpy.zeros(2, dtype=numpy.float32)}
        )
        state = state_session.persistent_state
        completion = runtime.TaskCompletion()
        completion.cancel("request cancelled")
        with self.assertRaises((ValueError, RuntimeError)):
            state_session.run(
                make_context(), {"delta": numpy.ones(2, dtype=numpy.float32)}, completion
            )
        numpy.testing.assert_array_equal(array(state.values["past"]), [0, 0])
        self.assertTrue(completion.is_ready())

    def test_inflight_cancellation_and_concurrent_operation_rejection(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18, "feedback.test" : 1]>'
            "blocked (float[2] past) => (float[2] present)"
            "{ present = feedback.test.Block(past) }"
        )
        add_binding(model, "past", "present")
        for global_registration in (False, True):
            with self.subTest(global_registration=global_registration):
                initial = numpy.zeros(2, dtype=numpy.float32)
                state_session = runtime.RuntimeSession(model, {"past": initial})
                state = state_session.persistent_state
                context = make_context()
                entered = threading.Event()
                resume = threading.Event()
                completion = runtime.TaskCompletion()

                def block(node, context):
                    """Waits for cancellation before producing an output."""
                    entered.set()
                    if not resume.wait(10):
                        raise RuntimeError("test timed out waiting for cancellation")
                    context.put_value(str(node.output[0]), numpy.ones(2, dtype=numpy.float32))

                registry = runtime if global_registration else context
                registry.register_custom_kernel("feedback.test", "Block", block)
                try:
                    with ThreadPoolExecutor(max_workers=1) as executor:
                        pending = executor.submit(state_session.run, context, {}, completion)
                        try:
                            self.assertTrue(entered.wait(10))
                            for operation in (
                                lambda: state_session.run(context, {}),
                                lambda: state.reset({"past": initial}),
                                lambda: state.values,
                            ):
                                with self.assertRaises(ValueError):
                                    operation()
                            completion.cancel("cancel during execution")
                        finally:
                            resume.set()
                        with self.assertRaises((ValueError, RuntimeError)):
                            pending.result(timeout=10)
                    numpy.testing.assert_array_equal(array(state.values["past"]), initial)
                finally:
                    registry.unregister_custom_kernel("feedback.test", "Block")

    def test_whole_structured_feedback_and_kernel_failure(self):
        tensor_type = oh.make_tensor_type_proto(onnx.TensorProto.FLOAT, [2])

        def struct_type(*names):
            """Returns a declaration containing named tensor fields."""
            return onnx.TypeProto(
                struct_type=onnx.StructTypeProto(
                    structure=onnx.StructTypeProto.Structure(
                        field=[
                            onnx.StructTypeProto.Structure.Field(name=name, type=tensor_type)
                            for name in names
                        ]
                    )
                )
            )

        model = oh.make_model(
            oh.make_graph(
                [
                    oh.make_node(
                        "Step", ["request", "tokens"], ["response"], domain="feedback.test"
                    )
                ],
                "structured_feedback",
                [
                    onnx.ValueInfoProto(name="request", type=struct_type("logits", "cache")),
                    onnx.ValueInfoProto(name="tokens", type=tensor_type),
                ],
                [onnx.ValueInfoProto(name="response", type=struct_type("logits", "cache"))],
            ),
            opset_imports=[oh.make_opsetid("", 18), oh.make_opsetid("feedback.test", 1)],
        )
        add_binding(model, "request", "response")
        verify.verify_model(model)
        initial_cache = numpy.zeros(2, dtype=numpy.float32)
        initial_logits = numpy.zeros(2, dtype=numpy.float32)
        cache_ref, logits_ref = weakref.ref(initial_cache), weakref.ref(initial_logits)
        state_session = runtime.RuntimeSession(
            model, {"request": {"cache": initial_cache, "logits": initial_logits}}
        )
        state = state_session.persistent_state
        snapshot = state.values
        self.assertEqual(
            array(snapshot["request"]["cache"]).ctypes.data, initial_cache.ctypes.data
        )
        self.assertEqual(
            array(snapshot["request"]["logits"]).ctypes.data, initial_logits.ctypes.data
        )
        del initial_cache, initial_logits
        gc.collect()
        self.assertIsNotNone(cache_ref())
        self.assertIsNotNone(logits_ref())
        context = make_context()
        fail = False

        def step(node, context):
            """Produces structured outputs through the ordinary custom-kernel API."""
            request = context.get_value(str(node.input[0]))
            cache = array(request["cache"]) + array(context.get_value(str(node.input[1])))
            context.put_value(str(node.output[0]), {"cache": cache, "logits": cache * 2})
            if fail:
                raise RuntimeError("failed after producing outputs")

        context.register_custom_kernel("feedback.test", "Step", step)
        stateless = runtime.RuntimeSession(model)
        manual = snapshot["request"]
        for expected in (1, 2):
            tokens = numpy.ones(2, dtype=numpy.float32)
            manual_context = make_context()
            manual_context.register_custom_kernel("feedback.test", "Step", step)
            manual_context.put_value(model.graph.persistent_bindings[0].input_name, manual)
            manual_context.put_value("tokens", tokens)
            stateless.run(manual_context)
            manual = manual_context.get_value(model.graph.persistent_bindings[0].output_name)
            output = state_session.run(context, {"tokens": tokens})
            numpy.testing.assert_array_equal(array(output["response"]["cache"]), [expected] * 2)
            for field in ("cache", "logits"):
                numpy.testing.assert_array_equal(
                    array(output["response"][field]), array(manual[field])
                )
                self.assertEqual(
                    array(state.values["request"][field]).ctypes.data,
                    array(output["response"][field]).ctypes.data,
                )
        self.assertEqual(set(state.values), {"request"})
        for replacement in (
            {},
            {"cache": numpy.ones(2, dtype=numpy.float32)},
            state.values["request"],
        ):
            with self.assertRaisesRegex(ValueError, "override retained input"):
                state_session.run(
                    context,
                    {"request": replacement, "tokens": numpy.ones(2, dtype=numpy.float32)},
                )
        with self.assertRaisesRegex(ValueError, "unknown graph input"):
            state_session.run(context, {"request.cache": numpy.ones(2, dtype=numpy.float32)})
        with self.assertRaisesRegex(ValueError, "missing field"):
            state.reset({"request": {"cache": numpy.zeros(2, dtype=numpy.float32)}})
        fail = True
        with self.assertRaisesRegex(RuntimeError, "failed after producing outputs"):
            state_session.run(context, {"tokens": numpy.ones(2, dtype=numpy.float32)})
        numpy.testing.assert_array_equal(array(state.values["request"]["cache"]), [2, 2])
        numpy.testing.assert_array_equal(array(state.values["request"]["logits"]), [4, 4])
        fail = False
        output = state_session.run(context, {"tokens": numpy.ones(2, dtype=numpy.float32)})
        numpy.testing.assert_array_equal(array(output["response"]["cache"]), [3, 3])
        del state, state_session
        numpy.testing.assert_array_equal(array(snapshot["request"]["cache"]), [0, 0])
        del snapshot
        gc.collect()
        self.assertIsNone(cache_ref())
        self.assertIsNone(logits_ref())

    def test_source_and_output_lifetimes(self):
        initial = numpy.zeros(2, dtype=numpy.float32)
        source_ref = weakref.ref(initial)
        address = initial.ctypes.data
        state_session = runtime.RuntimeSession(make_model(), {"past": initial})
        state = state_session.persistent_state
        retained = state.values["past"]
        self.assertEqual(array(retained).ctypes.data, address)
        del initial
        gc.collect()
        self.assertIsNotNone(source_ref())
        output = state_session.run(make_context(), {"delta": numpy.ones(2, dtype=numpy.float32)})
        saved = array(output["present"])
        state.reset({"past": numpy.zeros(2, dtype=numpy.float32)})
        del state, state_session, output
        gc.collect()
        numpy.testing.assert_array_equal(saved, [1, 1])
        numpy.testing.assert_array_equal(array(retained), [0, 0])
        del retained
        gc.collect()
        self.assertIsNone(source_ref())

    def test_next_invocation_receives_same_output_buffer(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18, "feedback.test" : 1]>'
            "observe (float[2] past) => (float[2] present)"
            "{ present = feedback.test.Observe(past) }"
        )
        add_binding(model, "past", "present")
        initial = numpy.zeros(2, dtype=numpy.float32)
        state_session = runtime.RuntimeSession(model, {"past": initial})
        state = state_session.persistent_state
        context = make_context()
        addresses = []

        def observe(node, context):
            """Forwards the same storage through the custom-kernel boundary."""
            value = context.get_value(str(node.input[0]))
            addresses.append(array(value).ctypes.data)
            context.put_value(str(node.output[0]), value)

        context.register_custom_kernel("feedback.test", "Observe", observe)
        for _ in range(3):
            output = state_session.run(context, {})
            self.assertEqual(array(output["present"]).ctypes.data, initial.ctypes.data)
            self.assertEqual(array(state.values["past"]).ctypes.data, initial.ctypes.data)
        self.assertEqual(addresses, [initial.ctypes.data] * 3)

    def test_runtime_tensor_input_without_copy(self):
        source = runtime.tensor_from_proto(onh.from_array(numpy.ones(2, dtype=numpy.float32)))
        address = array(source).ctypes.data
        state = runtime.PersistentValueState(make_model(), {"past": source})
        self.assertEqual(array(state.values["past"]).ctypes.data, address)
        del source
        gc.collect()
        numpy.testing.assert_array_equal(array(state.values["past"]), [1, 1])

    def test_bfloat16_numpy_input_without_copy(self):
        import ml_dtypes

        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 23]>'
            "bf16_feedback (bfloat16[2] past) => (bfloat16[2] present)"
            "{ present = Identity(past) }"
        )
        add_binding(model, "past", "present")
        initial = numpy.array([1, 2], dtype=ml_dtypes.bfloat16)
        state = runtime.PersistentValueState(model, {"past": initial})
        self.assertEqual(
            runtime.tensor_to_numpy(state.values["past"]).ctypes.data, initial.ctypes.data
        )
        with self.assertRaises(TypeError):
            state.reset({"past": numpy.zeros(4, dtype=ml_dtypes.bfloat16)[::2]})
        del state

    def test_scalar_numpy_input_without_copy(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 18]>'
            "scalar (float past) => (float present) { present = Identity(past) }"
        )
        add_binding(model, "past", "present")
        initial = numpy.array(3.0, dtype=numpy.float32)
        state_session = runtime.RuntimeSession(model, {"past": initial})
        state = state_session.persistent_state
        self.assertEqual(array(state.values["past"]).ctypes.data, initial.ctypes.data)
        output = state_session.run(make_context(), {})
        self.assertEqual(
            array(output["present"]).ctypes.data, array(state.values["past"]).ctypes.data
        )
        del initial, state
        gc.collect()
        numpy.testing.assert_array_equal(array(output["present"]), numpy.float32(3))

    def test_pytorch_input_without_copy(self):
        torch = import_or_skip("torch")
        source = torch.zeros(2, dtype=torch.float32)
        address = source.data_ptr()
        state_session = runtime.RuntimeSession(make_model(), {"past": source})
        state = state_session.persistent_state
        self.assertEqual(array(state.values["past"]).ctypes.data, address)
        del source
        gc.collect()
        delta = torch.ones(2, dtype=torch.float32)
        output = state_session.run(make_context(), {"delta": delta})
        numpy.testing.assert_array_equal(array(output["present"]), [1, 1])
        with self.assertRaises(TypeError):
            state.reset({"past": torch.zeros(4, dtype=torch.float32)[::2]})

    def test_rejects_inputs_requiring_copy(self):
        for initial in (
            numpy.zeros(4, dtype=numpy.float32)[::2],
            numpy.zeros(2, dtype=numpy.float32)[::-1],
            numpy.zeros(2, dtype=numpy.dtype(numpy.float32).newbyteorder("S")),
            [0.0, 0.0],
        ):
            with self.subTest(initial=initial), self.assertRaises((TypeError, ValueError)):
                runtime.PersistentValueState(make_model(), {"past": initial})

    def test_literal_dots_in_whole_structured_state(self):
        tensor_type = oh.make_tensor_type_proto(onnx.TensorProto.FLOAT, [2])

        def structure(fields):
            """Returns a named structure declaration."""
            return onnx.TypeProto(
                struct_type=onnx.StructTypeProto(
                    structure=onnx.StructTypeProto.Structure(
                        field=[
                            onnx.StructTypeProto.Structure.Field(name=name, type=field_type)
                            for name, field_type in fields
                        ]
                    )
                )
            )

        value_type = structure([("a.b", tensor_type), ("a", structure([("b", tensor_type)]))])
        model = oh.make_model(
            oh.make_graph(
                [oh.make_node("Echo", ["x"], ["y"], domain="feedback.test")],
                "literal_fields",
                [onnx.ValueInfoProto(name="x", type=value_type)],
                [onnx.ValueInfoProto(name="y", type=value_type)],
            ),
            opset_imports=[oh.make_opsetid("", 18), oh.make_opsetid("feedback.test", 1)],
        )
        add_binding(model, "x", "y")
        verify.verify_model(model)
        first = numpy.ones(2, dtype=numpy.float32)
        second = numpy.full(2, 2, dtype=numpy.float32)
        state_session = runtime.RuntimeSession(model, {"x": {"a.b": first, "a": {"b": second}}})
        state = state_session.persistent_state
        context = make_context()

        def echo(node, context):
            """Forwards named fields without flattening their names."""
            context.put_value(str(node.output[0]), context.get_value(str(node.input[0])))

        context.register_custom_kernel("feedback.test", "Echo", echo)
        output = state_session.run(context, {})
        self.assertEqual(set(state.values), {"x"})
        self.assertEqual(array(output["y"]["a.b"]).ctypes.data, first.ctypes.data)
        self.assertEqual(array(output["y"]["a"]["b"]).ctypes.data, second.ctypes.data)
        del state, state_session
        for field, name in (("input_name", "x.a.b"), ("output_name", "y.a.b")):
            setattr(model.graph.persistent_bindings[0], field, name)
            with self.assertRaisesRegex(ValueError, "exact.*input/output"):
                verify.verify_model(model)
            with self.assertRaisesRegex(ValueError, "exact.*input/output"):
                runtime.PersistentValueState(model, {"x": {"a.b": first, "a": {"b": second}}})
            setattr(
                model.graph.persistent_bindings[0], field, "x" if field == "input_name" else "y"
            )

    def test_literal_dotted_graph_name(self):
        model = oh.make_model(
            oh.make_graph(
                [oh.make_node("Identity", ["past.part"], ["present.part"])],
                "literal_root",
                [oh.make_tensor_value_info("past.part", onnx.TensorProto.FLOAT, [2])],
                [oh.make_tensor_value_info("present.part", onnx.TensorProto.FLOAT, [2])],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
        )
        add_binding(model, "past.part", "present.part")
        verify.verify_model(model)
        initial = numpy.ones(2, dtype=numpy.float32)
        state_session = runtime.RuntimeSession(model, {"past.part": initial})
        state = state_session.persistent_state
        context = make_context()
        output = state_session.run(context, {})
        self.assertEqual(set(state.values), {"past.part"})
        self.assertEqual(
            array(output["present.part"]).ctypes.data,
            array(state.values["past.part"]).ctypes.data,
        )
        with self.assertRaisesRegex(ValueError, "override retained input"):
            state_session.run(context, {"past.part": initial})
        with self.assertRaisesRegex(ValueError, "missing initial whole input"):
            state.reset({r"past\.part": initial})

    def test_graph_name_prefixes_are_independent_inputs(self):
        model = oh.make_model(
            oh.make_graph(
                [
                    oh.make_node("Identity", ["past"], ["present"]),
                    oh.make_node("Identity", ["past.part"], ["present.part"]),
                ],
                "literal_prefixes",
                [
                    oh.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [2])
                    for name in ("past", "past.part")
                ],
                [
                    oh.make_tensor_value_info(name, onnx.TensorProto.FLOAT, [2])
                    for name in ("present", "present.part")
                ],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
        )
        add_binding(model, "past", "present")
        verify.verify_model(model)
        first = numpy.ones(2, dtype=numpy.float32)
        second = numpy.full(2, 2, dtype=numpy.float32)
        state_session = runtime.RuntimeSession(model, {"past": first})
        state = state_session.persistent_state
        context = make_context()
        output = state_session.run(context, {"past.part": second})
        self.assertNotEqual(array(output["present.part"]).ctypes.data, second.ctypes.data)
        numpy.testing.assert_array_equal(array(output["present.part"]), second)
        self.assertEqual(set(state.values), {"past"})
        with self.assertRaisesRegex(ValueError, "unknown graph input"):
            state_session.run(context, {r"past\.part": second})
        del state, state_session
        add_binding(model, "past.part", "present.part")
        verify.verify_model(model)
        state_session = runtime.RuntimeSession(model, {"past": first, "past.part": second})
        state = state_session.persistent_state
        output = state_session.run(make_context(), {})
        self.assertEqual(set(state.values), {"past", "past.part"})
        self.assertEqual(
            array(output["present"]).ctypes.data, array(state.values["past"]).ctypes.data
        )
        self.assertEqual(
            array(output["present.part"]).ctypes.data,
            array(state.values["past.part"]).ctypes.data,
        )

    def test_initializer_output_retains_model(self):
        weights = numpy.ones(2, dtype=numpy.float32)
        model = oh.make_model(
            oh.make_graph(
                [
                    oh.make_node("Identity", ["W"], ["present"]),
                    oh.make_node("Shape", ["past"], ["past_shape"]),
                ],
                "initializer_feedback",
                [oh.make_tensor_value_info("past", onnx.TensorProto.FLOAT, [2])],
                [
                    oh.make_tensor_value_info("present", onnx.TensorProto.FLOAT, [2]),
                    oh.make_tensor_value_info("past_shape", onnx.TensorProto.INT64, [1]),
                ],
                [onh.from_array(weights, name="W")],
            ),
            opset_imports=[oh.make_opsetid("", 18)],
        )
        add_binding(model, "past", "present")
        state_session = runtime.RuntimeSession(
            model, {"past": numpy.zeros(2, dtype=numpy.float32)}
        )
        state = state_session.persistent_state
        output = state_session.run(make_context(), {})
        numpy.testing.assert_array_equal(array(output["past_shape"]), [2])
        self.assertEqual(
            array(output["present"]).ctypes.data, array(state.values["past"]).ctypes.data
        )
        del model, state, state_session
        gc.collect()
        numpy.testing.assert_array_equal(array(output["present"]), weights)


if __name__ == "__main__":
    unittest.main(verbosity=2)
