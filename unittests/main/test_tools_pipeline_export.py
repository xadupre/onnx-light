import os
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy

from onnx_light import onnx
from onnx_light.ext_test_case import ExtTestCase, import_or_skip
import onnx_light.onnx.numpy_helper as onh
from onnx_light.onnx.onnx_pb import PersistentBindingProto
from onnx_light.onnx_lib import parser
from onnx_light.tools.pipeline_export import (
    GENERATION_METADATA_KEY,
    PERSISTENT_BINDINGS_METADATA_KEY,
    STAGE_METADATA_KEY,
    PipelineExportError,
    pipeline_to_onnx_models,
    save_pipeline_as_onnx,
)


def _metadata(model):
    return {entry.key: entry.value for entry in model.metadata_props}


def _make_pipeline():
    embedding = parser.parse_model(
        '<ir_version: 10, opset_import: ["" : 23, "ai.rt" : 1]>'
        "embedding (int64[B, S] input_ids) => (float[B, S, 3] inputs_embeds)"
        "{ inputs_embeds = Gather(table, input_ids) }"
    )
    embedding.graph.initializer.append(
        onh.from_array(numpy.arange(9, dtype=numpy.float32).reshape(3, 3), name="table")
    )
    prefill = parser.parse_model(
        '<ir_version: 10, opset_import: ["" : 23]>'
        "prefill (float[B, S, 3] inputs_embeds, float[B, 3] state_in)"
        " => (float[B, S, 3] logits, float[B, 3] state_out)"
        "{ logits = Neg(inputs_embeds) state_out = Identity(state_in) }"
    )
    prefill.graph.persistent_bindings.append(
        PersistentBindingProto(input_name="state_in", output_name="state_out")
    )
    return onnx.PipelineProto(
        name="demo", embedding=embedding, prefill=prefill, max_new_tokens=4, top_k=2
    )


class TestPipelineExport(ExtTestCase):
    def test_export_stages_and_metadata(self):
        pipeline = _make_pipeline()
        original = pipeline.SerializeToString()
        models = pipeline_to_onnx_models(pipeline)
        self.assertEqual(pipeline.SerializeToString(), original)
        self.assertEqual(list(models), ["embedding", "prefill"])
        embedding, prefill = models["embedding"], models["prefill"]
        # The unused onnx-light runtime domain is dropped.
        self.assertEqual([(o.domain, o.version) for o in embedding.opset_import], [("", 23)])
        self.assertEqual(len(prefill.graph.persistent_bindings), 0)
        metadata = _metadata(prefill)
        self.assertEqual(metadata[STAGE_METADATA_KEY], "prefill")
        self.assertEqual(
            json.loads(metadata[PERSISTENT_BINDINGS_METADATA_KEY]),
            [{"input": "state_in", "output": "state_out"}],
        )
        settings = json.loads(metadata[GENERATION_METADATA_KEY])
        self.assertEqual(settings["max_new_tokens"], 4)
        self.assertEqual(settings["top_k"], 2)
        self.assertEqual(settings["input_ids_name"], "input_ids")
        self.assertNotIn(
            STAGE_METADATA_KEY,
            _metadata(pipeline_to_onnx_models(pipeline, add_metadata=False)["prefill"]),
        )

    def test_reports_extensions(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 23, "ai.rt" : 1]>'
            "bad (float[B, S, 3] x) => (float[B, S, 3] logits)"
            "{ y = ai.rt.Custom(x) logits = Identity(y) }"
        )
        model.graph.extended_initializer.append(
            onnx.ExtendedInitializerProto(encoded_value=onnx.EncodedValueProto(name="encoded"))
        )
        model.graph.value_info.add().CopyFrom(
            onnx.ValueInfoProto(name="y", type=onnx.TypeProto(struct_type=onnx.StructTypeProto()))
        )
        with self.assertRaises(PipelineExportError) as context:
            pipeline_to_onnx_models(onnx.PipelineProto(prefill=model))
        issues = "\n".join(context.exception.issues)
        self.assertIn("ai.rt::Custom", issues)
        self.assertIn("extended initializers ('encoded')", issues)
        self.assertIn("struct type", issues)

    def test_reports_frame_operators_and_view_types(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 23, "frame.onnx" : 1]>'
            "bad (float[B, S, 3] x) => (int64[3] logits)"
            "{ logits = frame.onnx.FrameShape(x) }"
        )
        model.graph.value_info.add().CopyFrom(
            onnx.ValueInfoProto(name="x", type=onnx.TypeProto(view_type=onnx.ViewTypeProto()))
        )
        with self.assertRaises(PipelineExportError) as context:
            pipeline_to_onnx_models(onnx.PipelineProto(prefill=model))
        issues = "\n".join(context.exception.issues)
        self.assertIn("frame.onnx::FrameShape", issues)
        self.assertIn("view type", issues)

    def test_reports_chart_types(self):
        model = parser.parse_model(
            '<ir_version: 10, opset_import: ["" : 23]>'
            "bad (float[3] x) => (float[3] y)"
            "{ y = Identity(x) }"
        )
        model.graph.value_info.add().CopyFrom(
            onnx.ValueInfoProto(name="c", type=onnx.TypeProto(chart_type=onnx.ChartTypeProto()))
        )
        with self.assertRaises(PipelineExportError) as context:
            pipeline_to_onnx_models(onnx.PipelineProto(prefill=model))
        self.assertIn("chart type", "\n".join(context.exception.issues))

    def test_requires_prefill(self):
        with self.assertRaises(ValueError):
            pipeline_to_onnx_models(onnx.PipelineProto())

    def test_external_metadata_is_normalized_per_stage(self):
        InferenceSession = import_or_skip("onnxruntime", "InferenceSession")
        pipeline = _make_pipeline()
        pipeline.prefill.CopyFrom(pipeline.embedding)
        for index, stage in enumerate(("embedding", "prefill")):
            tensor = getattr(pipeline, stage).graph.initializer[0]
            tensor.CopyFrom(
                onh.from_array(numpy.full((300, 3), index + 1, dtype=numpy.float32), name="table")
            )
            tensor.data_location = onnx.TensorProto.EXTERNAL
            tensor.external_data.add(key="location", value="weights.bin")
        original = pipeline.SerializeToString()
        with tempfile.TemporaryDirectory() as directory:
            for external in (False, True):
                paths = save_pipeline_as_onnx(
                    pipeline, directory, prefix=f"test{external}", save_as_external_data=external
                )
                for index, (stage, path) in enumerate(paths.items()):
                    tensor = onnx.load(path, load_external_data=False).graph.initializer[0]
                    if external:
                        self.assertEqual(
                            {entry.key: entry.value for entry in tensor.external_data}[
                                "location"
                            ],
                            f"test{external}.{stage}.onnx.data",
                        )
                    else:
                        self.assertEqual(len(tensor.external_data), 0)
                        self.assertNotEqual(tensor.data_location, onnx.TensorProto.EXTERNAL)
                    session = InferenceSession(path, providers=["CPUExecutionProvider"])
                    (result,) = session.run(
                        None, {"input_ids": numpy.array([[0]], dtype=numpy.int64)}
                    )
                    self.assertEqualArray(
                        result, numpy.full((1, 1, 3), index + 1, dtype=numpy.float32)
                    )
        self.assertEqual(pipeline.SerializeToString(), original)

    def test_rejects_unmaterialized_external_tensors(self):
        pipeline = _make_pipeline()
        pipeline.embedding.graph.initializer[0].CopyFrom(
            onnx.TensorProto(
                name="table",
                data_type=onnx.TensorProto.FLOAT,
                dims=[3, 3],
                data_location=onnx.TensorProto.EXTERNAL,
            )
        )
        tensor = pipeline.embedding.graph.initializer[0]
        tensor.external_data.add(key="location", value="../weights.bin")
        with tempfile.TemporaryDirectory() as directory:
            for external in (False, True):
                with (
                    self.subTest(external=external),
                    self.assertRaisesRegex(PipelineExportError, "without a materialized payload"),
                ):
                    save_pipeline_as_onnx(pipeline, directory, save_as_external_data=external)
                self.assertEqual(os.listdir(directory), [])

    def test_rejects_extension_tensor_types(self):
        pipeline = _make_pipeline()
        graph = pipeline.prefill.graph
        graph.input[0].type.tensor_type.elem_type = onnx.TensorProto.TIMESTAMP
        graph.output[0].type = onnx.TypeProto(
            sparse_tensor_type=onnx.TypeProto.SparseTensor(elem_type=onnx.TensorProto.DURATION)
        )
        graph.initializer.add(name="extended", data_type=onnx.TensorProto.DURATION)
        graph.sparse_initializer.add().values.data_type = onnx.TensorProto.TIMESTAMP
        node = graph.node[0]
        node.attribute.add(name="tensor", type=onnx.AttributeProto.TENSOR).t.data_type = (
            onnx.TensorProto.TIMESTAMP
        )
        node.attribute.add(
            name="sparse", type=onnx.AttributeProto.SPARSE_TENSORS
        ).sparse_tensors.add().values.data_type = onnx.TensorProto.DURATION
        with self.assertRaises(PipelineExportError) as context:
            pipeline_to_onnx_models(pipeline)
        issues = "\n".join(context.exception.issues)
        for expected in (
            "input 'inputs_embeds'",
            "output 'logits'",
            "initializer 'extended'",
            "sparse_initializer",
            "/tensor",
            "/sparse[0]",
        ):
            self.assertIn(expected, issues)

    def test_tensor_type_without_element_type(self):
        pipeline = _make_pipeline()
        pipeline.prefill.graph.value_info.add(
            name="unknown", type=onnx.TypeProto(tensor_type=onnx.TypeProto.Tensor())
        )
        self.assertIn("prefill", pipeline_to_onnx_models(pipeline))

    def test_function_defaults_are_validated(self):
        pipeline = _make_pipeline()
        function = pipeline.prefill.functions.add(name="local", domain="example")
        graph_attr = function.attribute_proto.add(name="graph", type=onnx.AttributeProto.GRAPH)
        graph_attr.g.node.add(op_type="Custom", domain="ai.rt")
        graph_attr.g.extended_initializer.add(encoded_value=onnx.EncodedValueProto(name="nested"))
        type_attr = function.attribute_proto.add(name="type", type=onnx.AttributeProto.TYPE_PROTO)
        type_attr.tp.struct_type.CopyFrom(onnx.StructTypeProto())
        tensor_attr = function.attribute_proto.add(name="tensor", type=onnx.AttributeProto.TENSOR)
        tensor_attr.t.data_type = onnx.TensorProto.TIMESTAMP
        with self.assertRaises(PipelineExportError) as context:
            pipeline_to_onnx_models(pipeline)
        issues = "\n".join(context.exception.issues)
        for expected in (
            "default 'graph'",
            "ai.rt::Custom",
            "extended initializers",
            "struct type",
            "default 'tensor'",
        ):
            self.assertIn(expected, issues)

    def test_function_default_lists_are_validated(self):
        pipeline = _make_pipeline()
        function = pipeline.prefill.functions.add(name="local", domain="example")
        graphs = function.attribute_proto.add(name="graphs", type=onnx.AttributeProto.GRAPHS)
        graphs.graphs.add().node.add(op_type="First", domain="ai.rt")
        graphs.graphs.add().node.add(op_type="Second", domain="ai.rt")
        types = function.attribute_proto.add(name="types", type=onnx.AttributeProto.TYPE_PROTOS)
        types.type_protos.add().sequence_type.elem_type.tensor_type.elem_type = (
            onnx.TensorProto.DURATION
        )
        tensors = function.attribute_proto.add(name="tensors", type=onnx.AttributeProto.TENSORS)
        tensor = tensors.tensors.add(name="missing")
        tensor.data_location = onnx.TensorProto.EXTERNAL
        tensor.external_data.add(key="location", value="missing.bin")
        with self.assertRaises(PipelineExportError) as context:
            pipeline_to_onnx_models(pipeline)
        issues = "\n".join(context.exception.issues)
        for expected in (
            "ai.rt::First",
            "ai.rt::Second",
            "default 'types'[0]",
            "default 'tensors'[0]",
            "without a materialized payload",
        ):
            self.assertIn(expected, issues)

    def test_function_default_preserves_runtime_import(self):
        pipeline = _make_pipeline()
        model = pipeline.prefill
        model.opset_import.add(domain="ai.rt", version=1)
        function = model.functions.add(name="local", domain="example")
        graph_attr = function.attribute_proto.add(name="graph", type=onnx.AttributeProto.GRAPH)
        graph_attr.g.node.add(op_type="Allowed", domain="ai.rt")
        model.functions.add(name="Allowed", domain="ai.rt")
        exported = pipeline_to_onnx_models(pipeline)["prefill"]
        self.assertIn("ai.rt", [op.domain for op in exported.opset_import])

    def test_function_reference_attributes_keep_absent_payloads(self):
        pipeline = _make_pipeline()
        function = pipeline.prefill.functions.add(name="local", domain="example")
        node = function.node.add(op_type="Custom")
        fields = (
            ("g", onnx.AttributeProto.GRAPH),
            ("t", onnx.AttributeProto.TENSOR),
            ("tp", onnx.AttributeProto.TYPE_PROTO),
            ("sparse_tensor", onnx.AttributeProto.SPARSE_TENSOR),
        )
        for field, attr_type in fields:
            node.attribute.add(name=field, ref_attr_name=field, type=attr_type)
        original = pipeline.SerializeToString()
        exported = pipeline_to_onnx_models(pipeline)["prefill"]
        self.assertEqual(pipeline.SerializeToString(), original)
        for attribute, (field, _) in zip(exported.functions[0].node[0].attribute, fields):
            with self.subTest(field=field):
                self.assertEqual(attribute.ref_attr_name, field)
                self.assertFalse(attribute.HasField(field))

    def test_rejects_nonlocal_time_operators(self):
        pipeline = _make_pipeline()
        model = pipeline.prefill
        model.graph.node.add(op_type="Cast", domain="ai.time")
        function = model.functions.add(name="local", domain="example")
        function.node.add(op_type="Cast", domain="ai.time")
        default = function.attribute_proto.add(name="graph", type=onnx.AttributeProto.GRAPH)
        default.g.node.add(op_type="Cast", domain="ai.time")
        with self.assertRaises(PipelineExportError) as context:
            pipeline_to_onnx_models(pipeline)
        self.assertEqual(str(context.exception).count("ai.time::Cast"), 3)

    def test_allows_local_time_function(self):
        pipeline = _make_pipeline()
        model = pipeline.prefill
        model.graph.node.add(op_type="Cast", domain="ai.time")
        model.functions.add(name="Cast", domain="ai.time")
        self.assertEqual(
            pipeline_to_onnx_models(pipeline)["prefill"].graph.node[-1].domain, "ai.time"
        )

    def test_saved_models_run_with_onnxruntime(self):
        InferenceSession = import_or_skip("onnxruntime", "InferenceSession")
        pipeline = _make_pipeline()
        with tempfile.TemporaryDirectory() as directory:
            for external in (False, True):
                with self.subTest(external=external):
                    paths = save_pipeline_as_onnx(
                        pipeline,
                        directory,
                        prefix=f"external{int(external)}",
                        save_as_external_data=external,
                    )
                    self.assertEqual(
                        os.path.basename(paths["prefill"]),
                        f"external{int(external)}.prefill.onnx",
                    )
                    sessions = {
                        stage: InferenceSession(path, providers=["CPUExecutionProvider"])
                        for stage, path in paths.items()
                    }
                    (embeds,) = sessions["embedding"].run(
                        None, {"input_ids": numpy.array([[2, 0]], dtype=numpy.int64)}
                    )
                    state = numpy.ones((1, 3), dtype=numpy.float32)
                    logits, new_state = sessions["prefill"].run(
                        None, {"inputs_embeds": embeds, "state_in": state}
                    )
                    table = numpy.arange(9, dtype=numpy.float32).reshape(3, 3)
                    self.assertEqualArray(-table[[[2, 0]]], logits)
                    self.assertEqualArray(state, new_state)

    def test_rejects_path_prefix(self):
        with tempfile.TemporaryDirectory() as directory, self.assertRaises(ValueError):
            save_pipeline_as_onnx(_make_pipeline(), directory, prefix="../escape")

    def test_command_line_export(self):
        InferenceSession = import_or_skip("onnxruntime", "InferenceSession")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.pipeline"
            pipeline = _make_pipeline()
            pipeline.embedding.graph.initializer[0].CopyFrom(
                onh.from_array(
                    numpy.arange(900, dtype=numpy.float32).reshape(300, 3), name="table"
                )
            )
            onnx.save(pipeline, source)
            original = source.read_bytes()
            for external in (False, True):
                with self.subTest(external=external):
                    output = root / f"output{external}"
                    command = [
                        sys.executable,
                        "-m",
                        "onnx_light",
                        "pipeline-export",
                        str(source),
                        "-o",
                        str(output),
                        "--prefix",
                        "exported",
                    ]
                    if external:
                        command.extend(["--external-data", "--no-metadata"])
                    result = subprocess.run(command, capture_output=True, text=True, check=True)
                    self.assertIn("embedding:", result.stdout)
                    self.assertIn("prefill:", result.stdout)
                    embedding = output / "exported.embedding.onnx"
                    prefill = output / "exported.prefill.onnx"
                    session = InferenceSession(str(embedding), providers=["CPUExecutionProvider"])
                    (embeds,) = session.run(
                        None, {"input_ids": numpy.array([[2, 0]], dtype=numpy.int64)}
                    )
                    table = numpy.arange(9, dtype=numpy.float32).reshape(3, 3)
                    self.assertEqualArray(table[[[2, 0]]], embeds)
                    metadata = _metadata(onnx.load(prefill))
                    self.assertEqual(STAGE_METADATA_KEY in metadata, not external)
                    self.assertIn(PERSISTENT_BINDINGS_METADATA_KEY, metadata)
                    if external:
                        self.assertTrue((output / "exported.embedding.onnx.data").exists())
                        model = onnx.load(embedding, load_external_data=False)
                        self.assertEqual(
                            model.graph.initializer[0].data_location, onnx.TensorProto.EXTERNAL
                        )
            self.assertEqual(source.read_bytes(), original)

    def test_command_line_loads_pipeline_external_weights(self):
        from onnx_light.onnx.external_data_helper import set_external_data

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.pipeline"
            pipeline = _make_pipeline()
            table = numpy.arange(900, dtype=numpy.float32).reshape(300, 3)
            tensor = pipeline.embedding.graph.initializer[0]
            tensor.CopyFrom(onh.from_array(table, name="table"))
            weights = root / "checkpoint" / "weights.bin"
            weights.parent.mkdir()
            header = b"checkpoint header"
            original_weights = header + table.tobytes()
            weights.write_bytes(original_weights)
            set_external_data(
                tensor, "checkpoint/weights.bin", offset=len(header), length=table.nbytes
            )
            tensor.ClearField("raw_data")
            onnx.save(pipeline, source)
            original_pipeline = source.read_bytes()

            output = root / "stages"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "onnx_light",
                    "pipeline-export",
                    str(source),
                    "-o",
                    str(output),
                    "--prefix",
                    "exported",
                    "--external-data",
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("embedding:", result.stdout)
            self.assertIn("prefill:", result.stdout)
            saved = output / "exported.embedding.onnx"
            model = onnx.load(saved, load_external_data=False)
            exported = model.graph.initializer[0]
            self.assertEqual(
                {entry.key: entry.value for entry in exported.external_data}["location"],
                "exported.embedding.onnx.data",
            )
            self.assertEqualArray(table, onh.to_array(exported, base_dir=str(output)))
            self.assertEqual(source.read_bytes(), original_pipeline)
            self.assertEqual(weights.read_bytes(), original_weights)

    def test_command_line_rejects_invalid_input(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "input.pipeline"
            onnx.save(_make_pipeline(), source)
            output = root / "output"
            command = [
                sys.executable,
                "-m",
                "onnx_light",
                "pipeline-export",
                str(source),
                "-o",
                str(output),
                "--prefix",
                "../escape",
            ]
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("plain file name", result.stderr)
            self.assertFalse(output.exists())
            model_path = root / "model.onnx"
            onnx.save(_make_pipeline().prefill, model_path)
            command[4] = str(model_path)
            result = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("Expected a pipeline file", result.stderr)
            self.assertFalse(output.exists())


if __name__ == "__main__":
    unittest.main(verbosity=2)
