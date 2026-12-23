"""Exports a :class:`~onnx_light.onnx.PipelineProto` as standard ONNX models.

A ``PipelineProto`` is an onnx-light container: neither upstream :epkg:`onnx`
nor :epkg:`onnxruntime` can load it. :func:`pipeline_to_onnx_models` returns
one standard :class:`~onnx_light.onnx.ModelProto` per stage present in the
pipeline (``encoder``, ``embedding``, ``prefill`` and ``decode``, in that order)
and :func:`save_pipeline_as_onnx` writes them as ``.onnx`` files.

The exported models do not include the generation loop. The caller runs the
stages in order, passes values between stages by name, feeds persistent
outputs back as inputs, and performs sampling and stopping. The generation
settings and persistent bindings are therefore recorded as metadata so that
they are not lost.

onnx-light extensions are handled as follows:

* ``GraphProto.persistent_bindings`` is removed from the graph and recorded
  as JSON in the ``onnx_light.persistent_bindings`` metadata entry;
* ``ModelProto.rewritings`` is removed: these replay plans do not change the
  canonical model;
* extended initializers, struct and view types, TIMESTAMP and DURATION tensor types,
  and ``ai.rt``, ``ai.time`` or ``frame.onnx`` operators that are not model-local functions
  cannot be represented in standard ONNX. The export raises :class:`PipelineExportError`
  and lists every occurrence instead of silently dropping them;
* external tensors must have materialized ``raw_data``. Their old external
  references are removed from the copies before exporting.

.. runpython::
    :showcode:

    from onnx_light import onnx
    from onnx_light.onnx_lib import parser
    from onnx_light.tools.pipeline_export import pipeline_to_onnx_models

    prefill = parser.parse_model(
        '<ir_version: 10, opset_import: ["" : 23]>'
        "prefill (float[B, S, 3] inputs_embeds) => (float[B, S, 3] logits)"
        "{ logits = Identity(inputs_embeds) }"
    )
    pipeline = onnx.PipelineProto(name="demo", prefill=prefill, max_new_tokens=4)
    for stage, model in pipeline_to_onnx_models(pipeline).items():
        print(stage, {p.key: p.value for p in model.metadata_props})
"""

from __future__ import annotations

import json
from pathlib import Path

from ..onnx import AttributeProto, GraphProto, ModelProto, PipelineProto, TensorProto, TypeProto
from ..onnx import save as save_model

#: Pipeline stages in execution order.
PIPELINE_STAGES = ("encoder", "embedding", "prefill", "decode")

#: Metadata key naming the exported stage.
STAGE_METADATA_KEY = "onnx_light.pipeline.stage"
#: Metadata key listing every exported stage in execution order.
STAGES_METADATA_KEY = "onnx_light.pipeline.stages"
#: Metadata key storing the pipeline generation settings as JSON.
GENERATION_METADATA_KEY = "onnx_light.pipeline.generation"
#: Metadata key storing the removed persistent bindings as JSON.
PERSISTENT_BINDINGS_METADATA_KEY = "onnx_light.persistent_bindings"

_ONNX_LIGHT_RUNTIME_DOMAIN = "ai.rt"
_ONNX_LIGHT_OPERATOR_DOMAINS = {_ONNX_LIGHT_RUNTIME_DOMAIN, "ai.time", "frame.onnx"}
_DEFAULT_INTERFACE_NAMES = {
    "input_ids_name": "input_ids",
    "logits_name": "logits",
    "attention_mask_name": "attention_mask",
    "position_ids_name": "position_ids",
}


class PipelineExportError(ValueError):
    """Raised when a pipeline stage uses onnx-light extensions without ONNX equivalent."""

    def __init__(self, issues: list[str]):
        self.issues = list(issues)
        super().__init__(
            "The pipeline cannot be exported as standard ONNX models:\n- "
            + "\n- ".join(self.issues)
        )


def _check_type(type_proto: TypeProto, where: str, issues: list[str]) -> None:
    kind = type_proto.WhichOneof("value")
    if kind == "struct_type":
        issues.append(f"{where} uses a struct type (onnx-light extension).")
    elif kind == "view_type":
        issues.append(f"{where} uses a view type (onnx-light extension).")
    elif kind == "chart_type":
        issues.append(f"{where} uses a chart type (onnx-light extension).")
    elif kind in ("tensor_type", "sparse_tensor_type"):
        tensor_type = getattr(type_proto, kind)
        if tensor_type.HasField("elem_type"):
            _check_element_type(tensor_type.elem_type, where, issues)
    elif kind == "sequence_type" and type_proto.sequence_type.HasField("elem_type"):
        _check_type(type_proto.sequence_type.elem_type, where, issues)
    elif kind == "optional_type" and type_proto.optional_type.HasField("elem_type"):
        _check_type(type_proto.optional_type.elem_type, where, issues)
    elif kind == "map_type" and type_proto.map_type.HasField("value_type"):
        _check_type(type_proto.map_type.value_type, where, issues)


def _check_element_type(data_type: int, where: str, issues: list[str]) -> None:
    if data_type in (TensorProto.TIMESTAMP, TensorProto.DURATION):
        issues.append(f"{where} uses tensor element type {data_type} (onnx-light extension).")


def _check_tensor(tensor: TensorProto, where: str, issues: list[str]) -> None:
    _check_element_type(tensor.data_type, where, issues)
    if tensor.data_location == TensorProto.EXTERNAL or len(tensor.external_data):
        if not tensor.HasField("raw_data"):
            issues.append(f"{where} references external data without a materialized payload.")
        else:
            tensor.external_data.clear()
            tensor.data_location = TensorProto.DEFAULT


def _check_sparse_tensor(tensor, where: str, issues: list[str]) -> None:
    _check_tensor(tensor.values, f"{where}/values", issues)
    _check_tensor(tensor.indices, f"{where}/indices", issues)


def _check_attribute(attribute, local_functions: set, where: str, issues: list[str]) -> bool:
    if attribute.type == AttributeProto.GRAPH and attribute.HasField("g"):
        return _check_graph(attribute.g, local_functions, where, issues)
    if attribute.type == AttributeProto.GRAPHS:
        uses_runtime_domain = False
        for position, graph in enumerate(attribute.graphs):
            uses_runtime_domain |= _check_graph(
                graph, local_functions, f"{where}[{position}]", issues
            )
        return uses_runtime_domain
    if attribute.type == AttributeProto.TYPE_PROTO and attribute.HasField("tp"):
        _check_type(attribute.tp, where, issues)
    elif attribute.type == AttributeProto.TYPE_PROTOS:
        for position, type_proto in enumerate(attribute.type_protos):
            _check_type(type_proto, f"{where}[{position}]", issues)
    elif attribute.type == AttributeProto.TENSOR and attribute.HasField("t"):
        _check_tensor(attribute.t, where, issues)
    elif attribute.type == AttributeProto.TENSORS:
        for position, tensor in enumerate(attribute.tensors):
            _check_tensor(tensor, f"{where}[{position}]", issues)
    elif attribute.type == AttributeProto.SPARSE_TENSOR and attribute.HasField("sparse_tensor"):
        _check_sparse_tensor(attribute.sparse_tensor, where, issues)
    elif attribute.type == AttributeProto.SPARSE_TENSORS:
        for position, tensor in enumerate(attribute.sparse_tensors):
            _check_sparse_tensor(tensor, f"{where}[{position}]", issues)
    return False


def _check_nodes(nodes, local_functions: set, where: str, issues: list[str]) -> bool:
    uses_runtime_domain = False
    for index, node in enumerate(nodes):
        node_where = f"{where}/node[{index}] {node.name or node.op_type!r}"
        if node.domain in _ONNX_LIGHT_OPERATOR_DOMAINS:
            if (node.domain, node.op_type, node.overload) in local_functions:
                uses_runtime_domain |= node.domain == _ONNX_LIGHT_RUNTIME_DOMAIN
            else:
                issues.append(
                    f"{node_where} uses operator {node.domain}::{node.op_type}, "
                    "which only onnx-light implements."
                )
        for attribute in node.attribute:
            attr_where = f"{node_where}/{attribute.name}"
            uses_runtime_domain |= _check_attribute(
                attribute, local_functions, attr_where, issues
            )
    return uses_runtime_domain


def _check_graph(graph: GraphProto, local_functions: set, where: str, issues: list[str]) -> bool:
    if len(graph.extended_initializer):
        names = ", ".join(
            repr(getattr(init, init.WhichOneof("value")).name if init.WhichOneof("value") else "")
            for init in graph.extended_initializer
        )
        issues.append(f"{where} has extended initializers ({names}).")
    if len(graph.persistent_bindings):
        issues.append(f"{where} declares persistent bindings outside the root graph.")
    for field in ("input", "output", "value_info"):
        for value in getattr(graph, field):
            if value.HasField("type"):
                _check_type(value.type, f"{where}/{field} {value.name!r}", issues)
    for tensor in graph.initializer:
        _check_tensor(tensor, f"{where}/initializer {tensor.name!r}", issues)
    for tensor in graph.sparse_initializer:
        _check_sparse_tensor(tensor, f"{where}/sparse_initializer {tensor.values.name!r}", issues)
    return _check_nodes(graph.node, local_functions, where, issues)


def _set_metadata(model: ModelProto, key: str, value: str) -> None:
    for entry in model.metadata_props:
        if entry.key == key:
            entry.value = value
            return
    entry = model.metadata_props.add()
    entry.key = key
    entry.value = value


def _generation_settings(pipeline: PipelineProto) -> dict:
    settings = {}
    for field in ("name", "domain", "doc_string"):
        if getattr(pipeline, f"has_{field}")():
            settings[field] = getattr(pipeline, field)
    for field in ("max_new_tokens", "seed", "pad_token_id", "top_k"):
        if getattr(pipeline, f"has_{field}")():
            settings[field] = int(getattr(pipeline, field))
    for field in ("temperature", "top_p"):
        if getattr(pipeline, f"has_{field}")():
            settings[field] = float(getattr(pipeline, field))
    settings["eos_token_ids"] = [int(token) for token in pipeline.eos_token_ids]
    for field, default in _DEFAULT_INTERFACE_NAMES.items():
        value = getattr(pipeline, field)
        settings[field] = value if value else default
    return settings


def _export_stage(
    stage: str, source: ModelProto, stages: list[str], settings: dict, add_metadata: bool
) -> tuple[ModelProto, list[str]]:
    model = ModelProto()
    model.CopyFrom(source)
    issues: list[str] = []
    if len(model.struct_types):
        issues.append(f"{stage} declares model struct types (onnx-light extension).")
    local_functions = {(f.domain, f.name, f.overload) for f in model.functions}
    uses_runtime_domain = False
    for function in model.functions:
        where = f"{stage}/function {function.domain}::{function.name}"
        uses_runtime_domain |= function.domain == _ONNX_LIGHT_RUNTIME_DOMAIN
        for value in function.value_info:
            if value.HasField("type"):
                _check_type(value.type, f"{where}/value_info {value.name!r}", issues)
        for attribute in function.attribute_proto:
            uses_runtime_domain |= _check_attribute(
                attribute, local_functions, f"{where}/default {attribute.name!r}", issues
            )
        uses_runtime_domain |= _check_nodes(function.node, local_functions, where, issues)

    graph = model.graph
    bindings = [
        {"input": binding.input_name, "output": binding.output_name}
        for binding in graph.persistent_bindings
    ]
    graph.persistent_bindings.clear()
    uses_runtime_domain |= _check_graph(graph, local_functions, f"{stage}/graph", issues)
    if issues:
        return model, issues

    model.rewritings.clear()
    if not uses_runtime_domain:
        kept = [
            (op.domain, op.version)
            for op in model.opset_import
            if op.domain != _ONNX_LIGHT_RUNTIME_DOMAIN
        ]
        if len(kept) != len(model.opset_import):
            model.ClearField("opset_import")
            for domain, version in kept:
                opset = model.opset_import.add()
                opset.domain = domain
                opset.version = version
    if bindings:
        _set_metadata(model, PERSISTENT_BINDINGS_METADATA_KEY, json.dumps(bindings))
    if add_metadata:
        _set_metadata(model, STAGE_METADATA_KEY, stage)
        _set_metadata(model, STAGES_METADATA_KEY, ",".join(stages))
        _set_metadata(model, GENERATION_METADATA_KEY, json.dumps(settings, sort_keys=True))
    return model, []


def pipeline_to_onnx_models(
    pipeline: PipelineProto, add_metadata: bool = True
) -> dict[str, ModelProto]:
    """Converts a pipeline into standard ONNX models, one per stage.

    The input pipeline is left unchanged. Values exchanged between stages
    keep their names: the output of a stage feeds the input with the same
    name in the next stages.

    :param pipeline: pipeline to convert, ``prefill`` is required.
    :param add_metadata: also records the stage name, the stage list and the
        generation settings in each model's ``metadata_props``. Persistent
        bindings are always recorded because removing them loses information.
    :raises PipelineExportError: if a stage uses an onnx-light extension
        which cannot be represented in standard ONNX, or references external
        tensor data without a materialized payload.

    Returns:
        An ordered dictionary ``{stage: model}`` following
        :data:`PIPELINE_STAGES`, containing only the stages present.
    """
    if not isinstance(pipeline, PipelineProto):
        raise TypeError(f"Expected a PipelineProto, got {type(pipeline)}.")
    if not pipeline.HasField("prefill"):
        raise ValueError("The pipeline has no prefill model.")
    pipeline.validate_deferred_export()
    stages = [stage for stage in PIPELINE_STAGES if pipeline.HasField(stage)]
    settings = _generation_settings(pipeline)
    models: dict[str, ModelProto] = {}
    issues: list[str] = []
    for stage in stages:
        model, stage_issues = _export_stage(
            stage, getattr(pipeline, stage), stages, settings, add_metadata
        )
        issues.extend(stage_issues)
        models[stage] = model
    if issues:
        raise PipelineExportError(issues)
    return models


def save_pipeline_as_onnx(
    pipeline: PipelineProto,
    directory: str | Path,
    prefix: str | None = None,
    save_as_external_data: bool = False,
    add_metadata: bool = True,
) -> dict[str, str]:
    """Saves every pipeline stage as a standard ``.onnx`` file.

    Files are named ``<prefix>.<stage>.onnx``. With *save_as_external_data*,
    each model stores its weights in ``<prefix>.<stage>.onnx.data``, which
    avoids the 2 GB limit of a single protobuf message in onnxruntime.

    :param pipeline: pipeline to convert, see :func:`pipeline_to_onnx_models`
    :param directory: destination directory, created if missing
    :param prefix: file name prefix, defaults to the pipeline name or ``"pipeline"``
    :param save_as_external_data: stores the weights in a separate file per stage
    :param add_metadata: see :func:`pipeline_to_onnx_models`

    Returns:
        The saved file paths indexed by stage name.
    """
    stem = prefix or pipeline.name or "pipeline"
    if Path(stem).name != stem or stem in (".", "..") or "\\" in stem:
        raise ValueError(f"prefix={stem!r} must be a plain file name.")
    models = pipeline_to_onnx_models(pipeline, add_metadata=add_metadata)
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    paths = {}
    for stage, model in models.items():
        path = directory / f"{stem}.{stage}.onnx"
        if save_as_external_data:
            save_model(model, str(path), save_as_external_data=True, location=f"{path.name}.data")
        else:
            save_model(model, str(path))
        paths[stage] = str(path)
    return paths
