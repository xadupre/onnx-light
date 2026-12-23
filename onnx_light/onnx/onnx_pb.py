"""Compatibility shim for :mod:`onnx.onnx_pb`.

Re-exports all protobuf message types from the top-level ``onnx_light.onnx``
package so that ``from onnx_light.onnx.onnx_pb import ModelProto`` works.
"""

from . import (  # noqa: F401
    AffineLayoutProto,
    AttributeProto,
    ChartProto,
    ChartTypeProto,
    DeviceConfigurationProto,
    EncodedValueProto,
    ExtendedInitializerProto,
    FunctionProto,
    LocalRewritingProto,
    RewritingProto,
    GraphProto,
    MapProto,
    ModelProto,
    NodeProto,
    OperatorSetIdProto,
    OptionalProto,
    PagedCacheBlockProto,
    PagedCacheProto,
    PipelineProto,
    PersistentBindingProto,
    SequenceProto,
    SparseTensorProto,
    StructTypeProto,
    TensorAnnotation,
    TensorProto,
    TensorShapeProto,
    TypeProto,
    ValueInfoProto,
    ViewBlockProto,
    ViewProto,
    ViewTypeProto,
)
