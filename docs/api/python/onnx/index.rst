onnx_light.onnx
===============

.. toctree::
    :maxdepth: 1

    backend
    checker
    compose
    defs
    external_data_helper
    helper
    inliner
    mapping
    numpy_helper
    onnx_pb
    parser
    printer
    reference
    shape_inference
    tools
    version_converter

Message types with dedicated API pages are listed in :doc:`../../protos/index`.

.. automodule:: onnx_light.onnx
    :members: FileLoadMode, LocalRewritingProto, MoveNodeProto, ParseOptions,
              PrintOptions, RawDataCallback, RewritingProto, SerializeFormat,
              SerializeOptions, TensorBufferOptions, align_external_data_streaming,
              collect_external_inputs, collect_node_inputs, collect_remaining_inputs,
              consolidate_tensors_to_buffer, load, load_encrypted,
              load_encrypted_string, load_model, load_tensor, proto_str_to_multiline,
              save, save_encrypted, save_encrypted_string, save_model,
              save_model_with_shared_external_data, save_tensor, save_to_file_descriptor,
              utils_onnx_read_varint64
