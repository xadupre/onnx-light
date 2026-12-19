pipeline-export
===============

Exports the stages of a pipeline as standard ONNX models.

.. code-block:: bash

    python -m onnx_light pipeline-export model.pipeline --output models --external-data

See :doc:`../protos/pipeline_proto` for export options and limitations.

Command-line reference
----------------------

.. runpython::

    from onnx_light.__main__ import _build_parser

    parser = _build_parser()
    print(parser._subparsers._group_actions[0].choices["pipeline-export"].format_help())
