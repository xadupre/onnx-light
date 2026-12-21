benchmark
=========

Measures LLM prefill and per-token decode latency on CPU or CUDA. Runs
forward passes, token generation, or both, and can write CSV and Excel reports.

.. code-block:: bash

    python -m onnx_light benchmark --help

See :doc:`../../howto/command_line/benchmark` for model export examples
and details about the reported measurements.

Command-line reference
----------------------

.. runpython::

    from onnx_light.__main__ import _build_parser

    parser = _build_parser()
    print(parser._subparsers._group_actions[0].choices["benchmark"].format_help())
