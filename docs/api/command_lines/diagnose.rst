diagnose
========

``python -m onnx_light diagnose`` is an alias for :doc:`diagnostic`.
Both names accept the same arguments and produce the same report.

Command-line reference
----------------------

.. runpython::

    from onnx_light.__main__ import _build_parser

    parser = _build_parser()
    print(parser._subparsers._group_actions[0].choices["diagnose"].format_help())
