diagnostic
==========

``python -m onnx_light diagnostic`` validates an ONNX model and reports
optimization opportunities without changing the model or loading external
weight payloads. Checks that need unavailable payloads are marked as skipped.

.. code-block:: bash

    python -m onnx_light diagnostic model.onnx --check 'view.*,duplicate.*'
    python -m onnx_light diagnostic model.onnx --format json -o report.json
    python -m onnx_light diagnostic model.onnx --optimize --patterns TransposeTranspose

Use ``--check`` and ``--skip-check`` to select check names or patterns containing
the ``*`` wildcard. ``--optimize`` compares the input model with an optimized
copy using the selected rewrite patterns. ``--patterns none`` disables pattern
inspection and rewriting, but does not disable optimizer cleanup passes.
Estimated gains are reported separately because different actions can overlap.

An invalid model or invalid arguments give exit status ``2``. With
``--fail-on warning`` or ``--fail-on error``, a report reaching the selected
severity gives status ``1``, even if ``--min-severity`` hides that finding
from the output. Otherwise the command returns ``0``.

See :ref:`l-example-plot-model-diagnostic` for the Python workflow.

Command-line reference
----------------------

.. runpython::

    from onnx_light.__main__ import _build_parser

    parser = _build_parser()
    print(parser._subparsers._group_actions[0].choices["diagnostic"].format_help())
