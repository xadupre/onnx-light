Command lines
=============

The ``onnx-light`` executable and ``python -m onnx_light`` provide the same
commands. Each page below describes one command, with its arguments and examples.

.. list-table:: Command-line summary
    :header-rows: 1
    :widths: 45 55

    * - Command line
      - Summary
    * - :doc:`python -m onnx_light <onnx_light>`
      - Lists available commands and displays command-specific help.
    * - :doc:`python -m onnx_light fillshape <fillshape>`
      - Adds inferred shapes and optional memory and shape-tag metadata to a model.
    * - :doc:`python -m onnx_light optimize <optimize>`
      - Optimizes a model using default patterns, named groups, or explicit patterns.
    * - :doc:`python -m onnx_light diagnostic <diagnostic>`
      - Reports optimization opportunities without modifying the model.
    * - :doc:`python -m onnx_light diagnose <diagnose>`
      - Alias for the diagnostic command.
    * - :doc:`python -m onnx_light pipeline-export <pipeline-export>`
      - Exports pipeline stages as standard ONNX models.
    * - :doc:`python -m onnx_light partition <partition>`
      - Extracts repeated layers or low-transfer operator groups as local functions.
    * - :doc:`python -m onnx_light show <show>`
      - Renders a model as text, a diagram, or code that rebuilds it.
    * - :doc:`python -m onnx_light run <run>`
      - Generates random inputs and executes a model with the reference evaluator.
    * - :doc:`python -m onnx_light benchmark <benchmark>`
      - Measures LLM forward passes and token generation on CPU or CUDA.
    * - :doc:`python -m onnx_light backend <backend>`
      - Measures selected backend test cases and optionally writes a report.
    * - :doc:`python -m onnx_light kernel <kernel>`
      - Lists registered kernels, inspects tunable parameters, or calibrates a kernel.
    * - :doc:`python -m onnx_light.tools.kernel_reports <kernel_reports>`
      - Collects kernel measurements and verifies persisted tuning profiles.

.. toctree::
    :maxdepth: 1

    onnx_light
    fillshape
    optimize
    diagnostic
    diagnose
    pipeline-export
    partition
    show
    run
    benchmark
    backend
    kernel
    kernel_reports
