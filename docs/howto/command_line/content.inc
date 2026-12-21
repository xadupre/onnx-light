.. _l-howto-command-line:

:html_theme.sidebar_secondary.remove:

How-tos Command Line
====================

Installing the Python package exposes the ``onnx-light`` executable::

    onnx-light <subcommand> [options]

The equivalent ``python -m onnx_light`` invocation is useful from an editable
checkout or when the executable is not on ``PATH``. Both forms call the same
entry point and accept the same arguments.

Use ``--help`` before or after a subcommand to inspect the installed version:

.. code-block:: bash

    onnx-light --help
    onnx-light show --help
    python -m onnx_light kernel --help

Command overview
----------------

.. list-table::
    :header-rows: 1
    :widths: 18 42 40

    * - Command
      - Purpose
      - Typical use
    * - :ref:`fillshape <l-cli-fillshape>`
      - Infers shapes and optionally writes memory, lifetime, and semantic
        metadata.
      - Prepare or inspect a model before optimization or execution.
    * - :ref:`optimize <l-cli-optimize>`
      - Rewrites a model using default patterns, named groups, or explicit patterns.
      - Optimize a model while reusing its external weight files.
    * - ``pipeline-export``
      - Exports pipeline stages as standard ONNX models.
      - Run individual stages with ONNX Runtime. See :doc:`/api/protos/pipeline_proto`.
    * - :ref:`show <l-cli-show>`
      - Renders a model as text, a diagram, Python code, or C++ code.
      - Review a model or generate code that rebuilds it.
    * - :ref:`partition <l-cli-partition>`
      - Extracts repeated layers or low-transfer operator groups without loading
        large raw weight payloads.
      - Inspect function partitions while preserving external weight references.
    * - :ref:`run <l-cli-run>`
      - Generates deterministic inputs and executes a model.
      - Smoke-test a model with the reference runtime.
    * - :ref:`benchmark <l-cli-benchmark>`
      - Measures LLM prefill and decode on CPU or CUDA.
      - Compare forward passes or token generation against ONNX Runtime.
    * - :ref:`backend <l-cli-backend>`
      - Runs and benchmarks selected C++ backend-test cases.
      - Measure kernels or compare explicit tuning parameters.
    * - :ref:`kernel <l-cli-kernel>`
      - Lists kernels and inspects or calibrates their tuning schemas.
      - Discover runtime coverage or persist a machine profile.

Output and automation
---------------------

``show`` writes its rendering to stdout unless ``--output`` is specified.
``benchmark`` and ``backend`` can write CSV or XLSX reports. Both ``backend``
and ``kernel`` support ``--json`` for machine-readable output. Progress requested with
``--verbose`` is written separately from structured output where applicable.

Shell scripts should select an explicit output format rather than parse the
human-readable tables. Run ``onnx-light COMMAND --help`` in the target
environment because optional runtime components and newly added options may
differ between installed versions.

.. _l-cli-backend:

backend
-------

Measures C++ backend test cases whose names match an ECMAScript regular
expression. ``test`` mode generates the ordinary correctness cases, while
``benchmark`` mode generates enlarged inputs for operators that provide a
benchmark case:

.. code-block:: bash

    python -m onnx_light backend \
        --regex "^test_cc_(abs|gemm)" \
        --mode benchmark

The report separates lazy case materialization, evaluator setup, warm-up, and
measured execution time for every selected case. ``--repeat`` controls measured
iterations and ``--warmup`` controls unmeasured iterations. Defaults are ten
measured iterations and two warm-up iterations per logical CPU. Each phase is
limited to one cumulative second by default; ``--max-repeat-time SECONDS``
changes this limit. Each case runs in an isolated process for at most two seconds
by default. ``--timeout SECONDS``
changes that limit; timed-out cases are stopped, reported with
``status=timeout``, and followed by the remaining cases. By default, big cases
containing ``_big_`` are excluded; ``--include-big`` includes them.
``--json`` returns the complete machine-readable report. ``--output`` writes
one row per selected case as CSV or XLSX according to the file extension:

.. code-block:: bash

    python -m onnx_light backend --regex ".*not.*" --output not.csv
    python -m onnx_light backend --regex ".*not.*" --output not.xlsx

XLSX output contains a ``summary`` sheet with the run configuration and CPU
descriptor, plus a ``backend`` sheet with one row per case.

``--save-models DIRECTORY`` saves every completed test as
``DIRECTORY/<test-name>.onnx``. The test name is also stored as the ONNX graph
name. Each model is self-contained in one file; timed-out tests do not produce
a model:

.. code-block:: bash

    python -m onnx_light backend --regex ".*not.*" \
        --save-models backend-models

Use the same ``--parameter`` syntax as ``kernel --tune`` to run backend cases
side by side with explicit tuning values. ``--kernel``, ``--dtype`` and
``--impl`` select the exact tuning schema, and ``--criterion`` selects the
metric to optimize:

.. code-block:: bash

    python -m onnx_light backend --regex ".*not.*" \
        --kernel Not --dtype BOOL --impl portable \
        --parameter parallel.minimum_elements=default,16384,32768 \
        --criterion median-speedup

``default`` resolves to the active value and defines the speedup baseline.
Repeat ``--parameter`` to evaluate the Cartesian product of several parameters.
Every selected backend case runs once per parameter set. The report includes
average, sum, median, and maximum latency together with average, median, and
maximum speedup for every set. A progress bar is written to standard error.
Text, JSON, CSV and XLSX output include the input shapes, parameter values and
speedups. Input shapes preserve their input names and dataset grouping. The
comparison uses temporary worker caches and never modifies the machine tuning
cache. The selected set is reported but not used by later kernels. See
:ref:`l-how-to-tune-kernel-thresholds` for criteria, timeout handling, result
locations, cache removal, and the Python analysis API.

.. _l-cli-kernel:

kernel
------

Lists every native kernel currently registered by the runtime:

.. code-block:: bash

    onnx-light kernel --list

Select one or more kernels by operator name to display every registered
tuning schema, including its element type, implementation, ABI, parameter
names, portable defaults, and active values:

.. code-block:: bash

    onnx-light kernel --kernel Gemm --kernel Softmax

A domain-qualified identifier such as ``ai.onnx:Gemm`` may be used when
operator names overlap across domains. ``--library``, ``--device``, ``--dtype``
and ``--impl`` select the complete tuning-key identity. Every dimension
defaults to all registered values:

.. code-block:: bash

    onnx-light kernel --kernel Gemm \
        --library onnx_light --device CPU \
        --dtype FLOAT --impl portable

Devices accept ``CPU``, ``Undefined``, ``GPU0`` through ``GPU8191``, or their
numeric value. Dtypes accept ONNX names such as ``FLOAT`` or their integer
values. The output includes the library, device, dtype and implementation for
every tuning schema, and the device also filters the native registrations
considered by ``--list`` and ``--kernel``. Fixed-policy kernels are reported
with ``no tunable parameters``. Add ``--json`` to either form for deterministic
machine-readable output.

Add ``--tune`` to calibrate and persist every matching tuning schema for one
selected native kernel. The command fails when the name or device selection
resolves to zero or multiple native kernels. It prints the active parameters
before and after calibration:

.. code-block:: bash

    onnx-light kernel --kernel Gemm \
        --dtype FLOAT --impl portable \
        --tune --verbose

``--verbose`` reports calibration progress on stderr. ``--cache`` selects an
explicit cache file, while ``--maximum-duration-ms`` and
``--maximum-memory-mb`` bound each calibration; zero uses the callback default.
The text output reports the selected budgets and, when parameters are
persisted, the machine tuning cache path and update status. With ``--json``,
the ``tuning_options``, ``before``, ``calibrations`` and ``after`` sections are
machine-readable.

Use ``--parameter NAME=default,VALUE,...`` to compare explicit integer values
with the kernel's calibration workload:

.. code-block:: bash

    python -m onnx_light kernel --kernel Gemm \
        --dtype FLOAT --impl portable --tune \
        --parameter parallel.minimum_tasks=default,1,2,4

``default`` resolves to the current active value and must come first. It is the
baseline for every reported speedup. The command prints each value's elapsed
time and speedup side by side, selects the fastest value, and persists it in the
same tuning cache as a regular calibration.

.. _l-cli-fillshape:

fillshape
---------

Fills a model's ``graph.value_info`` and ``graph.output`` with the shapes
inferred by the ``onnx_shapes`` shape-inference engine, then writes the result
back to disk.

.. code-block:: bash

    python -m onnx_light fillshape model.onnx

Synopsis::

    python -m onnx_light fillshape MODEL [--output OUTPUT] [--keep]
                                         [--inplace-info] [--release-info]
                                         [--peak-memory] [--shape-tag] [--show]
                                         [--token NAME=LOW:HIGH ...]
                                         [--verbose [LEVEL]]

Positional argument
^^^^^^^^^^^^^^^^^^^

``MODEL``
    Path to the input ``.onnx`` model file.

Options
^^^^^^^

``--output OUTPUT`` / ``-o OUTPUT``
    Write the result to *OUTPUT* instead of overwriting *MODEL* in place.

    When the model stores weights in a separate file (external data), the
    output ``.onnx`` file is always placed **next to the original model**
    regardless of the directory given to ``--output``, so that the
    relative weight-file paths encoded in the proto remain valid.
    The weight file is **not** written again.

``--keep``
    Seed the inference context from any shapes already present in the
    model's ``graph.value_info`` and ``graph.output``
    (``prefill_with_value_info_output=True``).  Existing non-conflicting
    shapes are kept as anchors.

``--inplace-info``
    After shape inference, compute in-place buffer-reuse opportunities
    and record them in each eligible node's ``metadata_props`` under the
    key ``onnx_light.inplace_reuse``.

``--release-info``
    After shape inference, compute last-use release hints and record them
    in each eligible node's ``metadata_props`` under the keys
    ``onnx_light.release_after`` and ``onnx_light.not_used_after``.

``--peak-memory``
    Compute estimated peak scratch memory for nodes with a registered
    peak-memory function and concrete input shapes. The estimate is stored in
    ``metadata_props`` under ``onnx_light.peak_memory``. Unsupported or dynamic
    nodes are left unchanged.

``--shape-tag``
    After shape inference, infer semantic ``shape``/``axes``/``weight``/``ambiguous``
    tags for every value and node in the graph and record them in
    ``metadata_props`` (per-value key ``onnx_light.value_tag`` on each
    ValueInfoProto/initializer, and per-node key ``onnx_light.node_tag``).

``--token NAME=LOW:HIGH``
    Bind a symbolic dimension token to an inclusive integer range before
    running shape inference.  May be specified multiple times.

    * ``--token seq=1:128`` — treats ``seq`` as having range ``[1, 128]``
      and uses ``1`` (the lower bound) for shape propagation.

    Symbolic dims not covered by ``--token`` remain symbolic.  Providing
    this option forces the use of the :class:`ShapesContext`-based path.

``--show``
    Print the model with inferred shapes to stdout using
    :func:`~onnx_light.tools.pretty_print.pretty_onnx`; do **not** save
    the model.

``--verbose [LEVEL]``
    Prints shape-inference progress information.

    When passed without a level (``--verbose``), level ``1`` is used and
    a short summary is printed.
    Level ``2`` (``--verbose 2``) also prints per-event details.

Examples
^^^^^^^^

Fill shapes and overwrite the file in place:

.. code-block:: bash

    python -m onnx_light fillshape model.onnx

Write the result to a separate file:

.. code-block:: bash

    python -m onnx_light fillshape model.onnx -o model_with_shapes.onnx

Preserve existing symbolic dimensions as anchors:

.. code-block:: bash

    python -m onnx_light fillshape model.onnx --keep

Bind symbolic dimensions to ranges for shape propagation:

.. code-block:: bash

    python -m onnx_light fillshape model.onnx --token batch=1:8 --token seq=1:128

Bind a symbolic dimension to a range (lower bound used for inference):

.. code-block:: bash

    python -m onnx_light fillshape model.onnx --token seq=1:512

Annotate nodes with in-place buffer-reuse information:

.. code-block:: bash

    python -m onnx_light fillshape model.onnx --inplace-info

Annotate nodes with release hints:

.. code-block:: bash

    python -m onnx_light fillshape model.onnx --release-info

Annotate supported nodes with estimated peak scratch memory:

.. code-block:: bash

    python -m onnx_light fillshape model.onnx --peak-memory

Annotate values and nodes with semantic shape/axes/weight/ambiguous tags:

.. code-block:: bash

    python -m onnx_light fillshape model.onnx --shape-tag

Print inferred shapes without saving:

.. code-block:: bash

    python -m onnx_light fillshape model.onnx --show

Print shape-inference events:

.. code-block:: bash

    python -m onnx_light fillshape model.onnx --verbose
    python -m onnx_light fillshape model.onnx --verbose 2

External-data models
^^^^^^^^^^^^^^^^^^^^

When a model stores its weight tensors in a separate ``.data`` file,
``fillshape`` handles it transparently:

- The model is loaded **without** reading the weight bytes (they are not
  needed for shape inference).
- When ``--output`` is used, the output ``.onnx`` file is placed in the
  **same directory as the input model** so that the relative paths to the
  weight file remain correct.  No new weight file is created.

.. code-block:: bash

    # model.onnx references model.onnx.data for its weights
    python -m onnx_light fillshape model.onnx -o model_filled.onnx
    # model_filled.onnx is written next to model.onnx (not in the cwd)
    # model.onnx.data is untouched

See also
^^^^^^^^

* :func:`~onnx_light.onnx_core.shape_inference.infer_shapes_model` — the
  Python function used under the hood.
* :ref:`l-howto-use-custom-shape-inference` — how to plug in a callback for
  custom operators before running shape inference.
* :ref:`l-how-to` — other onnx-light how-to recipes.

.. _l-cli-show:

show
----

Loads an ONNX model and renders it as plain text, a Mermaid flowchart, an SVG
image, Graphviz DOT source, Python code, or C++ code. The result is written to
stdout by default.

.. code-block:: bash

    python -m onnx_light show model.onnx

Synopsis::

    python -m onnx_light show MODEL
        [--format {pretty,mermaid,svg,dot,onnx-compact,builder,cpp}]
                                    [--output OUTPUT]
                                    [--shape-inference]
                                    [--no-shapes]
                                    [--include-attributes]
                                    [--include-inplace]
                                    [--include-release]
                                    [--include-node-tags]
                                    [--no-initializers]
                                    [--direction DIRECTION]
                                    [--layout {layered,umap}]
                                    [--graphviz GRAPHVIZ_FORMAT]

Positional argument
^^^^^^^^^^^^^^^^^^^

``MODEL``
    Path to the input ``.onnx`` model file.

Options
^^^^^^^

``--format FORMAT`` / ``-f FORMAT``
    Output format (default: ``pretty``).

    * ``pretty`` — compact text listing produced by
      :func:`~onnx_light.tools.pretty_print.pretty_onnx`.
    * ``mermaid`` — Mermaid flowchart source that can be embedded in Markdown
      or rendered with the Mermaid CLI.
    * ``svg`` — SVG image written to stdout (or to the file given by
      ``--output``).
    * ``dot`` — Graphviz DOT source produced by
      :func:`~onnx_light.tools.dot.to_dot`.
    * ``onnx-compact`` — Python code using the compact ONNX-compatible API.
    * ``builder`` — Python code using
      :class:`~onnx_light.onnx_core.graph_builder.GraphBuilder`.
    * ``cpp`` — C++ code that rebuilds the model.

``--output OUTPUT`` / ``-o OUTPUT``
    Write the rendered output to *OUTPUT* instead of printing to stdout.

``--shape-inference``
    Run onnx-light shape inference on the model before rendering.

``--no-shapes``
    Suppress shape annotations in the rendered output
    (applies to ``mermaid``, ``svg`` and ``dot`` formats).

``--include-attributes``
    Include node attributes in the rendered output.

``--include-inplace``
    Show in-place buffer-reuse annotations (``onnx_light.inplace_reuse``
    metadata).

``--include-release``
    Show ``onnx_light.release_after`` and ``onnx_light.not_used_after``
    lifetime annotations. Only used by the ``pretty`` format.

``--include-node-tags``
    Show semantic shape/axes/weight/ambiguous node-tag annotations
    (``onnx_light.node_tag`` metadata).  Only used by the ``pretty`` format.

``--no-initializers``
    Exclude initializer nodes from the rendered graph
    (applies to ``mermaid``, ``svg`` and ``dot`` formats).

``--direction DIRECTION``
    Flowchart direction for ``mermaid``, ``svg`` and ``dot`` formats.
    One of ``TB`` (default), ``LR``, ``TD`` or ``BT`` (Mermaid only).

``--layout {layered,umap}``
    Selects box positioning for SVG output. ``layered`` is the default;
    ``umap`` requires the optional ``umap-learn`` package.

``--graphviz GRAPHVIZ_FORMAT``
    Invoke the Graphviz ``dot`` executable on the generated DOT source and
    write the rendered image in *GRAPHVIZ_FORMAT* (e.g. ``png``, ``svg``,
    ``pdf``).  Only used when ``--format dot`` is given.  Requires Graphviz
    to be installed and ``dot`` to be available on ``PATH``.

Examples
^^^^^^^^

Print a compact text summary to stdout:

.. code-block:: bash

    python -m onnx_light show model.onnx

Run shape inference first, then show the model:

.. code-block:: bash

    python -m onnx_light show model.onnx --shape-inference

Render a Mermaid flowchart and save it to a file:

.. code-block:: bash

    python -m onnx_light show model.onnx --format mermaid -o model.mmd

Generate an SVG with a left-to-right layout:

.. code-block:: bash

    python -m onnx_light show model.onnx --format svg --direction LR -o model.svg

Show the model without initializer nodes and without shape annotations:

.. code-block:: bash

    python -m onnx_light show model.onnx --format mermaid --no-initializers --no-shapes

Dump the Graphviz DOT source to a file:

.. code-block:: bash

    python -m onnx_light show model.onnx --format dot -o model.dot

Render a PNG image via Graphviz (requires ``dot`` on PATH):

.. code-block:: bash

    python -m onnx_light show model.onnx --format dot --graphviz png -o model.png

Generate Python or C++ code that rebuilds the model:

.. code-block:: bash

    onnx-light show model.onnx --format onnx-compact -o model_compact.py
    onnx-light show model.onnx --format builder -o model_builder.py
    onnx-light show model.onnx --format cpp -o model.cc

See also
^^^^^^^^

* :func:`~onnx_light.tools.pretty_print.pretty_onnx` — the Python function
  used by the ``pretty`` format.
* :func:`~onnx_light.tools.dot.to_dot` — the Python function used by the
  ``dot`` format.
* :ref:`l-how-to` — other onnx-light how-to recipes.

.. _l-cli-run:

run
---

Generates random inputs for every graph input using the onnx-light
deterministic pseudo-random generators and runs the model through the
onnx-light runtime.

.. code-block:: bash

    python -m onnx_light run model.onnx

Synopsis::

    python -m onnx_light run MODEL [--dim NAME=VALUE ...]
                                   [--seed SEED]
                                   [--verbose [LEVEL]]
                                   [--dump PATH]

Positional argument
^^^^^^^^^^^^^^^^^^^

``MODEL``
    Path to the input ``.onnx`` model file.

Options
^^^^^^^

``--dim NAME=VALUE``
    Override a symbolic (dynamic) dimension by name.
    May be given multiple times (e.g. ``--dim batch=4 --dim seq=16``).
    Dimensions that have no concrete value and are not covered by ``--dim``
    default to ``1``.

``--seed SEED``
    Integer seed for the random input generator (default: ``0``).

``--verbose [LEVEL]`` / ``-v [LEVEL]``
    Print run progress.  When passed without a level (``--verbose``),
    level ``1`` is used.

    * Level ``1`` prints loading progress, input shapes and output shapes.
    * Level ``2`` also prints per-node execution details.

``--dump PATH``
    Write all inputs and outputs to *PATH* as an ONNX model whose
    ``graph.initializer`` contains one ``TensorProto`` per tensor.
    Non-array outputs (e.g. sequences) are skipped.

Examples
^^^^^^^^

Run a model with random inputs:

.. code-block:: bash

    python -m onnx_light run model.onnx

Set a specific batch size and sequence length for dynamic models:

.. code-block:: bash

    python -m onnx_light run model.onnx --dim batch=4 --dim seq=128

Use a fixed random seed for reproducible results:

.. code-block:: bash

    python -m onnx_light run model.onnx --seed 42

Print input/output shapes and execution progress:

.. code-block:: bash

    python -m onnx_light run model.onnx --verbose
    python -m onnx_light run model.onnx --verbose 2

Save the inputs and outputs to a file for later inspection:

.. code-block:: bash

    python -m onnx_light run model.onnx --dump io_tensors.onnx

See also
^^^^^^^^

* :class:`~onnx_light.onnx.reference.ReferenceEvaluator` — the Python
  evaluator used under the hood.
* :func:`~onnx_light.onnx.tools.make_random_input` — the public helper used
  to synthesize each input tensor.
* :ref:`l-how-to` — other onnx-light how-to recipes.
