"""
.. _l-example-plot-benchmark-profile:

Compare the memory profile of onnx-light and ONNX Runtime
=========================================================

The command line ``python -m onnx_light benchmark --profile PREFIX``
(see :ref:`l-cli-benchmark`) records one profile per runtime and gathers
them in ``PREFIX.xlsx`` and in a memory chart. For reference, the equivalent
command line for this example is:

.. code-block:: bash

    python -m onnx_light benchmark --test-model qwen2 --num-hidden-layers 4 \\
        --model-dtype float16 --prefill-length 1024 --device cpu \\
        --warmup 2 --repeat 2 --register onnx_light_cpu --profile profiles/qwen2

This example does not run it. It calls the Python function
:func:`onnx_light.tools.benchmark_model.profile_benchmark` that the command
uses, writes every profile into a temporary directory and displays the memory
chart produced by :func:`onnx_light.tools._profile_report.save_chart`. The
generation-state and pipeline runners of onnx-light are compared with
ONNX Runtime GenAI when ``onnxruntime-genai`` and ``onnx_light_cpu`` are
installed. Otherwise, the missing runtimes are skipped.
"""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

#####################################
# Profile every runtime
# =====================
#
# Four decoder layers in float16, a prompt of 1024 tokens, two warm-up runs
# and two timed runs on CPU. Every runtime is profiled into the temporary
# directory.


def profile_runtimes(directory):
    required = ["torch", "transformers", "yobx", "optree", "matplotlib", "pandas", "openpyxl"]
    missing = [name for name in required if find_spec(name) is None]
    if missing:
        print(f"Skipped: the example needs {', '.join(missing)}, which are not installed.")
        return []

    registrations = ("onnx_light_cpu",) if find_spec("onnx_light_cpu") is not None else ()
    if not registrations:
        print("onnx_light_cpu is not installed, standard ONNX kernels are used.")
    if find_spec("onnxruntime_genai") is None:
        print("onnxruntime-genai is not installed, only onnx-light is profiled.")

    from onnx_light.tools.benchmark_model import profile_benchmark

    written = profile_benchmark(
        directory / "qwen2",
        test_model="qwen2",
        num_hidden_layers=4,
        model_dtype="float16",
        prefill_length=1024,
        warmup=2,
        repeat=2,
        registrations=registrations,
    )
    for path in written:
        print(path.name)
    return written


#####################################
# Memory chart
# ============
#
# Each runtime has a line for the memory in use and a shaded area of the same
# color for the capacity its arena holds. The dotted lines mark the start of a
# warm-up, the dashed lines the start of a timed run, and the labelled solid
# line the end of the last run. The origin is the first timed run of every
# runtime.


def show_chart(path):
    import matplotlib.image as mpimg
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 1, figsize=(10, 6))
    ax.imshow(mpimg.imread(path))
    ax.axis("off")
    fig.tight_layout()


#####################################
# Per-node fields
# ===============
#
# ``PREFIX.xlsx`` has a ``profiles`` index sheet, then one table per profile
# with one row per trace record. Node records carry ``mem_bytes_in_use`` (the
# memory in use across the arenas), ``mem_arena_held`` (the capacity the
# arenas hold, live or retained) and ``thread_scheduling_stats`` (count,
# iterations, requested, admitted and observed threads of the parallel
# regions of the node).


def show_workbook(path):
    import pandas

    sheets = pandas.read_excel(path, sheet_name=None)
    index = sheets.pop("profiles")
    print(index.drop(columns=["file"]).to_string())
    for name, table in sheets.items():
        nodes = table[table["cat"] == "Node"]
        columns = [
            column
            for column in (
                "name",
                "dur",
                "mem_bytes_in_use",
                "mem_arena_held",
                "thread_scheduling_stats",
            )
            if column in nodes.columns
        ]
        print(f"\n{name}")
        print(nodes[columns].head(5).to_string())


if __name__ == "__main__":
    with TemporaryDirectory(prefix="onnx-light-profile-") as directory:
        for path in profile_runtimes(Path(directory)):
            if path.suffix == ".png":
                show_chart(path)
            elif path.suffix == ".xlsx":
                show_workbook(path)
