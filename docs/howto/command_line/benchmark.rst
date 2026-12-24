.. _l-cli-benchmark:

benchmark
=========

Measures prefill and decode latency for a local ONNX language model with
past/present KV caches. ``forward`` runs two model calls: one for the full
prompt (prefill), then one for a single token using the KV cache from prefill.
``generate`` runs prefill followed by as many greedy decode steps as needed
to reach ``--new-tokens``, without suppressing or stopping at any token ID.
``second-prompt`` measures a conversation turn: it first generates
``--new-tokens`` tokens after the prompt, then appends a second prompt of
``--second-prompt-length`` tokens (default: 32) and generates ``--new-tokens``
more. Only the second turn is timed. Its prefill evaluates the token selected
last by the first turn together with the second prompt, reusing the KV cache
of the first turn instead of processing the whole sequence again. The native
CPU runners call ``GenerationState.append_prompt``, ONNX Runtime GenAI appends
the tokens to the same generator, and the CUDA runners feed them to the next
step with the cache.

``Prefill (ms)`` is the median latency to process the full prompt and select
the first new token; in ``second-prompt`` mode it covers the pending token and
the second prompt instead. ``Decode (ms/token)`` is the median latency per
subsequent token across all timed decode steps, not the total for a sequence.
Each scenario prints the input shapes of its timed prefill and first timed
decode, and reports save them per row.

By default, all three modes run on CPU. Use ``--device all`` to show CPU and CUDA
results in the same table; ``--device cuda`` runs only the CUDA variants.
Use ``--mode forward``, ``--mode generate`` or ``--mode second-prompt`` to run
only one workload.

Set ``--prefill-length TOKENS`` (also spelled ``--prompt-length``) to change
the number of prompt tokens processed during prefill, which defaults to 256.
``--new-tokens`` controls the number of new tokens per generation run
(default: 10), including the first token selected during prefill. The
``generate`` summary shows this count and its prefill/decode split.
``forward`` always measures exactly one decode pass.

Without ``--threads``, the benchmark uses one thread per physical core
available to the process. If the physical core count is unknown, it uses
the available logical CPU count, or one thread if neither can be detected.
Use ``--threads 1 4 8`` to compare explicit settings on CPU; CUDA uses only
the first value for host-side execution.

The final summary on stdout shows one table per mode, with a ``Device``
column for CPU and CUDA. It also shows the repeat count, warm-up count, and
input tensor shapes at prefill and at the first decode step. The attention
mask and KV cache lengths grow as decoding continues.

Try the forward and generation scenarios with a two-layer Qwen2 from the yobx tests. These
examples require PyTorch and yobx, but do not download a model or require
ONNX Runtime. CUDA examples also require ``onnx-light-cuda``, a GPU, and a
CUDA-enabled build of PyTorch.

.. code-block:: bash

    python -m onnx_light benchmark --test-model qwen2 --mode forward --device cpu \
        --prefill-length 512 --no-compare
    python -m onnx_light benchmark --test-model qwen2 --mode generate --device cpu --no-compare
    python -m onnx_light benchmark --test-model qwen2 --mode forward --device cuda \
        --register onnx_light_cuda --no-compare
    python -m onnx_light benchmark --test-model qwen2 --mode generate --device cuda \
        --register onnx_light_cuda --no-compare
    python -m onnx_light benchmark --test-model qwen2 --mode second-prompt --device cpu \
        --second-prompt-length 32 --no-compare

With both kernel packages installed, run ``forward`` on both devices or
run the full matrix:

.. code-block:: bash

    python -m onnx_light benchmark --test-model qwen2 --mode forward --device all \
        --register onnx_light_cpu --register onnx_light_cuda --no-compare
    python -m onnx_light benchmark --test-model qwen2 --mode all --device all \
        --register onnx_light_cpu --register onnx_light_cuda --no-compare

``pipeline`` is a runner, not a backend. CPU generation measures the native
generation state both directly and with a loaded pipeline. CUDA generation
measures explicit steps both directly and through the pipeline's stages.
A pipeline without a separate decode stage reuses its prefill graph.

On CUDA, PyTorch creates prompt tokens, masks, positions and empty KV caches
on the GPU. The runners share device memory via DLPack and PyTorch selects each
new token on the GPU. Step times include CUDA synchronization. Model load and
weight upload happen before timing; only the generated IDs from the final run
and error status are read back afterward. Model metadata such as shapes and
axes can stay on the host without moving model data through it. Prompts are
reproducible across backends on each device.

Generation uses ONNX Runtime GenAI as its baseline on both devices; CUDA
generation requires ``onnxruntime-genai-cuda`` and receives the same prompt as
the onnx-light CUDA runners. Forward uses ONNX Runtime. The CUDA forward
baseline requires the CUDA execution provider, DLPack, ONNX Runtime's
input/output memory placement APIs, and PyTorch CUDA profiling. CPU operations
on shape metadata, such as the two ``Squeeze``
nodes seen in Qwen2, do not disqualify a measurement. The baseline binds model
inputs and outputs to CUDA and checks for actual CPU-to-GPU and GPU-to-CPU
copies in an untimed run. It uses the first warm-up for this check, or runs the
check after timing if ``--warmup 0``. If it detects transfers or cannot verify
them, it reports ``unsupported`` rather than reporting hybrid timings. Remove
``--no-compare`` to enable the comparison. ``--register`` loads trusted plugins
in the benchmark workers, not in the baseline processes.

The native CUDA runner calls ``onnx_light_cuda.optimize_model_for_cuda`` by
default. The optimizer replaces eligible constant-weight ``Transpose`` +
``MatMul`` pairs with a single matrix multiplication using cuBLAS's transpose
flag, fuses eligible SwiGLU subgraphs, and drops unused optional outputs of
``SkipSimplifiedLayerNormalization``. It does not change the logits output
shape; computing only the last token's logits is a separate opt-in
(``--last-token-logits``). Use ``--no-optimize-cuda`` to disable the rewrites.

``--arena-retention`` selects how much freed memory the onnx-light arenas keep
to serve later allocations without calling the system or CUDA allocator. It
applies to the CPU execution and I/O arenas and to the CUDA device arena:

``unbounded`` (default)
  Keeps every freed buffer, like onnxruntime's arenas.
``shrink_after_run``
  Reuses freed blocks within a step and returns them all when the step ends,
  like onnxruntime's ``memory.enable_memory_arena_shrinkage``.
``run_peak``
  Keeps as much memory as the previous step allocated beyond what was already
  live when it started, the amount a similar next step needs.
``frozen``
  Uses unbounded retention for setup and warm-up, then freezes the same
  arenas for timed runs. Requires ``--warmup`` of at least 1. Timed runs can
  reuse existing buffers, but any new allocation or resize raises an error.

``--arena-retention-mib N`` keeps at most ``N`` MiB per arena instead; ``0``
disables reuse (``--cuda-arena-retention-mib`` remains an alias). These options do not change which CUDA kernels the plugin registers.

Save the full report with ``--output`` (``-o``). The file extension selects
CSV or Excel. Relative paths are based on the current working directory,
and the parent directory must already exist. The report is written at the
end of the benchmark, and the command prints its absolute path on success.
Both formats contain one row per mode, device, backend, runner
and thread count, with median timings in ``prefill_ms`` and
``decode_ms_per_token``, benchmark settings, and speedups when a comparison
is available. ``second-prompt`` rows report the second turn in the same
columns; their ``new_tokens`` counts the tokens of both turns and
``second_prompt_length`` the appended prompt, empty for other modes. Every row starts with the model given on the command line
(``model``), its ``layers``, ``opset``, and the cache ``kv_heads``,
``head_dim`` and ``cache_dtype``, so reports of several models can be
concatenated.

.. code-block:: bash

    python -m onnx_light benchmark --test-model qwen2 --mode all \
        --no-compare --output benchmark.csv
    python -m onnx_light benchmark --test-model qwen2 --mode all \
        --no-compare --output benchmark.xlsx

``--profile PREFIX`` writes one profile per experiment, covering its warm-up
and timed runs, to ``PREFIX-<mode>-<device>-<backend>-<runner>-t<threads>.json``.
Missing parent directories are created. ONNX Runtime and ONNX Runtime GenAI
use their own profiler. onnx-light records runtime node events and saves them
in the same Chrome trace format, with one ``Session`` span per run labelled
``warmup <i>`` or ``repeat <i>``. Each node record names the node and gives
input and output types, shapes and sizes, the memory in use across the arenas,
including the I/O arenas that hold graph outputs, and its change during the
node (``mem_bytes_in_use``, ``mem_in_use_delta``), the same values and the peak
for the execution allocator alone (``mem_allocator_bytes_in_use``,
``mem_allocator_in_use_delta``, ``mem_allocator_in_use_peak``), the storage
capacity the arenas hold, live or retained (``mem_arena_held``), and
``thread_scheduling_stats``, which summarizes the
node's parallel regions: count, iterations, requested, admitted and observed
threads, wall time and process CPU time. On CUDA, node durations measure host-side
dispatch. Profiling CUDA runs allocates device memory through a Python arena.
Reported timings include profiling overhead. The report's ``profile`` column
lists each file.
At the end, ``PREFIX.xlsx`` gathers the profiles: a ``profiles`` index sheet,
then one table per profile with one row per trace record. If matplotlib is
installed, ``PREFIX-mem-<mode>-<device>-t<threads>.png`` plots, for every
experiment, the memory in use of each runtime, as a line, and the capacity its
arena holds, live or retained (``mem_arena_held``), as a shaded area of the
same color, against the time since its first timed run, so warm-ups have negative times and every runtime starts its timed
runs at 0. Vertical lines of the same color mark each run: dotted at the start
of a warm-up, dashed at the start of a timed run, and solid, labelled with its
time, at the end of the last run.

.. code-block:: bash

    python -m onnx_light benchmark --test-model qwen2 --num-hidden-layers 4 \
        --model-dtype float16 --device all --register onnx_light_cuda \
        --register onnx_light_cpu --prefill-length 1024 --profile profiles/qwen2

:ref:`l-example-plot-benchmark-profile` renders such a comparative memory
profile on CPU (``--warmup 2 --repeat 2``) from Python, without the command line.

To export a model instead, install PyTorch and yobx and pass a Hugging Face
model ID. The exported model is reused on subsequent runs. Exports use
standard ONNX operators unless a CPU-only run registers ``onnx_light_cpu``:

.. code-block:: bash

    python -m onnx_light benchmark --model-id Qwen/Qwen2.5-0.5B-Instruct \
        --no-pretrained --model-dtype float32 --num-hidden-layers 4 --no-compare

To keep the checkpoint and export it yourself, run the yobx commands
explicitly. Keep the checkpoint under the directory containing the pipeline
so the pipeline can find its weights. ``pipeline-export`` writes one ONNX
file per stage and stores large weights in sidecar files. For this Qwen
pipeline, the single ``prefill`` graph also runs decode:

.. code-block:: bash

    python -m yobx model-id -m Qwen/Qwen2.5-0.5B-Instruct \
        --random-weights --num-hidden-layers 4 -o qwen-checkpoint
    python -m yobx export qwen-checkpoint --format transformers --opset 18 \
        --block-contrib-ops no -o qwen.pipeline
    python -m onnx_light pipeline-export qwen.pipeline -o qwen-onnx --prefix qwen --external-data
    python -m onnx_light benchmark qwen-onnx/qwen.prefill.onnx --mode all --no-compare

For a quick offline benchmark, ``--test-model`` exports a tiny Qwen
architecture used by the yobx block-builder unit tests. Weights are
initialized locally; no Hugging Face download is needed. The defaults are
two decoder layers for Qwen2 and one for Qwen3. Use ``--num-hidden-layers``
to override them. The benchmark report shows the actual layer count.
``--model-opset`` selects the ONNX opset of the export, 18 by default. From
opset 23, the attention is exported as one ``Attention`` node per layer
instead of basic operators. The opset is part of the cache folder name, such
as ``random-4layers-float16-standard-opset24``. ``--model-dtype`` selects
``float32`` (default), ``float16`` or ``bfloat16``. When ONNX Runtime has no
kernel for the model, for example ``bfloat16`` on CPU, its row is reported as
unsupported and the other backends are still measured.

.. code-block:: bash

    python -m onnx_light benchmark --test-model qwen2 --no-compare
    python -m onnx_light benchmark --test-model qwen3 --no-compare
    python -m onnx_light benchmark --test-model qwen2 --num-hidden-layers 4 --no-compare
    python -m onnx_light benchmark --test-model qwen2 --model-opset 24 --no-compare

Run ``python -m onnx_light benchmark --help`` for the full list of options.
