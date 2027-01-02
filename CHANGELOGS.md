# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/).

## [0.3.3] – Unreleased

## [0.3.2]

### New Features

- The `Greater`, `GreaterOrEqual` and `LessOrEqual` kernels accept `double` inputs, and `ArgMax`/`ArgMin` accept double, float16, bfloat16 and all 8- to 64-bit integer types in addition to float ([#6410](https://github.com/xadupre/onnx-light/pull/6410)).
- More kernels accept dtypes that the ONNX spec allows:
  - `Cos`, `Sin` and `Pow` accept double.
  - `HardSigmoid` accepts double, float16 and bfloat16, and its output now has the input dtype.
  - `IsInf`, `Max` and `Min` accept bfloat16.
  - `NonZero` accepts float16 and bfloat16.

  Double is computed in double; float16 and bfloat16 are computed in float ([#6411](https://github.com/xadupre/onnx-light/pull/6411)).
- `python -m onnx_light benchmark` accepts decoders with `cross_key_values.<i>.key|value` inputs, as in Whisper. They are treated as constant per-sequence inputs, and a symbolic encoder length defaults to 1500 frames. This is the first step towards benchmarking Whisper ([#6390](https://github.com/xadupre/onnx-light/pull/6390)).

### Changed

- The C++ libraries are built as shared libraries by default, including pure C++ builds. The new CMake option `ONNX_LIGHT_BUILD_SHARED_LIBS=OFF` builds static libraries. It is off by default only for `ONNX_LIGHT_PROVIDE_ONNX_TARGETS=ON` without Python, and Python builds cannot use it. Installed shared libraries find their dependencies through an `$ORIGIN`/`@loader_path` rpath ([#6404](https://github.com/xadupre/onnx-light/pull/6404)).

### Bug Fixes

- `Max` and `Min` return NaN when either operand is NaN, whatever its position. Previously `Max([nan, 1], [1, nan])` returned `[1, nan]` ([#6409](https://github.com/xadupre/onnx-light/pull/6409)).
- `Pow` no longer narrows double or int64 exponents to float, so an odd exponent such as 16777217 keeps its parity. Variadic `Max`/`Min` fold their inputs through intermediates with the right broadcast shape ([#6411](https://github.com/xadupre/onnx-light/pull/6411)).

### Documentation & CI

- The Doxygen workflow is merged into the weekly documentation workflow, which now fails on Doxygen errors and skips scheduled runs when there is no recent commit ([#6392](https://github.com/xadupre/onnx-light/pull/6392)).
- Fixed documentation build failures: the pixi `docs` environment now installs `sphinx-datatables` and `sphinx-runpython`, duplicate link targets in `quantized_values.rst` are removed, and the build timeout is raised to 60 minutes ([#6394](https://github.com/xadupre/onnx-light/pull/6394), [#6400](https://github.com/xadupre/onnx-light/pull/6400), [#6403](https://github.com/xadupre/onnx-light/pull/6403)).

## [0.3.1]

### New Features

- `make_block_quantizer_model` and `quantize_weight` (`onnx_light.onnx_core.quantization`) build and run reusable ONNX models that quantize weights offline to integer, FP8, FP4, MX and NVFP4 block formats, with an optional `importance` input. The new `ai.rt::BlockQuantizationScales` operator offers six scale searches (`ABSMAX`, `ABSMAX_FULL_RANGE`, `LEAST_SQUARES`, `ALTERNATING`, `GRID`, `EXACT`) and can be replaced by a custom kernel; `ai.rt::PackMatMulNBits` packs integer codes for `com.microsoft::MatMulNBits`. `portable=True` adds standard ONNX function bodies for every method except `EXACT` ([#6388](https://github.com/xadupre/onnx-light/pull/6388)).
- `python -m onnx_light benchmark` accepts decoders with an `image_features` input, such as the Gemma3 text decoder, and runs them in text-only mode with an empty tensor ([#6387](https://github.com/xadupre/onnx-light/pull/6387)).

### Changed

- `SerializeToString` now checks that it wrote exactly the predicted size.
- Shape inference, `GraphBuilder` and graph annotations record initializer `min`/`max` bounds only for tensors of at most 1024 elements, so their cost no longer grows with weight size.
- `SerializeToString` and `ParseFromIstream` ask Linux for transparent huge pages on buffers of 32 MiB or more before filling them, cutting first-touch page faults by 100× (640 MiB model: 0.36 s → 0.13–0.30 s depending on available huge pages) ([#6372](https://github.com/xadupre/onnx-light/issues/6372)).
- Parsing copies weights faster on Linux: tensor buffers of 4 MiB or more are 2 MiB-aligned and use transparent huge pages, and `MmapFileStream` prefaults the mapped source (`MADV_POPULATE_READ`) before copying 1 MiB or more. Parsing a 640 MiB model with `MmapFileStream` in copy mode goes from 0.51 s to 0.23 s, `FileStream` from 0.27 s to 0.19 s and `ParseFromString` from 0.24 s to 0.13 s.

### Bug Fixes

- Peak-memory analysis of `LinearAttention`, packed `Attention` and `RMSNormalization` returns a usable bound inside model-local functions when attributes such as head counts, `update_rule` or `axis` refer to function attributes, instead of an unknown bound or a literal reading of the reference ([#6381](https://github.com/xadupre/onnx-light/pull/6381)).

### Documentation & CI

- Python wheels exclude the C++ implementation files the installed package never reads; headers, native libraries and the sources used by `onnx_light.tools.kernel_inventory` are kept ([#6384](https://github.com/xadupre/onnx-light/pull/6384)).
- Wheels and C++ SDK archives include the license notices of bundled dependencies and ported code ([#6386](https://github.com/xadupre/onnx-light/pull/6386)).
- manylinux wheels are built with `gcc-toolset-15`, avoiding false-positive `-Warray-bounds` errors ([#6369](https://github.com/xadupre/onnx-light/pull/6369)).
- The arena design page is completed and compares the arenas with onnxruntime's `BFCArena` ([#6366](https://github.com/xadupre/onnx-light/pull/6366)).
- Fixed Doxygen and Sphinx warnings in the published documentation ([#6383](https://github.com/xadupre/onnx-light/pull/6383)).

## [0.3.0] – 2026-12-25

### New Features

- `DiagnoseModel` (C++), `onnx_light.diagnose` (Python) and `python -m onnx_light diagnostic` report, without modifying the model, forced view copies, duplicated initializers, nodes, constants, functions, metadata and subgraphs, applicable patterns and near misses, and dead code, as text, JSON (`schema_version` 1), markdown or HTML. Checks that cannot be evaluated (cost-based pattern checks, kernels, unknown shapes) are listed as skipped with the reason ([#6286](https://github.com/xadupre/onnx-light/issues/6286), [#6344](https://github.com/xadupre/onnx-light/pull/6344)).
- `GenerationState::AppendPrompt` (`GenerationState.append_prompt` in Python) starts a new conversation turn: it appends a tokenized prompt suffix, clears the turn-local EOS state and lets the next `Generate` evaluate only the pending token and the suffix, reusing the KV cache and prepared sessions ([#6320](https://github.com/xadupre/onnx-light/issues/6320)).
- `python -m onnx_light benchmark --mode second-prompt` (also part of `--mode all`) measures the latency of a second prompt of `--second-prompt-length` tokens appended after a first generation, reusing its KV cache; only the second turn is timed and reported as new rows with the usual prefill and decode columns.
- `RuntimeSession` applies the planned in-place reuse (`onnx_light.inplace_reuse`) on CPU: an output takes the buffer of an input released right after the node, without a new allocation, when the kernel accepts it through the new `KernelBase::MayRunInPlace` (Neg, Abs, Sqrt, Relu, Sigmoid, Tanh, Exp, Reciprocal, Add, Sub, Mul, Div). The reuse is limited to sequential runs that release intermediates and to equal-size execution-arena buffers. Plugins built against an earlier `KernelBase` must be rebuilt ([#6282](https://github.com/xadupre/onnx-light/issues/6282)).
- Views are runtime values: the new `frame.onnx` domain provides `FrameShape`, `FrameConcat`, `FrameSlice` and `FrameGather`, which return the view dimensions, concatenate views and tensors along columns or rows, and slice or gather rows and logical columns. `TypeProto.view_type` (`ViewTypeProto`) types view values with their number of rows, block schemas and column order, and shape inference propagates it ([#6291](https://github.com/xadupre/onnx-light/issues/6291)).
- `ViewProto` and `ChartProto` store tables and charts in a model as extended initializers, or alone. They are validated by `check_model`, `verify_model`, `verify_view` and `verify_chart`, and `GraphBuilder` keeps them with the initializers they refer to ([#6291](https://github.com/xadupre/onnx-light/issues/6291)).
- `ArenaRetention::kFrozen` (`"frozen"` in Python and `--arena-retention frozen`) makes `ExecutionArena`, `IOArena` and `DeviceArena` keep every buffer and throw instead of allocating or resizing when no retained buffer fits, without calling the backend ([#6281](https://github.com/xadupre/onnx-light/issues/6281)).
- `ExecutionArena`, `IOArena` and `DeviceArena` share the `ArenaRetention` policy: `kUnbounded` (default, like onnxruntime), `kFixed`, `kShrinkAfterRun` (frees every free buffer when a run ends) or `kRunPeak` (keeps what the previous run allocated). `RuntimeSession` brackets each run with the new `RawBufferAllocator::BeginRun`/`EndRun` hooks and `DeviceArena::BeginRun`/`EndRun`; Python exposes `set_retention_policy` on every arena, `RuntimeContext.set_device_arena_retention` and `ReferenceEvaluator(arena_retention=...)`. `python -m onnx_light benchmark` applies `onnx_light_cuda.optimize_model_for_cuda` by default and selects the CPU and CUDA arena strategy with `--arena-retention` (default `unbounded`) or a fixed `--arena-retention-mib` ([#6280](https://github.com/xadupre/onnx-light/pull/6280)).
- Models can declare hard bounds and advisory maxima for symbolic dimensions. The runtime enforces hard bounds and uses advisory maxima to size CPU arena buffers; valid inputs above a hint still run ([#6247](https://github.com/xadupre/onnx-light/pull/6247)).
- `Identity`, `Reshape`, `Flatten`, `Squeeze` and `Unsqueeze` no longer copy data inside a `RuntimeSession` on any device: the execution plan aliases their output to the buffer of their input and releases the shared buffer after its last view; outputs that outlive the scope still own their buffer ([#6275](https://github.com/xadupre/onnx-light/issues/6275), [#6276](https://github.com/xadupre/onnx-light/issues/6276), [#6277](https://github.com/xadupre/onnx-light/issues/6277), [#6278](https://github.com/xadupre/onnx-light/issues/6278)).
- Lifetime, in-place reuse and memory analyses (`ComputeContext`, whole-graph and incremental) are alias-aware: a view output allocates nothing, the value it aliases stays alive until the last read of any of its views, a view is never overwritten in place, and the root of an alias group may be reused by the last node reading the group when it reads no other member. `ExecutionPlan` allows that root reuse and an `ExecutionPlanner` order placing a root reuse before a view read is rejected. `GraphBuilder::MoveShapeAndSizeNodes` also moves later readers of an alias group before the node that could overwrite the root in place ([#6285](https://github.com/xadupre/onnx-light/issues/6285)).
- CPU decode spends less time per node: `ExecutionArena` keeps its LRU and free-bucket bookkeeping without allocating, `RuntimeContext` indexes value slots in fixed chunks instead of a `std::deque`, the `Tensor` and `AllocationHandle` moves are inline, per-node device and allocator checks take a single slot lookup, and `ParallelFor` and `CpuExecutor` cache the process id instead of calling `getpid()` on every dispatch. Tensors stored in a `RuntimeContext` no longer carry a copy of their name: `Tensor::slot` identifies the value and `RuntimeContext::ValueName(slot)` returns its name, while `RunModel` still names the outputs it returns. Input/output slot lookups, arity checks and device validation are inline and no longer reread the `NodeProto` on the success path.
- `GenerationState` built from a `LoadedRuntimePipeline` acquires its CPU executor once instead of on every `Generate` call, which reread the processor topology from `/sys` for each decoded token (CPU pipeline decode on the 4-layer qwen2 benchmark drops from 1.42 ms to 0.50 ms per token).
- `RuntimeSession` seeds its initializer views into a `RuntimeContext` once instead of on every run: `RuntimeContext::ResetInvocation` keeps the views marked with `MarkSeeded`, the owning session skips them on the next run, another session replaces them, a caller-supplied value overrides them for one run, and `RuntimeContext::Clear` drops them. `ReferenceEvaluator.run` resets its context with `ResetInvocation`.
- `python -m onnx_light benchmark --model-opset N` (and `profile_benchmark(model_opset=...)`) selects the ONNX opset of the model exported with `--model-id` or `--test-model`, 18 by default; from opset 23 the attention is exported as `Attention` nodes. The cache folder name now ends with `-opset<N>`, so models cached under the previous names are regenerated.

### Bug Fixes

- A model-local function whose outputs are declared graph outputs (for example persistent outputs) now allocates them directly in the caller's I/O arena, so `ReferenceEvaluator.generate` no longer fails with "backed by an allocator other than the session's I/O allocator" when a function such as `com.microsoft.LinearAttention` produces a persistent output ([#6362](https://github.com/xadupre/onnx-light/issues/6362)).
- `GraphBuilder.constant_fold` no longer folds nodes with an attribute holding a `ref_attr_name` (for example a `Constant` in a local function body referencing a function attribute), nor the nodes depending on them ([#6361](https://github.com/xadupre/onnx-light/issues/6361)).
- `Reshape2Of3Pattern` no longer duplicates a Reshape feeding both inputs of a binary node (`Mul(r, r)`, the RMSNorm square): `Match` lists it once, and the optimizer no longer fails with `GraphBuilder: multiple definitions` on Qwen3 models when the Reshape is also used elsewhere.
- `python -m onnx_light benchmark --mode generate` uses ONNX Runtime GenAI as its baseline on CUDA as well as CPU, instead of a hand-written ONNX Runtime step loop, and gives GenAI the same CUDA prompt as the onnx-light CUDA runners.
- The native ORT FlatBuffers writer no longer interprets operator names: `lib_onnx_proto` drops its operator type-inference table, the generated operator input-schema snapshot and its generator, and the `Constant`-to-initializer conversion. Every value must have a declared type (otherwise serialization fails), `Constant` nodes are written as nodes, and `input_arg_counts` holds one entry per actual input slot, which ONNX Runtime regroups by schema when loading (#6289).
- Python callables retained by native objects (custom kernels, parse/serialize callbacks, shape-inference callbacks) are released by an `atexit` hook, so callbacks whose globals reach their owner no longer trigger `nanobind: leaked ...` diagnostics at interpreter shutdown ([#6308](https://github.com/xadupre/onnx-light/issues/6308)).
- `EXT_THROW`/`EXT_ENFORCE` families and the generated parsers' invalid-field-number error now build the message once and throw through shared out-of-line `[[noreturn]]` helpers, shrinking `lib_onnx_proto` `.text` by about 274 KiB (1.97 MB to 1.69 MB, static archive) without changing exception types or messages (#6289).

- Shape inference preserves declared symbolic ranges on sequence outputs while updating other inferred dimensions, including shared dimensions when `SequenceConstruct` combines tensors of different shapes ([#6264](https://github.com/xadupre/onnx-light/pull/6264), [#6267](https://github.com/xadupre/onnx-light/pull/6267)).
- `Cast` avoids double rounding from 64-bit integers to `FLOAT` and `BFLOAT16` and accepts `UINT64` inputs for `FLOAT`, `FLOAT16`, and `BFLOAT16` ([#6263](https://github.com/xadupre/onnx-light/pull/6263)).
- `Split-18` rejects output counts that would produce a negative final chunk, while still allowing a zero-length final chunk ([#6260](https://github.com/xadupre/onnx-light/pull/6260)).

### Documentation & CI

- Consolidated CI dependency locks in `pixi.lock`. Weekly upstream compatibility checks still use the latest `onnx-weekly` and `onnxruntime` ([#6262](https://github.com/xadupre/onnx-light/pull/6262)).

## [0.2.16] – 2026-12-20

### New Features

- Added `onnx_light.tools.pipeline_export.pipeline_to_onnx_models`, `save_pipeline_as_onnx`, and the `onnx-light pipeline-export` command to export each `PipelineProto` stage as a standard ONNX model that ONNX Runtime can load. Persistent bindings and generation settings are kept as metadata; extensions without an ONNX equivalent are reported. Documented the proto messages upstream ONNX does not define ([#6242](https://github.com/xadupre/onnx-light/pull/6242)).
- Native generation pipelines can run an optional encoder once per request and reuse its outputs during prefill and decode. Pipeline validation checks element types, ranks, and fixed dimensions where encoder outputs feed same-name inputs ([#6227](https://github.com/xadupre/onnx-light/pull/6227), [#6251](https://github.com/xadupre/onnx-light/pull/6251)).
- `ReferenceEvaluator` accepts `rewriting=` to select a named model variant before optimization and exposes the available names through `rewriting_names`. The source model is unchanged ([#6240](https://github.com/xadupre/onnx-light/pull/6240)).
- `GraphGraph.optimize` and `ModelOptimizationOptions` accept `keep_names` to retain named intermediate values through optimization without making them graph outputs ([#6250](https://github.com/xadupre/onnx-light/pull/6250)).
- Added `onnx_light.onnx.helper.append_model_lineage` and `get_model_lineage` for optional model lineage metadata ([#6199](https://github.com/xadupre/onnx-light/pull/6199)).

### Improvements

- The optimizer fuses eligible tiled Qwen2 grouped-query attention into a single ONNX `Attention` node at opset 23 or later, preserving the additive mask, softmax precision, and KV cache layout ([#6237](https://github.com/xadupre/onnx-light/pull/6237)).
- Python wheels include a versioned CycloneDX software bill of materials ([#6234](https://github.com/xadupre/onnx-light/pull/6234)).

### Bug Fixes

- `onnx.load` resolves external weights for all `PipelineProto` stages relative to the pipeline file when external data loading is enabled ([#6246](https://github.com/xadupre/onnx-light/pull/6246)).
- Graph import ignores stale `value_info` annotations for undefined values while keeping annotations for defined and inherited values. The tanh GELU matcher safely skips producers that lack the expected inputs ([#6245](https://github.com/xadupre/onnx-light/pull/6245), [#6225](https://github.com/xadupre/onnx-light/pull/6225)).
- The ONNX text printer emits parseable literals for complex and sub-byte tensors instead of eliding their values ([#6206](https://github.com/xadupre/onnx-light/pull/6206)).

### Documentation & CI

- Reduced C++ rebuild work by trimming transitive header dependencies and splitting large binding and test translation units. Release C++ test optimization is configurable through `ONNX_LIGHT_TEST_OPTIMIZATION`, without changing library optimization ([#6211](https://github.com/xadupre/onnx-light/pull/6211), [#6224](https://github.com/xadupre/onnx-light/pull/6224), [#6229](https://github.com/xadupre/onnx-light/pull/6229), [#6230](https://github.com/xadupre/onnx-light/pull/6230)).
- Reused C++ compilations across Linux wheel builds and expanded structured fuzz coverage for native ONNX kernels ([#6201](https://github.com/xadupre/onnx-light/pull/6201), [#6248](https://github.com/xadupre/onnx-light/pull/6248)).

## [0.2.15] – 2026-12-17

### New Features

- C++ runtime sessions support opt-in custom execution planners and per-session executors for prepared kernels ([#6158](https://github.com/xadupre/onnx-light/pull/6158), [#6169](https://github.com/xadupre/onnx-light/pull/6169)).
- `GraphBuilder` exposes exact local function lookup by domain, name, and overload. Device annotations are stored separately from active execution placement ([#6188](https://github.com/xadupre/onnx-light/pull/6188), [#6168](https://github.com/xadupre/onnx-light/pull/6168)).
- The version converter supports `TopK` downgrades from opset 10 to 9 and `NonMaxSuppression` downgrades from opset 11 to 10 when the inputs are representable in the older schemas ([#6174](https://github.com/xadupre/onnx-light/pull/6174), [#6170](https://github.com/xadupre/onnx-light/pull/6170)).

### Improvements

- Opset 30 admits `FLOAT6E2M3` and `FLOAT6E3M2` in 16 non-compute operator schemas, including sequence and optional types in `If` and `Loop`. The version converter rejects downgrades to opset 29 when one of these operators uses FP6 ([#6162](https://github.com/xadupre/onnx-light/issues/6162)).
- `RuntimeSession` prepares eligible literal `Constant` nodes as initializers. Generation reduces overhead from logits and output arena handling ([#6186](https://github.com/xadupre/onnx-light/pull/6186), [#6172](https://github.com/xadupre/onnx-light/pull/6172)).

### Bug Fixes

- Shape inference leaves the transformed axis unknown for `DFT-20` with a dynamic length, guards `TfIdfVectorizer` output dimensions against overflow, and rejects nondivisible dimensions in legacy `DepthToSpace` and `SpaceToDepth` schemas ([#6173](https://github.com/xadupre/onnx-light/pull/6173), [#6175](https://github.com/xadupre/onnx-light/pull/6175), [#6171](https://github.com/xadupre/onnx-light/pull/6171)).
- Fixed slow repeated parallel saves of models with a separate external data file on Linux ([#6155](https://github.com/xadupre/onnx-light/pull/6155)).

### Documentation & CI

- Updated the README with current Python and C++ build requirements, documented the exported C++ libraries and reduced build option, and fixed the CMake install example ([#6196](https://github.com/xadupre/onnx-light/pull/6196)).
- Reduced unnecessary work in local Python and C++ builds and sped up uncached C++ core builds with precompiled headers ([#6192](https://github.com/xadupre/onnx-light/pull/6192), [#6194](https://github.com/xadupre/onnx-light/pull/6194)).

## [0.2.14] – 2026-12-15

### New Features

- Exposed `GraphBuilder.name`, `inputs`, `outputs`, `nodes`, `initializers` and `local_functions` in Python as views over the builder storage, so callers no longer need `build_graph()` or `to_onnx()` to inspect a builder ([#6114](https://github.com/xadupre/onnx-light/pull/6114)).
- Exposed read-only `GraphBuilder.domain` and `GraphBuilder.overload` in Python so callers can key local functions by `(domain, name, overload)` without exporting the model ([#6129](https://github.com/xadupre/onnx-light/pull/6129)).
- `GraphBuilder.make_local_function(function)` imports a `FunctionProto`, reuses equivalent local definitions, and returns the retained `(domain, name, overload)`. Conflicting definitions get a numeric name suffix ([#6143](https://github.com/xadupre/onnx-light/pull/6143)).
- The version converter downgrades `Resize` from opset 11 to 10 when it uses scales and asymmetric coordinates with linear interpolation or nearest interpolation that rounds down, and `exclude_outside` is disabled ([#6136](https://github.com/xadupre/onnx-light/issues/6136)).
- Added native `GraphBuilder` name reservations, prefix scopes, and unique symbolic dimension name allocation ([#6126](https://github.com/xadupre/onnx-light/pull/6126), [#6128](https://github.com/xadupre/onnx-light/pull/6128)).
- `GraphBuilder` tracks per-value device placement with `has_device`, `get_device`, and `set_device`. Placements can propagate through nodes without changing the graph-wide execution target and are not serialized into ONNX ([#6144](https://github.com/xadupre/onnx-light/pull/6144)).
- Symbolic shape expressions support checked integer powers, and `ShapesContext` distinguishes known tensor rank from element-type-only information ([#6108](https://github.com/xadupre/onnx-light/pull/6108), [#6127](https://github.com/xadupre/onnx-light/pull/6127)).
- Native `RNN`, `GRU`, and `LSTM` honor ONNX activation attributes, and `BatchNormalization` supports the legacy opset-9 five-output training form ([#6106](https://github.com/xadupre/onnx-light/pull/6106), [#6104](https://github.com/xadupre/onnx-light/pull/6104)).

### Improvements

- Synced with ONNX weekly: the schema registry and runtime accept standard opset 30, which adds no operator schemas. Updated `MatMul` and `HammingWindow` schema documentation and backend coverage ([#6084](https://github.com/xadupre/onnx-light/pull/6084)).
- The optimizer normalizes eligible tensor and scalar/list `Constant` nodes into initializers, including in subgraphs, without requiring a rewrite pattern or device-specific kernels. Constant folding runs on the CPU even for GPU-targeted graphs ([#6109](https://github.com/xadupre/onnx-light/pull/6109), [#6110](https://github.com/xadupre/onnx-light/pull/6110), [#6112](https://github.com/xadupre/onnx-light/pull/6112)).
- Native `ReduceSum`, `ReduceL1`, `ReduceProd`, and `CumProd` accumulate FLOAT16 and BFLOAT16 inputs in FLOAT32 before rounding results to the input type ([#6091](https://github.com/xadupre/onnx-light/pull/6091)).
- CPU worker threads that are still spinning no longer park when a narrower parallel region skips them, and the adaptive spin policy now spins for 1 ms instead of a fixed number of pause instructions. Wide regions no longer pay one serialized wakeup per worker; Qwen2 1.5B INT4 decode drops from about 88 to 74 ms/token on 8 threads ([#6145](https://github.com/xadupre/onnx-light/pull/6145)).

### Bug Fixes

- `GraphBuilder` keeps node names unique, preserves model and root graph metadata on round trips, retains custom shape callbacks across rebuilds and re-imports, and re-infers affected consumers when input annotations change ([#6130](https://github.com/xadupre/onnx-light/pull/6130), [#6133](https://github.com/xadupre/onnx-light/pull/6133), [#6132](https://github.com/xadupre/onnx-light/pull/6132), [#6131](https://github.com/xadupre/onnx-light/pull/6131)).
- Shape inference handles `Optional` with an omitted input and preserves decoder sequence lengths for Whisper. Native `Trilu` handles extreme diagonal offsets without signed overflow ([#6140](https://github.com/xadupre/onnx-light/pull/6140), [#6100](https://github.com/xadupre/onnx-light/pull/6100), [#6105](https://github.com/xadupre/onnx-light/pull/6105)).
- ONNX shape inference validates 64-bit axes before narrowing and handles large or indeterminate `Split-18` sizes. The checker validates text encoding and required types, and the text format preserves quoted identifiers, partial types, and delimiters for empty collections ([#6090](https://github.com/xadupre/onnx-light/pull/6090), [#6141](https://github.com/xadupre/onnx-light/pull/6141)).
- The version converter handles default-mode `AveragePool` and `DepthToSpace` downgrades, emits a compatible shape initializer for legacy `Reshape` upgrades, and validates converted models when the input passes full validation ([#6089](https://github.com/xadupre/onnx-light/pull/6089)).

### Documentation & CI

- Fixed the Sphinx release build, added native kernel fuzz coverage, and documented a proposal for proving graph rewrites in Lean 4 ([#6095](https://github.com/xadupre/onnx-light/pull/6095), [#6091](https://github.com/xadupre/onnx-light/pull/6091), [#6134](https://github.com/xadupre/onnx-light/pull/6134)).

## [0.2.13] – 2026-12-07

### New Features

- Added `--tag-nodes` to `partition layer` and `partition mincut` to annotate repeated layers or partition groups without extracting local functions ([#6077](https://github.com/xadupre/onnx-light/pull/6077)).

## [0.2.12] – 2026-12-06

## [0.2.11] – 2026-12-05

### New Features

- Added the non-standard `TIMESTAMP` and `DURATION` tensor types, stored as signed 64-bit nanoseconds, and `ai.time` arithmetic, `Cast`, and reduction operators. Durations can be scaled by INT64, FLOAT, or DOUBLE; duration division also supports dimensionless ratios. These extension types are not portable to standard ONNX implementations without support for them ([#6071](https://github.com/xadupre/onnx-light/pull/6071)).

## [0.2.10] – 2026-12-04

### New Features

- Added the C++ and Python backend API `make_qwen3_like_model` (C++: `MakeQwen3LikeModel`) to generate fused, shape-only ONNX models with configurable layer count, hidden and intermediate sizes, attention heads, head dimension, and vocabulary size. The registered four-layer backend cases retain their defaults ([#6061](https://github.com/xadupre/onnx-light/pull/6061)).
- Added configurable `alpha` and `beta` coefficients to `HammingWindow` in opset 29. Conversion preserves the legacy coefficients when upgrading and rejects downgrades that cannot represent the requested coefficients ([#6055](https://github.com/xadupre/onnx-light/pull/6055)).

### Improvements

- GPU sessions can run device-agnostic view, container, and shape kernels without falling back to CPU kernels. Views such as `Unsqueeze` preserve device storage, while control tensors and `Shape` and `Size` results stay on the CPU ([#6053](https://github.com/xadupre/onnx-light/pull/6053), [#6058](https://github.com/xadupre/onnx-light/pull/6058)).
- Model checking and path-based shape inference stream regular protobuf model files without a full-file copy. Python NumPy conversion propagates an explicit `base_dir` through sequences, maps, and optionals for external tensor data, and `onnx_light.onnx` explicitly exports `load` and `save` ([#6048](https://github.com/xadupre/onnx-light/pull/6048)).

### Bug Fixes

- `extract_model` resolves external weights relative to the input model so the extracted model works in another directory, and rejects output paths that refer to the input file ([#6057](https://github.com/xadupre/onnx-light/pull/6057)).
- The checker validates local-function attribute defaults in their reference scopes, handles sparse index bounds without overflowing on large dense shapes, and rejects negative model IR versions ([#6051](https://github.com/xadupre/onnx-light/pull/6051)).
- Shape inference validates dtype and opset values before narrowing, handles extreme `Slice` steps safely, and preserves partial inference results when input types are unknown ([#6050](https://github.com/xadupre/onnx-light/pull/6050)).
- The version converter supports more opset downgrades, including default `Reshape.allowzero`, and rejects unsupported element types, out-of-range Scatter and Softmax-family axes, and incorrectly typed attributes ([#6049](https://github.com/xadupre/onnx-light/pull/6049)).
- Improved numerical stability of the opset-29 function bodies for `Softplus`, `Elu`, `Selu`, `ReduceLogSumExp`, and `LogCumSumExp`. Fixed `Gemm` opset-6 `beta` handling and output dtype, and added scalar-input coverage for `RandomNormalLike` and `RandomUniformLike` ([#6047](https://github.com/xadupre/onnx-light/pull/6047)).

### Documentation & CI

- Centralized the package and CMake version and removed the disabled mbext and yobx integration workflows and the shape inference coverage failure reporting workflow ([#6041](https://github.com/xadupre/onnx-light/pull/6041)).
- Expanded native fuzz coverage for ONNX utilities and shape inference, including repeated inference and generated nested control-flow graphs ([#6047](https://github.com/xadupre/onnx-light/pull/6047), [#6050](https://github.com/xadupre/onnx-light/pull/6050), [#6057](https://github.com/xadupre/onnx-light/pull/6057)).
- Made the version-header rebuild test portable on macOS ([#6060](https://github.com/xadupre/onnx-light/pull/6060)).

## [0.2.9] – 2026-12-03

### New Features

- Added opset-29 `GeGLU`, `Pack`/`Unpack` (bit and radix/group encodings), `LogCumSumExp`, `reduction="mean"` for `ScatterElements`/`ScatterND`, `CausalConvWithState` dilation, and `LinearAttention` `v_num_heads` with an optional `states` output, across schemas, shape inference, native kernels, function expansion and version conversion. Downgrades that cannot represent the new semantics are rejected ([#6003](https://github.com/xadupre/onnx-light/pull/6003), [#5967](https://github.com/xadupre/onnx-light/pull/5967), [#5958](https://github.com/xadupre/onnx-light/pull/5958), [#5987](https://github.com/xadupre/onnx-light/pull/5987), [#5986](https://github.com/xadupre/onnx-light/pull/5986), [#6018](https://github.com/xadupre/onnx-light/pull/6018)).
- `Unpack` accepts inline `EncodedValueProto` storage for declared UINT8/UINT32 array and bit-packing layouts, with strict validation; affine layouts, shared parameters, structures and codecs are rejected ([#6005](https://github.com/xadupre/onnx-light/pull/6005)).
- Added opt-in graph optimization to `ReferenceEvaluator` (`optimize=True` or `ModelOptimizationOptions`), backed by a native `OptimizeModel`/`optimize_model` that leaves the source model unchanged and shares eligible tensor payloads copy-on-write ([#6020](https://github.com/xadupre/onnx-light/pull/6020)).
- Added a `tag_nodes` mode to `RepeatedLayerPattern` and `PartitionGroupPattern` that records repeated-region family/occurrence memberships in `onnx_light.repeated_layer` and partition groups with transfer estimates in `onnx_light.partition_group` node metadata, instead of extracting local functions. Graph structure and opsets are unchanged; PartitionGroup also tags the Constant/Shape producers extraction would internalize, and retagging clears stale memberships ([#6023](https://github.com/xadupre/onnx-light/pull/6023)).
- Added device-resident runtime tensors: device memory is allocated only through a reusing `DeviceArena` whose backends implement block allocation and, optionally, device-to-device copy; this keeps inputs, intermediates and outputs in GPU memory without implicit host transfers. A standalone C++ example implements a CUDA kernel, and Python exchanges CUDA tensors with PyTorch through DLPack (`Tensor.from_dlpack`, `RuntimeContext(device=..., device_arena=DeviceArena subclass)`) without copying ([#6033](https://github.com/xadupre/onnx-light/pull/6033)).
- Added stable checker error codes (`ValidationError::code()` in C++, `ValidationError.code` in Python) so callers can classify failures without matching messages ([#5992](https://github.com/xadupre/onnx-light/pull/5992)).
- Added `--register MODULE[:FUNCTION]` to `partition`, `optimize`, `fillshape`, `show` and `run` to load kernels, shapes or patterns from another library, such as `onnx-light-cpu`, before processing a model ([#5997](https://github.com/xadupre/onnx-light/pull/5997)).

### Improvements

- `GenerationState.prepare()` initializes native prefill kernels without generating tokens, and successful resets reuse prepared sessions and weights while restarting the original request.
- Python exposes `runtime.LoadedRuntimePipeline`, loading a `PipelineProto` file once and generating through `generate()` or `GenerationState` while reusing its prepared weights.
- `RepeatedLayer` detection is now purely structural and independent of node order, recognizes `Attention` operators in every domain, and exposes a per-pattern `max_growth_attempts` search budget in C++ and Python ([#5997](https://github.com/xadupre/onnx-light/pull/5997)).
- Local-function calls no longer scan and shadow every caller value, so invocation cost no longer grows with unrelated runtime state ([#5976](https://github.com/xadupre/onnx-light/pull/5976)).
- Partition proposals compute boundary costs incrementally, removing repeated boundary scans from the dynamic program ([#5977](https://github.com/xadupre/onnx-light/pull/5977)).
- Optimized native Q4_0 and Q8_0 packed-weight decoding by writing results directly to output storage ([#6001](https://github.com/xadupre/onnx-light/pull/6001)).
- Added BFLOAT16 support to native `Where` and FLOAT16 support to native `AveragePool`, accumulating window sums in double precision to avoid overflow ([#6000](https://github.com/xadupre/onnx-light/pull/6000), [#5990](https://github.com/xadupre/onnx-light/pull/5990)).
- `make_graph` copies initializers tensor by tensor, matching upstream ONNX ([#5995](https://github.com/xadupre/onnx-light/pull/5995)).
- Added opt-in `TransposeMatMulPattern(allow_reshape=True)`, which rewrites a higher-rank `MatMul(x, Transpose(W))` into `Reshape`, `Gemm(transB=1)` and `Reshape`, so tied-embedding heads read the untransposed weight instead of transposing it on every run.

### Bug Fixes

- Fresh native generation requests clear stale invocation tensors so retained initializers remain eligible for constant-weight preparation.
- Native `DequantizeLinear` honors an explicit `block_size` when the final block is shorter, instead of inferring it from the scale shape ([#6022](https://github.com/xadupre/onnx-light/pull/6022)).
- Integer-to-integer `Cast` preserves values above 2^53 by converting through INT64 rather than `double` ([#5999](https://github.com/xadupre/onnx-light/pull/5999)).
- Native `Pow` lets size-1 dimensions broadcast to size 0, so scalar exponents over empty tensors produce empty outputs instead of errors ([#5994](https://github.com/xadupre/onnx-light/pull/5994)).
- `LogSoftmax` and `SoftmaxCrossEntropyLoss` preserve tiny log probabilities and losses instead of rounding them to zero, and FLOAT64 losses no longer downcast ([#5978](https://github.com/xadupre/onnx-light/pull/5978), [#6018](https://github.com/xadupre/onnx-light/pull/6018)).
- Converting `Hardmax` from opset 12 to 13 preserves the legacy flatten-first semantics ([#6004](https://github.com/xadupre/onnx-light/pull/6004)).
- Shape inference for ML and text operators no longer crashes when input types are unknown ([#5991](https://github.com/xadupre/onnx-light/pull/5991)).
- In-memory model checks no longer resolve external-data locations against the working directory, and normalized `#` synthetic references can no longer bypass validation ([#5965](https://github.com/xadupre/onnx-light/pull/5965)).
- `make_tensor` keeps trailing NUL bytes in string tensors and no longer coerces mixed string/bytes inputs ([#5979](https://github.com/xadupre/onnx-light/pull/5979)).
- Native PNG decoding returns three channels for RGB/BGR output from grayscale, palette and alpha sources ([#5966](https://github.com/xadupre/onnx-light/pull/5966)).
- Ported recent ONNX fixes: `RMSNormalization` output type follows the scale, external-data references are validated without opening files, GatherND/ScatterND downgrades with missing inputs are rejected, empty `TypeProto` values are treated as untyped, shape-inference allocations are bounded, and compose collision checks include unused graph inputs ([#6021](https://github.com/xadupre/onnx-light/pull/6021)).
- Fixed builds with GCC 15 by replacing `OptionalString`'s `std::optional` inheritance with composition ([#6007](https://github.com/xadupre/onnx-light/pull/6007)).

### Documentation & CI

- Added finite-range `LpNormalization`, portable `Pack`/`Unpack` empty-row and FLOAT4/FLOAT6 `Cast` conformance coverage from ONNX ([#5996](https://github.com/xadupre/onnx-light/pull/5996), [#6002](https://github.com/xadupre/onnx-light/pull/6002), [#5989](https://github.com/xadupre/onnx-light/pull/5989), [#5980](https://github.com/xadupre/onnx-light/pull/5980)).
- Fixed ONNX and ONNX Runtime comparison suites, skipping the `GroupedMatMul` schema sync only for ONNX < 1.24, and removed per-operator tests already covered by the all-cases backend runners ([#6013](https://github.com/xadupre/onnx-light/pull/6013), [#5988](https://github.com/xadupre/onnx-light/pull/5988), [#6016](https://github.com/xadupre/onnx-light/pull/6016)).
- Split upstream ONNX and ONNX Runtime comparisons out of `ci-1-core` into weekly workflows that open an issue on failure, and raised the Ubuntu core job timeout ([#6014](https://github.com/xadupre/onnx-light/pull/6014), [#6019](https://github.com/xadupre/onnx-light/pull/6019), [#6015](https://github.com/xadupre/onnx-light/pull/6015)).
- Restricted the default `GITHUB_TOKEN` to `contents: read` in every workflow, confined write permissions to dedicated publisher jobs, and removed workflows with unsafe `workflow_run` checkouts ([#6011](https://github.com/xadupre/onnx-light/pull/6011), [#6024](https://github.com/xadupre/onnx-light/pull/6024), [#6010](https://github.com/xadupre/onnx-light/pull/6010)).
- Scheduled Scorecard weekly and grouped Dependabot updates monthly ([#6012](https://github.com/xadupre/onnx-light/pull/6012), [#5974](https://github.com/xadupre/onnx-light/pull/5974)).
- Disabled unused CMake C++ module scanning, which added `-fmodules-ts` to every compilation with GCC 14+ and prevented sccache from caching CI builds ([#6025](https://github.com/xadupre/onnx-light/pull/6025)).

## [0.2.8] – 2026-11-15

### New Features

- Added validated GPTQModel checkpoint import/export for GPTQ v1/v2/planes, AWQ GEMM/GEMV/GEMV-fast/LLM-AWQ, bitsandbytes NF4/FP4/INT8, QQQ tiled weights, native FP8 inverse-scale layouts and VPTQ codebook state, with native reference reconstruction. Support is revision- and layout-specific, accepts already-loaded tensors and explicit metadata, and does not imply whole-model loading, training or accelerated inference ([#5886](https://github.com/xadupre/onnx-light/pull/5886), [#5867](https://github.com/xadupre/onnx-light/pull/5867), [#5892](https://github.com/xadupre/onnx-light/pull/5892), [#5909](https://github.com/xadupre/onnx-light/pull/5909), [#5916](https://github.com/xadupre/onnx-light/pull/5916), [#5944](https://github.com/xadupre/onnx-light/pull/5944)).
- Added pinned GPTQModel EXL3 trellis/codebook weight import/export and C++/Python reference reconstruction, separate from the portable affine `exl3` profile. Preserves native state for integer rates 1–8 and three procedural codebooks, with validated block-128 transforms and explicit FLOAT32/FLOAT16-intermediate arithmetic contracts; no accelerated matmul or training support is claimed ([#5859](https://github.com/xadupre/onnx-light/pull/5859)).
- Added explicit BitBLAS `row-packed-v1` checkpoint import/export and historical Marlin imports through declared GPTQ/AWQ source layouts. Target-specific BitBLAS transforms and Marlin runtime tiles are unsupported; Marlin exports use ordinary GPTQ/AWQ layouts ([#5915](https://github.com/xadupre/onnx-light/pull/5915)).
- Added pinned GPTQModel ParoQuant checkpoint round-trips and reference linear execution, retaining AWQ weights, rotations, channel scales and optional bias. Generic weight dequantization rejects this operator schema because reconstructed weights alone omit the activation transform ([#5945](https://github.com/xadupre/onnx-light/pull/5945)).
- Added ONNX opset-29 `Expm1`, `MeanVarianceNormalization`, INT32 indices for `GatherND` and `ScatterND`, and `DequantizePacked` with native decoding for 27 GGUF profiles. Packed tensor decoding does not add native `.gguf` container loading ([#5940](https://github.com/xadupre/onnx-light/pull/5940), [#5956](https://github.com/xadupre/onnx-light/pull/5956), [#5869](https://github.com/xadupre/onnx-light/pull/5869), [#5941](https://github.com/xadupre/onnx-light/pull/5941)).
- Added top-k and top-p sampling after temperature scaling in native generation, with seed-controlled sampling and forwarded Python evaluator settings ([#5882](https://github.com/xadupre/onnx-light/pull/5882)).
- Added separate prefill/decode models to native `PipelineProto` generation and opt-in `GenerationState` pause/resume with retained caches, pending tokens, EOS state and RNG progress. Resuming continues the original request rather than appending new conversation turns; the native Python binding exposes the retained state ([#5884](https://github.com/xadupre/onnx-light/pull/5884), [#5891](https://github.com/xadupre/onnx-light/pull/5891)).
- Added explicit generation-only `PrepareGenerationModel` preparation that gathers the last hidden position before supported floating-point MatMul LM heads, changing logits from `[B,S,V]` to `[B,1,V]` without copying weights ([#5866](https://github.com/xadupre/onnx-light/pull/5866)).
- Added `partition --max-constant-inputs` overrides for constant-input limits in layer and mincut partitioning ([#5885](https://github.com/xadupre/onnx-light/pull/5885)).

### Improvements

- Added `IfIdenticalBranchesPattern` to inline recursively equivalent If branches while preserving captures, metadata and device constraints ([#5910](https://github.com/xadupre/onnx-light/pull/5910)).
- Optimized newly extracted local functions within the same optimization pass, allowing their operators to fuse without a second optimization invocation ([#5943](https://github.com/xadupre/onnx-light/pull/5943)).
- Localized `RepeatedLayer` capture limits and exposed resource exhaustion rather than silently treating bounded searches as exhaustive ([#5946](https://github.com/xadupre/onnx-light/pull/5946)).

### Bug Fixes

- `RepeatedLayer` keeps constant weight-preparation chains (`Cast`, `CastLike`, `Concat`, `Flatten`, `Identity`, `Reshape`, `Squeeze`, `Transpose`, `Unsqueeze` on initializers or constants) outside layer bodies, like initializers. Models that prepare every layer's weights before the first layer, such as Qwen3 exported by mbext, now extract whole decoder layers instead of small fragments ([#5902](https://github.com/xadupre/onnx-light/pull/5902), fixes #5901).
- `diff_models` and `GraphBuilder::DiffRewritings` now report every incompatible model declaration (IR version, domain, model version, metadata and existing opset versions with source and target values), name each mismatched graph input or output with its source and target tensor types, and name removed or conflicting local functions and changed internal value metadata instead of raising generic errors ([#5883](https://github.com/xadupre/onnx-light/pull/5883)).
- Preserved captured-value ordering and per-reference graph attribute identity during rewriting, semantic comparisons, proto copies and optimizer-plan serialization ([#5865](https://github.com/xadupre/onnx-light/pull/5865)).
- Preserved live output-name reservations when pruning retired subgraphs, preventing name collisions in subsequent mutations ([#5890](https://github.com/xadupre/onnx-light/pull/5890)).
- Preserved and converted model-local functions using their own opset imports during version conversion, including constants introduced by adapters ([#5906](https://github.com/xadupre/onnx-light/pull/5906)).
- Enabled optimization and partitioning with deferred inline weights by loading needed constants on demand while leaving unrelated payloads deferred and preserving replay/export behavior ([#5905](https://github.com/xadupre/onnx-light/pull/5905), [#5911](https://github.com/xadupre/onnx-light/pull/5911)).
- Started repeated-layer detection at the first eligible candidate so preceding nodes with unresolved attributes no longer hide later layers, and reused freshly revalidated extraction proposals when applying graph rewrites ([#5952](https://github.com/xadupre/onnx-light/pull/5952), [#5957](https://github.com/xadupre/onnx-light/pull/5957)).
- Rejected MatMul post-Reshape fusion with output rank below two before accessing matrix dimensions ([#5950](https://github.com/xadupre/onnx-light/pull/5950)).
- Corrected low-precision LogSoftmax and cross-entropy computation and made half-precision InstanceNormalization and LRN overflow-safe ([#5875](https://github.com/xadupre/onnx-light/pull/5875), [#5873](https://github.com/xadupre/onnx-light/pull/5873)).
- Rejected externally stored STRING tensors in the checker ([#5955](https://github.com/xadupre/onnx-light/pull/5955)).
- Restored macOS universal2 builds by avoiding unsupported floating-point `from_chars` in bitsandbytes parsing, fixed ReduceMean `nodiscard` warnings on Windows ARM64, and avoided GCC 14 array-bounds warnings in Whisper case generation ([#5953](https://github.com/xadupre/onnx-light/pull/5953), [#5954](https://github.com/xadupre/onnx-light/pull/5954), [#5896](https://github.com/xadupre/onnx-light/pull/5896)).
- Installed the version-converter forwarding header for standalone SDK consumers ([#5898](https://github.com/xadupre/onnx-light/pull/5898)).

### Performance

- `RepeatedLayer` caches value and node comparisons, encodes region topology and boundaries with integer value identifiers, and no longer repeats its whole-graph search in `Apply`. On Qwen3-0.6B (mbext), extraction drops from about 10.6 s to 0.8 s with the same result ([#5903](https://github.com/xadupre/onnx-light/pull/5903)).

### Documentation & CI

- Added a pinned GPTQModel checkpoint compatibility matrix distinguishing supported layouts, reconstruction contracts and unsupported containers/backends ([#5949](https://github.com/xadupre/onnx-light/pull/5949)).
- Added four-layer Whisper shape-inference cases and external-data sidecar write regressions ([#5888](https://github.com/xadupre/onnx-light/pull/5888), [#5942](https://github.com/xadupre/onnx-light/pull/5942)).
- Displayed the documentation generation date alongside the release version, used relative local documentation/source links, and documented the `merge_models` producer-name default ([#5894](https://github.com/xadupre/onnx-light/pull/5894), [#5877](https://github.com/xadupre/onnx-light/pull/5877), [#5871](https://github.com/xadupre/onnx-light/pull/5871)).
- Shipped `NOTICE` in Python and native packages alongside the new packed-weight decoder ([#5941](https://github.com/xadupre/onnx-light/pull/5941)).
- Updated Ruff from `0.17.3` to `0.17.4`, pyrefly from `1.4.0` to `1.4.1`, and clang-format from `23.1.3` to `23.1.5` ([#5914](https://github.com/xadupre/onnx-light/pull/5914), [#5912](https://github.com/xadupre/onnx-light/pull/5912), [#5913](https://github.com/xadupre/onnx-light/pull/5913)).

## [0.2.7] – 2026-11-09

### New Features

- Added native MXFP4 E2M1 and MXFP8 E4M3FN weight codecs with automatic group-32 E8M0 scales, versioned storage, FLOAT32 reconstruction and lossless packed-weight import/export in C++ and Python. Existing portable MXFP4 and `fp8_e4m3` contracts remain unchanged; these codecs do not add accelerated matrix multiplication ([#5800](https://github.com/xadupre/onnx-light/pull/5800), [#5803](https://github.com/xadupre/onnx-light/pull/5803)).
- Added the explicit `mxfp6_e2m3` profile with compressed-tensors-compatible E2M3 codes, group-32 E8M0 scales and packed-weight import/export, while preserving legacy `mxfp6` and `fp6_llm` E3M2 payloads ([#5805](https://github.com/xadupre/onnx-light/pull/5805)).
- Added validated compressed-tensors checkpoint adapters for signed/asymmetric 1–8-bit `pack-quantized`, MXFP4, MXFP6 E2M3, MXFP8 and NVFP4 weights. Imports and exports preserve codes and parameters without dequantizing/requantizing, using already-loaded arrays and explicit metadata rather than checkpoint discovery or activation execution ([#5815](https://github.com/xadupre/onnx-light/pull/5815)).
- Replaced incompatible generic GGML-named encodings with exact native GGML blocks for `Q4_0`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_NL`, `IQ1_S`, `TQ1_0` and `TQ2_0`. Standard dequantization APIs and GPTQModel weight import/export now preserve native block semantics and bytes. Former generic v1/v2 GGML-named payloads are rejected; floating-point quantization and standalone `.gguf` container loading remain unsupported ([#5825](https://github.com/xadupre/onnx-light/pull/5825)).
- Added Gemm-29 support for vector and higher-rank activations with shared rank-two weights, preserved leading dimensions, native prepacked/preallocated execution and NumPy evaluation. Earlier schemas remain unchanged, and downgrade to opset 28 requires a known rank-two activation ([#5831](https://github.com/xadupre/onnx-light/pull/5831)).
- Added native model-to-model diff through `GraphBuilder::DiffRewritings` and Python `diff_models` / `builder.diff_rewritings`, using existing hash-validated rewriting plans without changing proto serialization. Supports compatible initializer and nested-graph edits while preserving unchanged external references; incompatible interfaces and unsupported function changes fail explicitly. Project-owned removal APIs now use `Remove` names without compatibility aliases ([#5857](https://github.com/xadupre/onnx-light/pull/5857)).
- Added `prefill_only_inputs` to C++ and Python cached generation, replacing explicitly listed embedding-only feature feeds with correctly typed empty tensors during decode instead of reusing prefill image features. Caller feeds, persistent decoder state and default behavior remain unchanged ([#5802](https://github.com/xadupre/onnx-light/pull/5802)).

### Improvements

- Paired peak-memory estimators with kernel factories through `KernelRegistration`, including global/context-local overrides and resolved-session accounting. Refused overrides change neither implementation nor accounting, and an omitted estimator means zero additional memory rather than inherited estimates ([#5806](https://github.com/xadupre/onnx-light/pull/5806)).
- Extended `GeluPattern` to recognize validated exact Erf-based decompositions and emit standard-domain `Gelu(approximate="none")` at opset 20+, preserving the existing tanh rewrite and rejecting numerically unsafe or shared intermediate layouts ([#5809](https://github.com/xadupre/onnx-light/pull/5809)).
- Added `PadPoolPattern` to fuse safe non-negative zero-valued spatial padding into AveragePool and UINT8 MaxPool, preserving divisors, output names and pooling attributes while rejecting unsafe ceil-mode, shared-value and unsupported dtype cases ([#5811](https://github.com/xadupre/onnx-light/pull/5811)).
- Extended MatMul/BatchNormalization fusion through private, statically validated Reshape/Transpose chains that preserve the channel mapping; retained shape operations and output names without adding kernels ([#5854](https://github.com/xadupre/onnx-light/pull/5854)).
- Optimized native Col2Im with clipped strided accumulation while preserving upstream kernel-offset addition order for byte-exact floating-point results, including empty batches/channels and 1D–3D boundary cases ([#5841](https://github.com/xadupre/onnx-light/pull/5841)).
- Ported upstream read-only string-view handling in parsing, printing and type-string utilities, preserving escaped identifiers and literal text while removing ad-hoc string-range handling ([#5843](https://github.com/xadupre/onnx-light/pull/5843)).

### Fixes

- Recorded only actual node deletions in cleanup rewriting provenance, keeping unchanged live nodes out of matches and replacements. Initializer-only cleanup now records zero impacted/replacement nodes while preserving replay, undo, nested scopes and shared tensor storage ([#5814](https://github.com/xadupre/onnx-light/pull/5814), [#5816](https://github.com/xadupre/onnx-light/pull/5816)).
- Simplified inverse Transpose pairs through Identity chains, retaining shared prefixes and continuing past rejected branches so consumer order no longer hides a valid cancellation ([#5818](https://github.com/xadupre/onnx-light/pull/5818)).
- Honored registered-operator precedence when merging colliding local-function declarations during rewriting replay, preserving required overload declarations and genuine function-resolution conflicts ([#5851](https://github.com/xadupre/onnx-light/pull/5851)).
- Excluded discarded function proposals and superseded bodies from replay caller analysis, preventing ignored proposals from forcing local-function resolution or spurious declaration conflicts ([#5853](https://github.com/xadupre/onnx-light/pull/5853)).
- Made integer Range shape inference exact across signed boundaries using overflow-safe unsigned distances and ceiling division; rejected zero steps and lengths exceeding INT64_MAX without changing floating-point inference ([#5835](https://github.com/xadupre/onnx-light/pull/5835)).
- Preserved reduction semantics when downgrading axes inputs by removing unsupported `noop_with_empty_axes` attributes and rejecting identity cases that older opsets cannot represent ([#5833](https://github.com/xadupre/onnx-light/pull/5833)).
- Preserved scalar operands, including trailing empty terms, in Einsum shape inference and explicitly rejected type strings missing a map key/value separator ([#5843](https://github.com/xadupre/onnx-light/pull/5843)).
- Hardened ONNX literal parsing with checked integer conversions, direct FLOAT attribute parsing and length-aware string handling. Numeric overflow and negative unsigned literals now report parser errors; floating-point underflow, signed zero, subnormals and embedded NUL bytes are preserved ([#5845](https://github.com/xadupre/onnx-light/pull/5845)).
- Avoided GCC 13 array-bounds diagnostics when constructing GroupedMatMul backend case names, preserving names and warnings-as-errors in standalone Release builds ([#5824](https://github.com/xadupre/onnx-light/pull/5824)).

### Documentation & CI

- Documented ONNX Runtime DLPack bool/uint8 compatibility and added CPU interoperability regressions for dtype/value preservation, shared storage, byte offsets and capsule ownership without reinterpreting legacy uint8-labelled bool exports ([#5812](https://github.com/xadupre/onnx-light/pull/5812)).
- Kept higher-rank `MatMulAddPattern(allow_reshape=true)` explicitly opt-in after assessing empty-layout and dynamic-opset limitations, adding structural and numerical coverage without enabling the optional path by default ([#5856](https://github.com/xadupre/onnx-light/pull/5856)).
- Ported historical C++ shape-inference coverage for Slice, pooling, Conv, ConvTranspose, Flatten and Gemm across applicable registered schema versions ([#5839](https://github.com/xadupre/onnx-light/pull/5839), [#5847](https://github.com/xadupre/onnx-light/pull/5847)).
- Enabled ASan/UBSan instrumentation for native fuzzed libraries and harnesses, with symbolized diagnostics, bounded crash replay and uploaded reproducer artifacts ([#5849](https://github.com/xadupre/onnx-light/pull/5849)).
- Corrected strict Sphinx source diagnostics for RST tables/headings, test-name literals and duplicate compatibility-shim API indexing without expanding warning exemptions ([#5823](https://github.com/xadupre/onnx-light/pull/5823)).
- Added weekly/manual Pixi lockfile updates for OpenSSL and CMake, opening or updating a PR only when dependencies change ([#5821](https://github.com/xadupre/onnx-light/pull/5821)).
- Made sccache installation optional in cache-enabled core and clang-tidy CI jobs, warning and clearing compiler launchers when setup fails while keeping compilation, tests and analysis mandatory ([#5858](https://github.com/xadupre/onnx-light/pull/5858)).
- Updated mypy from `2.4.0` to `2.4.1` and `prefix-dev/setup-pixi` from `0.11.2` to `0.11.3` ([#5808](https://github.com/xadupre/onnx-light/pull/5808), [#5807](https://github.com/xadupre/onnx-light/pull/5807)).

## [0.2.6] – 2026-11-03

### Improvements

- Extended native CPU additional peak-memory estimates for MatMul, Gather, Slice and RMSNormalization, including half-precision output temporaries. Restored zero for missing estimators while preserving explicit unknown bounds from registered estimators, distinguished missing input descriptors from scalars, and eliminated heap allocations for binary broadcast strides ([#5795](https://github.com/xadupre/onnx-light/pull/5795)).

### Fixes

- Recognized dotted symbolic names in expression variable extraction and renaming, allowing qualified dimensions such as `component.model.past_sequence_len` to be replaced inside arithmetic expressions without changing division or function-call handling ([#5797](https://github.com/xadupre/onnx-light/pull/5797)).

## [0.2.5] – 2026-11-03

### New Features

- Added symbolic `PeakMemoryEstimate` results with mandatory `worst_case` and optional justified `average_case` bounds, propagated through dispatch, memory profiles, metadata and Python bindings. Unknown workspace remains explicitly unresolved rather than zero. Native consumers must rebuild; Python callers now access `estimate.worst_case.value()` and the optional `estimate.average_case.value()`. Legacy integer-returning C++ callbacks remain source-compatible as upper bounds without an assumed average ([#5769](https://github.com/xadupre/onnx-light/pull/5769)).
- Allowed successful kernel preparations to retire exclusively owned initializer sources after all preparations reading them complete, avoiding persistent duplication of packed weights. Enabled this in the owning single-model loader and through explicit C++ consumption options or Python `ReferenceEvaluator(..., consume_initializers=True)`. Borrowed/reusable models and generation pipelines retain their sources; temporary packing peaks may still include both representations ([#5765](https://github.com/xadupre/onnx-light/pull/5765)).

### Improvements

- Replaced Python external-data export's full-model serialize/reparse copy with a structural copy sharing eligible tensor storage. Recognized NumPy and bytes/bytearray buffers retain their owners; unproven borrowed buffers are conservatively snapshotted in the source model, preserving values and metadata but potentially changing source addresses and aliasing even if a later save step fails ([#5764](https://github.com/xadupre/onnx-light/pull/5764)).

### Fixes

- Preserved symbolic max/min grouping in sums, differences and coefficient products, preventing arithmetic round trips from changing expression values and underestimating memory profiles ([#5772](https://github.com/xadupre/onnx-light/pull/5772)).

### Documentation & CI

- Installed and verified Ninja explicitly before Windows x64 and x86 core builds ([#5770](https://github.com/xadupre/onnx-light/pull/5770)).

## [0.2.4.1] – 2026-11-02

### Documentation & CI

- Removed stale native build directories before each Linux release wheel build to prevent disk exhaustion.

## [0.2.4] – 2026-11-02

### New Features

- Replaced `onnx-light layers` with `onnx-light partition layer` and added `partition mincut` for bounded transfer-aware grouping, with boundary-byte, group-size and constant-input limits. Both methods share core proposals and replacement scheduling while preserving large external-weight references ([#5725](https://github.com/xadupre/onnx-light/pull/5725)).
- Added repeatable `optimize --function-pattern TEMPLATE REPLACEMENT` arguments accepting inline ONNX function texts, with builder-local registration and optional `--function-pattern-as-function` replacements alongside default or explicitly selected patterns ([#5755](https://github.com/xadupre/onnx-light/pull/5755)).
- Added `optimize --report PATH` to export UTF-8 optimization statistics, including phase timings, per-pattern matching and nested-subgraph statistics. Report destinations are protected against existing files, links and external-weight collisions, including tensors introduced by custom function patterns ([#5753](https://github.com/xadupre/onnx-light/pull/5753)).

### Improvements

- Accelerated `FdReadStream` payload skipping by seeking over regular-file prefixes instead of reading and discarding them, preserving active limits, EOF handling and byte counts. Pipes and Linux pseudo-files retain buffered reads ([#5758](https://github.com/xadupre/onnx-light/pull/5758)).
- Reused equivalent mincut partition functions through extraction-local fingerprints and exact body, interface and opset comparisons, normalizing each prior definition only once. Different attributes and embedded constants retain distinct functions; external weights remain call arguments ([#5751](https://github.com/xadupre/onnx-light/pull/5751)).
- Simplified ONNX Python helpers with `functools.cache` and consolidated warning capture while preserving existing APIs ([#5744](https://github.com/xadupre/onnx-light/pull/5744)).

### Fixes

- Made optimizer rewriting plans replayable against the original graph in C++ and Python, with structural hashes, explicit simultaneous node moves and reversible default Shape/Size hoisting. Export no longer reorders nodes and canonicalization is opt-in; legacy plans missing either hash are rejected and must be regenerated ([#5757](https://github.com/xadupre/onnx-light/pull/5757)).
- Preserved large inline tensor payloads and Constant attributes in both partition commands, including in-place rewriting, while keeping large external weights unloaded. Previously corrupted partition exports must be regenerated from the original model ([#5749](https://github.com/xadupre/onnx-light/pull/5749)).
- Matched equivalent numeric tensor attributes in `FunctionPattern` across raw and typed storage, preserving exact dtype, shape and payload-bit comparisons without loading external or deferred tensors ([#5750](https://github.com/xadupre/onnx-light/pull/5750)).
- Rejected dynamic or overridable axes/split inputs during opset downgrades instead of freezing runtime values, and removed omitted optional input slots while preserving shared values ([#5746](https://github.com/xadupre/onnx-light/pull/5746)).
- Rejected sparse initializers explicitly during version conversion, including unused initializers and nested graphs, rather than discarding them or producing misleading errors ([#5748](https://github.com/xadupre/onnx-light/pull/5748)).
- Validated segmented tensor bounds against the full shape and sized raw, typed, packed and external payloads by the segment length, with overflow checks and preserved bound presence during serialization ([#5742](https://github.com/xadupre/onnx-light/pull/5742)).
- Fixed the installed SDK's `onnx_lib/common/visitor.h` to include the exported `onnx_proto/onnx.h`, restoring standalone C++ consumer builds ([#5738](https://github.com/xadupre/onnx-light/pull/5738)).

### Documentation & CI

- Added C++ `QLinearMatMul` backend regressions for ties-to-even rounding before adding odd output zero points, covering signed/unsigned outputs and unsigned saturation ([#5740](https://github.com/xadupre/onnx-light/pull/5740)).
- Kept CMake available after debug builds so CTest discovery no longer references a deleted isolated build environment ([#5731](https://github.com/xadupre/onnx-light/pull/5731)).
- Made shared test helpers importable in reduced-wheel CI without shadowing the installed wheel ([#5730](https://github.com/xadupre/onnx-light/pull/5730)).
- Updated cibuildwheel from `4.3.2` to `4.3.5` ([#5727](https://github.com/xadupre/onnx-light/pull/5727)).
- Updated Ruff to `0.17.3` ([#5726](https://github.com/xadupre/onnx-light/pull/5726)).

## [0.2.3] – 2026-10-30

### New Features

- Added `onnx-light optimize` with comma-separated pattern names and registered groups, external-weight reuse, and exclusive output creation that protects input models and existing files ([#5718](https://github.com/xadupre/onnx-light/pull/5718)).
- Added metadata-only `onnx-light layers` extraction with tiny shape-tensor loading, preserved external weights, rewritten model output, and per-layer summaries ([#5715](https://github.com/xadupre/onnx-light/pull/5715)).
- Added owning pipeline loading with bounded preparation shared across prefill and embedding stages, integrated with native generation ([#5706](https://github.com/xadupre/onnx-light/pull/5706)).
- Supported multiple end-of-sequence token IDs in native generation, with per-row stopping and padding until all batch rows finish ([#5699](https://github.com/xadupre/onnx-light/pull/5699)).

### Improvements

- Improved repeated-layer sharing across exporter provenance and recomputed shapes, extracted complete hybrid layer motifs, and preserved custom annotations while keeping data-dependent output symbols independent across calls ([#5715](https://github.com/xadupre/onnx-light/pull/5715)).
- Included external tensor metadata in initializer deduplication hashes to distinguish unloaded weights efficiently ([#5724](https://github.com/xadupre/onnx-light/pull/5724)).

### Fixes

- Inferred omitted external tensor lengths from fixed-width shapes in the owning runtime loader while preserving memory admission bounds, and defaulted omitted external-data offsets to zero during model loading ([#5700](https://github.com/xadupre/onnx-light/pull/5700), [#5721](https://github.com/xadupre/onnx-light/pull/5721)).
- Preserved graph and node metadata during ONNX version conversion ([#5714](https://github.com/xadupre/onnx-light/pull/5714)).
- Accepted zero- or one-element `NonMaxSuppression` optional inputs regardless of rank, treating empty tensors as absent and clamping non-positive output limits before capacity multiplication ([#5713](https://github.com/xadupre/onnx-light/pull/5713)).
- Exposed missing cosine-sum window attributes and defaults in `LightOpSchema` ([#5722](https://github.com/xadupre/onnx-light/pull/5722)).
- Absorbed output Transposes into unbiased Gemm operations ([#5701](https://github.com/xadupre/onnx-light/pull/5701)).
- Avoided nanobind shutdown leaks caused by runtime overload registration for optimization callbacks ([#5716](https://github.com/xadupre/onnx-light/pull/5716)).

### Documentation & CI

- Added external-data fuzzing for overlapping writes and save/load round trips, and ported upstream schema-registry checks ([#5710](https://github.com/xadupre/onnx-light/pull/5710), [#5708](https://github.com/xadupre/onnx-light/pull/5708)).
- Displayed the package version on the documentation homepage ([#5705](https://github.com/xadupre/onnx-light/pull/5705)).

## [0.2.2] – 2026-10-29

### New Features

- Added C++ and Python `FunctionPattern` rewrites defined by template and replacement ONNX functions, with positional interfaces, captured reference attributes, and local producer/consumer matching for connected multi-output templates ([#5676](https://github.com/xadupre/onnx-light/pull/5676)).
- Added opt-in `FunctionPattern` local-function replacements through `as_function`, sharing replacement definitions and forwarding captured attributes while preserving inline replacement by default. Local-call rewrites are restricted to the model graph and its subgraphs, excluding local function bodies and their nested subgraphs ([#5688](https://github.com/xadupre/onnx-light/pull/5688), [#5693](https://github.com/xadupre/onnx-light/pull/5693)).
- Added native generation step callbacks with emitted token IDs, prefill/decode timings, cooperative cancellation, and optional original-dtype last-position logits bounded by a per-call byte budget ([#5695](https://github.com/xadupre/onnx-light/pull/5695)).
- Added builder-local `OperatorRegistry` schema histories and shape-inference callbacks through `GraphBuilder(..., local_registry=...)`. Builders snapshot registrations and propagate them to nested scopes, export, replay, and undo without changing independent builders or global registries ([#5669](https://github.com/xadupre/onnx-light/pull/5669)).
- Added opt-in version-2 FLOAT quantization reconstruction through `plan.reconstruction_dtype`, independently of the final output dtype. Version-1 DOUBLE reconstruction remains the default, preserving existing serialized values and ORT-compatible profiles ([#5674](https://github.com/xadupre/onnx-light/pull/5674)).

### Improvements

- Indexed pattern candidates by operator type for each frozen matching iteration, preserving graph order, priorities, disjoint matches, and sequential/parallel behavior. Added configurable C++ and Python `FunctionPattern` anchors (`anchor=-1` retains the last-node default) and a focused matching-phase benchmark ([#5684](https://github.com/xadupre/onnx-light/pull/5684)).
- Deferred `GraphBuilder` numerical memory and peak-memory profiling until export while keeping shapes, tags, lifetimes, and in-place reuse coherent during construction and mutations ([#5678](https://github.com/xadupre/onnx-light/pull/5678)).
- Made repeated-layer extraction generic across domains and available shape-inference registrations, retaining exact operation order, optional ports, attributes, and explicit state/cache interfaces rather than relying on an operator whitelist ([#5669](https://github.com/xadupre/onnx-light/pull/5669)).
- Reused equivalent extracted Layer functions across renamed scopes and attribute serialization orders while preserving interface types and initializer values. Existing helpers with caller-specific value bounds are not reused ([#5679](https://github.com/xadupre/onnx-light/pull/5679)).
- Accelerated exact large-tensor quantiles and medians with bounded histogram refinement and multiselection, avoiding tensor-sized selection copies where applicable. Added native progress and cooperative cancellation callbacks while preserving interpolation and non-finite handling ([#5664](https://github.com/xadupre/onnx-light/pull/5664)).
- Set the default priorities of `GroupedMatMul`, `GemmSumFusion`, `MatMulAdd`, `MatMulBatchNormalizationFusion`, and `MatMulScaleFusion` to `2`, preserving other defaults and explicit overrides ([#5667](https://github.com/xadupre/onnx-light/pull/5667)).

### Fixes

- Allowed operator/local-function name collisions with registered-operator precedence for shape inference, memory analysis, and execution, including normalized domain aliases and overload handling. Errors from the selected operator propagate without retrying the local body or changing global registries ([#5682](https://github.com/xadupre/onnx-light/pull/5682)).
- Preserved repeated formal outputs in local-function runtime calls and normalized explicit runtime-context opset domains before compatibility checks ([#5690](https://github.com/xadupre/onnx-light/pull/5690), [#5691](https://github.com/xadupre/onnx-light/pull/5691)).
- Corrected `GemmTransposePattern` to absorb one or both rank-two input Transposes into the corresponding Gemm flags for dynamic or constant inputs, preserving scaling, bias, legacy `broadcast`, output names, and shared or exported Transpose producers ([#5681](https://github.com/xadupre/onnx-light/pull/5681)).
- Added FLOAT16, BFLOAT16, and INT8 native Hann/Hamming window outputs using wide-precision calculation before the final cast, avoiding low-precision overflow and NaNs for long windows ([#5661](https://github.com/xadupre/onnx-light/pull/5661)).

### Documentation & CI

- Raised the minimum supported CMake version to `4.0` across builds, packaging, examples, and CI, removing CMake 3 coverage ([#5672](https://github.com/xadupre/onnx-light/pull/5672)).
- Shared the shape-inference test harness across operator, data-propagation, and function-inference suites without changing their comparison policies ([#5663](https://github.com/xadupre/onnx-light/pull/5663)).

## [0.2.1] – 2026-10-27

### New Features

- Added ONNX opset-29 `GroupedMatMul` schemas, shape inference, context-dependent function decomposition, and native execution with optional per-group bias, FLOAT/FLOAT16/BFLOAT16/DOUBLE data, and INT32/INT64 expert indices ([#5613](https://github.com/xadupre/onnx-light/pull/5613)).
- Added the C++ and Python `GroupedMatMulPattern` to fuse batched, unrolled, and fixed-trip `Loop` expert-selection subgraphs, including optional gathered bias, without materializing selected weight tensors ([#5626](https://github.com/xadupre/onnx-light/pull/5626)).
- Added C++ and Python optimization callbacks for progress reporting and per-match rejection, including nested scopes. Rejection occurs before node reservation so other patterns remain eligible ([#5592](https://github.com/xadupre/onnx-light/pull/5592)).
- Exposed `before_bytes`, `during_bytes`, `after_bytes`, and `released_bytes` in C++ and Python node-memory profiles, including scratch allocations and post-release retained memory ([#5645](https://github.com/xadupre/onnx-light/pull/5645)).
- Added C++ and Python tensor statistics for numeric and quantized values, including histograms, quantiles, median, and area-averaged rectangle maps. Output allocations share a configurable `max_output_bytes` budget, defaulting to 64 MiB ([#5508](https://github.com/xadupre/onnx-light/pull/5508), [#5531](https://github.com/xadupre/onnx-light/pull/5531), [#5543](https://github.com/xadupre/onnx-light/pull/5543)).
- Added opt-in repeated-layer extraction, with extracted regions represented as model-local `ai.rt::Layer`, `Layer_1`, and subsequent functions rather than a dedicated Layer operator ([#5516](https://github.com/xadupre/onnx-light/pull/5516), [#5571](https://github.com/xadupre/onnx-light/pull/5571)).
- Added opt-in `load(path, defer_weights=True)` and native `ParseOptions.defer_weights`, with per-name and bulk weight loading/unloading and loaded-state queries. Deferred loading supports validated inline raw and ordinary external weights; unsupported payload types, input modes, and unsafe exports are rejected explicitly ([#5561](https://github.com/xadupre/onnx-light/pull/5561)).
- Supported encrypted models with separately authenticated AES-256-GCM external weight files, automatic shard loading, and ciphertext digests bound to model metadata ([#5534](https://github.com/xadupre/onnx-light/pull/5534)).
- Recognized `.pipe-onnx` and `.pipeline` as binary `PipelineProto` extensions in `onnx.load` and supported pipeline objects in `onnx.save` ([#5566](https://github.com/xadupre/onnx-light/pull/5566)).

### Improvements

- Removed the per-pattern `SupportsLocalFunctions` and `supports_local_functions` hooks. Function calls resolve through model or `GraphBuilder` definitions, without changing the `Match`/`Apply` interfaces ([#5654](https://github.com/xadupre/onnx-light/pull/5654)).
- Applied pattern optimization inside local function bodies, including optimization reports and rewritten definitions captured for replay and undo ([#5573](https://github.com/xadupre/onnx-light/pull/5573)).
- Added opt-in `optimize(parallel=True)` for native pattern matching while preserving deterministic, sequential rewrite application. Python-defined patterns remain sequential ([#5594](https://github.com/xadupre/onnx-light/pull/5594)).
- Exposed named, overlapping fusion groups through `standard_pattern_sets()`, covering standard, ONNX Runtime-shared, onnx-light-only, and opt-in repeated-layer patterns. Python pattern enumeration now excludes opt-in patterns by default; pass `include_opt_in=True` to list them without activating them ([#5569](https://github.com/xadupre/onnx-light/pull/5569), [#5541](https://github.com/xadupre/onnx-light/pull/5541)).
- Removed OpenMP discovery, linkage, and package dependencies; native parallel execution continues to use onnx-light's own `std::thread` workers ([#5549](https://github.com/xadupre/onnx-light/pull/5549)).
- Ported applicable LLVM 23 compatibility changes, including signed-shift replacements in shape arithmetic and clang-tidy compatibility updates, and eliminated macOS release-build warnings ([#5536](https://github.com/xadupre/onnx-light/pull/5536), [#5514](https://github.com/xadupre/onnx-light/pull/5514)).

### Fixes

- Rejected model-local functions that reuse a registered operator's normalized domain and name, regardless of overload, and rejected function overloads on registered operator nodes. Preserved legitimate custom-domain functions and distinguished their domains and overloads during primitive rewrites and deduplication ([#5654](https://github.com/xadupre/onnx-light/pull/5654)).
- Restricted normalization cast elimination to standard `LayerNormalization` and `RMSNormalization` with FP16 I/O, FP32 accumulation, constant unit scale, and absent bias, preserving intermediate rounding, signed zero, saved statistics, and shared promotions ([#5652](https://github.com/xadupre/onnx-light/pull/5652)).
- Made `MeanVarianceNormalization` schema expansion dtype-aware for DOUBLE and FLOAT16/BFLOAT16 inputs using context-dependent function builders, and retained calls whose input types are insufficient for expansion ([#5628](https://github.com/xadupre/onnx-light/pull/5628)).
- Prevented intermediate summation overflow in native `ReduceMean` when a finite mean is representable, while preserving existing finite results and NaN/Inf input behavior ([#5606](https://github.com/xadupre/onnx-light/pull/5606)).
- Checked dimension arithmetic in `Tile`, `Reshape`, `Flatten`, `DepthToSpace`, and attention output/cache shapes before integer overflow ([#5632](https://github.com/xadupre/onnx-light/pull/5632)).
- Checked tensor byte counts, aggregate live allocations, and attention scratch estimates for overflow. `ComputeContext::Compute` now explicitly rejects unsupported or unresolved allocations instead of silently omitting them ([#5647](https://github.com/xadupre/onnx-light/pull/5647)).
- Preserved context-local shape-inference callbacks across resets and repeated inference, and inherited them in local functions without sharing mutable registration maps ([#5648](https://github.com/xadupre/onnx-light/pull/5648)).
- Preserved tensor names containing semicolons and percent signs in execution-plan lifetime metadata, with validated encoding and backward-compatible handling of unmarked metadata ([#5643](https://github.com/xadupre/onnx-light/pull/5643)).
- Released unused ordinary and shape-tagged outputs at their producer, keeping lifetime events, execution-plan deletes, and incremental memory accounting consistent ([#5644](https://github.com/xadupre/onnx-light/pull/5644)).
- Included affine quantization parameters and struct constants in external-data offset planning across nested graphs and functions, preserving serialization order and aligned or chunked exports ([#5646](https://github.com/xadupre/onnx-light/pull/5646)).
- Materialized graph-valued function arguments during undo tag restoration and preserved unknown tensor rank during nested-function memory estimation ([#5588](https://github.com/xadupre/onnx-light/pull/5588), [#5589](https://github.com/xadupre/onnx-light/pull/5589)).
- Rejected negative `Slice` dimensions before clamp-bound arithmetic and rejected unsupported characters or repeated ellipses in `Einsum` input equations ([#5598](https://github.com/xadupre/onnx-light/pull/5598), [#5600](https://github.com/xadupre/onnx-light/pull/5600)).
- Preserved shared scales during `Upsample` opset-9-to-8 conversion and rejected overridable initializer defaults rather than freezing them into attributes ([#5604](https://github.com/xadupre/onnx-light/pull/5604)).
- Fixed standalone `TensorProto.SerializeToFile` dispatch and rejected unsupported output modes and size-limit failures before opening or truncating destination files ([#5584](https://github.com/xadupre/onnx-light/pull/5584)).
- Honored metadata-only loading and payload thresholds for encrypted external tensors without reading or decrypting skipped shards, while retaining metadata, path, range, and resource-limit validation ([#5564](https://github.com/xadupre/onnx-light/pull/5564)).
- Deferred encrypted-model node, graph, and function callbacks until external shards resolve successfully, preserving callback replacements and nested ordering ([#5563](https://github.com/xadupre/onnx-light/pull/5563)).
- Included sparse initializer payloads in extracted-layer memory estimates ([#5542](https://github.com/xadupre/onnx-light/pull/5542)).
- Supported rank-2 real `STFT` signals in shape inference and represented omitted Qwen test weights as synthetic external tensors so strict verification and metadata refresh do not require materializing their payloads ([#5520](https://github.com/xadupre/onnx-light/pull/5520), [#5510](https://github.com/xadupre/onnx-light/pull/5510)).

### Documentation & CI

- Added 91 native backend operator/dtype cases, sub-byte `BitCast` width and bit-preservation regressions, and negative-end `Shape` coverage ([#5609](https://github.com/xadupre/onnx-light/pull/5609), [#5612](https://github.com/xadupre/onnx-light/pull/5612), [#5602](https://github.com/xadupre/onnx-light/pull/5602)).
- Compared sequential and parallel native pattern matching against onnxscript in the fusion benchmark, and preserved synthetic weight references when re-exporting the annotated Qwen3 memory example ([#5623](https://github.com/xadupre/onnx-light/pull/5623), [#5621](https://github.com/xadupre/onnx-light/pull/5621)).
- Kept four ONNX Runtime `ReduceMean` overflow comparisons visible as explicit expected failures rather than broad exclusions ([#5650](https://github.com/xadupre/onnx-light/pull/5650)).
- Removed external ir-py test execution while preserving mbext integration coverage and its dependencies ([#5583](https://github.com/xadupre/onnx-light/pull/5583)).
- Added tensor-statistics gallery examples and expanded the Python tensor-statistics API documentation ([#5530](https://github.com/xadupre/onnx-light/pull/5530), [#5532](https://github.com/xadupre/onnx-light/pull/5532)).
- Moved Sphinx and Doxygen builds to weekly schedules with manual dispatch and automatic failure issues ([#5548](https://github.com/xadupre/onnx-light/pull/5548)).
- Ran native shape inference on every backend case, added native `WhereInPlaceTyped` and sequence-state `Loop` reachability coverage, and corrected optional ONNX Runtime dependency handling and quantization selection in Pixi tests ([#5522](https://github.com/xadupre/onnx-light/pull/5522), [#5577](https://github.com/xadupre/onnx-light/pull/5577), [#5575](https://github.com/xadupre/onnx-light/pull/5575), [#5581](https://github.com/xadupre/onnx-light/pull/5581)).

## [0.2.0] – 2026-10-22

### New Features

- Extracted the native ONNX proto implementation into a standalone C++ project that supports independent static/shared builds, installation, and `find_package(onnx_proto CONFIG REQUIRED)` ([#5348](https://github.com/xadupre/onnx-light/pull/5348)).
- Added `onnx_light.onnx.load_tensor` and `save_tensor` for standalone `TensorProto` files such as ONNX backend `input_0.pb` and `output_0.pb`, with binary streams and explicit or inferred protobuf/textproto formats ([#5368](https://github.com/xadupre/onnx-light/pull/5368)).
- Added explicit and lazy session prepacking that overlaps preparation with model payload loading ([#5404](https://github.com/xadupre/onnx-light/pull/5404)).
- Added serialized graph-rewriting plans with reusable function recipes and named model variants, plus `GraphBuilder.to_onnx` export modes for optimized or replayable bundled models ([#5408](https://github.com/xadupre/onnx-light/pull/5408), [#5412](https://github.com/xadupre/onnx-light/pull/5412), [#5452](https://github.com/xadupre/onnx-light/pull/5452), [#5464](https://github.com/xadupre/onnx-light/pull/5464)).

### Improvements

- Reduced graph-rewriting memory use by explicitly sharing unchanged tensor storage across import/export, canonical snapshots, capture, undo and replay, releasing temporary canonical exports promptly, and avoiding tensor-data-sized hashing and bounds-scan buffers. Ordinary proto copies retain their existing semantics ([#5484](https://github.com/xadupre/onnx-light/pull/5484)).
- Kept `GraphBuilder` dependency order coherent during targeted mutations and rejected masked cycles before refreshing graph metadata ([#5425](https://github.com/xadupre/onnx-light/pull/5425), [#5455](https://github.com/xadupre/onnx-light/pull/5455)).

### Fixes

- Invalidated stale in-memory rewriting undo captures after root or nested builder mutations, including declaration-only changes, while preserving valid captures across moves ([#5501](https://github.com/xadupre/onnx-light/pull/5501)).
- Refreshed newly captured outer inputs and removed stale inherited shape entries during explicit nested rewrites, including parents without a shape function ([#5503](https://github.com/xadupre/onnx-light/pull/5503)).
- Disambiguated duplicate FLOAT16/BFLOAT16 `GreaterOrEqual` and `LessOrEqual` backend-test names with a `_2d` suffix, preserving all datasets and keeping ONNX Runtime CPU exclusions aligned with the renamed cases ([#5502](https://github.com/xadupre/onnx-light/pull/5502)).
- Kept explicitly shared snapshots independent on mutation, preserved NumPy/DLPack export lifetimes, and fixed aliased raw-data assignment and aligned-buffer resize failure safety ([#5484](https://github.com/xadupre/onnx-light/pull/5484)).
- Rejected invalid `GatherND` index dimensions and negative `batch_dims`, including unknown-shape fallbacks, with bounds checks before potentially overflowing additions ([#5488](https://github.com/xadupre/onnx-light/pull/5488)).
- Checked `SplitToSequence` split-size sums for integer overflow during shape inference ([#5490](https://github.com/xadupre/onnx-light/pull/5490)).
- Supported locale-independent, round-trip-exact floating-point printing on older macOS and iOS targets without floating-point `std::to_chars` ([#5492](https://github.com/xadupre/onnx-light/pull/5492)).
- Aligned negative axes in output-dimension expansion with `Unsqueeze` output-rank semantics; `dim_idx=-1` now appends a trailing dimension ([#5494](https://github.com/xadupre/onnx-light/pull/5494)).
- Avoided null-pointer `memcpy` calls when constructing or assigning scalar runtime shapes from empty dimension vectors, fixing UBSan failures in downstream sanitizer builds ([#5498](https://github.com/xadupre/onnx-light/pull/5498)).
- Validated tensor shape and payload consistency, rejected unknown tensor data types on validation fast paths, and prevented overflow in packed-payload size checks ([#5389](https://github.com/xadupre/onnx-light/pull/5389), [#5436](https://github.com/xadupre/onnx-light/pull/5436), [#5438](https://github.com/xadupre/onnx-light/pull/5438)).
- Corrected symbolic shape arithmetic for singleton-value broadcasting ([#5385](https://github.com/xadupre/onnx-light/pull/5385)).
- Rejected forward local-function calls instead of silently resolving them through native operator fallback ([#5426](https://github.com/xadupre/onnx-light/pull/5426)).
- Allowed external tensor data in one existing child directory while rejecting absolute paths, parent traversal, deeper paths, and statically resolved escapes ([#5305](https://github.com/xadupre/onnx-light/pull/5305)).
- Expanded scalar `SplitToSequence` splits into explicit lengths, including a final remainder, when rewriting to `Split`, and ignored `keepdims` when a split input is present ([#5300](https://github.com/xadupre/onnx-light/pull/5300)).
- Preserved symbolic dimensions for open-ended `Slice` inference by treating `INT64_MAX` ends as the input extent rather than a concrete output dimension ([#5301](https://github.com/xadupre/onnx-light/pull/5301)).
- Omitted symbolic value bounds for floating-point tensors containing NaNs, avoiding platform-dependent extrema while retaining infinity and signed-zero behavior in constant-space scans ([#5505](https://github.com/xadupre/onnx-light/issues/5505)).

### Documentation & CI

- Adding `ParseOptions::graph_callback` and `ParseOptions::function_callback` changes the C++ layout of `ParseOptions`. Rebuild downstream C++ libraries and extensions against matching onnx-light headers and binaries; mixing prebuilt consumers of the old structure with this release is unsupported ([#5515](https://github.com/xadupre/onnx-light/pull/5515)).
- Removed the ORT plugin roadmap after moving it to the separate `xadupre/onnx-light-ort` project ([#5499](https://github.com/xadupre/onnx-light/pull/5499)).

## [0.1.32] – 2026-10-15

### New Features

- Added `PipelineProto` support for serializing generation models and options ([#5286](https://github.com/xadupre/onnx-light/pull/5286)).
- Supported multi-graph generation with a shared CPU executor and persistent recurrent state consumed by multiple nodes ([#5270](https://github.com/xadupre/onnx-light/pull/5270), [#5271](https://github.com/xadupre/onnx-light/pull/5271)).
- Supported rank-3 multi-axis M-RoPE position IDs during native generation, including models with a dynamic axis count ([#5289](https://github.com/xadupre/onnx-light/pull/5289)).
- Added native `Cast` runtime support for complex outputs ([#5183](https://github.com/xadupre/onnx-light/pull/5183)).

### Fixes

- Resolved split-generation feeds against each receiving model's quantization parameter catalogue while preserving shared model and tensor storage ([#5287](https://github.com/xadupre/onnx-light/pull/5287)).
- Preserved Phi-3 attention-mask values until their final consumer and rejected premature release annotations ([#5288](https://github.com/xadupre/onnx-light/pull/5288)).
- Rejected private value-name collisions between generation pipeline models ([#5285](https://github.com/xadupre/onnx-light/pull/5285)).
- Corrected symbolic shape inference for fused Qwen3 graphs, optimizer revalidation, and empty control-flow outputs ([#5273](https://github.com/xadupre/onnx-light/pull/5273), [#5284](https://github.com/xadupre/onnx-light/pull/5284)).
- Kept global runtime registries read-only while resolving explicit local registrations before global fallbacks ([#5281](https://github.com/xadupre/onnx-light/pull/5281)).

### Documentation & CI

- Created GitHub issues automatically when the shape-inference coverage workflow finds missing operators ([#5277](https://github.com/xadupre/onnx-light/pull/5277)).

## [0.1.31] – 2026-10-14

### New Features

- Added authenticated AES-256-GCM encrypted model saving and automatic format detection when loading ([#5211](https://github.com/xadupre/onnx-light/pull/5211)).
- Exposed kernel-usage information on Python runtime sessions and `ReferenceEvaluator` ([#5197](https://github.com/xadupre/onnx-light/pull/5197)).

### Improvements

- Parallelized DFT, STFT, global pooling, independent `ReduceSum` and `ReduceMean` output slices, and normalization kernels with tunable thresholds ([#5130](https://github.com/xadupre/onnx-light/pull/5130), [#5139](https://github.com/xadupre/onnx-light/pull/5139), [#5154](https://github.com/xadupre/onnx-light/pull/5154), [#5156](https://github.com/xadupre/onnx-light/pull/5156), [#5158](https://github.com/xadupre/onnx-light/pull/5158), [#5199](https://github.com/xadupre/onnx-light/pull/5199)).
- Made native variance-based normalization deterministic using Welford/Chan accumulation ([#5205](https://github.com/xadupre/onnx-light/pull/5205)).
- Kept `GraphBuilder` metadata consistent after mutations while refreshing only affected values and consumers ([#5162](https://github.com/xadupre/onnx-light/pull/5162), [#5242](https://github.com/xadupre/onnx-light/pull/5242)).
- Made the C++ `ShapesContext` API move-only to prevent accidental full context and expression-cache copies ([#5245](https://github.com/xadupre/onnx-light/pull/5245)).
- Inlined local functions containing control-flow subgraphs without copying unchanged nodes ([#5166](https://github.com/xadupre/onnx-light/pull/5166), [#5196](https://github.com/xadupre/onnx-light/pull/5196)).
- Fused Slice-based half-rotary embeddings and made unused-node cleanup optional during graph optimization ([#5202](https://github.com/xadupre/onnx-light/pull/5202), [#5194](https://github.com/xadupre/onnx-light/pull/5194)).
- Removed locking from kernel prepacking and propagated immutable initializer provenance into nested runtime sessions ([#5219](https://github.com/xadupre/onnx-light/pull/5219), [#5240](https://github.com/xadupre/onnx-light/pull/5240)).

### Fixes

- Selected runtime kernels using model opset imports, including in nested execution ([#5203](https://github.com/xadupre/onnx-light/pull/5203)).
- Preserved anonymous dynamic dimensions and annotated custom-domain outputs during shape inference, and inferred `Squeeze` with explicitly empty axes ([#5179](https://github.com/xadupre/onnx-light/pull/5179), [#5204](https://github.com/xadupre/onnx-light/pull/5204), [#5182](https://github.com/xadupre/onnx-light/pull/5182)).
- Preserved subgraph-local functions during model extraction and rejected captured-only nested graph outputs ([#5238](https://github.com/xadupre/onnx-light/pull/5238), [#5241](https://github.com/xadupre/onnx-light/pull/5241)).
- Preserved classifier label flattening after `ArrayFeatureExtractor` and supported string decision-path outputs in the native evaluator ([#5180](https://github.com/xadupre/onnx-light/pull/5180), [#5181](https://github.com/xadupre/onnx-light/pull/5181)).
- Corrected FLOAT8E8M0 rounding for subnormal and float64 inputs and prevented FLOAT16 `ReduceLogSumExp` overflow ([#5213](https://github.com/xadupre/onnx-light/pull/5213), [#5234](https://github.com/xadupre/onnx-light/pull/5234)).
- Handled incompatible `Resize` configurations when converting from opset 12 to 13 and aligned the zero-input `DynamicQuantizeLinear` function with ONNX ([#5239](https://github.com/xadupre/onnx-light/pull/5239), [#5237](https://github.com/xadupre/onnx-light/pull/5237)).
- Supported string keys in `numpy_helper.from_dict`, converted booleans in repeated integer attributes, and preserved typed-empty optional values as `None` ([#5141](https://github.com/xadupre/onnx-light/pull/5141), [#5224](https://github.com/xadupre/onnx-light/pull/5224), [#5233](https://github.com/xadupre/onnx-light/pull/5233)).
- Deferred stale execution-plan unlocks and fixed Windows serialized-size cache collisions ([#5165](https://github.com/xadupre/onnx-light/pull/5165), [#5195](https://github.com/xadupre/onnx-light/pull/5195)).
- Drained global custom-kernel callbacks registered during shutdown cleanup ([#5185](https://github.com/xadupre/onnx-light/pull/5185)).
- Checked serialization before saving inferred models and normalized empty external-data base directories for contained access ([#5225](https://github.com/xadupre/onnx-light/pull/5225), [#5227](https://github.com/xadupre/onnx-light/pull/5227)).

### Documentation & CI

- Documented Python ABI compatibility, added weekly Dependabot updates, gated free-threaded builds on preflight success, and propagated compiler hardening options ([#5152](https://github.com/xadupre/onnx-light/pull/5152), [#5178](https://github.com/xadupre/onnx-light/pull/5178), [#5215](https://github.com/xadupre/onnx-light/pull/5215), [#5221](https://github.com/xadupre/onnx-light/pull/5221)).

## [0.1.30] – 2026-10-04

### Improvements

- Parallelized numeric `Where` over disjoint output ranges with typed runtime tuning, while preserving serial execution for strings and aliased outputs ([#5127](https://github.com/xadupre/onnx-light/pull/5127)).
- Parallelized native convolution and attention kernels with typed tuning, partitioning independent output elements, planes, batches, or heads ([#5104](https://github.com/xadupre/onnx-light/pull/5104)).
- Parallelized `Softmax` and `LogSoftmax` over independent rows while preserving each row's reduction order ([#5124](https://github.com/xadupre/onnx-light/pull/5124)).
- Supported downgrading `Mul` from opset 14 to 13 for compatible input types ([#5106](https://github.com/xadupre/onnx-light/pull/5106)).

### Fixes

- Supported INT64 inputs and outputs in the native `ReduceSum` kernel, including wrapping integer accumulation ([#5133](https://github.com/xadupre/onnx-light/pull/5133)).
- Accepted contiguous BFLOAT16 KV-cache feedback without a copy during generation ([#5122](https://github.com/xadupre/onnx-light/pull/5122)).
- Derived missing last-use releases and unlocks when execution-plan metadata is only partially annotated ([#5120](https://github.com/xadupre/onnx-light/pull/5120), [#5125](https://github.com/xadupre/onnx-light/pull/5125)).
- Corrected `Resize` coordinates for fractional-scale `align_corners` and singleton `pytorch_half_pixel` outputs ([#5110](https://github.com/xadupre/onnx-light/pull/5110), [#5114](https://github.com/xadupre/onnx-light/pull/5114)).
- Preserved input dtype for FLOAT16, BFLOAT16, and DOUBLE `Det` outputs ([#5112](https://github.com/xadupre/onnx-light/pull/5112)).
- Handled variadic `Mean` inputs whose broadcast shape expands after the first two inputs ([#5116](https://github.com/xadupre/onnx-light/pull/5116)).

### Documentation & CI

- Made the Python stable ABI optional through `ONNX_LIGHT_PYTHON_STABLE_ABI`, retaining it as the default ([#5128](https://github.com/xadupre/onnx-light/pull/5128)).
- Added a gallery benchmark comparing `GraphBuilder` with onnxscript ([#5119](https://github.com/xadupre/onnx-light/pull/5119)).

## [0.1.29] – 2026-10-02

### New Features

- Added `MixedReferenceEvaluator`, which uses NumPy for `Gemm`, `MatMul`, `Conv`, and `Attention` and native kernels for other operators ([#5082](https://github.com/xadupre/onnx-light/pull/5082)).
- Added string-valued `OneHot` outputs ([#5076](https://github.com/xadupre/onnx-light/pull/5076)).

### Improvements

- Parallelized native `MatMul` across output ranges ([#5083](https://github.com/xadupre/onnx-light/pull/5083)).
- Parallelized non-identity `Transpose` over contiguous copy blocks while retaining a single-copy path for identity permutations ([#5093](https://github.com/xadupre/onnx-light/pull/5093)).
- Parallelized supported `Cast` conversions with type-specific runtime tuning, while keeping packed-output writes serial to avoid byte-level races ([#5097](https://github.com/xadupre/onnx-light/pull/5097)).
- Folded initializer-backed `Transpose` and `Unsqueeze`–`Cast` chains during optimization, preserving dtype, shape, output names, folding controls, and externally visible values ([#5094](https://github.com/xadupre/onnx-light/pull/5094), [#5095](https://github.com/xadupre/onnx-light/pull/5095)).

### Fixes

- Bounded symbolic broadcast-expression growth during graph construction ([#5087](https://github.com/xadupre/onnx-light/pull/5087)).
- Preserved symbolic shape values through statically known `Slice` operations ([#5086](https://github.com/xadupre/onnx-light/pull/5086)).
- Fixed native sklearn classifier execution for string `Reshape`, binary `TreeEnsembleClassifier` margins, and `SVMClassifier` probability calibration ([#5088](https://github.com/xadupre/onnx-light/pull/5088)).
- Aligned `ReduceLogSumExp` behavior for non-finite inputs with upstream ONNX ([#5072](https://github.com/xadupre/onnx-light/pull/5072)).

### Documentation & CI

- Added a completion roadmap for native kernel parallelization, documented seeded random generators as intentionally serial, completed the custom/quantized/persistent-value roadmap, and retired the proposed split-wheel refactoring ([#5099](https://github.com/xadupre/onnx-light/pull/5099)).
- Added persistent-feedback decode validation and revision-stamped measurements, plus guidance to reduce wasted CI runs ([#5070](https://github.com/xadupre/onnx-light/pull/5070), [#5078](https://github.com/xadupre/onnx-light/pull/5078)).

## [0.1.28] – 2026-09-30

### New Features

- Added graph-declared persistent input/output bindings with zero-copy feedback state and contiguous KV-buffer reuse for eligible CPU Attention consumers ([#5016](https://github.com/xadupre/onnx-light/pull/5016), [#5023](https://github.com/xadupre/onnx-light/pull/5023)).
- Added autoregressive generation in C++ and Python with greedy or seeded temperature sampling and optional persistent-cache decoding; models without persistent bindings execute the full prefix ([#5062](https://github.com/xadupre/onnx-light/pull/5062)).
- Added portable tensor and encoded-value quantization codecs, native `ai.rt` `Quantize`/`Dequantize` graph kernels, and shared model-level quantization parameters ([#5025](https://github.com/xadupre/onnx-light/pull/5025), [#5027](https://github.com/xadupre/onnx-light/pull/5027), [#5031](https://github.com/xadupre/onnx-light/pull/5031)).
- Added zero-copy `TensorProto` DLPack import/export and opt-in borrowed NumPy initializers with retained owners ([#5015](https://github.com/xadupre/onnx-light/pull/5015), [#5021](https://github.com/xadupre/onnx-light/pull/5021), [#5022](https://github.com/xadupre/onnx-light/pull/5022)).
- Integrated structured values with `GraphBuilder`, inference, and export ([#5007](https://github.com/xadupre/onnx-light/pull/5007)).
- Added opt-in paged KV attention with independent per-page K/V formats, `PagedCacheProto` serialization, graph cache initializers, and persistent state integration ([#5024](https://github.com/xadupre/onnx-light/pull/5024)).
- Added `ai.rt::QuantizePagedCache` to quantize selected pages into affine
  INT2/UINT2, INT4/UINT4, or INT8/UINT8 storage and dequantize them into
  FLOAT/FLOAT16/BFLOAT16. Conversions preserve valid lengths and page capacities,
  retain unselected payloads, and validate the complete cache before publication.
- Added native ORT FlatBuffers serialization and parsing through the C++ and Python memory, stream, and file APIs, without a FlatBuffers library or ONNX Runtime conversion dependency ([#4990](https://github.com/xadupre/onnx-light/pull/4990)). The writer emits ORT version 4 for full ONNX Runtime builds; the reader accepts supported version 4, 5, and 6 models and reconstructs executable ONNX models.
- Added ORT support for inline tensor payloads, nested control-flow graphs, serialization
  and parsing callbacks, payload alignment, and checked decoding limits. Formal node
  input counts are resolved from versioned schemas, including variadic and optional
  inputs. ORT decoding is sequential and copies tensor data into owned storage.
  Unsupported constructs and external tensor offsets are rejected explicitly; the
  writer does not support minimal ONNX Runtime builds or low-bit tensor types.

### Improvements

- Prepacked immutable `Gemm` weights per runtime session and added ownership-transferring initializer insertion to `GraphBuilder` ([#5009](https://github.com/xadupre/onnx-light/pull/5009), [#5012](https://github.com/xadupre/onnx-light/pull/5012)).
- Made graph-pattern selection device-aware and compared proto fields directly rather than comparing serialized representations ([#5026](https://github.com/xadupre/onnx-light/pull/5026), [#5033](https://github.com/xadupre/onnx-light/pull/5033)).

### Fixes

- Fixed `Identity` and `ShapeBasedIdentity` optimization of constants and dynamic `Slice` bounds, and honored optional output arity in `GraphBuilder` ([#5003](https://github.com/xadupre/onnx-light/pull/5003), [#5004](https://github.com/xadupre/onnx-light/pull/5004), [#5005](https://github.com/xadupre/onnx-light/pull/5005)).
- Preserved external tensor data on NumPy conversion and wrote external payloads in per-file offset order ([#5035](https://github.com/xadupre/onnx-light/pull/5035), [#5045](https://github.com/xadupre/onnx-light/pull/5045)).
- Enforced declared IR-version tensor types and corrected `GridSample` mode defaults and opset-10-to-11 `Resize` conversion ([#5051](https://github.com/xadupre/onnx-light/pull/5051), [#5039](https://github.com/xadupre/onnx-light/pull/5039), [#5055](https://github.com/xadupre/onnx-light/pull/5055)).
- Fixed repeated-message `add(**kwargs)` to populate repeated fields using the same logic as proto constructors, including repeated string values ([#4989](https://github.com/xadupre/onnx-light/pull/4989)).
- Fixed attribute checking to recognize scalar and repeated `GraphProto` values ([#4988](https://github.com/xadupre/onnx-light/pull/4988)).
- Propagated upstream shape-inference fixes for `Split`, `SplitToSequence`, `LayerNormalization`, and `GatherND`, covering invalid attributes, axis bounds, omitted optional inputs, and omitted trailing outputs ([#4986](https://github.com/xadupre/onnx-light/pull/4986)).

### Documentation & CI

- Added an executable Python gallery example for selected-page INT4/UINT4
  quantization, FLOAT16/BFLOAT16 restoration, and mixed-format cache serialization
  in `docs/examples/runtime/plot_quantize_paged_cache.py`.
- Replaced permanently skipped `TensorProto.SerializeToFile` tests with round-trip coverage for the supported `SerializeToFileDescriptor` and `SerializeToOstream` APIs ([#4987](https://github.com/xadupre/onnx-light/pull/4987)).
- Added native ORT read/write documentation, an interoperability example, malformed-input
  regressions, and synchronization checks for the compact operator-input schema snapshot.
- Updated proto-library binary-size budgets to account for the native ORT codec while
  retaining installed-size, code-size, dynamic-symbol, and shared-dependency checks.

## [0.1.27] – 2026-09-16

### New Features

- Added the `StructTypeProto` / `EncodedValueProto` custom value representation
  (`TypeProto.struct_type`, `GraphProto.encoded_initializer` and `ModelProto.struct_types`
  on the reserved field number 1000), with serialization for typed and constant fields,
  arrays, bit-packed records and shared type references.
- Added built-in affine INT8/UINT8 and INT4/UINT4 encoded layouts, with per-value
  quantization parameters and inline or external payload metadata. Catalogue resolution,
  checked layout arithmetic and payload-derived record counts are validated through
  `onnx_light/onnx_proto/onnx_verify.h` and integrated into `VerifyModel`/`VerifyGraph`.
- Added ONNX `FLOAT6E2M3` and `FLOAT6E3M2` support across schemas, serialization,
  validation, runtime tensors, `Cast`, `QuantizeLinear`, and `DequantizeLinear`.
- Added portable optimizer patterns for linear algebra, convolution, normalization,
  collection, padding, activation, STFT, gather propagation, shape simplification, and
  linear attention, together with peak-memory estimation for the latter.
- Added context-local kernel factory registration through `RuntimeContext::RegisterKernelFn`,
  with local factories overriding global registrations and inheriting into child contexts.
- Added kernel-usage recording to `RuntimeContext`, shared across subgraph and function
  contexts, to track backend kernel selections independently of custom registrations.
- Added opt-in bounded nested parallelism in `CpuExecutor`, allowing nested regions to
  borrow idle workers from the same pool without oversubscribing its participant limit.

### Improvements

- Unified fixed-width element-size metadata across structured-value validation and
  `BitCast` schemas, shape inference and runtime kernels.
- Synchronized the opset 28 schemas with ONNX weekly 1.24, including BF16 constraints
  and `SpaceToDepth`/`DepthToSpace` function bodies.
- Aligned default CPU affinity with ONNX Runtime.
- Extended `QuantizeLinear` and `DequantizeLinear` with `FLOAT16` rounding, per-axis, and
  blocked-quantization support.
- Closed native `GraphBuilder` compatibility gaps for local functions, shape and lifetime
  analyses, optimization replay, and native data-type handling.
- Made `setup.py build_ext --inplace` reject editable installs that redirect imports to
  another source tree while continuing to allow editable installs of the current tree.
- Required nanobind 3.0.1 or newer.
- Improved `STFT` shape inference for dynamic inputs, added validation for optional inputs,
  and aligned the runtime default for omitted frame lengths with the schema.
- Aligned reduction shape inference with the opset transitions for input-based axes and
  empty-axis semantics.
- Used the public `TestCase.unload()` API directly when processing backend test cases.
- Added negative-padding support to the `Pad` kernel.
- Added signed-integer support for `BitShift` in opset 28.
- Extended the `Optional` operators to all IR version 14 types and propagated ONNX opset 29
  metadata.
- Unified default CPU thread-count resolution across `ParallelFor`, runtime parameters,
  and kernel tuning, preferring process-visible physical cores and respecting CPU affinity.
- Reduced warm thread-pool dispatch contention by publishing work without requiring
  spinning workers to acquire the state mutex.
- Unified global and context-local kernel lifetimes: each resolved node retains its
  session-owned kernel across runs and input-shape changes. Replacing or removing a
  registration affects only future resolutions.
- Separated the `parallel.minimum_elements` serial/parallel crossover threshold from
  block grain size, which is derived from the admitted participant count.

### Fixes

- Fixed protobuf oneof resets with the legacy MSVC preprocessor, ensuring every backing
  field is cleared when switching or resetting alternatives.
- Honored globally registered shape callbacks in custom domains during native shape inference
  and `GraphBuilder` construction.
- Corrected variadic output bounds for `If`, `Loop`, `Scan`, and `SequenceMap` so native
  `GraphBuilder` accepts multi-output control flow, including `Scan` inside local functions.
- Added BF16 `Einsum` and `Unique`, floating-point floor remainder for `Mod`, and CRD
  mode for `SpaceToDepth`; corrected dilated `AveragePool` padding counts and
  explicit `MaxUnpool` output shapes.
- Aligned the ONNX schema determinism API and corrected schema synchronization tests
  to compare upstream metadata and resolve attributes declared by schema helpers.
- Prevented crashes and invalid memory access on malformed models during function inlining,
  version conversion, and node-level shape inference.
- Preserved the input type when propagating `Attention` masks for low-precision inputs.
- Avoided redefining toolchain-provided `_FORTIFY_SOURCE` settings in release wheel builds.
- Fixed subprocess cleanup in the ONNX cold-start gallery example.
- Prevented `Einsum` shape inference crashes for inputs with mismatched ellipsis ranks.
- Added input validation to `GroupNormalization` shape inference.
- Restricted opset 28 `ReduceLogSum` to floating-point types and added version conversion
  support.
- Propagated upstream ONNX fixes for initializer handling, `Resize`, and tensor diagnostics.
- Fixed signed `INT64` raw-data decoding.
- Made the global thread pool fork-safe by replacing inherited state on first use in the
  child without joining vanished workers. Pool references obtained before `fork()` must
  be reacquired in the child.
- Persisted the calibration execution descriptor, including the effective thread count,
  in the kernel-tuning cache.
- Excluded calibration groups whose reference and candidate use the same execution path,
  including single-task `Gemm` cases, and selected crossover thresholds from measured
  stable wins rather than extrapolating below measured sizes.
- Corrected parallel-region profiling to count threads that actually execute work rather
  than reporting the planned participant count.
- Validated `AffineGrid` runtime dimensions and checked allocation sizes before constructing
  output tensors.
- Rejected invalid `TreeEnsemble` topology before execution, with validation also integrated
  into shape inference, model verification, and native `GraphBuilder`.

### Documentation & CI

- Increased core CI timeouts to 90 minutes on Windows x64 and 60 minutes on macOS,
  leaving room for tests after cold builds.
- Reduced the release wheel matrix while retaining CPython 3.12–3.14 coverage.
- Refreshed the project goals, fuzzing, pattern optimization, and no-copy ownership
  documentation.
- Consolidated the custom, quantized, prepared, and persistent-value roadmaps, separated
  prepacking concerns, and reordered next-step discussions ahead of completed work.
- Centralized static ONNX operator schema documentation and documented the pattern-porting
  workflow.
- Improved generated pattern diagrams and catalog links, restored ONNX introduction
  navigation, added gallery thumbnails, and graphed ONNX cold-start timings.
- Corrected `Pad` reflect-mode examples and expanded the `STFT` operator documentation.
- Added C++ backend coverage for 3D `GlobalMaxPool` and stabilized the backend benchmark
  timing test on loaded CI runners.
- Added high-arity C++ backend cases for five-input `Max`, `Min`, `Mean`, `Sum`, and
  `Concat`, three-input `Einsum`, and five-output `Split`, with end-to-end model coverage
  for `Einsum` and `Split`.
- Regenerated the published x86-64 calibration profile and added regression checks for
  compatibility with the current tuning schemas.
- Added `TreeEnsemble` `SOFTMAX_ZERO` backend regression coverage.
- Documented custom-kernel registration and lifetime guarantees, bounded nested
  parallelism, and measured calibration crossover bounds.

## [0.1.21] – 2026-08-30

### New Features

- Added a prepared-execution pipeline with resolved fixtures, persistent prepared-object
  storage and arenas, constant-B GEMM packing, budgeted scheduling, asynchronous
  `PrepareAsync`/`RunAsync` handles, and readiness-aware execution.
- Added bounded prepared-object residency and packed-cache reload, including loading
  compatible prepared tensors before portable weights and overlapping preparation with
  first-token execution.
- Added fixed-placement CUDA GEMM preparation variants.
- Added bounded `ParallelFor` profiling with run identity, CPU utilization, immutable C++
  and Python reports, optional Linux hardware counters, and calibration diagnostics.
- Added compact `GraphBuilder` authoring APIs.
- Added an adaptive external-data I/O policy and an ORT-independent `MappedPayload`
  ownership contract for fast model loading.

### Improvements

- Made every collected C++ backend test case lazily materialized and unloadable,
  including manually assembled control-flow, sequence, and shape-analysis cases;
  Python collection and exhaustive processing APIs now unload native-backed
  payloads by default.
- Removed compatibility-parser input staging and the external-data pre-scan, resolving
  descriptors in a single pass while freezing live payload manifests before materialization.
- Cached runtime initializer tensors per session and reused compatible CPU executor pools.
- Expanded kernel-tuning schema coverage, added bounded GEMM calibration, and published a
  verified x86-64 machine profile while retaining conservative portable defaults.
- Added `Attention` opset 25 local windows and a lightweight `Pow` 15 schema from upstream
  ONNX changes.
- Replaced exception-driven C++ control flow with explicit precondition checks.

### Fixes

- Based cost-aware CPU loop planning on recurring warm-pool dispatch and
  participant coordination instead of one-time executor startup.
- Prevented a lost thread-pool completion notification from blocking parallel regions,
  especially during repeated small GEMM executions on Windows.
- Fixed the Linux release build when the CPU helper is conditionally unused.
- Matched persisted tuning profiles to the default session thread count on SMT systems.
- Propagated upstream ONNX fixes for version-converter initializer lifetime, protobuf file
  loading, graph-use queries, unknown-rank metadata, and the Windows `OPTIONAL` macro clash.
- Rejected zero scalar `SplitToSequence` splits and fixed ONNX printer handling of
  fixed-width raw tensor data.

### Documentation & CI

- Added runnable guides and galleries for `GraphBuilder`, pattern optimization, runtime
  execution, kernel tuning, compute analyses, and ONNX Runtime benchmark comparisons.
- Documented CPU thread-pool dispatch, split the fast-loading work into ordered roadmaps,
  and clarified the next-step objectives and dependencies.
- Reorganized the generated API catalogues under a `ByOp` page, including pattern rewrites
  and registered peak-memory functions.
- Isolated and bounded benchmark gallery measurements.
- Fixed macOS GoogleTest discovery by deferring it to `PRE_TEST` mode.

## [0.1.20] – 2026-08-20

### Improvements

- Treated C++ compiler warnings as errors on GCC/Clang too (`-Werror`), controlled by the
  new `ONNX_LIGHT_WERROR` CMake option which also gates the existing MSVC `/WX`.
- Made the requested degree of parallelism effective: a runtime session now leases a shared
  CPU executor matching its execution policy and every parallel region its kernels launch
  runs on exactly those participants instead of a process-wide thread pool.
- Exposed typed CPU execution requests, immutable resolutions, executor sharing identities,
  and optional dispatch counters through the Python runtime and `ReferenceEvaluator`.
- Made calibration use an explicitly selected CPU executor and reject execution descriptors
  that disagree with the active participants.
- Tagged node runtime events with the exact shared CPU executor instance and its effective
  participants, and fixed future prepared execution to the same executor ownership contract.
- Accepted runtime `Tensor` objects, and sequences mixing them with NumPy arrays, as
  `ReferenceEvaluator` inputs, borrowing their buffers zero-copy while keeping their owners
  alive.
- Ported the MatMul and normalization optimization patterns to C++: `MatMulAdd`,
  `GemmTranspose`, `TransposeMatMul`, the MatMul reshape patterns, `LayerNormalization`,
  `RMSNormalization`, `BatchNormalization`, `Gelu`, `LeakyRelu` and their variants.
- Ported the rotary embedding and attention optimization patterns to C++:
  `RotaryEmbedding`, `RotaryConcatPart`, the causal mask and cos/sin cache function
  patterns, `FunctionAttention` and the grouped-query attention patterns.
- Added `onnx_light.tools.translate`, which converts an ONNX model or graph into Python
  code rebuilding it, either with the *onnx-compact* `onnx.helper` API or with
  `GraphBuilder`.

### Fixes

- Removed the remaining unused lambda captures reported by Clang in the Python bindings and
  in the backend test cases.

### Documentation & CI

- Standardized the python imports of the helper modules: `import onnx.helper as oh` and
  `import onnx.numpy_helper as onh` (and their `onnx_light.onnx` counterparts) replace
  the `from onnx import helper, numpy_helper` form in the code base and the documentation.
- Made `setup.py` honor `CMAKE_BUILD_PARALLEL_LEVEL` explicitly by forwarding it as
  `cmake --build --parallel N`, falling back to the number of available CPUs.
- Ported the upstream Python pattern tests, so the C++ patterns are checked against the
  same expectations as the original implementation.
- Refreshed the quick tour, getting started, main page and README documentation to reflect
  the implemented features.
- Documented the plans for session-owned CPU execution pools and for faster model loading,
  and closed the execution pool roadmap once every step was implemented.
- Fixed a doxygen warning caused by the unexpanded `FIELD_BYTES` macro.

## [0.1.19] – 2026-08-18

### Improvements

- Kept `ReferenceEvaluator` NumPy inputs zero-copy across repeated runs, including
  non-contiguous inputs, while preserving their lifetime and allocator accounting.
- Improved element-wise steady-state performance with a persistent low-latency thread pool,
  physical-core-aware defaults, and calibration that matches the runtime thread count.
- Optimized the `Abs` kernel for floating-point types with sign-bit masking and a lower,
  tunable parallel-execution threshold.

### Documentation & CI

- Updated the `Abs` benchmark to compare steady-state execution fairly across supported
  element types and omit incomparable `bfloat16` speed-ups.

## [0.1.18] – 2026-08-18

### Improvements

- Kept backend benchmark models compatible with ONNX IR version 13.
- Generated `BFLOAT16` backend benchmark cases by default.
- Declared `ml_dtypes>=0.5.0` as a package dependency.

### Fixes

- Fixed release builds against older NumPy versions that do not expose `PyDataType_KIND`.

### Documentation & CI

- Added a design page for buffer-reuse arenas and marked the I/O arena plan complete.
- Reorganized the design documentation and runtime examples.

## [0.1.17] – 2026-08-17

### New Features

- Added a pattern-based `GraphBuilder` optimizer: a `GraphGraph` read-only index, a `PatternOptimization` engine that matches and rewrites subgraphs (recursively, including nested subgraphs), a pattern registry and dispatch table, a dedicated patterns library, and canonicalization patterns for redundant `Cast`, binary `Cast`, and `Cast`-op-`Cast`.
- Added a kernel auto-tuning framework: a `KernelTuning` registry and persistent tuning cache with atomic updates, shared unary/binary calibration, portable GEMM tuning, and per-session integration through the runtime session and kernel context, tuning logical and math kernels.
- Added constant folding to `GraphBuilder`, backed by the read-only `GraphGraph` index and build-time constant-information analysis.
- Added a `RunModel` C++ helper for whole-model execution with `Tensor` I/O and exposed it in Python.
- Exposed a public tensor comparison helper with `atol`/`rtol`.
- Added persistent execution and I/O buffer-reuse arenas with independent retention controls,
  output leases that safely outlive a runtime context, and Python runtime integration.

### Improvements

- Routed every built-in kernel output by output slot directly to its final arena and every
  workspace to the execution arena, eliminating the final execution-to-I/O copy on the normal
  runtime path, including for mixed-output nodes.
- Improved runtime performance and expanded the Python NumPy kernel bindings.
- Added a CPU descriptor exposing processor topology for processor-aware kernel thresholds.
- Made the opaque type unconditional (propagated from onnx/onnx#8269).
- Corrected optional input/output presence in `InferenceContextImpl` (propagated from onnx/onnx#8271).
- Made `ScopedResource` use a `Traits` type to avoid a pointer non-type template parameter (propagated from onnx/onnx#8279).

### Fixes

- Fixed a local build failure in `setup.py`.
- Fixed a `cpp-tests` install failure by disabling GMock in the fetched googletest.

### Documentation & CI

- Added next-steps design pages for profiling and async execution, parallel model initialization with prepacking, prepared execution, a buffer-reuse arena allocator, processor-aware kernel thresholds, and wheel packaging.
- Documented the kernel tuning workflow and graph pattern integration.
- Added a benchmark for cold kernel tuning resolution and characterized allocator-backed output lifetime.
- Updated the formatting and typing tools.
- Switched C++ backend tests to `RandnTensor` instead of `Tensor::FromX` + `Randn`.
- Improved schema-comparison coverage.
- Removed the numpy `run_model` benchmark from the `plot_abs_benchmark` example and asserted onnx-light is slower than ONNX Runtime at the smallest size.

## [0.1.16] – 2026-08-10

### Improvements

- Stopped zero-initialising result buffers on allocation, zeroing explicitly only where kernels rely on it.
- Reduced the binary size of `lib_onnx_proto` further across several passes.
- Exported `ParseLimitExceeded` in the proto public API.
- Fixed `get_cpp_build_info` for editable installs and static builds.

### Documentation & CI

- Added a next-steps design page for a C++ pattern-based `GraphBuilder` optimizer.
- Added last-updated dates to the gallery examples and split `plot_onnx_time` into three separate figures.
- Added backend run-model tests for previously untested logical kernels.
- Improved test coverage for `run_nodes.cc`, `simple_tensor.cc`, `node_helpers`, and `onnx_light_helpers.cc`.
- Added a test verifying the serialized `raw_data` size matches the buffer size for `QuantizedTensorProto`.
- Enabled build caching in CI.

## [0.1.15] – 2026-08-08

### New Features

- Added support for registering custom kernels globally or per session.
- Gave every kernel a unique device- and library-qualified name, exposed through the session and Python.

### Improvements

- Made dispatch-table overrides order-independent.
- Spawned the load/save thread-pool workers lazily to fix slow small-model initialization.
- Reduced the stripped `lib_onnx_proto` size by hiding internal symbols and explicitly exporting
  its public cross-library ABI.

### Documentation & CI

- Annotated `onnx.h` with the canonical ONNX proto definitions.
- Added a gallery example benchmarking model initialization (ONNX Runtime vs onnx-light).
- Added a `register_custom_kernel` example in both C++ and Python.
- Added quantization and next-steps documentation.

## [0.1.14] – 2026-08-07

### New Features

- Added a `NodeProto` callback hook to `ParseOptions` and `SerializeOptions` so callers can inspect or rewrite each node while a model is being parsed or serialized.

### Improvements

- Propagated reverse and bidirectional `RNN`/`GRU`/`LSTM` support (propagated from onnx/onnx#7935).
- Improved ONNX Runtime compatibility: added ordering operators and an implicit conversion to `const std::string&` to `OptionalString`, made `add_string_data` accept an `OptionalString`, switched `AttributeProto.strings` to `FIELD_REPEATED_STR`, and stopped creating an empty shape in `TypeProto::FromString` for tensor types without a shape.
- Modernized the `ParseData` `raw_data` handling (propagated from onnx/onnx#8109).
- Made `FileLoadMode.AUTO` use a buffered stream instead of memory mapping.
- Honored `file_load_mode="MMAP"` when loading models with external data.
- Loaded deeply nested control-flow models by raising the default proto recursion limit.
- Accepted the packed wire format for repeated integer proto fields.
- Added an opt-in bypass for the external `TensorProto` location error in the checker.
- Reduced the binary size of `onnx_proto` via section garbage collection / dead-code elimination.

### Fixes

- Fixed single-file mmap `no_copy` zero-copy parsing.
- Added proto2-style presence tracking for `FIELD_BYTES`.
- Fixed the `Attention` mode-3 fully-masked `NaN` output.
- Stopped reading an optional message sub-field from auto-creating it.
- Fixed a `ParseFromFile` `RuntimeError` when `file_load_mode` is set together with an `external_data_file`.
- Returned the real parse result from `TraditionalMLData::ParseFromArray`.
- Refined the cyclic model-local function error message (propagated from onnx/onnx#8233).
- Fixed compilation when OpenSSL is built without ChaCha20-Poly1305.
- Fixed the `ScatterND` `updates` shape documentation (propagated from onnx/onnx#8212).

### Security

- Added overflow-checked `int64` arithmetic in shape inference (propagated from onnx/onnx#8031).
- Bounded external-data padding on serialization (propagated from onnx/onnx#8260).

### Testing

- Made the upstream node backend-test consumers work when `onnx` builds node test
  data on the fly (`TestCase.model` / `TestCase.data_sets` in memory with
  `model_dir` set to `None`) instead of materialising it on disk under
  `onnx/backend/test/data/node` (propagated from onnx/onnx#7959). Both the
  `schema_comparison` backend-test counter and the `ImageDecoder` case generator
  now prefer the in-memory model and fall back to the on-disk layout.
- Added a `TreeEnsembleLeafLike` backend test case (`UINT8` `nodes_modes` via `int32_data`).
- Fixed the skipped external-data tests and a latent `Normalizer` benchmark count bug.
- Fixed unit tests failing due to the latest `onnx-weekly`.
- Investigated and documented the known-missing ONNX backend tests.

### Documentation & CI

- Added a benchmark tool measuring single-model load times across `onnx`, `onnxruntime`, and `onnx_light`.
- Extended `plot_onnx_time.py`: produced three graphs (all / Python / C++), used a single argument parser, added a `ReferenceEvaluator` load benchmark, and fixed the `--model` option for custom models and external weights.
- Added a descriptive-statistics-over-ND-initializers example and persisted the ONNX graphs built by gallery examples to disk.
- Added a `--run-cpp-tests` option to `setup.py` to build and run the C++ tests, and ran the C++ tests in the Windows x86 CI job.
- Enabled the `modernize-concat-nested-namespaces` check (propagated from onnx/onnx#8150) and the clang-tidy math-parentheses and consistent-parameter-name checks (propagated from onnx/onnx#8259).

## [0.1.12] – 2026-08-05

### New Features

- Added `__setitem__` (index assignment) to the `RepeatedProtoField` Python bindings, so `model.graph.node[i] = node` works; negative indices and bounds checks match `__getitem__`, and the assigned element is stored as a copy.

### Improvements

- Added an opt-in `allow_external_output_allocators` option to `RuntimeSession` (C++ `RuntimeSessionOptions` and the Python constructors, with a matching read-only accessor/property) that relaxes the per-node output-allocator verification so kernels may legitimately return outputs allocated outside the session's common allocator; the strict check remains the default.
- Added a `str_<name>()` accessor to the `FIELD_STR` proto macro that returns the stored string as a `const std::string&` (or a shared empty string when unset), avoiding the `OptionalString` wrapper.
- Moved `SerializeOptions`, `ParseOptions`, and their supporting types (`TensorBufferOptions`, `FileLoadMode`, `SerializeFormat`) out of `onnx_proto/stream_class.h` into a dedicated `onnx_proto/serialize_options.h` header.

### Testing

- Asserted that untagged backend test cases carry no in-place-reuse, `shape_tag`, or release metadata, checking every case strictly by tag.

### Documentation & CI

- Split the `plot_onnx_time` benchmark chart into dedicated Python-API and C++-API graphs alongside the existing combined chart.
- Raised the Windows CI build timeout to 60 minutes.

## [0.1.11] – 2026-08-03

### New Features

- Added recursive `RemoveUnusedNodes`, `RemoveIdentityNodes`, and `RemoveDuplicateInitializers` passes to `GraphBuilder`.
- Added recursive duplicate-node removal (common subexpression elimination) to `GraphBuilder`.
- Added local-function inlining to `GraphBuilder`.

### Improvements

- Added an opt-in `steal` parameter to the `tensor_to_numpy` runtime binding: when set and the tensor owns its bytes inline (not allocator-backed and not a borrowed view), the buffer's ownership is transferred to NumPy through a DLPack-style capsule instead of borrowing it, so the source tensor can be released while the array lives on. `ReferenceEvaluator` uses it when converting terminal graph outputs.
- Made `RuntimeSession::Run` detach borrowed graph outputs from the model: when a declared graph output is a borrowed view into the model (e.g. a `Constant` reading its value's `raw_data` or an initializer passed straight through), the session materializes it into an owned tensor before returning (new `Tensor::ToOwned()` / `Tensor::is_borrowed()`). The output then owns its bytes and stays valid after the model is released. Exposed `Tensor.has_borrowed_data()` to Python.
- Made `ReferenceEvaluator` import standard-dtype runtime `Tensor` outputs into NumPy through the DLPack exchange protocol (`Tensor.__dlpack__` / `numpy.from_dlpack`), keeping the zero-copy conversion while relying on the standard protocol; bfloat16/float8 and sub-byte/STRING tensors keep their existing fallbacks.
- Made the C++ `RunNode` / `RuntimeSession` dispatch device-aware: a `RuntimeContext` pinned to a non-CPU device now resolves the device-qualified kernel and fails with a diagnostic naming the device when none is registered, instead of silently dispatching to the CPU kernel.
- Routed `Tensor::elem_num()` and `Tensor::size_from_dim()` through the new `safe_dim_product` helper so tensor dimension overflow and negative dimensions raise `tensor_error` (propagated from onnx/onnx#8220).
- Turned the `TensorProto` `dims` into `int64_t`.
- Made `OptionalString::value()` return a `const std::string&`.
- Improved compatibility with ONNX Runtime.
- Preserved unshaped `Scan` inputs in the `Scan` 8 → 9 version-converter adapter.
- Validated `int32_data` payload sizes in `VerifyTensor` (propagated from onnx/onnx#8211).
- Preserved signed zero for zero-point-less `FLOAT4E2M1` `QuantizeLinear`.
- Removed the remaining C++ compiler warnings under `-Wall` / `ONNX_HARDENING`.

### Testing

- Fixed the `-Wmissing-field-initializers` warning in the backend-test `IoData` initializers.

### Documentation & CI

- Fixed the macOS C++ release build by raising the deployment target to 13.3.
- Dropped the Python 3.10 wheels and fixed the Windows release wheel repair.
- Enabled ASan container-overflow detection in CI (propagated from onnx/onnx#8213).
- Hardened the ASan CI options with `alloc_dealloc_mismatch=1` and `abort_on_error=1` (propagated from onnx/onnx#7471).
- Disabled precompiled headers when an sccache/ccache launcher is active.
- Fixed the C++ documentation namespace (`onnx::` → `onnx_light::`).
- Refreshed the custom-kernel how-to for the current `ReferenceEvaluator` runtime APIs.
- Documented the core/extension registration design for shape, peak-memory, kernels, backend tests, and `LightOpSchema`.

## [0.1.10] – 2026-07-30

### New Features

- Added `ReferenceEvaluator.unregister_custom_kernel` to restore a built-in kernel after a custom one has been registered.

### Improvements

- Extended `ParallelFor` to the unary elementwise kernels and parallelized the `Abs` kernel execution.
- Reused `RuntimeSession` instances and made the `MatMul` kernel more cache-friendly after profiling `RuntimeSession` on `tiny_llm`.
- Fixed the O(N²) `GraphBuilder` construction from a `ModelProto`.
- Simplified `run_nodes` and removed the unused `CallModelLocalFunction` helper.
- Improved the Python bindings and the `collect_test_case` backend-test collection helpers.
- Removed the TIFF/WebP/JPEG2000 `ImageDecoder` support and the `ONNX_LIGHT_BUILD_IMAGE_CODECS` flag.

### Testing

- Added the missing `Softmax` backend test cases to match the ONNX node tests.
- Fixed the runtime coverage report to honor tolerances and flag missing reference outputs.

### Documentation & CI

- Documented how to run and verify `clang-format` in the Copilot guidelines.
- Fixed the release wheel build by dropping the unsupported `cp313t` cibuildwheel selector.

## [0.1.9] – 2026-07-29

### New Features

- Introduced a `RuntimeSession` that separates one-time kernel initialization from execution, and extended `ComputeContext` to orchestrate graph analyses and build the `ExecutionPlan`.
- Added an incremental `GraphBuilder` in `onnx_core/builder` with Python bindings, a `ModelProto`-to-`GraphBuilder` import path (with local-function/subgraph round-trip support), and an opt-in `check_shapes` flag on `RuntimeSession` to validate concrete against symbolic shapes.

### Improvements

- Routed kernel intermediate and output buffers through the `RuntimeContext` allocator instead of temporary `std::vector`s (`Attention`, `FlexAttention`, `Gather`, `GatherND`, `Range`, `Resize`, `Momentum`, `RegexFullMatch`, `RNN`, `LinearClassifier`, `SVMClassifier`, and a direct-to-output `Gemm`).
- Migrated many kernels to the fixed-capacity `Shape` type for rank-sized working arrays instead of `std::vector<int64_t>` (conv/pool, `Reduce*`, `Squeeze`/`Unsqueeze`, `Where`, `Pad`, `Slice`, `Compress`, `Expand`, `CenterCropPad`, `DequantizeLinear`, `QLinearConv`, `QLinearMatMul`, and the `RowMajorStrides`/`ResolveAxes` helpers).
- Cached the `Einsum` contraction plan, built `TreeEnsemble*` structures in the kernel constructors, and reused per-row/per-sample scratch in `TfIdfVectorizer` and `TreeEnsembleClassifier`.
- Migrated repeated proto-message fields from `std::vector<T>` to `RepeatedProtoField<T>` across `NodeProto`, the `GraphBuilder` inputs/outputs/initializers/attributes, and the shape-inference and schema APIs (including `TypeProto`).
- Moved `DimSum` and `IsZeroDim` into the `expressions` module and renamed the `_onnxpyoptim` extension module to `_onnxpycore`.

### Testing

- Added C++ and Python tests that run every backend model case through `RuntimeSession`, plus `GraphBuilder` round-trip coverage over all backend test cases.

### Documentation & CI

- Refreshed the design-page links and shape-inference docs to match the current library layout, showed all top-level navigation links, and renamed "Operators" to "Ops" on the documentation main page.
- Enabled `sccache` on the Ubuntu CI jobs, bumped the GitHub Actions versions, and enabled ASan container-overflow detection.

## [0.1.8] – 2026-07-22

### New Features

- Added a `RuntimeParameters` class to control graph execution parallelism.
- Introduced a first-class `ExecuteAction` describing every memory-management and execution step of an `ExecutionPlan` (allocate/delete buffer, lock/unlock, transfer, execute node, create/delete shape), each tied to the owning allocator and exposed through the Python bindings with a concise `summary()` helper.
- Added peak-memory annotations to the shape-inference pipeline and a `WritePeakMemoryToMetadata` step to persist the estimate.
- Added a `Resize` opset 18 → 17 version-converter adapter.

### Improvements

- Refactored `ExecutionPlan` around the `ExecuteAction` list: every constructor now takes a `RawBufferAllocator*` and builds its actions through a single virtual extension point, and the per-node release schedule is derived entirely from that list (dropping the redundant `annotated_`/topology-fallback state) with `RunNodes` release routed through the action replay.
- Reorganized the C++ tree: moved execution primitives and annotations into `onnx_core/compute`, split `ComputeContext` into `compute_context.h`/`compute_context.cc`, moved `ExecuteActionKindName` out of the header, and switched switch-based enum→string helpers to `inline constexpr const char *`.
- Improved SVG readability by rendering edge labels smaller, staggered to reduce collisions, and without a highlight halo.

### Fixes

- Validated `int32_data` size for non-packed types in the checker (propagate onnx/onnx#8211).
- Fixed a `run_add_node_test` compile break by aligning the backend-test namespace and `TestCase` API usage.

### Testing

- Extended the big Qwen3 shape-inference case with expected intermediate shapes and embedded/verified golden in-place-reuse metadata.
- Added a `cc_release` test case covering a graph initializer in `not_used_after` metadata and per-operator benchmark coverage to the C++ backend test suite.

### Documentation & CI

- Synced the Python API docs with the current public modules, renamed the example galleries (`core` → `proto`, `optimization` → `core`), and refreshed documentation.

## [0.1.7] – 2026-07-21

### New Features

- Added a `RuntimeContext` allocator framework (`SimpleRawBufferAllocator`, allocator-backed kernel outputs) and custom-op `shape_tag` registration hooks.
- Added a symbolic gradient framework (reverse-mode `Conv`/normalization gradients with backend-test verification) and a peak-memory dispatch registry.
- Extended the Python/serialization API (`SaveToFileDescriptor`, `SerializeToOstream`) and added `cp313`/`cp314` wheels.

### Improvements

- Reorganized the C++ tree around a new intermediate `lib_onnx_core` and an `onnx_extensions` layout (`onnx_backend_test`/`onnx_kernels`/`onnx_gradient` moves, `onnx_optim`→`onnx_shapes` rename, `ExecutionPlan` split).
- Migrated kernels to the dedicated `Shape` type and routed their output allocation through the `RuntimeContext` allocator, preserving ownership and reusing shared empty-tensor fallbacks.
- Reduced string copies and allocations across parsing/graph paths (`RepeatedProtoField`, more `constexpr` helpers, removed `memcpy`/type-punning hotspots) and extended shape-tag metadata coverage.

### Fixes

- Corrected in-place reuse and shape-tag propagation across many operators and preserved `doc_string` in the IR converter.
- Propagated upstream ONNX fixes (shape inference, locale-independent text parser/printer, `TopK` `sorted=0`) and hardened version conversion for malformed `Scan`/default-domain imports.
- Fixed expression-simplification, SVG rendering edge cases, and spelling across the codebase.

### Security

- Fixed a `size_t` underflow in `Scan` shape inference (GHSA-qrhj-v62m-vmpf) and hardened zero-copy ORT parsing and tar-extraction path validation.
- Prevented command injection/insecure I/O (`graphviz` args, temp files) and GitHub Actions code injection in workflows.
- Addressed external-data advisories, raised the ONNX minimum to 1.21.0, and added defense-in-depth checks (GHSA-3jf9-582g-jjmq, GHSA-xrch-8vh7-h656, GHSA-p893-rvq9-2xf9, GHSA-hqmj-h5c6-369m, GHSA-8qff-7g33-75mx).

### Testing

- Extended C++/Python backend and shape-inference coverage (gradient verification, pooling, local functions, metadata/value-tag enforcement, `OpSchema` attribute parity).
- Delayed backend-test `ModelProto` construction via `TestCase::emplace_model()` and forwarded `TestMode` through the Python facade.

### Documentation & CI

- Added the changelog and string-types documentation.
- Sped up CI (`sccache` for `clang-tidy`, trimmed Windows jobs, parallel preflights, C++-build skips in style/typing jobs).

## [0.1.4] – 2026-07-07

### Fixes

- Fix Win32 narrowing in backend-test DLPack shape conversion ([#3223](https://github.com/xadupre/onnx-light/pull/3223))
- Suppress GCC 13 false-positive `-Wfree-nonheap-object` in `ComputeScaleIndex` ([#3227](https://github.com/xadupre/onnx-light/pull/3227))

### Security

- Validate `raw_data` alignment in `ParseData` to prevent out-of-bounds copy (propagate ONNX #8032) ([#3225](https://github.com/xadupre/onnx-light/pull/3225))

## [0.1.3] – 2026-07-06

### New Features

- Added serialization safety and diagnostics: `SerializeOptions.max_serialized_size_bytes` cap, node indexes in `pretty_onnx`, verbose `fillshape` output/progress.
- Extended `fillshape`/CLI tooling: `--token` binding, `--release-info`, `run` subcommand, `--verbose [LEVEL]`, `python -m onnx_light fillshape`.
- Added shape/dimension utilities: `dim_ranges_from_expressions`, `make_random_input`, C++/nanobind shape/axes/weight metadata tagging with tag-aware Mermaid/SVG rendering.
- Added `ai.rt` `DelayedInitializer` schema/kernel/shape-inference, a pre-serialization weight rewrite callback, and ChaCha20-Poly1305 encrypted model I/O.
- Added parsing/graph-rendering features: `ParseFromIstream`, parse callback support, `include_inplace`/`include_release` rendering options, in-place reuse metadata recording, and a graph-input overwrite guard.

### Improvements

- Updated onnxruntime integration and mirrored an upstream nanobind cross-compile CMake fix (onnx/onnx#8157).
- Improved shape inference: Python `//` floor-division semantics, symbolic `Reshape`/`Slice` expressions, empty-axis broadcasting, half-precision `RMSNormalization`.
- Propagated and reused shape-tag metadata through `Reshape` and `fillshape` writing paths.
- Reorganized in-place reuse and value-tag helpers into `onnx_shapes.annotations`.
- Miscellaneous: improved `to_svg` layout, `RepeatedField` iterable support, `ByteSpan`/`TensorProto` deleter implementation, tiny external-tensor inlining moved into `ParseOptions`.

## [0.1.1] – 2026-06-22

### New Features

- Added a pure-Python textproto parser/serializer and `format="textproto"` support in `load`/`save`.
- Extended shape-expression support: exact-division operator (`/:`), `compare_expressions`.
- Extended proto API surface: `WhichOneof`, keyword-argument constructors, `RepeatedProtoField.add()` kwargs, `String.decode()`.
- Added sub-byte dtype support (`int2`/`uint2`/`int4`/`uint4`/`float4`) in `make_tensor` and exposed `OpSchema.Attribute.default_value`.
- Added `PrintOptions` indentation/`inline_threshold`, GitHub Releases wheel publishing, and offset-aware `Attention` `is_causal` masking for external KV cache.

### Improvements

- Brought `infer_shapes` to parity with onnx (`check_type`, `strict_mode`, `data_prop`) and validated `ConvTranspose` group divisibility.
- Registered repeated-field containers as `collections.abc.Sequence` with list/`String` comparison support.
- Guessed in-place input reuse from `onnx_shapes` shape inference and reduced Windows/macOS wheel size.
- Bumped mirrored ONNX to 1.23.0, enabled the ONNX backend optional-sequence loop case, and extended `Where` backend coverage across dtypes.
- Replaced ad-hoc exception throws with `EXT_ENFORCE_INVALID`/`EXT_THROW_INVALID`, fixed serialization/IOBinding gaps (`TensorProto.segment`, sub-byte `Cast`, low-precision ORT backend tests), and passed non-null pointer params by reference (onnx#8105).

### Testing

- Added unit tests for proto/numpy helpers, print helpers, and field-serialization helpers.
- Added unit tests for sparse/sequence/optional helpers and `RunLoopWithSequenceState`.
- Added unit tests for `get_total_memory_gb`, `get_cpu_topology`, `_schema_to_rst`, and `hide_stdout`.
- Added C++ serialization tests and shape-inference examples (`MatMul` with an initializer weight, sequential `TopK`).
- Added manual CI jobs validating onnx-light against ir-py, mbext, and yobx.

## [0.1.0] – 2026-06-18

Initial public release.
