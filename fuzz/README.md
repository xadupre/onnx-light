# onnx-light OSS-Fuzz Harnesses (C++)

This directory contains [libFuzzer](https://llvm.org/docs/LibFuzzer.html)-based
C++ fuzz targets for `onnx-light`, ported from the upstream ONNX
harnesses introduced in [onnx/onnx#8052](https://github.com/onnx/onnx/pull/8052)
and rewritten directly against the onnx-light C++ API.

## Harnesses

| File                              | Entry point fuzzed                                                       | Input path                          |
|-----------------------------------|--------------------------------------------------------------------------|-------------------------------------|
| `fuzz_checker.cc`                 | `ModelProto::ParseFromString` + `checker::check_model`                   | Raw bytes → protobuf parser         |
| `fuzz_model_loader.cc`            | `ModelProto::ParseFromString` + graph walk + `checker::check_model`      | Raw bytes → protobuf parser         |
| `fuzz_parser.cc`                  | `OnnxParser::Parse` for models, graphs, functions, and nodes              | Length-preserving text and scalar literals |
| `fuzz_shape_inference.cc`         | `shape_inference::InferShapes`                                           | Raw protobuf or bounded structured fallback |
| `fuzz_optim_shape_inference.cc`   | `onnx_shapes::shapes::InferShapesModel`                                   | Raw bytes → protobuf parser         |
| `fuzz_version_converter.cc`       | `version_conversion::ConvertVersion`                                     | Raw bytes → protobuf parser         |
| `fuzz_compose.cc`                 | `MergeModels` / `MergeGraphs` / `AddPrefix` / `CheckOverlappingNames` / `ExpandOutDim` | Length-prefixed bytes → two protobuf models |
| `fuzz_external_data.cc`           | External-data checking, tensor/model reads, single/multi-tensor writes, and external-data conversion | Six-byte header + bounded payload + disposable filesystem |
| `fuzz_ort_flatbuffers.cc`         | `ModelProto::ParseFromString` with `SerializeFormat::kOrtFlatbuffers`    | Raw bytes → ORT flatbuffer parser   |
| `fuzz_inliner.cc`                 | Local and selected function inlining, including schema functions         | Raw model bytes or a bounded function fixture, selected by the final byte |
| `fuzz_reduction.cc`               | Native float32 `ReduceSum`, `ReduceMean`, `ReduceL1`, and `ReduceMax` kernels | Bounded shape, axes, attributes, and tensor values |
| `fuzz_native_kernels.cc`          | Native float32 `Gemm`, `DFT`, `LayerNormalization`, and `ScatterElements` kernels | Bounded, compatible tensors and attributes |
| `make_seed_corpus.cc`             | *(seed generator, not a fuzzer)*                                         | Writes seed files for OSS-Fuzz      |

## Building

The parser harness treats returned parse errors as expected, but leaves unexpected
exceptions visible to libFuzzer. It checks integer ranges, scalar/tensor floating-point
value and sign consistency, and escaped-string byte preservation, including embedded NULs.
Its seed corpus includes numeric boundaries, overflow, underflow, and malformed exponents.

The shape-inference harness parses complete, unframed ONNX models. Bits in the final
byte select strict mode, type checking, and data propagation without removing any
bytes from a raw model. If parsing fails, bit 2 enables a bounded structured
fallback using the preceding bytes. It generates nested `If`, `Loop`, and `Scan`
bodies, including compatible and malformed control-flow signatures, and non-empty
`GRAPHS` attributes. Since no standard operator infers a graph list, the generated
list bodies are also inferred independently with typed inputs. For small raw models
and structured models accepted in strict mode, a repeat pass checks that known tensor
element types, ranks, and concrete dimensions remain stable for graph inputs,
outputs, and intermediate values, including those in nested bodies. The raw corpus
also includes unknown producer types, an omitted input, and an initializer at the
signed 64-bit boundary.

The harnesses are compiled when `ONNX_LIGHT_BUILD_FUZZERS=ON` is
passed to CMake. Clang is required because libFuzzer
(`-fsanitize=fuzzer,...`) ships with Clang.

```bash
CC=clang CXX=clang++ cmake -S . -B build-fuzz \
    -DONNX_LIGHT_BUILD_FUZZERS=ON \
    -DONNX_LIGHT_BUILD_PYTHON=OFF
cmake --build build-fuzz -j
```

The default sanitizer set is `address` (so the link line is
`-fsanitize=fuzzer,address`). Pass `-DONNX_LIGHT_FUZZER_SANITIZERS=...`
to override it; the `fuzzer` sanitizer is always added automatically.

## Running locally

Each harness is a standard libFuzzer executable:

```bash
./build-fuzz/fuzz_checker -runs=1000
./build-fuzz/fuzz_model_loader -runs=1000
./build-fuzz/fuzz_parser -runs=1000
./build-fuzz/fuzz_shape_inference -runs=1000
./build-fuzz/fuzz_optim_shape_inference -runs=1000
./build-fuzz/fuzz_version_converter -runs=1000
./build-fuzz/fuzz_compose -runs=1000
./build-fuzz/fuzz_external_data -runs=1000
./build-fuzz/fuzz_ort_flatbuffers -runs=1000
./build-fuzz/fuzz_inliner -runs=1000
./build-fuzz/fuzz_reduction -runs=1000 -max_len=263
./build-fuzz/fuzz_native_kernels -runs=1000 -max_len=101
```

To generate seed corpora that OSS-Fuzz uses as starting inputs:

```bash
./build-fuzz/make_seed_corpus \
    /tmp/fuzz_seeds/version_converter \
    /tmp/fuzz_seeds/parser \
    /tmp/fuzz_seeds/shape_inference \
    /tmp/fuzz_seeds/external_data \
    /tmp/fuzz_seeds/reduction \
    /tmp/fuzz_seeds/native_kernels
```

The fourth output directory is optional, preserving existing three-output
invocations. It contains 21 external-data seeds adapted from
[onnx/onnx#8659](https://github.com/onnx/onnx/pull/8659).
The optional fifth directory contains six compact float32 reduction seeds.
The optional sixth directory contains six successful native-kernel cases.
Both native harnesses are built only when `ONNX_LIGHT_BUILD_KERNELS=ON` (the default).

The harnesses accept a seed-corpus directory as a positional
argument:

```bash
./build-fuzz/fuzz_shape_inference /tmp/fuzz_seeds/shape_inference -runs=1000
./build-fuzz/fuzz_reduction /tmp/fuzz_seeds/reduction -runs=1000 -max_len=263
./build-fuzz/fuzz_native_kernels /tmp/fuzz_seeds/native_kernels -runs=1000 -max_len=101
```

## How OSS-Fuzz uses these files

The companion OSS-Fuzz infrastructure clones this repository and
builds each `fuzz/fuzz_*.cc` target. The OSS-Fuzz `build.sh` should
configure the project with
`-DONNX_LIGHT_BUILD_FUZZERS=ON -DONNX_LIGHT_BUILD_PYTHON=OFF`, build
each `fuzz_*` target, run `make_seed_corpus`, and zip each output
directory into the matching `$OUT/fuzz_<target>_seed_corpus.zip`.

## Continuous fuzzing in CI

The `.github/workflows/cq_fuzz.yml` workflow builds the harnesses with
Clang + libFuzzer and runs a short smoke campaign (`-runs=2000` per
harness) on a daily schedule (06:00 UTC, skipped if there is no recent
commit), on manual `workflow_dispatch`, and on pushes/pull requests
that touch `fuzz/**`, `.github/workflows/cq_fuzz.yml`, or
`CMakeLists.txt`. It is meant to
catch regressions in the harnesses themselves and obvious shallow
bugs; long-running coverage-guided campaigns are still expected to be
driven by OSS-Fuzz.

Following [onnx/onnx#8751](https://github.com/onnx/onnx/pull/8751), the CI
build instruments both the libraries and harnesses with AddressSanitizer and
UndefinedBehaviorSanitizer, using `RelWithDebInfo` and frame pointers for native
stack traces. Sanitizer reports abort the process so libFuzzer records the input.
Crashing inputs are saved under `crashes/<harness>/`, replayed on failure with
a 25-second timeout to print native backtraces, and uploaded as `fuzz-crashes`.
These are standalone C++ executables, so no Python `faulthandler` or sanitizer
`LD_PRELOAD` is needed, and leak detection stays enabled.

## Design notes

### Why `catch (...) { return 0; }`?

Fuzz targets must never crash on expected errors — only on
*unexpected* ones (memory corruption, hangs, sanitizer reports). All
protobuf parse failures, `ValidationError`, `InferenceError`,
`ConvertError`, etc. are expected when the fuzzer feeds random bytes.
Catching them lets libFuzzer keep searching for inputs that cause
real bugs.

### What do successful calls check?

| Harness | Invariant |
|---|---|
| `fuzz_checker.cc` | After a full check, the standard ONNX protobuf string fields contain valid UTF-8. Protobuf `bytes` fields are not checked as strings. |
| `fuzz_model_loader.cc`, `fuzz_parser.cc` | Printed text reparses through the matching entry point and prints identically. This is a text invariant, not lossless protobuf serialization; it skips unsupported tensor payloads and native grammar limitations such as extended initializers and nonempty lists of graph, tensor, or type attributes. |
| `fuzz_version_converter.cc` | A successful conversion of a fully checked model also passes a full check and imports the requested default-domain opset. Refusing a conversion is allowed. |
| `fuzz_inliner.cc` | Inlining all functions from the acyclic, matching-opset fixture leaves no local function definitions or calls, including calls inside subgraphs. |
| `fuzz_reduction.cc` | The returned tensor has float32 type, the reference shape and byte count, and values matching an independent coordinate-based reduction. |
| `fuzz_native_kernels.cc` | All outputs have float32 type and the expected shape, byte count, and values, including LayerNormalization's mean and inverse standard deviation. |

### Why `LLVMFuzzerTestOneInput`?

`LLVMFuzzerTestOneInput` is the [standard libFuzzer entry point](https://llvm.org/docs/LibFuzzer.html#fuzz-target).
Each harness defines it with `extern "C"` so libFuzzer's runtime can
call it directly without name mangling.

### `fuzz_reduction.cc` structured inputs

Inspired by [onnx/onnx#8893](https://github.com/onnx/onnx/pull/8893), this target
calls opset 18 kernels directly rather than passing models through a runner.
The seven-byte header selects the operator, rank, `keepdims`,
`noop_with_empty_axes`, axis order, and omitted versus explicit empty axes.
Axis masks keep axes unique and in range, with optional negative indexing.
Rank and each dimension are in `[1, 4]`, so there are at most 256 elements.
Payload bytes supply finite quarter-integer values, repeated when short, and
any bytes beyond the tensor are ignored. Sum, L1, and max are exact on this
domain; mean allows float32 rounding. With empty axes and the no-op flag,
L1 still computes elementwise absolute values. Since every generated case is
valid, the harness does not suppress exceptions.

### `fuzz_native_kernels.cc` structured inputs

Of the operators in [onnx/onnx#8944](https://github.com/onnx/onnx/pull/8944),
this target covers four gaps not exercised by `fuzz_reduction`. It calls the
native CPU kernels directly:

| Operator | Generated cases and reference check |
|---|---|
| `Gemm` | Both transpose flags, coefficients, and optional row-broadcast bias; compares against scalar dot products. |
| `DFT` | Real or complex forward transforms, one-sided real forward transforms, and full complex inverse transforms; compares against a complex Fourier sum, including padding and truncation. |
| `LayerNormalization` | One- or two-dimensional suffixes, optional bias, and varying epsilon; compares against a two-pass mean and variance calculation. |
| `ScatterElements` | Both axes and signed index forms, replacement at distinct offsets, and addition at possibly repeated offsets; compares against coordinate-based updates. |

The low two bits of the first byte select the operator. Subsequent bytes
select dimensions, attributes, and finite values. Missing bytes are zero and
unused trailing bytes are ignored. Each tensor has at most 64 elements, and
the largest case reads at most 101 bytes. All generated cases are valid for
the selected kernel: exceptions are not suppressed. Malformed-model
validation remains in the parser and checker harnesses.

The other registered kernels from the upstream list are deferred to keep this
harness focused: `LinearAttention`, `RotaryEmbedding`, `AffineGrid`,
`BatchNormalization`, `MaxUnpool`, `ReduceLogSumExp`, `MelWeightMatrix`,
`StringNormalizer`, `Unique`, `BitShift`, `Squeeze`, `Unsqueeze`, and the
ML and training operators (`ArrayFeatureExtractor`, `LinearClassifier`,
`Adam`, `Momentum`, `Adagrad`). The reduction target does not cover
`ReduceLogSumExp`. `If`, `Loop`, local functions, and `Constant` attribute
encodings are not part of this direct-call target; nested graphs and local
functions already have separate shape-inference and inliner coverage, not
equivalent runtime coverage.

### `fuzz_external_data.cc` filesystem boundary

The target adapts the filesystem-aware harness from ONNX PR #8659 to the native
APIs; `ModelContainer` is not implemented in onnx-light. A private disposable
workspace contains a fresh model directory and an outside sentinel on each
iteration. Locations cover ordinary and nested files, missing files, traversal,
absolute paths, UNC and Windows drive forms, encoded traversal text, symlinks,
and hardlinks. Link and escape fixtures point to the sentinel.

The six-byte header selects the operation, location, duplicate/unknown metadata
flags, offset, length, and alternate location/second offset. At most 4096 remaining
bytes form the tensor payload. Operations cover metadata checking, tensor and whole-model
loading, bounded streaming reads (including no-copy reads), single/multi-tensor
writes with supplied offsets, external-data conversion, and model save/load.
The standalone loader has no allocation-budget option, so gigabyte-scale length
cases are routed to the streaming parser with an 8192-byte allocation limit.

The target aborts on sentinel modification even after an expected validation
exception. Read fixtures exclude the sentinel byte, letting the target detect
sentinel disclosure in completed tensor reads independently of the library's
path validation, even if a later model-parse step fails. Successful reads whose
candidate locations are all unsafe are also findings, including zero-length
reads. Fixture setup failures are not
suppressed. Scheduler-dependent replacement races remain outside the harness.

## Adding a new harness

1. Create `fuzz/fuzz_<name>.cc` following the pattern of an existing
   harness (single `extern "C" int LLVMFuzzerTestOneInput(const
   uint8_t *data, size_t size)` entry point). Handle expected input
   rejection where applicable without suppressing unexpected failures.
2. CMake picks the new file up automatically because the fuzzer
   target list is globbed from `fuzz/fuzz_*.cc`. Kernel-only targets
   also go in `onnx_light_kernel_fuzzers`. List the target and its
   smoke run in `.github/workflows/cq_fuzz.yml`.
3. If the fuzzer benefits from seed inputs, add them to
   `fuzz/make_seed_corpus.cc` and wire up the matching output
   directory in the OSS-Fuzz `build.sh`.
4. Open a PR here; once merged, update the OSS-Fuzz `build.sh` if a
   new seed directory was added.
