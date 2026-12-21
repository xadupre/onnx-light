# onnx-light

<p align="center">
  <a href="https://github.com/xadupre/onnx-light">
    <img src="docs/_static/logo.svg" alt="onnx-light logo" width="280">
  </a>
</p>

`onnx-light` is a C++ implementation of ONNX with Python bindings and no
dependency on the Protocol Buffers library. It reads and writes standard ONNX
models and provides model checking, symbolic shape inference, graph
optimization, and a reference runtime.

[![core](https://github.com/xadupre/onnx-light/actions/workflows/ci_core.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/ci_core.yml)
[![build-reduced](https://github.com/xadupre/onnx-light/actions/workflows/build_reduced_wheel.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/build_reduced_wheel.yml)
[![Build Release Wheels](https://github.com/xadupre/onnx-light/actions/workflows/build_release_wheel.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/build_release_wheel.yml)
[![Build C++ Release Artifacts](https://github.com/xadupre/onnx-light/actions/workflows/build_release_cpp.yml/badge.svg?event=release)](https://github.com/xadupre/onnx-light/actions/workflows/build_release_cpp.yml?query=event%3Arelease)
[![asan-ubsan](https://github.com/xadupre/onnx-light/actions/workflows/cq_asan_ubsan.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/cq_asan_ubsan.yml)
[![fuzz](https://github.com/xadupre/onnx-light/actions/workflows/cq_fuzz.yml/badge.svg?branch=main)](https://github.com/xadupre/onnx-light/actions/workflows/cq_fuzz.yml?query=branch%3Amain)
[![hardening](https://github.com/xadupre/onnx-light/actions/workflows/cq_hardening.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/cq_hardening.yml)
[![Documentation](https://github.com/xadupre/onnx-light/actions/workflows/docs.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/docs.yml)
[![Doxygen](https://github.com/xadupre/onnx-light/actions/workflows/doc_cpp.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/doc_cpp.yml)
[![Style](https://github.com/xadupre/onnx-light/actions/workflows/style.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/style.yml)
[![clang-format](https://github.com/xadupre/onnx-light/actions/workflows/clang_format.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/clang_format.yml)
[![clang-tidy](https://github.com/xadupre/onnx-light/actions/workflows/clang_tidy.yml/badge.svg?event=schedule)](https://github.com/xadupre/onnx-light/actions/workflows/clang_tidy.yml)
[![Typing](https://github.com/xadupre/onnx-light/actions/workflows/typing.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/typing.yml)
[![SBOM](https://github.com/xadupre/onnx-light/actions/workflows/cq_sbom.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/cq_sbom.yml)
[![Spelling](https://github.com/xadupre/onnx-light/actions/workflows/spelling.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/spelling.yml)
[![pixi](https://github.com/xadupre/onnx-light/actions/workflows/cq_pixi.yml/badge.svg)](https://github.com/xadupre/onnx-light/actions/workflows/cq_pixi.yml)
[![codecov](https://codecov.io/gh/xadupre/onnx-light/branch/main/graph/badge.svg)](https://codecov.io/gh/xadupre/onnx-light)
[![Ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

[Documentation](https://sdpython.github.io/doc/onnx-light/dev/index.html) ·
[Releases](https://github.com/xadupre/onnx-light/releases) ·
[Changelog](CHANGELOGS.md)

See also the [ONNX roadmap](https://github.com/onnx/onnx/blob/main/ROADMAP.md)
for the upstream project's direction and priorities.

> **Note:** `onnx-light` started from the upstream ONNX pull request
> [onnx/onnx#7208](https://github.com/onnx/onnx/pull/7208), which is the
> initial code base from which this project diverged.

## Model loading and saving

- **ONNX files larger than 2 GB** – the built-in parser and serializer are
  not subject to the Protocol Buffers library's 2 GB message size limit.
- **Parallel loading and saving**: significantly faster compared to the single-threaded path
- **Zero-copy parsing** – creates the ModelProto without any tensor copy
- **Aligned external tensor offsets** – external tensor data can be written
  with explicit offset alignment
- **No serialize/parse round-trip for C++ tools** – the Python `ModelProto`
  *is* the C++ `ModelProto`
- Supports ONNX (Protocol Buffers wire format) and ONNX Runtime (FlatBuffers) models.

## Modular C++ libraries

The C++ code is split into several small libraries so a downstream project
can link only what it needs:

- `onnx_proto::lib_onnx_proto` – protobuf-compatible message types,
  parser / serializer, external data, optional encrypted save / load
  (AES-256-CBC, ChaCha20-Poly1305, or AES-256-GCM).
- `onnx_light::lib_onnx_core` – implements *all* the generic
  functionalities (runtime value types and execution engine, the
  `LightOpSchema` data structures, `GraphBuilder`, the symbolic expression
  engine, and the kernel / shape-inference dispatch tables) but ships **no** concrete
  operators. The dispatch tables start empty and are filled by the
  extension libraries below.
- `onnx_light::lib_onnx_manipulations` – graph and model manipulation utilities.
- `onnx_light::lib_onnx_op` – lightweight `LightOpSchema` registrations for
  ONNX operator domains, with no shape inference.
- `onnx_light::lib_onnx_lib` – full ONNX-compatible schemas (with history),
  checker, inliner, shape inference and version converter.
- `onnx_light::lib_onnx_shape` – shape-inference and peak-memory registrations.
- `onnx_light::lib_onnx_patterns` – standard graph rewrite patterns.
- `onnx_light::lib_onnx_kernels` – C++ kernels used to generate the backend
  test outputs and to evaluate models with the reference runtime.
- `onnx_light::lib_onnx_backend_test` – C++ backend test infrastructure and cases.
- `onnx_light::lib_onnx_gradient` – ONNX graph differentiation.

`onnx_core` only implements the mechanisms: the actual operator schemas,
kernels, shape-inference and peak-memory functions are **registered** into
the shared dispatch tables owned by `onnx_core` by the extension libraries
(`onnx_op`, `onnx_shapes`, `onnx_kernels`, ...) through their
`Register*Functions()` entry points. This keeps the extensions
independent from each other while sharing the same core engine.

## Kernels and Backend Tests

- Each operator has a corresponding runtime implementation in C++,
  it is used to generate the C++ output of the backend tests.
- Fully written in C++, it can be used in any language.
- Outputs are always generated with a C++ kernel.
- The kernels can be used without the backend tests.

## Runtime, Optimization and Gradients

- **Reference runtime** – the kernels double as a self-contained C++ runtime
  for the ONNX operator set, so a model can be evaluated in C++ or from Python
  without a third-party runtime. A `RuntimeSession` parses a model once, builds
  an execution plan and can then be run repeatedly on runtime `Tensor` inputs.
- **Graph optimization** – a model is optimized by repeatedly matching small
  `PatternOptimization` subgraphs and replacing them with a simplified
  equivalent. Patterns are implemented in C++ and registered into a shared
  dispatch table so a downstream project can add its own; every applied rewrite
  is recorded and can be replayed.
- **Gradients** – gradients of an ONNX graph can be computed and used to train
  a model.
- **Encrypted save / load** – models can be encrypted with legacy, unauthenticated
  AES-256-CBC (`ONNXCRY1`), ChaCha20-Poly1305 (`ONNXCRY2`), or AES-256-GCM
  (`ONNXCRY3`). Prefer either authenticated format for new files. All use PBKDF2-HMAC-SHA256
  key derivation, and saved to a single self-contained `.onnxc` file or
  serialized to an in-memory `bytes` object.

## Software Bill of Materials (SBOM)

A [CycloneDX 1.7](https://cyclonedx.org/) Software Bill of Materials is shipped
at the root of the repository as [`sbom.cdx.json`](sbom.cdx.json) and is also
included in the source distribution. It lists the third-party components
bundled into the built artifacts, including `nanobind` for the Python bindings
and GGML IQ codebooks for quantized tensor decoding. The file is validated
against the CycloneDX 1.7 schema by the [`SBOM`](.github/workflows/cq_sbom.yml)
GitHub Actions workflow.

Full and reduced Python wheels embed this inventory under `.dist-info/sboms/`.
The embedded SBOM identifies the distribution by its package name and full
version from the wheel metadata; the reduced wheel's build tag is not part of
that version. Wheel build workflows validate the embedded SBOM before upload.

## Vulnerability Exploitability eXchange (VEX)

The [`.vex/`](.vex/) directory contains [OpenVEX](https://openvex.dev/)
statements for dependency vulnerabilities assessed as not affecting onnx-light.
The protobuf statement concerns the onnx-light package only: protobuf is not a
runtime dependency, and onnx-light does not parse protobuf JSON. If your
application uses protobuf directly (including through optional development
dependencies), assess that usage separately. The SBOM workflow validates these
statements against the OpenVEX schema.

## Getting started

The Python package requires Python 3.12 or later. Download a wheel for your
platform from [GitHub Releases](https://github.com/xadupre/onnx-light/releases),
or build from a source checkout. Source builds require CMake 4.0 or later
and a C++20 compiler.

For development, install the package in editable mode:

```bash
pip install -e .[dev] -v
```

Or build the extensions directly into the checkout without an editable install
(requires setuptools, NumPy, and nanobind to be available):

```bash
python setup.py build_ext --inplace
```

The `setup.py build_ext --inplace` command refuses to run when an editable
`onnx-light` installation points to another source tree, or when an import hook
left behind by a removed installation is still present, because such a hook
hides the extensions built in the current source tree. An editable installation
of the current source tree is fine. Uninstall the conflicting one with
`python -m pip uninstall onnx-light`; the error reports every location that must
be removed.

`setup.py build_ext` configures CMake with `-DCMAKE_BUILD_TYPE=Release` by
default (unless `CMAKE_ARGS` already sets `CMAKE_BUILD_TYPE`).
By default, it builds the Python extensions and their native libraries,
without rebuilding C++ test executables from the same CMake tree.
``--cpp-tests`` builds the C++ unit tests and runs them with ``ctest --verbose``.

To speed up compilation with multiple threads, pass `--parallel` (or `-j`) with
the number of jobs:

```bash
python setup.py build_ext --inplace --parallel 8
```

Without `--parallel`, `python setup.py build_ext` uses
`CMAKE_BUILD_PARALLEL_LEVEL` if set to a positive integer, or the CPU count
otherwise.

Alternatively, when installing with pip, you can control parallel builds using
the ``CMAKE_BUILD_PARALLEL_LEVEL`` environment variable:

```bash
CMAKE_BUILD_PARALLEL_LEVEL=8 pip install -e .[dev] -v
```

Run a quick check:

```bash
python -c "import onnx_light; print(onnx_light.__version__)"
```

The release version is defined in `onnx_proto/cmake/onnx_light_version.h`.
Python package metadata and CMake package versions derive from this file.

After installing the package, run `onnx-light --help` to see the CLI commands,
or run `onnx-light show model.onnx` to inspect a model.

Build and run the C++ unit tests from a source checkout:

With `pip install`:

```bash
pip install -C build-dir=build -C cmake.build-type=Debug -C cmake.define.ONNX_LIGHT_BUILD_TESTS=ON -e .[dev] -v
ctest --test-dir build --verbose
```

With `setup.py`, `--cpp-tests` builds the C++ unit tests and runs them with
`ctest --verbose` in one step, showing output even for passing tests and
reporting the total number of skipped GoogleTest cases:

```bash
python setup.py build_ext --inplace --build-temp build --cpp-tests
```

The Python extensions are built in place *before* the C++ unit tests are
built and run.

On multi-config generators such as Visual Studio, add the matching
configuration to `ctest`: use `-C Debug` when the build was configured with
`cmake.build-type=Debug`, and `-C Release` after `python setup.py build_ext
--cpp-tests`.

Load a model with parallel tensor parsing:

```python
import onnx_light.onnx

model = onnx_light.onnx.load("model.onnx", num_threads=4)
print(model.ir_version)
```

## Using onnx_light as a C++ library

### Installing the C++ library

Build and install the static libraries and headers to a local prefix
(Python extension not required):

```bash
cmake -S . -B build-install \
  -DCMAKE_BUILD_TYPE=Release \
  -DONNX_LIGHT_BUILD_PYTHON=OFF \
  -DCMAKE_INSTALL_PREFIX="$PWD/install"
cmake --build build-install
cmake --install build-install
```

This installs:
- Static libraries under `<prefix>/lib` (or the platform's configured library directory)
- Public C++ headers under `<prefix>/include`
- CMake package config files under `<prefix>/lib/cmake`

Add `-DONNX_LIGHT_BUILD_KERNELS=OFF` to omit the runtime kernels, backend
tests, and gradient libraries while retaining the proto, schema, shape, and
optimization libraries.

### Using `find_package(onnx_light)` in your project

Once installed, any CMake project can locate and link the library with:

```cmake
find_package(onnx_light REQUIRED)
target_link_libraries(my_target PRIVATE onnx_light::lib_onnx_lib)
```

If the code only needs protobuf-compatible message parsing/serialization and does
not need operator schemas, checker, or shape inference, it can link against the
lighter ``onnx_proto::lib_onnx_proto`` target instead:

```cmake
find_package(onnx_light REQUIRED)
target_link_libraries(my_target PRIVATE onnx_proto::lib_onnx_proto)
```

If the code needs lightweight math operator schemas without shape inference, it
can link against ``onnx_light::lib_onnx_op`` and query
``onnx_op::math::GetAllOnnxOpMathSchemasWithHistory()``.

Pass `-DCMAKE_PREFIX_PATH=<prefix>` when configuring your project if the
library was installed to a non-standard prefix.
