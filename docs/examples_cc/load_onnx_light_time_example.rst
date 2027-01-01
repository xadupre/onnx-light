.. _l-cpp-load-onnx-light-time-example:

Standalone C++ example: load an ONNX file with onnx_light
=========================================================

This page documents ``examples/load_onnx_light_time``
(`view on GitHub <https://github.com/xadupre/onnx-light/tree/main/examples/load_onnx_light_time>`_),
a self-contained CMake
project that demonstrates how to consume *onnx-light* as an installed C++
library, repeatedly load an ONNX file, and print timing statistics together
with a summary of the model.

Step 1 – Install the C++ library
---------------------------------

From the *onnx-light* repository root, build and install the libraries
and their public headers.  The Python extension is not required:

.. code-block:: bash

    cmake -S . -B build-install \
          -DCMAKE_BUILD_TYPE=Release \
          -DONNX_LIGHT_BUILD_PYTHON=OFF \
          -DCMAKE_INSTALL_PREFIX=/usr/local
    cmake --build  build-install
    cmake --install build-install

The install step places:

* the ``lib_onnx_proto`` and ``lib_onnx_lib`` shared libraries into
  ``<prefix>/lib`` (DLLs into ``<prefix>/bin`` on Windows)
* All public C++ headers under ``<prefix>/include/onnx_light``
* CMake package config files under ``<prefix>/lib/cmake/onnx_light``

Step 2 – Build the example
---------------------------

Point ``CMAKE_PREFIX_PATH`` at the install prefix chosen above:

.. code-block:: bash

    cmake -S examples/load_onnx_light_time -B build-load-onnx-light-time \
          -DCMAKE_BUILD_TYPE=Release \
          -DCMAKE_PREFIX_PATH=/usr/local
    cmake --build build-load-onnx-light-time

Step 3 – Run the example
-------------------------

.. code-block:: bash

    ./build-load-onnx-light-time/load_onnx_light_time path/to/model.onnx 10 4

To measure the shared-buffer external-data path directly from C++, pass the
optional ``nocopy`` mode on a model that uses external tensor data:

.. code-block:: bash

    ./build-load-onnx-light-time/load_onnx_light_time path/to/model.onnx 10 1 nocopy

Example output:

.. code-block:: text

    Loaded: path/to/model.onnx
      File size (MB)   : 42.000
      Iterations       : 10
      Num threads      : 1
      Copy mode        : default
      Touch pages      : false
      Total load (ms)  : 53.210
      Average load (ms): 5.321
      Median load (ms) : 5.300
      Min load (ms)    : 5.002
      Max load (ms)    : 5.889
      Std load (ms)    : 0.250
      IR version       : 9
      Producer name    : my_framework
      Graph name       : my_graph
      Nodes            : 42
      Inputs           : 2
      Outputs          : 1
      Initializers     : 10

CMakeLists.txt
--------------

The example CMake project uses ``find_package`` to locate the installed
library and links against the exported ``onnx_proto::lib_onnx_proto`` target.
That is enough here because the example only parses protobuf-compatible model
messages and does not need operator-aware APIs:

.. code-block:: cmake

    cmake_minimum_required(VERSION 4.0)
    project(load_onnx_light_time LANGUAGES CXX)

    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)

    find_package(onnx_light REQUIRED)

    add_executable(load_onnx_light_time main.cc)
    target_link_libraries(load_onnx_light_time PRIVATE onnx_proto::lib_onnx_proto)

main.cc
--------

The program opens the ONNX file with :cpp:class:`onnx_light::utils::MmapFileStream`
(the default fast path) or :cpp:class:`onnx_light::utils::FileStream` (for the
``nocopy`` mode), parses it with :cpp:func:`onnx_light::ParseModelProtoFromStream`,
reports parse-time statistics from repeated in-process iterations, and prints
model metadata. File-not-found and parse errors are caught and reported to
``stderr``. Before timing, the program tunes the glibc allocator
(``mallopt(M_TRIM_THRESHOLD, -1)`` and ``mallopt(M_MMAP_MAX, 0)``) so that the
large per-tensor ``raw_data`` buffers freed at the end of each iteration are
kept in the allocator arena for reuse instead of being returned to the OS.
Without this, every iteration re-``mmap``\ s those buffers and pays the
kernel's page zero-fill cost on first touch, which dominates the measurement
and makes the short-lived executable look several times slower than the
equivalent in-process Python loop (whose long-lived heap already retains the
freed blocks). A warm-up iteration is also executed before timing to avoid
cold-cache effects. An abbreviated illustration of the core parse-and-print
pattern:

.. code-block:: cpp

    #include "onnx.h"
    #include "onnx_helper.h"
    #include "stream.h"

    #include <iostream>
    #include <string>

    namespace onnx_light = ONNX_LIGHT_NAMESPACE;

    int main(int argc, char *argv[]) {
      if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <model.onnx>\n";
        return 1;
      }

      const std::string file_path = argv[1];

      onnx_light::ModelProto model;
      try {
        onnx_light::utils::MmapFileStream stream(file_path);
        onnx_light::ParseOptions opts;
        onnx_light::ParseModelProtoFromStream(model, stream, opts);
      } catch (const std::exception &e) {
        std::cerr << "Error loading '" << file_path << "': " << e.what() << "\n";
        return 1;
      }

      std::cout << "Loaded: " << file_path << "\n";

      if (model.has_ir_version())
        std::cout << "  IR version       : " << model.ref_ir_version() << "\n";
      if (model.has_producer_name())
        std::cout << "  Producer name    : " << model.ref_producer_name() << "\n";

      if (model.has_graph()) {
        const onnx_light::GraphProto &graph = model.ref_graph();
        std::cout << "  Graph name       : " << graph.ref_name() << "\n";
        std::cout << "  Nodes            : " << graph.ref_node().size() << "\n";
        std::cout << "  Inputs           : " << graph.ref_input().size() << "\n";
        std::cout << "  Outputs          : " << graph.ref_output().size() << "\n";
        std::cout << "  Initializers     : " << graph.ref_initializer().size() << "\n";
      }

      return 0;
    }

Key API types
-------------

:cpp:class:`onnx_light::utils::MmapFileStream`
    Memory-mapped binary input stream.  Used as the default stream for fast
    single-file loads; falls back to a ``FileStream``-backed path when
    ``no_copy=true`` is requested.  Also serves as the base class for the
    external-data stream :cpp:class:`onnx_light::utils::TwoFilesStream`.

:cpp:class:`onnx_light::ParseOptions`
    Controls parsing behaviour.  Set ``num_threads = N`` (with ``N > 1``,
    or a negative value to use the number of CPU cores) to enable parallel
    tensor loading across *N* threads
    (useful for large models with many initializers).

:cpp:func:`onnx_light::ParseModelProtoFromStream`
    Parses the binary protobuf stream into a :cpp:class:`onnx_light::ModelProto`.
    Handles both single-file models and models with external data (via
    :cpp:class:`onnx_light::utils::TwoFilesStream`).

:cpp:class:`onnx_light::ModelProto`
    Top-level ONNX model container.  Access the embedded graph with
    ``model.ref_graph()`` (returns :cpp:class:`onnx_light::GraphProto`).

See also
--------

* :ref:`l-api-onnx-onnx-proto-stream` – full reference for ``FileStream``,
  ``StringStream``, and write streams.
* :ref:`l-api-onnx-onnx-proto-onnx-helper` – ``ParseModelProtoFromStream`` and related helpers.
