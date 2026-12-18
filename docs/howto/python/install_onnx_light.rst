.. _l-howto-install-onnx-light:
.. _l-howto-install-onnx-light-python:

How to install *onnx-light*
===========================

This guide covers the Python interface. For the other language, see
:doc:`../cpp/install_onnx_light`.

This page covers *onnx-light* installation for Python, including local
development, faster builds, and basic post-install validation.

Common install patterns
-----------------------

Install for local development
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^


.. code-block:: bash

    pip install -e .[dev] -v

To build the extensions from a source checkout without installing the Python
package into ``site-packages``, run:

.. code-block:: bash

    python setup.py build_ext --inplace --build-temp build/temp

This command compiles and links the extensions and places them in the source
tree.

Speed up the build
^^^^^^^^^^^^^^^^^^


.. code-block:: bash

    CMAKE_BUILD_PARALLEL_LEVEL=8 pip install -e .[dev]

For an in-place build, use ``python setup.py build_ext --inplace --parallel 8``.

.. _l-python-build-without-optimizations:

Disable C++ optimization for local development
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

With GCC or Clang on Linux, pass CMake options to ``setup.py`` through
``CMAKE_ARGS``. To shorten local compile times, keep the Release configuration
and ``-DNDEBUG``, but replace ``-O3`` with ``-O0``:

.. code-block:: bash

    CMAKE_ARGS='-DCMAKE_CXX_FLAGS_RELEASE="-O0 -DNDEBUG"' \
        python setup.py build_ext --inplace --build-temp build/temp

CMake saves the flags in the build directory's cache. Unsetting ``CMAKE_ARGS``
does not restore the previous flags. To switch back to the standard Linux
Release flags for performance testing, rerun with
``CMAKE_ARGS='-DCMAKE_CXX_FLAGS_RELEASE="-O3 -DNDEBUG"'`` and the same
``--build-temp``. Switching flags causes affected C++ objects and precompiled
headers to be rebuilt.

Verify the install
^^^^^^^^^^^^^^^^^^


.. code-block:: bash

    python -c "import onnx_light; print(onnx_light.__version__)"

Load a model with the proto-only target
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^


.. code-block:: python

    import onnx_light.onnx as onnxl

    model = onnxl.load("model.onnx")

Notes
-----

* Python editable installs pull build dependencies from ``pyproject.toml`` and
  build the extension in place for local development.
* The C++ install flow exports CMake targets under ``onnx_light::...`` and does
  not require building the Python extension when
  ``-DONNX_LIGHT_BUILD_PYTHON=OFF`` is set.
* If the C++ library is installed to a non-standard prefix, configure the
  downstream project with ``-DCMAKE_PREFIX_PATH=<prefix>`` before calling
  ``find_package(onnx_light REQUIRED)``.
* Use ``onnx_light::lib_onnx_lib`` for higher-level ONNX features such as checker,
  shape inference, or version conversion. Use
  ``onnx_proto::lib_onnx_proto`` when the downstream code only needs proto
  parsing and serialization.

See also
--------

* :ref:`l-design-cpp-linking`
* :ref:`l-howto-load-save-onnx-files-python`
* :ref:`l-cpp-load-onnx-light-time-example`
