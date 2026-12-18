expressions.h
=============

Symbolic dimension-expression utilities for ONNX shape inference.

Provides a lightweight AST-based library for parsing, simplifying,
evaluating, and renaming symbolic shape expressions such as those produced
during ONNX shape inference (e.g. ``"2*batch//batch"`` → ``"batch"``).

See :doc:`/api/python/onnx_core/expressions` for the Python interface.
Use :doc:`dimension_types` when only dimension values or cache types are needed.

.. doxygenfile:: onnx_core/expressions/expressions.h
   :project: onnx-light
