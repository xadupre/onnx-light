arena_retention
===============

``ArenaRetention`` decides how much freed memory an arena keeps for reuse. The
CPU ``ExecutionArena`` and ``IOArena`` and the GPU ``DeviceArena`` share it:

* ``kUnbounded`` (default) keeps every freed buffer, like onnxruntime;
* ``kFixed`` keeps at most a fixed number of bytes;
* ``kShrinkAfterRun`` releases every free buffer when the outermost run ends,
  like onnxruntime's arena shrinkage;
* ``kRunPeak`` sets the cap, when a run ends, to the capacity that run held
  beyond what was live when it started.

``RuntimeSession`` brackets every run with ``BeginRun`` and ``EndRun`` on each
arena of the context (``ArenaRunScope``); nested runs count once.
``ArenaRetentionState`` holds the bookkeeping shared by the arenas.

.. doxygenfile:: onnx_core/runtime/memory/arena_retention.h
   :project: onnx-light
