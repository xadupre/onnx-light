.. _l-design-arenas:

Buffer-reuse arenas
===================

The runtime allocates tensor storage through two buffer-reuse arenas instead of
calling the system allocator for every result. The arenas remove repeated
allocation and page-fault costs without weakening the ownership guarantees of
zero-copy NumPy outputs. The detailed implementation plan and the pull requests
that delivered it are recorded in :ref:`l-next-steps-buffer-reuse-arena`.

Two buffer lifetimes
++++++++++++++++++++

A value produced during a run has one of two lifetimes, and each lifetime maps
to its own arena:

* **execution buffers** hold intermediate node results and kernel workspaces.
  They can be reused as soon as the execution plan reaches their last use;
* **I/O buffers** cross the runtime boundary. An output exposed as a NumPy array
  cannot be reused until that array is destroyed.

Treating both categories as one free list obscures when a buffer is actually
reusable and can lead either to dangling NumPy arrays or to unnecessarily pinned
execution memory. The two lifetimes therefore require separate ownership,
retention policies, and accounting.

The two arenas
++++++++++++++

:cpp:class:`ExecutionArena`
  Allocates node intermediates and other run-local temporary results. The
  execution plan returns a buffer at its last use, after which the arena may
  immediately reuse it.

:cpp:class:`IOArena`
  Allocates graph outputs and any owned input staging buffers. An output
  allocation remains live while Python, another API consumer, or an explicit
  I/O binding holds it. It returns to the I/O arena only when the last external
  owner releases it.

These arenas manage host memory. A context running on a GPU replaces both with
one :cpp:class:`DeviceArena` (see :doc:`../../api/cpp/onnx_core/runtime/device_arena`):
outputs and temporaries are allocated from it, released blocks return to its
free lists, and the runtime has no path to allocate device memory outside it.
GPU dispatch uses a device-specific kernel or an explicitly registered
device-agnostic kernel; it does not fall back to the CPU registry.
Device-agnostic view kernels share device storage when the operation permits a
view, and reject operations that would need host access to that storage.
Set ``allow_host_tensors`` on an arena-backed context to supply CPU control
inputs (such as reshape targets and axes) and receive CPU ``Shape`` and ``Size``
results. The option permits mixed residency without transferring any tensor.
Both arenas belong to one root runtime-context hierarchy and are shared by its
functions and subgraphs. Their retained storage survives
:cpp:func:`RuntimeContext::Clear` and repeated calls to ``Run`` on that context,
so pages materialized during warm-up remain available to later runs. A
short-lived invocation may instead own the arenas: exported I/O leases then keep
its I/O arena alive after the invocation context is destroyed, while its
execution arena disappears with the invocation.
The execution arena has the fixed slot count computed by the execution plan.
The bound covers two slots per stable value, two workspace/state slots per
operand of the widest node in the root, nested graphs, or model-local
functions, and any temporary slot declared by peak-memory metadata. This keeps
the arena fixed during one plan's execution while covering kernels, such as
Attention and recurrent operators, that hold several internal tensors at once.
If one context is later reused with an unrelated plan requiring a larger fixed
arena, the context installs another plan-sized arena and retains the previous
arena until the context is destroyed. This context-lifetime retention keeps
allocation-owner pointers valid for tensors that may still reference an older
arena.
The I/O arena starts from that plan-sized capacity but grows stable slots when
all existing slots are live or leased: the number of externally retained
outputs and nested sequence tensors is runtime-dependent and cannot be bounded
by the number of ONNX value names.

Movable allocation handle
+++++++++++++++++++++++++

A bare ``RawBuffer *`` is not a sufficient cross-boundary ownership token, so the
arenas hand out an :cpp:class:`AllocationHandle` that carries:

* the buffer pointer;
* its owning arena;
* its logical size and retained capacity;
* an explicit operation for returning the allocation exactly once.

A :cpp:class:`Tensor` owns this handle while the value is internal. Moving a
tensor moves the handle. Destroying or replacing the tensor returns the handle
to its arena unless ownership has been transferred to an external consumer.

An I/O allocation exported for external ownership is pinned by a
reference-counted :cpp:class:`IOLease`. The lease keeps the buffer live and the
:cpp:class:`IOArena` alive on its own, so destroying the runtime before an older
NumPy array does not leave a capsule with a dangling arena pointer.

Allocation routing
++++++++++++++++++

The runtime chooses the arena from the value's role, not merely from the
operator that creates it:

* graph outputs are allocated from the I/O arena;
* intermediate node outputs are allocated from the execution arena;
* temporary kernel workspaces are allocated from the execution arena;
* borrowed inputs allocate nothing;
* copied or converted inputs are allocated from the I/O arena.

The kernel does not decide whether one of its outputs is final. That information
belongs to the graph/session layer. Before each node's kernel runs,
:cpp:class:`RuntimeSession` records the allocation role of each output *slot* by
comparing ``node.output(slot)`` with the names declared by
``GraphProto::output``. A kernel then requests storage for a slot through the
slot-aware :cpp:func:`RuntimeContext::MakeOutputTensor` overload, and
:cpp:func:`RuntimeContext::AllocatorForOutput` resolves that slot to its final
arena. A kernel workspace has the opposite requirement to a declared output: it
must stay in the execution arena even when the node is routed to the I/O
allocator, so :cpp:func:`RuntimeContext::MakeTemporaryTensor` always allocates
from :cpp:func:`RuntimeContext::execution_allocator`.

Because each output is materialized directly in its final arena, a mixed-output
node — one that produces at least one declared output alongside an intermediate
— needs no promotion copy: its declared outputs go to the I/O arena and its
intermediates to the execution arena without migration.

.. code-block:: text

      GraphProto::output names
                  |
                  v
    ExecutionPlan: (node, output slot) -> allocation role
                  |
                  v
    kernel asks for output slot N
                  |
                  +-- execution role --> ExecutionArena
                  |
                  `-- I/O role -------> IOArena

Subgraphs and functions follow the same rule relative to their caller. Values
that remain internal use the caller's shared execution arena. Only values
crossing the root runtime boundary use the shared I/O arena and can be leased
without copying. String outputs own their string payload directly instead of
retaining an irrelevant raw-buffer allocation.

Export to NumPy
+++++++++++++++

Exporting an allocator-backed output transfers its allocation handle out of the
tensor and into the NumPy owner capsule. :cpp:func:`IOArena::ExportHandle` turns
a live buffer into an :cpp:class:`AllocationHandle` backed by an
:cpp:class:`IOLease`, so the capsule owns the allocation itself, not the whole
:cpp:class:`RuntimeContext`. Therefore:

* :cpp:func:`RuntimeContext::Clear` may remove the tensor entry without
  invalidating an older NumPy array;
* a subsequent run cannot overwrite a buffer still referenced by Python;
* destroying the array returns the buffer to the I/O arena for a later run;
* multiple arrays from different runs may coexist safely.

Reuse and retention policy
++++++++++++++++++++++++++

Each arena maintains its own retained free lists:

* it uses bucketed capacities so allocation does not scan every free buffer;
* it chooses the smallest available bucket that satisfies the request;
* it preserves capacity when resizing a reused buffer;
* it allocates new storage only when no suitable free buffer exists;
* it bounds retained capacity through a per-arena retention cap and evicts the
  least-recently-freed buffers when the cap is exceeded;
* it exposes ``Trim`` to release retained free-buffer storage on demand.

Every arena (``ExecutionArena``, ``IOArena`` and ``DeviceArena``) chooses its
cap through the shared ``ArenaRetention`` policy: ``kUnbounded`` keeps every
freed buffer (the default, as in onnxruntime), ``kFixed`` keeps a fixed number
of bytes, ``kShrinkAfterRun`` releases every free buffer when the outermost run
ends, and ``kRunPeak`` sets the cap to the capacity the previous run held
beyond what was live when it started. ``kFrozen`` keeps every buffer and
refuses any new allocation or resize: a request that no retained buffer can
serve throws, without calling the backend. Use it after a warmup, once the
arenas hold what the steady state needs. ``RuntimeSession`` calls ``BeginRun`` and
``EndRun`` on each arena of the context around every run, and nested runs only
count once. When a larger plan replaces the execution arena, the new arena keeps
the policy of the old one.

Separate caps matter: a burst of externally retained outputs must not evict
useful execution buffers, and a large workspace spike must not consume the
memory budget intended for repeated outputs. Live and leased buffers are never
evicted, so trimming and eviction only give back capacity that is currently
idle.

Accounting
++++++++++

Memory is reported by arena and by state:

``LiveExecutionSize``
  Bytes currently owned by live intermediate results and workspaces.

``RetainedExecutionSize``
  Capacity of free buffers retained by the execution arena.

``LiveIOSize``
  Bytes owned by live graph outputs, exported arrays, and owned input staging
  buffers.

``RetainedIOSize``
  Capacity of free buffers retained by the I/O arena.

Peak counters exist for both live categories. Retained capacity is never
presented as live tensor memory.

Correctness invariants
++++++++++++++++++++++

The design preserves the following invariants:

1. A buffer belongs to exactly one arena.
2. A live allocation is owned by exactly one tensor, binding, or external lease.
3. A buffer appears on a free list only after its last owner releases it.
4. Clearing a runtime context cannot invalidate an exported output.
5. A new run cannot reuse storage pinned by an output from an older run.
6. Borrowed input memory is never inserted into an arena free list.
7. Transferring an allocation between owners does not move or copy its bytes.

Design points
+++++++++++++

Why the execution arena cannot grow in place
  :cpp:class:`ExecutionArena` stores its slots in a fixed
  ``std::vector<RawBuffer>`` and ``Free`` recovers the slot index from the
  buffer pointer by pointer arithmetic (``SlotIndex``). Growing the vector
  would move the slots and invalidate the ``RawBuffer *`` held by live
  tensors. :cpp:func:`RuntimeContext::BindExecutionPlan` therefore installs a
  larger arena instead of growing the current one.

Capacity is a slot count, not bytes
  Each ``RawBuffer`` owns its own heap storage, so byte sizes already grow per
  buffer. ``ExecutionPlan::arena_capacity()`` only bounds the number of slots
  needed at once. Model-local function call sites are counted as if they were
  inlined, so a replacement is rare in practice.

Arena replacement copies nothing
  Live tensors stay in their ``RawBuffer`` and keep a raw pointer to their
  owning arena (``Tensor::allocation_owner()``). They free directly into that
  arena and the new arena does not route anything. The costs are:

  * the retired arena stops caching (``ExecutionArena::Retire`` and
    ``StopCaching``), so its retained warm buffers are lost;
  * retired arenas stay in ``retired_execution_arena_owners_`` until the
    context is destroyed, because tensors do not keep them alive.

Contrast with the I/O arena
  :cpp:class:`IOArena` already grows in place. It stores its slots in a
  ``std::deque<RawBuffer>``, which keeps slot addresses stable, and finds the
  slot on ``Free`` through a ``std::unordered_map<RawBuffer *, size_t>``.

Threading model
  In the default CPU path, the root :cpp:class:`RuntimeContext` shares its
  execution and I/O arenas with nested contexts. Neither arena uses a mutex.
  Concurrent runs use independent sessions and root contexts, avoiding arena
  lock contention but potentially duplicating retained buffers. Retention is
  unbounded by default; a fixed cap limits retained free storage per arena.

Local functions
  ``ModelLocalFunctionKernel`` runs the function body on the caller's context:
  there is no per-function arena. Its :cpp:class:`RuntimeSession` (plan and
  kernels) is cached per call site across runs.

Comparison with onnxruntime's BFCArena
++++++++++++++++++++++++++++++++++++++

onnxruntime manages CPU memory with ``BFCArena``
(``onnxruntime/core/framework/bfc_arena.{h,cc}``).

.. list-table::
   :header-rows: 1
   :widths: 16 42 42

   * - Aspect
     - onnx-light ``ExecutionArena``
     - onnxruntime ``BFCArena``
   * - Unit managed
     - slots, each with independent heap storage
     - byte chunks sub-allocated in large regions
   * - Growth
     - replaces the arena (execution) or grows a ``deque`` (I/O)
     - ``Extend`` adds a region (``kNextPowerOfTwo`` or ``kSameAsRequested``)
       and never moves existing ones
   * - Pointer to owner on free
     - pointer arithmetic (execution) or hash map (I/O)
     - binary search over sorted regions (``RegionManager::RegionFor``)
   * - Fragmentation
     - no coalescing; oversized buffers may be reused. If no free buffer fits,
       the arena uses an unused slot if available, or grows the largest
       undersized free buffer if one exists
     - adjacent free chunks are coalesced
   * - Memory return
     - retention cap, LRU eviction, ``Trim``, run-based policies
     - regions are kept until allocator destruction unless ``Shrink`` releases
       eligible regions with no live chunks
   * - Locking
     - none (arena per context)
     - ``std::mutex`` on every allocation and free
   * - Sharing
     - per context; functions and subgraphs share the caller's arenas
     - per session/allocator; local functions inlined at load, subgraphs
       reuse the parent allocators

When each design is preferable
  * **Stable shapes**: when the retention policy keeps warm buffers, the
    onnx-light slot design can reuse them across runs without arena locking
    or byte-range sub-allocation. A reused buffer can retain more capacity
    than the request needs.
  * **Dynamic shapes or KV-cache growth**: buffers of changing sizes can leave
    uncoalesced free slots of the wrong size, where ``BFCArena`` coalesces
    adjacent chunks and splits regions more flexibly.
  * **Many concurrent requests**: per-context arenas avoid lock contention
    but duplicate retained memory; a shared ``BFCArena`` pays a mutex per
    allocation and free but pools memory across requests.

Possible follow-up
  The execution arena could grow in place, either with chunked slot blocks
  located by binary search (as ``RegionManager`` does) or with the I/O arena's
  ``deque`` plus hash map. This would avoid replacing the arena and losing its
  warm buffers, at the cost of a slower ``Free`` (search or hashing instead of
  pointer arithmetic) and more complex slot bookkeeping.
