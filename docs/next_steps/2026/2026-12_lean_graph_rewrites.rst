.. _l-next-steps-lean-graph-rewrites:

Lean representation and proofs for graph rewrites
=================================================

:Date: 2026-12

**discussion**

Objective
+++++++++

Document a small subset of ONNX semantics in Lean 4 and prove that selected
onnx-light rewrites preserve it. Check concrete edits emitted by the C++
optimizer against the same contracts. Keep the Lean project independent of
the normal C++ and Python builds.

Representation and numerical contract
++++++++++++++++++++++++++++++++++++++

Represent a tensor by its element type, shape, and a function from valid
indices to elements. Represent a graph by an ordered list of nodes, with explicit
inputs, outputs, attributes, and operator versions. Give supported operators
executable shape and evaluation rules. Distinguish invalid inputs from features
that the formal model does not yet support.

Begin with structural operators whose semantics move elements without doing
arithmetic. Represent floating-point elements by their bit patterns so a proof
can require preservation of signed zeros, infinities, NaN encodings, and
subnormals. Use bit equality here, not floating-point comparison or a tolerance.

For arithmetic rewrites, document the element formats, rounding, overflow,
underflow, and treatment of special values before making an IEEE 754 claim.
Record separately whether a rule is bit-exact, exact under stated preconditions
and an explicit notion of equality, approximate with a stated error bound, or
not verified. A proof over the reals is not a floating-point proof. For example,
``x * 0 -> 0`` is invalid for an infinite ``x``.

Implementation sequence
+++++++++++++++++++++++

1. **Formal model and pilot proof.** Add a standalone Lake project with a
   pinned Lean toolchain. Define ``Transpose`` and prove that composing two
   valid permutations gives the same output shape and maps every output index
   to the same input index. Cover cancellation as the case where the composed
   permutation is the identity. Generate reference documentation from the
   definitions and theorem statements.
2. **Check concrete rewrites.** Export the supported graph fragment and the
   corresponding edit from ``RewritingProto``. Check the original nodes, their
   dependencies, the replacement, and the values visible to outside consumers
   before applying the theorem. Reject invalid edits and report unsupported
   edits as unverified. A pattern name in the record is not proof that the
   matcher checked the right conditions.
3. **Run targeted conformance tests.** Exercise the real C++ matcher and replay
   path. Use non-symmetric shapes and distinct element values to expose index
   errors, and explicit floating-point encodings to check signed zeros,
   infinities, NaNs, and subnormals. Include rank-zero and zero-sized tensors
   where supported, and edits with invalid permutations or invalid wiring.
   Run the Lean build and fixture checks in a separate CI job.
4. **Extend coverage incrementally.** Add a table mapping supported patterns
   to their theorem, numerical contract, and C++ tests. Start with structural
   patterns; add arithmetic only after specifying the required semantics and
   confirming that the matcher enforces the theorem's preconditions.

Acceptance criteria
+++++++++++++++++++

The pilot is complete when Lean checks the double-transpose theorem without
``sorry``, the checker accepts a real optimizer edit and rejects an edit with
an incorrect permutation, and C++ tests confirm bit-for-bit preservation of the
tested special values. The proof covers the stated semantics and checked edit,
not the correctness of the C++ kernels, all ONNX operators, or all backends.
