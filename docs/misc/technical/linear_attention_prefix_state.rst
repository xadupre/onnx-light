.. Copyright (c) ONNX Project Contributors
   SPDX-License-Identifier: Apache-2.0

Recovering the state of an accepted LinearAttention prefix
==========================================================

When an opset-29 ``LinearAttention`` call verifies ``T`` candidate tokens
but accepts only the first ``a``, the next call needs the state after
exactly ``a`` updates, not necessarily the final ``present_state``.

Request the optional third output, ``states``. It contains the state
after each update and has shape ``[B, T, H_v, d_k, d_v]``. Supply
``past_state`` explicitly (zeros for a fresh sequence) to make the
zero-token state available and to give it the same element type as
``states``. Prepend it along the token axis:

.. code-block:: text

    initial = Unsqueeze(past_state, axes=[1])
    trajectory = Concat<axis=1>(initial, states)

Now ``trajectory[:, 0]`` is the initial state, and
``trajectory[:, T]`` is ``present_state``. For a shared acceptance
count, use ``Gather<axis=1>(trajectory, accepted)`` with an ``int64``
scalar. For one count per batch row, use
``GatherND<batch_dims=1>(trajectory, Unsqueeze(accepted, axes=[1]))``
with ``accepted`` of shape ``[B]``. Both produce
``[B, H_v, d_k, d_v]``. Using a vector of counts with ``Gather`` would
instead select every count for every row.

Keep counts in ``[0, T]``; negative gather indices count from the end.
For ``T = 0``, only the initial state is available. The attention output
is causal, so the accepted prefix of that output does not need to be
recomputed.

A runtime can avoid materializing the full state trajectory by replaying
only the accepted updates from ``past_state`` after it knows the counts.
This is valid only if all uses of ``states`` can be satisfied by the
selected states; it cannot discard a trajectory that the graph exposes.
Replay must preserve the update rule, head mapping, accumulation
precision, update order, and casts at the output boundary. In particular,
using a rounded state snapshot for an intermediate update or attempting
to invert rejected updates can change the result.

See the `upstream ONNX technical note
<https://onnx.ai/onnx/technical/linear_attention_prefix_state.html>`_
for the update equations and a worked example.
