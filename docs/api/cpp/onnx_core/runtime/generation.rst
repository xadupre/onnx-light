generation
==========

Pause and resume
----------------

``GenerationState`` is opt-in. Ordinary ``Generate`` calls remain independent.
For a model with graph-declared persistent bindings, the first invocation
prefills the prompt and later invocations process only the pending token:

.. code-block:: cpp

    GenerationOptions options;
    options.temperature = 0.8;
    options.seed = 7;
    GenerationState state(model, context, feeds, options);
    Tensor first = state.Generate(1);   // Prompt plus one sampled, pending token.
    Tensor result = state.Generate(9);  // Same result as an uninterrupted 10 tokens.
    Tensor unchanged = state.Generate(0); // No model invocation.
    state.Reset();                     // Restarts the original prompt and seed.

A pipeline constructor accepts ``PipelineProto`` and explicit generation options,
including pipelines with distinct prefill/decode models. A ``LoadedRuntimePipeline``
constructor also reuses its session settings, CPU executor policy and preparation
store; the loaded owner must outlive the state. Without persistent bindings,
single-model generation still recomputes the full prefix.

The native Python runtime binding provides the same request object:

.. code-block:: python

    from onnx_light.onnx_py._onnxpykernels import runtime

    options = runtime.GenerationOptions()
    options.seed = 7
    state = runtime.GenerationState(model, context, feeds, options)
    first = state.generate(1)
    result = state.generate(9)
    state.reset()

The context must have the same kernel registrations and execution setup as for
``runtime.generate``. Returned tensors include the complete original prompt and
all tokens emitted so far; Python callers can use ``numpy.from_dlpack(result)``.

Each state is bound to one immutable model/pipeline, context, copied initial feeds
and sampling/EOS settings. A resume call cannot replace any of these. Initial
caches must describe an empty prefix. Reset discards caches, pending tokens,
finished rows, appended turns and RNG progress, and starts the original request
again. EOS-finished rows stay finished until ``AppendPrompt`` starts a new turn.

Second turn
-----------

``AppendPrompt`` (``append_prompt`` in Python) appends the tokenized suffix of a
new user turn to the conversation. The suffix holds only the new tokens,
including chat-template separators; tokenization and templating stay with the
caller. The next ``Generate`` evaluates only the tokens missing from the caches:
the pending token of the previous reply (also after EOS, a token budget or an
observer stop), then the suffix. The cached prefix is neither copied nor
replayed, and the result equals a fresh greedy generation from the complete
token history.

.. code-block:: cpp

    GenerationState state(model, context, feeds, options);
    Tensor first = state.Generate(max_new_tokens);
    state.AppendPrompt(Tensor::FromInt64({batch, n}, second_turn_tokens));
    Tensor second = state.Generate(max_new_tokens); // History, first reply, suffix, reply.

.. code-block:: python

    state = runtime.GenerationState(model, context, feeds, options)
    first = state.generate(max_new_tokens)
    state.append_prompt(numpy.array([[...]], dtype=numpy.int64))
    second = state.generate(max_new_tokens)

Turn-local stop state (finished rows) is cleared; the RNG continues from where
the previous reply stopped, so a state is not reseeded between turns. A single
model or a pipeline (including an optional embedding model or separate decode
model) must use persistent bindings to carry the caches. The decode path must
support processing the pending token and suffix together in a single step.
For example, a decode input declared with a sequence width of one cannot accept
a suffix. Unsupported
requests throw ``std::invalid_argument`` (``ValueError`` in Python) before any
change and leave the state resumable: no reply generated yet (or after
``Reset``), a failed request, a suffix that is not a nonempty host INT64
``[batch, sequence]`` tensor of nonnegative IDs with the request's batch size, a
batch row that stopped before the last emitted token (it carries padding), or a
model without persistent bindings. A later execution failure, including when
the model cannot handle the suffix despite compatible declared shapes, requires
``Reset``.

In C++, models, context and allocator owners must outlive the state and remain
unchanged. Python keeps the model and context alive, but external allocator owners
are still the caller's responsibility. The state owns its sessions and mutable
caches; caches are not copied at pause/resume boundaries. Different conversations
need separate states. State calls are exclusive, and execution sharing a context
or static preparation store must be serialized, including ordinary runtime calls.
Initializer consumption is rejected for retained requests.

``Generate(budget, observer, logit_byte_budget)`` also supports native step
observation. Indices continue across calls, and logit capture budgets are per call.
Returning false pauses after committing the emitted token. Observer exceptions
propagate with that token committed, and the request can resume. Other execution
or sampling failures invalidate continuation until reset: a runtime run may have
published a cache before sampling fails. This does not weaken the runtime's
per-run guarantee that persistent values publish only on successful execution.
Invalid budgets and other validation errors before execution do not advance state.

.. doxygenfile:: onnx_core/runtime/generation.h
    :project: onnx-light
