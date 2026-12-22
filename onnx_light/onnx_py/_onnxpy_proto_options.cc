#include "_onnxpy_proto_internal.h"

namespace onnxpy_proto_internal {

void AddProtoOptions(nb::module_ &m) {
  m.def(
      "utils_onnx_read_varint64",
      [](nb::bytes data) -> nb::tuple {
        std::string raw(static_cast<const char *>(data.data()), data.size());
        const uint8_t *ptr = reinterpret_cast<const uint8_t *>(raw.data());
        utils::StringStream st(ptr, raw.size());
        int64_t value = st.next_int64();
        return nb::make_tuple(value, st.tell());
      },
      nb::arg("data"),
      R"pbdoc(Reads a int64_t (protobuf format)
:param data: bytes
:return: 2-tuple, value and number of read bytes
)pbdoc");

  m.def(
      "collect_external_inputs",
      [](nb::handle nodes) {
        return WithNodeList(nodes, [](const utils::RepeatedProtoField<NodeProto> &typed_nodes) {
          return core::graph::CollectExternalInputs(typed_nodes);
        });
      },
      nb::arg("nodes"),
      "Returns the list of input names referenced by ``nodes`` that are not "
      "produced as outputs by any node in the same list. The function "
      "recursively inspects names captured by subgraph attributes "
      "(``GRAPH`` / ``GRAPHS``). "
      "The returned list preserves first-seen order and contains no duplicates; "
      "it skips empty input names.");

  m.def(
      "collect_node_inputs",
      [](const NodeProto &node) { return core::graph::CollectNodeInputs(node); }, nb::arg("node"),
      "Returns the full list of tensor / sequence names that a single ``node`` depends on "
      "at runtime. Includes names referenced by ``node.input()`` and external inputs "
      "captured by subgraph attributes (``GRAPH`` / ``GRAPHS``), preserves "
      "first-seen order without duplicates, and skips empty input names.");

  m.def(
      "collect_remaining_inputs",
      [](nb::handle nodes, const std::vector<std::string> &outputs) {
        return WithNodeList(nodes,
                            [&outputs](const utils::RepeatedProtoField<NodeProto> &typed_nodes) {
                              return core::graph::CollectRemainingInputs(typed_nodes, outputs);
                            });
      },
      nb::arg("nodes"), nb::arg("outputs"),
      "Returns, for every node in ``nodes``, the list of input names that must "
      "already be available before that node runs in order to eventually produce "
      "the requested ``outputs``. Starting from ``outputs``, a backward "
      "reachability analysis determines their ancestors; for index ``i`` only the "
      "nodes of ``nodes[i:]`` that contribute to ``outputs`` are kept (unrelated "
      "branches are pruned) and the names they read (including names captured by "
      "subgraph attributes ``GRAPH`` / ``GRAPHS``) that are not produced within "
      "that suffix are reported. ``nodes`` is expected to be in topological "
      "order. The result is a list with one entry per node; each entry preserves "
      "first-seen order, contains no duplicates and skips empty input names.");

  nb::enum_<FileLoadMode>(m, "FileLoadMode",
                          "Selects the file-backed stream implementation used when parsing "
                          "a model from a file path.")
      .value("AUTO", FileLoadMode::kAuto,
             "Pick a compatible stream without memory-mapping (currently the buffered "
             "FileStream; this choice may change in the future).")
      .value("MMAP", FileLoadMode::kMmap, "Force MmapFileStream (memory-mapped file).")
      .value("IFSTREAM", FileLoadMode::kFileStream, "Force FileStream (buffered std::ifstream).");

  nb::enum_<SerializeFormat>(m, "SerializeFormat",
                             "Selects the on-disk serialization format used when parsing or "
                             "serializing a ModelProto.")
      .value("ONNX", SerializeFormat::kOnnx, "Default ONNX protobuf wire format.")
      .value("ORT_FLATBUFFERS", SerializeFormat::kOrtFlatbuffers,
             "Flatbuffer-based format used by onnxruntime (``.ort`` files). "
             "Supports ModelProto serialization and parsing.");

  nb::class_<TensorBufferOptions>(m, "TensorBufferOptions",
                                  "Common options for tensor buffer operations: in-place "
                                  "consolidation, serialization, and parsing.")
      .def(nb::init<>())
      .def_rw("raw_data_threshold", &TensorBufferOptions::raw_data_threshold,
              "Minimum raw_data size (in bytes) to include in buffer operations. "
              "Tensors whose raw_data is smaller than this threshold are left in-place. "
              "Default: 64 (kSmallTensorDataThresholdBytes).")
      .def_rw("alignment", &TensorBufferOptions::alignment,
              "If > 0, each tensor's offset within the buffer is padded to a multiple of this many "
              "bytes. 0 disables alignment. Use 4096 for mmap-friendly page-aligned offsets.");

  nb::class_<RawDataCallback>(
      m, "RawDataCallback",
      "Reusable :attr:`ParseOptions.raw_data_callback` that keeps the default C++ allocation "
      "(tensor ownership unchanged) while letting users observe parsing progress.\n\n"
      "It is callable as ``fn(tensor, graph)``: it forwards the freshly parsed "
      ":class:`TensorProto` "
      "to "
      "the optional ``on_tensor`` callable (for example to print progress) and always returns "
      "``None``, so the tensor's ``raw_data`` is left to the default allocator. Assign an "
      "instance to :attr:`ParseOptions.raw_data_callback`, or subclass it and override "
      "``__call__`` for richer behavior.")
      .def(nb::init<nb::object>(), nb::arg("on_tensor").none() = nb::none(),
           "Builds the callback. ``on_tensor`` is an optional callable invoked as "
           "``on_tensor(tensor)`` for every parsed tensor; pass ``None`` (the default) for a "
           "no-op that simply preserves the default allocation.")
      .def_prop_rw(
          "on_tensor", [](RawDataCallback &self) -> nb::object { return self.on_tensor; },
          [](RawDataCallback &self, nb::object value) { self.on_tensor = value; },
          "Optional callable invoked as ``on_tensor(tensor)`` for every parsed tensor; "
          "``None`` disables it.",
          nb::for_setter(nb::arg("value").none()))
      .def(
          "__call__",
          [](RawDataCallback &self, TensorProto &tensor, nb::object /*graph*/) -> nb::object {
            if (self.on_tensor.is_valid() && !self.on_tensor.is_none()) {
              self.on_tensor(nb::cast(&tensor, nb::rv_policy::reference));
            }
            return nb::none();
          },
          nb::arg("tensor"), nb::arg("graph").none() = nb::none(),
          "Invokes ``on_tensor(tensor)`` when set and returns ``None`` so the tensor's "
          "``raw_data`` keeps the default C++ allocation. ``graph`` is the tensor's parent "
          "GraphProto (or ``None``) and is accepted but ignored.");

  nb::class_<ParseOptions, TensorBufferOptions>(m, "ParseOptions",
                                                "Parsing options for proto classes")
      .def(nb::init<>())
      .def_rw("skip_raw_data", &ParseOptions::skip_raw_data,
              "if true, raw data will not be read but skipped, tensors are not valid in that "
              "case  but the model structure is still available")
      .def_rw(
          "defer_weights", &ParseOptions::defer_weights,
          "Defers all raw payloads from an ONNX file for per-name load/unload. "
          "Typed payloads, bytes inputs, explicit external streams and no_copy are unsupported.")
      .def_rw("num_threads", &ParseOptions::num_threads,
              "Number of threads to use for parallel reading. Any negative value "
              "(``-1`` is the default) picks a sensible value based on the number "
              "of available CPU cores. ``1`` means no parallelization, and ``> 1`` "
              "uses exactly that many worker threads.")
      .def("is_parallel", &ParseOptions::is_parallel,
           "Returns True when parallel reading should be enabled (num_threads != 1).")
      .def_rw("min_parallel_block_size", &ParseOptions::min_parallel_block_size,
              "minimum raw-data block size in bytes to submit to the thread pool when parallel "
              "reading is enabled (num_threads != 1); "
              "blocks smaller than this value are read on the main thread to avoid thread-pool "
              "overhead")
      .def_rw("no_copy", &ParseOptions::no_copy,
              "If true, raw_data bytes are not copied during parsing. Inline protobuf raw_data "
              "borrows directly from the source bytes buffer, so the caller MUST keep the "
              "original bytes object alive for as long as the parsed model is in use. For "
              "external-data files, each weights file is loaded once into a shared model-owned "
              "buffer and every tensor borrows a view into that buffer.")
      .def_rw("_touch_raw_data_pages", &ParseOptions::_touch_raw_data_pages,
              "If true, this option touches one byte per page in every non-empty tensor "
              "raw_data buffer (plus the last byte) after parsing, forcing lazy page faults "
              "to occur during parse timing.")
      .def_rw("tiny_external_data_threshold", &ParseOptions::tiny_external_data_threshold,
              "Loads tiny external-data tensors inline during parsing when reading from a model "
              "file path without an explicit external_data_file stream. Negative disables it "
              "(default); non-negative values load tensors whose declared external-data "
              "``length``/``size`` is strictly below the threshold (in bytes).")
      .def_rw("file_load_mode", &ParseOptions::file_load_mode,
              "Selects the file-backed stream used when parsing a model from a path: "
              "FileLoadMode.AUTO (default) picks a compatible stream and does not "
              "memory-map (currently the buffered std::ifstream-based FileStream, but "
              "this choice may change in the future), FileLoadMode.MMAP forces "
              "MmapFileStream, and FileLoadMode.IFSTREAM always forces the buffered "
              "std::ifstream-based FileStream. "
              "Ignored when parsing from bytes or when an external_data_file is provided.")
      .def_rw("format", &ParseOptions::format,
              "Selects the on-disk serialization format expected when parsing. "
              "SerializeFormat.ONNX (default) parses the ONNX protobuf wire format; "
              "SerializeFormat.ORT_FLATBUFFERS parses the onnxruntime flatbuffer format "
              "(``.ort`` files) into ModelProto.")
      .def_rw("max_recursion_depth", &ParseOptions::max_recursion_depth,
              "Maximum nesting depth of protobuf sub-messages accepted while parsing "
              "(default 100). Protects against stack overflow / out-of-memory from deeply "
              "nested messages; parsing raises an error when a message nests deeper than "
              "this value. The default matches protobuf's own limit of 100 so that any "
              "model protobuf accepts is also accepted here, including deeply nested "
              "control-flow models with dozens of nested Loop/If subgraphs.")
      .def_rw("max_tensor_size_bytes", &ParseOptions::max_tensor_size_bytes,
              "Maximum number of bytes that may be allocated for a single tensor's raw "
              "data (or packed repeated-field payload) during parsing (default 0 = no limit). "
              "Protects against OOM from maliciously or accidentally large size prefixes in "
              "the wire format: parsing raises an error when the declared byte count for any "
              "single tensor allocation exceeds this value. The check fires before the "
              "allocation. Set to 0 to disable (default) or to a value comfortably above the "
              "largest legitimate tensor you expect, e.g. 2 * 1024 ** 3 for a 2 GB cap.")
      .def_prop_rw(
          "raw_data_callback",
          [](ParseOptions &options) -> nb::object {
            if (!options.raw_data_callback) {
              return nb::none();
            }
            if (const PyRawDataCallback *cb =
                    options.raw_data_callback.target<PyRawDataCallback>()) {
              return cb->fn.get();
            }
            return nb::none();
          },
          [](ParseOptions &options, nb::object fn) {
            if (fn.is_none()) {
              options.raw_data_callback = {};
            } else {
              options.raw_data_callback = PyRawDataCallback{fn};
            }
          },
          "Optional callable invoked for every parsed TensorProto once its ``raw_data`` has "
          "been resolved (including external-data tensors). It is called as "
          "``fn(tensor, graph)`` with the freshly parsed :class:`TensorProto` and its parent "
          ":class:`GraphProto` (or ``None`` when the tensor is parsed on its own) and must return "
          "either ``None`` (ownership unchanged) or a zero-argument callable used as the deleter "
          "attached to the tensor's ``raw_data``; the deleter runs once when that raw_data is "
          "released. Setting it to ``None`` (the default) disables the callback. See "
          ":class:`RawDataCallback` for a ready-made object that only reports progress while "
          "keeping the default allocation.",
          nb::for_setter(nb::arg("value").none()))
      .def_prop_rw(
          "node_callback",
          [](ParseOptions &options) -> nb::object {
            if (!options.node_callback) {
              return nb::none();
            }
            if (const PyNodeCallback *cb = options.node_callback.target<PyNodeCallback>()) {
              return cb->fn.get();
            }
            return nb::none();
          },
          [](ParseOptions &options, nb::object fn) {
            if (fn.is_none()) {
              options.node_callback = {};
            } else {
              options.node_callback = PyNodeCallback{fn};
            }
          },
          "Optional callable invoked as ``fn(node, graph)`` for every :class:`NodeProto` once it "
          "has been fully parsed. The node and its parent :class:`GraphProto` are passed by "
          "reference; the node may be inspected or edited in place. Setting it to ``None`` (the "
          "default) disables the callback.",
          nb::for_setter(nb::arg("value").none()))
      .def_prop_rw(
          "graph_callback",
          [](ParseOptions &options) -> nb::object {
            if (!options.graph_callback)
              return nb::none();
            if (const auto *callback = options.graph_callback.target<PyProtoCallback<GraphProto>>())
              return callback->fn.get();
            return nb::cpp_function(
                [callback = options.graph_callback](GraphProto &graph) { callback(graph); },
                nb::arg("graph"));
          },
          [](ParseOptions &options, nb::object fn) {
            if (fn.is_none())
              options.graph_callback = {};
            else {
              if (!PyCallable_Check(fn.ptr()))
                throw nb::type_error("graph_callback must be callable or None");
              options.graph_callback = PyProtoCallback<GraphProto>{fn};
            }
          },
          "Holds an optional callable invoked as ``fn(graph)`` after all graph fields and node "
          "callbacks, including for empty graphs. Nested graphs complete before their owners. "
          "The graph argument is borrowed; retain its proto owner if keeping the reference. "
          "Setting None disables the callback. Assigning a non-callable raises TypeError.",
          nb::for_setter(nb::arg("value").none()))
      .def_prop_rw(
          "function_callback",
          [](ParseOptions &options) -> nb::object {
            if (!options.function_callback)
              return nb::none();
            if (const auto *callback =
                    options.function_callback.target<PyProtoCallback<FunctionProto>>())
              return callback->fn.get();
            return nb::cpp_function([callback = options.function_callback](
                                        FunctionProto &function) { callback(function); },
                                    nb::arg("function"));
          },
          [](ParseOptions &options, nb::object fn) {
            if (fn.is_none())
              options.function_callback = {};
            else {
              if (!PyCallable_Check(fn.ptr()))
                throw nb::type_error("function_callback must be callable or None");
              options.function_callback = PyProtoCallback<FunctionProto>{fn};
            }
          },
          "Holds an optional callable invoked as ``fn(function)`` after all function fields and "
          "nested graphs, including for empty functions. The function argument is borrowed; "
          "retain its proto owner if keeping the reference. Setting None disables the callback. "
          "Assigning a non-callable raises TypeError.",
          nb::for_setter(nb::arg("value").none()));

  nb::class_<SerializeOptions, TensorBufferOptions>(m, "SerializeOptions",
                                                    "Serializing options for proto classes")
      .def(nb::init<>())
      .def_rw("skip_raw_data", &SerializeOptions::skip_raw_data,
              "if true, raw data will not be written but skipped, tensors are not valid in that "
              "case  but the model structure is still available")
      .def_rw("num_threads", &SerializeOptions::num_threads,
              "Number of threads to use for parallel writing. Any negative value "
              "(``-1`` is the default) picks a sensible value based on the number "
              "of available CPU cores. ``1`` means no parallelization, and ``> 1`` "
              "uses exactly that many worker threads.")
      .def("is_parallel", &SerializeOptions::is_parallel,
           "Returns True when parallel writing should be enabled (num_threads != 1).")
      .def_rw("min_parallel_block_size", &SerializeOptions::min_parallel_block_size,
              "minimum raw-data block size in bytes to submit to the thread pool when parallel "
              "writing is enabled (num_threads != 1); "
              "blocks smaller than this value are written on the main thread to avoid thread-pool "
              "overhead")
      .def_rw("use_external_data_location", &SerializeOptions::use_external_data_location,
              "if true, tensors already marked as EXTERNAL are written to the file specified by "
              "external_data.location; this allows serialization into one or more weights files.")
      .def_rw("max_serialized_size_bytes", &SerializeOptions::max_serialized_size_bytes,
              "Maximum serialized size in bytes allowed for one serialization operation "
              "(default 0 = no limit). The limit applies to the total output size "
              "(protobuf payload + external data). Serialization reports failure when "
              "the computed size exceeds this value.")
      .def_rw("max_external_file_size", &SerializeOptions::max_external_file_size,
              "maximum size in bytes for one external weights file when writing external data; "
              "0 means no limit")
      .def_rw("format", &SerializeOptions::format,
              "Selects the on-disk serialization format produced when serializing. "
              "SerializeFormat.ONNX (default) writes the ONNX protobuf wire format; "
              "SerializeFormat.ORT_FLATBUFFERS writes the onnxruntime flatbuffer format "
              "(``.ort`` files) for ModelProto.")
      .def_prop_rw(
          "raw_data_callback",
          [](SerializeOptions &options) -> nb::object {
            if (!options.raw_data_callback) {
              return nb::none();
            }
            if (const PySerializeRawDataCallback *cb =
                    options.raw_data_callback.target<PySerializeRawDataCallback>()) {
              return cb->fn.get();
            }
            return nb::none();
          },
          [](SerializeOptions &options, nb::object fn) {
            if (fn.is_none()) {
              options.raw_data_callback = {};
            } else {
              options.raw_data_callback = PySerializeRawDataCallback{fn};
            }
          },
          "Optional callable invoked as ``fn(tensor, graph, buffer, size_only)`` for every "
          "tensor carrying ``raw_data`` immediately before serialization. ``graph`` is the "
          "tensor's parent :class:`GraphProto` (or ``None``). The callback "
          "is first called with ``buffer=None`` and ``size_only=True`` and must return "
          "the number of bytes it will serialize. onnx-light then allocates a writable "
          "1-D uint8 buffer of that size and calls ``fn(tensor, graph, buffer, "
          "size_only=False)``; "
          "the callback may update the :class:`TensorProto` metadata in place, must fill "
          "the provided buffer, and must return the same size again. When a tensor was "
          "previously marked as EXTERNAL and still carries ``raw_data`` (for example "
          "after ``tensor.load_external_data(...)``), serialization refreshes that "
          "metadata after the callback so the written ``length`` and ``offset`` match "
          "the rewritten bytes. Setting it to ``None`` (the default) disables the "
          "callback.",
          nb::for_setter(nb::arg("value").none()))
      .def_prop_rw(
          "node_callback",
          [](SerializeOptions &options) -> nb::object {
            if (!options.node_callback) {
              return nb::none();
            }
            if (const PyNodeCallback *cb = options.node_callback.target<PyNodeCallback>()) {
              return cb->fn.get();
            }
            return nb::none();
          },
          [](SerializeOptions &options, nb::object fn) {
            if (fn.is_none()) {
              options.node_callback = {};
            } else {
              options.node_callback = PyNodeCallback{fn};
            }
          },
          "Optional callable invoked as ``fn(node, graph)`` for every :class:`NodeProto` "
          "immediately before it is serialized. The node and its parent :class:`GraphProto` are "
          "passed by reference (from a working copy of the model, so edits never alter the "
          "caller's model) and the node may be inspected or edited in place. Setting it to "
          "``None`` (the default) disables the callback.",
          nb::for_setter(nb::arg("value").none()));

  nb::class_<SerializeSizeResult>(m, "SerializeSizeResult",
                                  "Splits serialized bytes between proto data and tensor content.")
      .def(nb::init<>())
      .def_rw("small_data_size", &SerializeSizeResult::small_data_size,
              "Bytes written outside the main proto for small tensor payloads.")
      .def_rw("big_data_size", &SerializeSizeResult::big_data_size,
              "Bytes written outside the main proto for big tensor payloads.")
      .def_prop_ro(
          "data_size",
          [](const SerializeSizeResult &self) { return self.small_data_size + self.big_data_size; },
          "Returns the total bytes written outside the main proto.")
      .def_rw("proto_size", &SerializeSizeResult::proto_size,
              "Bytes written into the main protobuf payload.")
      .def("size", &SerializeSizeResult::size, "Returns the total number of serialized bytes.");

  m.def(
      "consolidate_tensors_to_buffer",
      [](ModelProto &model, nb::object opts) {
        if (nb::isinstance<TensorBufferOptions &>(opts)) {
          TensorBufferOptions &copts = nb::cast<TensorBufferOptions &>(opts);
          ConsolidateTensorsToBuffer(model, copts);
        } else {
          TensorBufferOptions default_opts;
          ConsolidateTensorsToBuffer(model, default_opts);
        }
      },
      nb::arg("model"), nb::arg("opts") = nb::none(),
      R"pbdoc(Moves all tensor raw_data (whose size >= opts.raw_data_threshold) into a
single contiguous buffer owned via shared ownership, then rebinds each qualifying
tensor to borrow from that buffer.  After the call the buffer lifetime is managed
by the tensors themselves; the caller does not need to keep any extra reference.

This mirrors the no-copy external-data loading scenario and avoids per-tensor
memory allocations.

:param model: ModelProto whose tensors will be consolidated in-place.
:param opts: TensorBufferOptions (or a subclass such as SerializeOptions) that
    controls the size threshold and byte alignment.  Pass None to use default
    options (threshold=0, alignment=0 → consolidate all tensors without alignment).
)pbdoc");

  m.def(
      "align_external_data_streaming",
      [](const std::string &src_onnx_path, const std::string &dst_onnx_path,
         const std::string &dst_weights_path, int64_t alignment, int64_t chunk_size) -> int64_t {
        return static_cast<int64_t>(AlignExternalDataStreaming(
            src_onnx_path, dst_onnx_path, dst_weights_path, alignment, chunk_size));
      },
      nb::arg("src_onnx_path"), nb::arg("dst_onnx_path"), nb::arg("dst_weights_path"),
      nb::arg("alignment") = 4096, nb::arg("chunk_size") = 4 * 1024 * 1024,
      R"pbdoc(Rewrites an existing two-file ONNX model (``.onnx`` + one or more
external weights file(s)) into a new ``(dst_onnx_path, dst_weights_path)`` pair
so that every tensor's offset inside the destination weights file is aligned to
``alignment`` bytes — without ever loading the full set of weights in memory.
The destination always uses a single consolidated weights file even when the
source spreads tensors across multiple ``external_data.location`` files.

The source ``.onnx`` is parsed with ``skip_raw_data=True``, so only the
initializer metadata (including ``external_data``) is read.  For each tensor
referenced as external data, ``length`` bytes are streamed from the source
weights file to the destination weights file in chunks of ``chunk_size`` bytes,
and the proto's ``external_data`` entries are updated in place to point at the
new file and aligned offset.  Finally, the updated proto is written to
``dst_onnx_path``.

Peak heap usage is therefore bounded by the proto metadata size plus
``chunk_size`` bytes — independent of the total weights size.  Use this when
you need to align weights for mmap or accelerator-friendly loading but cannot
afford to load the full model in memory.

:param src_onnx_path: Path to the source ``.onnx`` file.
    ``external_data.location`` entries are resolved relative to its parent
    directory.
:param dst_onnx_path: Destination ``.onnx`` file (created/truncated).
:param dst_weights_path: Destination weights file (created/truncated).
:param alignment: Alignment in bytes (power of two, >= 1).  Defaults to 4096.
:param chunk_size: Maximum bytes copied per I/O call.  Defaults to 4 MiB.
:return: Total bytes written to ``dst_weights_path`` (including padding).
)pbdoc");

  m.def(
      "save_model_with_shared_external_data",
      [](ModelProto &model, const std::string &dst_onnx_path,
         const SerializeOptions &options) -> int64_t {
        return static_cast<int64_t>(SaveModelWithSharedExternalData(model, dst_onnx_path, options));
      },
      nb::arg("model"), nb::arg("dst_onnx_path"), nb::arg("options") = SerializeOptions{},
      R"pbdoc(Saves a model while reusing already-external weights of any
previously saved model the initializers were taken from.

This is the companion of :func:`align_external_data_streaming` for the scenario
where a first model has already been written to disk (one ``.onnx`` + one or
more weights files) and was then loaded **without** external data, so its
initializers still carry the original ``external_data`` metadata.  A model is
then built that mixes some of those reused initializers with new initializers
carrying inline ``raw_data``.

Calling this function serializes that model to ``dst_onnx_path`` such that:

* Initializers already marked as EXTERNAL are written out as-is: their
  ``external_data`` entries (``location``, ``offset``, ``length``) are kept
  unchanged, so they keep referencing whatever weights file they already
  pointed at.  No byte is copied from those files.  The caller is responsible
  for the recorded ``location`` remaining resolvable relative to
  ``dst_onnx_path``'s parent directory.
* New initializers carrying inline ``raw_data`` are written to a single
  secondary weights file named ``<dst_onnx_path>.data`` (placed next to
  ``dst_onnx_path``) at aligned offsets.  Their inline bytes are then cleared
  from the in-memory proto and their ``external_data`` entries are updated to
  point at that secondary file.  The secondary file therefore contains *only*
  the new weights, and is not created at all when every initializer is reused.

:param model: ModelProto, mutated in place.  After the call, new initializers
    reference the secondary weights file instead of carrying inline
    ``raw_data``.
:param dst_onnx_path: Destination ``.onnx`` file (created/truncated).  The
    secondary weights file (when needed) is created at
    ``dst_onnx_path + ".data"``.
:param options: :class:`SerializeOptions`.  Only ``alignment`` (inherited from
    :class:`TensorBufferOptions`) is honored: it controls the alignment in
    bytes applied to each new tensor's offset in the secondary weights file
    (``0`` disables alignment; use ``4096`` for mmap-friendly pages).  Defaults
    to a freshly constructed :class:`SerializeOptions`.
:return: Total bytes written to the secondary weights file (including any
    alignment padding; ``0`` when no new initializer needed to be written).
)pbdoc");

  m.def(
      "convert_model_to_external_data",
      [](ModelProto &model, bool all_tensors_to_one_file, const std::string &location,
         int64_t size_threshold, bool convert_attribute) {
        EXT_ENFORCE_INVALID(size_threshold >= 0, "size_threshold must be non-negative, got ",
                            size_threshold, ".");
        try {
          ConvertModelToExternalData(model, all_tensors_to_one_file, location,
                                     static_cast<size_t>(size_threshold), convert_attribute);
        } catch (const ExternalDataLocationExistsError &e) {
          PyErr_SetString(PyExc_FileExistsError, e.what());
          throw nb::python_error();
        }
      },
      nb::arg("model"), nb::arg("all_tensors_to_one_file") = true,
      nb::arg("location") = std::string(), nb::arg("size_threshold") = 1024,
      nb::arg("convert_attribute") = false,
      R"pbdoc(Marks every initializer tensor of *model* whose ``raw_data`` is at
least ``size_threshold`` bytes long as EXTERNAL.  The actual bytes are not
written; they remain in ``raw_data`` and are flushed to disk by the next
serialization call (e.g. :func:`onnx_light.onnx.save`).

Mirrors :func:`onnx.external_data_helper.convert_model_to_external_data` on top
of onnx-light's protos.

:param model: ModelProto to modify in place.
:param all_tensors_to_one_file: When True (default), every qualifying tensor
    points at the same external file (``location`` or a generated
    ``<uuid>.data`` name).  When False, each tensor is given its own file
    named after the tensor.
:param location: Relative path of the external data file.  Must be relative to
    the model file.  Ignored when ``all_tensors_to_one_file=False``.  Empty
    means "generate a name".
:param size_threshold: Only tensors whose ``raw_data`` size is greater than or
    equal to ``size_threshold`` bytes are moved to external storage.  Set to
    ``0`` to externalize every tensor with raw data.
:param convert_attribute: When True, also externalize tensors stored inside
    node attributes (``AttributeProto.t`` and ``AttributeProto.tensors``).
:raises ValueError: When ``location`` is an absolute path.
:raises FileExistsError: When ``location`` already exists on disk.
)pbdoc");

  m.def(
      "load_external_data_for_model",
      [](ModelProto &model, const std::string &base_dir) {
        LoadExternalDataForModel(model, base_dir);
      },
      nb::arg("model"), nb::arg("base_dir"),
      R"pbdoc(Loads external tensor bytes into *model* in place.

For every tensor whose data lives in an external file, reads the bytes from
``base_dir`` into the tensor's ``raw_data`` and resets ``data_location`` to
``DEFAULT``, dropping the ``external_data`` entries.

Mirrors :func:`onnx.external_data_helper.load_external_data_for_model`.

:param model: ModelProto whose external tensors are loaded in place.
:param base_dir: Directory that contains the external data files referenced
    by the tensors.
)pbdoc");

  nb::class_<utils::PrintOptions>(m, "PrintOptions", "Printing options for proto classes")
      .def(nb::init<>())
      .def_rw("skip_raw_data", &utils::PrintOptions::skip_raw_data,
              "if true, raw data will not be printed but skipped, tensors are not valid in that "
              "case  but the model structure is still available")
      .def_rw("raw_data_threshold", &utils::PrintOptions::raw_data_threshold,
              "if skip_raw_data is true, raw data will be printed only if it is larger than the "
              "threshold")
      .def_rw("inline_threshold", &utils::PrintOptions::inline_threshold,
              "repeated fields with at most this many elements are printed as a bracketed list; "
              "all output is flat (no newlines)")
      .def_rw("max_short_repr_length", &utils::PrintOptions::max_short_repr_length,
              "maximum number of characters produced when printing a short representation; "
              "printing stops once this bound is reached and the text ends with an ellipsis; "
              "zero (the default) means no limit");

  nb::class_<utils::String>(m, "String", "Simplified string with no final null character.")
      .def(nb::init<std::string>())
      .def(
          "__str__", [](const utils::String &self) -> std::string { return self; },
          "Converts this instance into a python string.")
      .def(
          "__add__",
          [](const utils::String &self, const nb::str &s) -> std::string {
            return self + nb::cast<std::string>(s);
          },
          "Concatenates this string and a python string.", nb::is_operator())
      .def(
          "__radd__",
          [](const utils::String &self, const nb::str &s) -> std::string {
            return nb::cast<std::string>(s) + self;
          },
          "Concatenates a python string and this string.", nb::is_operator())
      .def(
          "__repr__", [](const utils::String &self) -> std::string { return "'" + self + "'"; },
          "Representation with surrounding quotes.")
      .def(
          "__len__", [](const utils::String &self) -> int { return self.size(); },
          "Returns the length of the string.")
      .def(
          "__eq__",
          [](const utils::String &self, const std::string &s) -> bool { return self == s; },
          "Compares two strings.")
      .def(
          "__eq__",
          [](const utils::String &self, const nb::bytes &bytes_obj) -> bool {
            std::string st(static_cast<const char *>(bytes_obj.data()), bytes_obj.size());
            return self == st;
          },
          "Compares to a byte string.")
      .def(
          "__eq__",
          [](const utils::String &self, const utils::String &s) -> bool { return self == s; },
          "Compares two String instances.", nb::is_operator())
      .def(
          "__eq__", [](const utils::String &, nb::object) -> bool { return false; },
          nb::arg("other").none(), "Returns False when compared to an object that is not a string.",
          nb::is_operator())
      .def(
          "__ne__",
          [](const utils::String &self, const std::string &s) -> bool { return self != s; },
          "Checks inequality with a python string.", nb::is_operator())
      .def(
          "__ne__",
          [](const utils::String &self, const nb::bytes &bytes_obj) -> bool {
            std::string st(static_cast<const char *>(bytes_obj.data()), bytes_obj.size());
            return self != st;
          },
          "Checks inequality with a byte string.", nb::is_operator())
      .def(
          "__ne__",
          [](const utils::String &self, const utils::String &s) -> bool { return self != s; },
          "Checks inequality with a String.", nb::is_operator())
      .def(
          "__ne__", [](const utils::String &, nb::object) -> bool { return true; },
          nb::arg("other").none(), "Returns True when compared to an object that is not a string.",
          nb::is_operator())
      .def(
          "__lt__",
          [](const utils::String &self, const std::string &s) -> bool { return self < s; },
          "Checks whether this string is less than a python string.", nb::is_operator())
      .def(
          "__lt__",
          [](const utils::String &self, const nb::bytes &bytes_obj) -> bool {
            std::string st(static_cast<const char *>(bytes_obj.data()), bytes_obj.size());
            return self < st;
          },
          "Checks whether this string is less than a byte string.", nb::is_operator())
      .def(
          "__lt__",
          [](const utils::String &self, const utils::String &s) -> bool { return self < s; },
          "Checks whether this string is less than a String.", nb::is_operator())
      .def(
          "__gt__",
          [](const utils::String &self, const std::string &s) -> bool { return self > s; },
          "Checks whether this string is greater than a python string.", nb::is_operator())
      .def(
          "__gt__",
          [](const utils::String &self, const nb::bytes &bytes_obj) -> bool {
            std::string st(static_cast<const char *>(bytes_obj.data()), bytes_obj.size());
            return self > st;
          },
          "Checks whether this string is greater than a byte string.", nb::is_operator())
      .def(
          "__gt__",
          [](const utils::String &self, const utils::String &s) -> bool { return self > s; },
          "Checks whether this string is greater than a String.", nb::is_operator())
      .def(
          "__hash__",
          [](const utils::String &self) -> Py_hash_t {
            nb::str py_str(self.data(), self.size());
            return PyObject_Hash(py_str.ptr());
          },
          "Returns the same hash as the equivalent Python str, enabling use as dict keys.")
      .def(
          "decode",
          [](const utils::String &self, const char *encoding, const char *errors) -> nb::object {
            std::string s = self;
            nb::bytes data(s.data(), s.size());
            return data.attr("decode")(encoding, errors);
          },
          nb::arg("encoding") = "utf-8", nb::arg("errors") = "strict",
          "Decodes the string like a Python :class:`bytes` object, returning a Python str.");

  DECLARE_REPEATED_FIELD(int64_t, rep_int64_t);
  define_repeated_field_type(rep_int64_t);
  define_repeated_field_type_extend(rep_int64_t);

  DECLARE_REPEATED_FIELD(int32_t, rep_int32_t);
  define_repeated_field_type(rep_int32_t);
  define_repeated_field_type_extend(rep_int32_t);

  DECLARE_REPEATED_FIELD(uint64_t, rep_uint64_t);
  define_repeated_field_type(rep_uint64_t);
  define_repeated_field_type_extend(rep_uint64_t);

  DECLARE_REPEATED_FIELD(float, rep_float);
  define_repeated_field_type(rep_float);
  define_repeated_field_type_extend(rep_float);

  DECLARE_REPEATED_FIELD(double, rep_double);
  define_repeated_field_type(rep_double);
  define_repeated_field_type_extend(rep_double);

  nb::class_<utils::RepeatedField<utils::String>> rep_string(m, "RepeatedFieldString",
                                                             "RepeatedFieldString");
  define_repeated_field_type(rep_string);
  // Override __init__ for String to handle str/bytes/String types
  rep_string.def(
      "__init__",
      [](utils::RepeatedField<utils::String> *self, nb::iterable iterable) {
        new (self) utils::RepeatedField<utils::String>();
        if (nb::isinstance<utils::RepeatedField<utils::String>>(iterable)) {
          self->extend(nb::cast<utils::RepeatedField<utils::String> &>(iterable));
        } else {
          for (auto it : iterable) {
            if (nb::isinstance<utils::String>(it)) {
              self->push_back(nb::cast<utils::String &>(it));
            } else if (nb::isinstance<nb::bytes>(it)) {
              nanobind::bytes bytes_obj = nb::borrow<nb::bytes>(it);
              std::string st(static_cast<const char *>(bytes_obj.data()), bytes_obj.size());
              self->push_back(utils::String(st));
            } else {
              self->push_back(utils::String(nb::cast<std::string>(it)));
            }
          }
        }
      },
      nb::arg("iterable"), "Creates a RepeatedFieldString from an iterable.");
  define_repeated_field_type_extend(rep_string);
  nb::class_<utils::RepeatedStringField, utils::RepeatedField<utils::String>> rep_string_name(
      m, "RepeatedFieldStringName", "RepeatedFieldStringName");
  rep_string_name.def(
      "__iter__",
      [](utils::RepeatedStringField &self) -> nb::object {
        nb::list values;
        for (const auto &it : self) {
          values.append(nb::cast(std::string(it)));
        }
        return nb::iter(values);
      },
      "Iterates over name-like string elements as python str.");

  nb::enum_<OperatorStatus>(m, "OperatorStatus", nb::is_arithmetic())
      .value("EXPERIMENTAL", OperatorStatus::EXPERIMENTAL)
      .value("STABLE", OperatorStatus::STABLE)
      .export_values();
}

} // namespace onnxpy_proto_internal
