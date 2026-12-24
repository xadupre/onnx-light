#pragma once

#include "onnx.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <initializer_list>
#include <optional>
#include <ranges>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE {

/// Inclusive hard bounds and an optional advisory maximum for a symbolic dimension.
struct DimRange {
  int64_t min = 0;
  std::optional<int64_t> max;
  std::optional<int64_t> hint_max;
};

using DimRanges = std::unordered_map<std::string, DimRange>;

/// Reports whether a value type references any dimension in the supplied declarations.
ONNX_LIGHT_PROTO_API bool UsesDimRange(const TypeProto &type, const DimRanges &ranges);

/// Reads and validates declarations in one graph scope, optionally inheriting outer bounds.
ONNX_LIGHT_PROTO_API DimRanges ReadDimRanges(const GraphProto &graph, const DimRanges &outer = {});
/// Reads and validates declarations in a function's independent scope.
ONNX_LIGHT_PROTO_API DimRanges ReadDimRanges(const FunctionProto &function);
/// Validates declarations throughout a graph or function, including nested graph attributes.
ONNX_LIGHT_PROTO_API void ValidateDimRanges(const GraphProto &graph, const DimRanges &outer = {});
ONNX_LIGHT_PROTO_API void ValidateDimRanges(const FunctionProto &function);

/// Replaces a dimension's declaration; omitted properties are removed.
ONNX_LIGHT_PROTO_API void SetDimRange(GraphProto &graph, const std::string &name,
                                      std::optional<int64_t> min = {},
                                      std::optional<int64_t> max = {},
                                      std::optional<int64_t> hint_max = {});
ONNX_LIGHT_PROTO_API void SetDimRange(FunctionProto &function, const std::string &name,
                                      std::optional<int64_t> min = {},
                                      std::optional<int64_t> max = {},
                                      std::optional<int64_t> hint_max = {});

namespace utils::detail {

/**
 * Copies model structure while retaining proven in-memory tensor allocations.
 * Snapshots other borrowed byte fields in the source first, so overwriting a mapped
 * source file cannot invalidate the caller's model, even if a later write fails.
 * Uses the authoritative proto field traversal, including nested and encoded payloads.
 */
ONNX_LIGHT_PROTO_API ModelProto MakeExternalDataExportCopy(ModelProto &model);

/** Applies node, graph, and function parse callbacks to live scopes in child-first order. */
void ApplyParseScopeCallbacks(ModelProto &model, const ParseOptions &options);

/** Associates a layout tensor with its owning graph. */
struct LayoutTensor {
  TensorProto *tensor;
  GraphProto *graph;
  bool embedded_only = false;
};

/** Collects tensors nested in a layout-owning submessage in serialization order. */
void CollectLayoutTensors(void *source, uint16_t proto_id, std::vector<LayoutTensor> &tensors,
                          GraphProto *graph = nullptr);

} // namespace utils::detail

namespace tensor_values_detail {

template <typename T, typename Values, typename Consumer>
bool WithTensorValues(const TensorProto &tensor, const Values &typed, uint64_t count,
                      Consumer &&consume) {
  if (!typed.empty())
    return typed.size() == count && consume(typed);
  const auto &raw = tensor.ref_raw_data();
  if (!tensor.is_raw_data() || raw.size() % sizeof(T) != 0 || raw.size() / sizeof(T) != count)
    return false;
  auto values =
      std::views::iota(size_t{0}, raw.size() / sizeof(T)) | std::views::transform([&raw](size_t i) {
        uint8_t bytes[sizeof(T)];
        std::memcpy(bytes, raw.data() + i * sizeof(T), sizeof(T));
        if constexpr (std::endian::native == std::endian::big)
          std::reverse(std::begin(bytes), std::end(bytes));
        T value;
        std::memcpy(&value, bytes, sizeof(T));
        return value;
      });
  return consume(values);
}

// Checks payload counts before exposing a constant-space, read-only numeric range.
template <typename Consumer>
bool WithNumericTensorValues(const TensorProto &tensor, uint64_t count, Consumer &&consume) {
  switch (tensor.data_type()) {
  case TensorProto::FLOAT:
    return WithTensorValues<float>(tensor, tensor.float_data(), count, consume);
  case TensorProto::DOUBLE:
    return WithTensorValues<double>(tensor, tensor.double_data(), count, consume);
  case TensorProto::INT64:
  case TensorProto::TIMESTAMP:
  case TensorProto::DURATION:
    return WithTensorValues<int64_t>(tensor, tensor.int64_data(), count, consume);
  case TensorProto::INT32:
    return WithTensorValues<int32_t>(tensor, tensor.int32_data(), count, consume);
  case TensorProto::INT16:
    return WithTensorValues<int16_t>(tensor, tensor.int32_data(), count, consume);
  case TensorProto::INT8:
    return WithTensorValues<int8_t>(tensor, tensor.int32_data(), count, consume);
  case TensorProto::UINT64:
    return WithTensorValues<uint64_t>(tensor, tensor.uint64_data(), count, consume);
  case TensorProto::UINT32:
    return WithTensorValues<uint32_t>(tensor, tensor.uint64_data(), count, consume);
  case TensorProto::UINT16:
    return WithTensorValues<uint16_t>(tensor, tensor.int32_data(), count, consume);
  case TensorProto::UINT8:
    return WithTensorValues<uint8_t>(tensor, tensor.int32_data(), count, consume);
  default:
    return false;
  }
}

} // namespace tensor_values_detail

/**
 * Returns the physical width in bits of a fixed-width ONNX element type, or 0
 * when the type has no fixed inline width.
 */
inline constexpr uint32_t FixedBitWidth(TensorProto::DataType data_type) {
  switch (data_type) {
  case TensorProto::UINT2:
  case TensorProto::INT2:
    return 2;
  case TensorProto::UINT4:
  case TensorProto::INT4:
  case TensorProto::FLOAT4E2M1:
    return 4;
  case TensorProto::FLOAT6E2M3:
  case TensorProto::FLOAT6E3M2:
    return 6;
  case TensorProto::UINT8:
  case TensorProto::INT8:
  case TensorProto::BOOL:
  case TensorProto::FLOAT8E4M3FN:
  case TensorProto::FLOAT8E4M3FNUZ:
  case TensorProto::FLOAT8E5M2:
  case TensorProto::FLOAT8E5M2FNUZ:
  case TensorProto::FLOAT8E8M0:
    return 8;
  case TensorProto::UINT16:
  case TensorProto::INT16:
  case TensorProto::FLOAT16:
  case TensorProto::BFLOAT16:
    return 16;
  case TensorProto::UINT32:
  case TensorProto::INT32:
  case TensorProto::FLOAT:
    return 32;
  case TensorProto::UINT64:
  case TensorProto::INT64:
  case TensorProto::TIMESTAMP:
  case TensorProto::DURATION:
  case TensorProto::DOUBLE:
  case TensorProto::COMPLEX64:
    return 64;
  case TensorProto::COMPLEX128:
    return 128;
  default:
    return 0;
  }
}

/**
 * Returns true when an external-data ``location`` entry is a relative path that
 * cannot escape the directory it is resolved against.
 *
 * The lexically-normalised path must be non-empty, must have no root component,
 * must not contain ``..``, must end on a file name, and may have at most one
 * subdirectory. This is the single
 * definition of the rule; ``TensorProto::LoadExternalData`` and the
 * ``EncodedValueProto`` metadata validator both use it so an untrusted model
 * cannot reach outside its own directory.
 *
 * @param location Raw ``location`` value taken from ``external_data``.
 *
 * Returns: True when the location is safe to resolve against a base directory.
 */
ONNX_LIGHT_PROTO_API bool IsSafeExternalDataLocation(std::string_view location);

// Canonical name of the default ONNX domain. The empty string used by
// ``NodeProto::domain()`` for the default ONNX domain is normalised to
// this value before dispatch-table lookups.
inline const std::string kDefaultOnnxDomain = "ai.onnx";

inline const std::string &NormaliseDispatchDomain(const NodeProto &node) {
  if (node.domain().empty() || node.domain() == "onnx.ai")
    return kDefaultOnnxDomain;
  return node.domain().value();
}

/// Returns ``domain`` with the empty (default) domain normalised to the
/// canonical ``ai.onnx`` (:cpp:var:`kDefaultOnnxDomain`), so that ``""``,
/// ``"ai.onnx"`` and ``"onnx.ai"`` compare equal. Shared by the opset, dispatch
/// and builder lookups.
inline std::string NormaliseDomain(const std::string &domain) {
  return domain.empty() || domain == "onnx.ai" ? kDefaultOnnxDomain : domain;
}

/**
 * The function populates external data for every tensor.
 * The function does not remove anything from the model.
 * @param model Model to update.
 * @param threshold Minimum raw_data size (in bytes) to switch to external storage.
 * @param external_data_location Relative or absolute path to the external weights file.
 * @param use_external_data_location If true, tensors already marked as EXTERNAL keep their current
 *        external_data.location instead of being reassigned.
 * @param max_external_file_size Maximum size in bytes for one external weights file.
 *        If > 0, tensors are split across multiple files by appending ``.1``, ``.2``...
 * @param alignment If > 0, each tensor's offset within its weights file is rounded up to
 *        the nearest multiple of alignment bytes.  Use 4096 for mmap-friendly page alignment.
 * @return The total number of bytes in the external weights file(s), including any padding.
 */
ONNX_LIGHT_PROTO_API offset_t PopulateExternalData(ModelProto &model, size_t threshold,
                                                   const std::string &external_data_location,
                                                   bool use_external_data_location = true,
                                                   int64_t max_external_file_size = 0,
                                                   int64_t alignment = 0);

/**
 * Clears the external data from the model.
 * @param model Model to update.
 */
ONNX_LIGHT_PROTO_API void ClearExternalData(ModelProto &model);

/**
 * Applies :cpp:member:`SerializeOptions::raw_data_callback` and
 * :cpp:member:`SerializeOptions::node_callback` to every tensor/node in ``model`` in place.
 *
 * The callbacks mutate the model directly (the ``raw_data_callback`` is first asked for the
 * rewritten byte size, then invoked again with an onnx-light-allocated writable buffer of that
 * size so it can populate the serialized bytes and update tensor metadata). To avoid deep-copying
 * the whole model, the returned :cpp:class:`SerializeCallbackRestorer` records an undo action for
 * each visited tensor/node; keep it alive while serializing and let it restore the model
 * afterwards.
 */
[[nodiscard]] ONNX_LIGHT_PROTO_API SerializeCallbackRestorer
ApplySerializeRawDataCallback(ModelProto &model, const SerializeOptions &options);

/**
 * Rewrites an existing two-file ONNX model (one ``.onnx`` proto + one or more
 * external weights files) into a new ``(.onnx, weights)`` pair so that every
 * tensor's offset inside the destination weights file is aligned to
 * ``alignment`` bytes.
 *
 * The whole model is **never loaded in memory**:
 *
 *  - The source ``.onnx`` is parsed with ``skip_raw_data=true``, so the
 *    initializer metadata (including ``external_data``) is read but the
 *    tensor bytes are not.  Models whose initializers all live in external
 *    files only carry a few kilobytes of metadata.
 *  - For each tensor with ``external_data``, the function streams ``length``
 *    bytes from the source weights file at the recorded ``offset`` to the
 *    destination weights file at a newly aligned offset, copying at most
 *    ``chunk_size`` bytes per I/O call.  The tensor's ``external_data`` keys
 *    (``location``/``offset``/``length``) are updated in the in-memory proto
 *    to point at the new file and offset.
 *  - The updated proto is then serialized into ``dst_onnx_path``.
 *
 * Peak heap usage is therefore bounded by the proto metadata size plus
 * ``chunk_size`` bytes — independent of the total weights size.
 *
 * @param src_onnx_path     Path to the source ``.onnx`` file.  Initializer
 *                          ``external_data.location`` entries are resolved
 *                          relative to this file's parent directory.
 * @param dst_onnx_path     Destination ``.onnx`` file (created/truncated).
 * @param dst_weights_path  Destination weights file (created/truncated).
 *                          Its location relative to ``dst_onnx_path``'s parent
 *                          directory is stored in every tensor's
 *                          ``external_data.location``.
 * @param alignment         Alignment in bytes applied to each tensor's offset
 *                          in the destination weights file.  Must be a power
 *                          of two (>= 1).  Use 4096 for mmap-friendly pages.
 * @param chunk_size        Maximum number of bytes copied per read/write call.
 *                          Bounds peak memory used while copying.  Must be > 0.
 * @return The total number of bytes written to ``dst_weights_path``, including
 *         any alignment padding.
 *
 * @note Tensors **without** ``external_data`` (i.e. inline ``raw_data`` left in
 *       the source ``.onnx``) are preserved as-is in the destination ``.onnx``,
 *       only when their inline ``raw_data`` is smaller than the parser's
 *       ``raw_data_threshold`` — larger inline payloads would be skipped by
 *       ``skip_raw_data`` and lost.  The function therefore throws when it
 *       encounters such a tensor; externalize all big weights first (for
 *       example by saving the model once with ``TwoFilesWriteStream``).
 */
ONNX_LIGHT_PROTO_API offset_t AlignExternalDataStreaming(const std::string &src_onnx_path,
                                                         const std::string &dst_onnx_path,
                                                         const std::string &dst_weights_path,
                                                         int64_t alignment,
                                                         int64_t chunk_size = 4 * 1024 * 1024);

/**
 * Saves a model while reusing already-external weights of any previously saved
 * model the initializers were taken from.
 *
 * Companion of :func:`AlignExternalDataStreaming` for the scenario described in
 * the issue: a first model has already been written to disk (one ``.onnx`` +
 * one or more weights files) and was then loaded **without** external data, so
 * its initializers still carry the original ``external_data`` metadata.  A
 * model is built that mixes some of those reused initializers with new ones
 * carrying inline ``raw_data``.  This function serializes that model in a way
 * that avoids re-writing the reused weights:
 *
 *  - Initializers already marked as EXTERNAL are left untouched: their
 *    ``external_data`` entries (``location``, ``offset``, ``length``) are
 *    serialized as-is, so they keep referencing whatever weights file they
 *    already pointed at.  No byte is copied from those files.  The caller is
 *    responsible for the recorded ``location`` remaining resolvable relative
 *    to ``dst_onnx_path``'s parent directory (for example by saving the
 *    model next to the first model, or by using an absolute path on the first
 *    model's initializers).
 *  - Initializers carrying inline ``raw_data`` (the "new" weights) are written
 *    out to a single secondary weights file named ``<dst_onnx_path>.data``
 *    (placed next to ``dst_onnx_path``) at aligned offsets.  Their inline
 *    bytes are cleared from the in-memory proto and their ``external_data``
 *    entries are set to point at that secondary file (location stored
 *    relative to ``dst_onnx_path``'s parent directory).
 *  - The resulting proto is serialized to ``dst_onnx_path`` as a single
 *    ``.onnx`` file.  The secondary weights file is created only when the
 *    model has at least one new inline initializer; it is not created at all
 *    when every initializer is reused from the first model.
 *
 * @param model           Model, mutated in place.  After the call, the inline
 *                        ``raw_data`` of new initializers has been moved to
 *                        the secondary weights file and their
 *                        ``external_data`` updated accordingly.
 * @param dst_onnx_path   Destination ``.onnx`` file (created/truncated).  The
 *                        secondary weights file (when needed) is created at
 *                        ``dst_onnx_path + ".data"``.
 * @param options         Serializing options.  Only ``alignment`` (inherited
 *                        from :cpp:class:`TensorBufferOptions`) is honored:
 *                        it controls the alignment in bytes applied to each
 *                        new tensor's offset in the secondary weights file
 *                        (``0`` disables alignment; use ``4096`` for
 *                        mmap-friendly pages).
 * @return The total number of bytes written to the secondary weights file,
 *         including any alignment padding (``0`` when no new initializer
 *         needed to be written).
 *
 * @note Tensors that have neither inline ``raw_data`` nor ``external_data``
 *       are left untouched (e.g. small tensors that use the typed ``*_data``
 *       fields).  A tensor having both inline ``raw_data`` and an EXTERNAL
 *       ``data_location`` is rejected.
 */
ONNX_LIGHT_PROTO_API offset_t
SaveModelWithSharedExternalData(ModelProto &model, const std::string &dst_onnx_path,
                                const SerializeOptions &options = SerializeOptions{});

/**
 * Transfers all tensor raw_data whose size is >= opts.raw_data_threshold into a single
 * contiguous buffer owned via a shared_ptr, updating each qualifying tensor's raw_data
 * to borrow from that buffer.  The buffer is kept alive by the shared_ptr stored inside
 * each tensor's ByteSpan; the caller does not need to retain the returned shared_ptr
 * for the tensors to remain valid.
 *
 * Mirrors the no-copy external-data loading scenario: each tensor borrows a slice
 * of a single shared buffer, avoiding per-tensor allocations.
 *
 * @param model Model whose tensors will be consolidated in-place.
 * @param opts  Options controlling the size threshold and byte alignment.
 *              - raw_data_threshold: only tensors with raw_data.size() >= this value are moved.
 *              - alignment: if > 0, each tensor's offset is padded to a multiple of this value.
 * @return      Shared ownership handle for the consolidated buffer, or nullptr if no tensors
 *              qualified.  The buffer lifetime is also managed by the individual tensors.
 */
ONNX_LIGHT_PROTO_API std::shared_ptr<uint8_t[]>
ConsolidateTensorsToBuffer(ModelProto &model,
                           const TensorBufferOptions &opts = TensorBufferOptions{});

/**
 * Thrown by :func:`ConvertModelToExternalData` when ``location`` already
 * exists on disk.  The Python bindings translate this to
 * :class:`FileExistsError`.
 */
class ONNX_LIGHT_PROTO_API ExternalDataLocationExistsError : public std::runtime_error {
public:
  using std::runtime_error::runtime_error;
  ~ExternalDataLocationExistsError() override;
};

/**
 * Marks every initializer tensor of *model* whose ``raw_data`` is at least
 * ``size_threshold`` bytes long as EXTERNAL.  The actual bytes are not
 * written; they remain in ``raw_data`` and are flushed to disk by the next
 * serialization call (e.g. :func:`SerializeModelProtoToStream` /
 * :func:`PopulateExternalData`).
 *
 * Mirrors :func:`onnx.external_data_helper.convert_model_to_external_data`
 * on top of onnx-light's protos.
 *
 * @param model Model to modify in place.
 * @param all_tensors_to_one_file When ``true`` (default), every qualifying
 *        tensor points at the same external file (``location`` or a
 *        generated ``<uuid>.data`` name).  When ``false``, each tensor is
 *        given its own file named after the tensor.
 * @param location Relative path of the external data file.  Must be
 *        relative to the model file.  Ignored when
 *        ``all_tensors_to_one_file=false``.  Empty means "generate a name".
 * @param size_threshold Only tensors whose ``raw_data`` size is greater
 *        than or equal to ``size_threshold`` bytes are moved to external
 *        storage.  Set to ``0`` to externalize every tensor with raw data.
 * @param convert_attribute When ``true``, also externalize tensors stored
 *        inside node attributes (``AttributeProto.t`` and
 *        ``AttributeProto.tensors``).
 * @throws std::invalid_argument When ``location`` is an absolute path.
 * @throws ExternalDataLocationExistsError When ``location`` already exists.
 */
ONNX_LIGHT_PROTO_API void ConvertModelToExternalData(ModelProto &model,
                                                     bool all_tensors_to_one_file = true,
                                                     const std::string &location = "",
                                                     size_t size_threshold = 1024,
                                                     bool convert_attribute = false);

/**
 * Loads external tensor bytes into *model* in place.
 *
 * For every tensor whose data lives in an external file (i.e.
 * ``data_location == EXTERNAL``), reads the bytes from ``base_dir`` into
 * the tensor's ``raw_data`` field, resets ``data_location`` to ``DEFAULT``
 * and clears the ``external_data`` entries.
 *
 * Mirrors :func:`onnx.external_data_helper.load_external_data_for_model`.
 *
 * @param model Model whose external tensors are loaded in place.
 * @param base_dir Directory that contains the external data files
 *        referenced by the tensors.
 */
ONNX_LIGHT_PROTO_API void LoadExternalDataForModel(ModelProto &model, const std::string &base_dir);

/** Returns whether two deferred tensors share a backing-file snapshot and byte range,
 * without opening or reading their backing files. */
ONNX_LIGHT_PROTO_API bool HaveSameDeferredWeightSource(const TensorProto &left,
                                                       const TensorProto &right);

/** Returns whether a deferred or external tensor payload has not been loaded. */
ONNX_LIGHT_PROTO_API bool HasUnavailableTensorData(const TensorProto &tensor);

/** Returns whether standalone comparison is unsafe due to deferred or unloaded external data. */
ONNX_LIGHT_PROTO_API bool HasDeferredOrUnloadedTensorData(const NodeProto &node);
ONNX_LIGHT_PROTO_API bool HasDeferredOrUnloadedTensorData(const GraphProto &graph);
ONNX_LIGHT_PROTO_API bool HasDeferredOrUnloadedTensorData(const FunctionProto &function);

/**
 * IteratorTensorProto is an iterator that traverses all TensorProto objects.
 */
class ONNX_LIGHT_PROTO_API IteratorTensorProto {
protected:
  /**
   * Tracks traversal indices for one scope in the DFS stack.
   */
  struct Position {
    Position(utils::RepeatedProtoField<NodeProto> *nodes = nullptr,
             utils::RepeatedProtoField<TensorProto> *initializers = nullptr,
             utils::RepeatedProtoField<AttributeProto> *attributes = nullptr,
             utils::RepeatedProtoField<SparseTensorProto> *sparse_initializers = nullptr,
             GraphProto *graph = nullptr)
        : nodes(nodes), initializers(initializers), attributes(attributes),
          sparse_initializers(sparse_initializers), graph(graph) {}

    /**
     * Points to the nodes traversed at this stack level.
     */
    utils::RepeatedProtoField<NodeProto> *nodes = nullptr;
    /**
     * Points to the optional initializer list at this stack level.
     */
    utils::RepeatedProtoField<TensorProto> *initializers = nullptr;
    /**
     * Points to function-default attributes when no node owns them.
     */
    utils::RepeatedProtoField<AttributeProto> *attributes = nullptr;
    utils::RepeatedProtoField<SparseTensorProto> *sparse_initializers = nullptr;
    GraphProto *graph = nullptr;
    bool validated_extensions = false;
    /**
     * Stores the current node index.
     */
    size_t node_index = 0;
    /**
     * Stores the current attribute index in node->ref_attribute().
     */
    size_t attr_index = 0;
    /**
     * Stores the tensor and graph indices within the current attribute.
     */
    size_t attr_tensor_index = 0;
    size_t attr_sparse_tensor_index = 0;
    size_t attr_graph_index = 0;
    bool attr_repeated_fields = false;
    /**
     * Stores the current initializer index.
     */
    size_t node_initializer_index = 0;
    size_t sparse_initializer_index = 0;
    std::vector<utils::detail::LayoutTensor> layout_tensors;
    size_t layout_tensor_index = 0;
    bool collected_layouts = false;
  };

public:
  /**
   * Initializes the iterator from a graph root.
   * @param graph Root graph to traverse.
   */
  explicit inline IteratorTensorProto(GraphProto *graph) : tp_(nullptr), positions_() {
    positions_.emplace_back(Position{&graph->ref_node(), &graph->ref_initializer(), nullptr,
                                     &graph->ref_sparse_initializer(), graph});
  }
  /**
   * Initializes the iterator from a model, including functions and rewrite plans.
   * @param model Root model to traverse.
   */
  explicit IteratorTensorProto(ModelProto *model);
  /**
   * Returns the current tensor reference.
   */
  inline TensorProto &operator*() { return *tp_; }
  /**
   * Returns the current tensor pointer.
   */
  inline TensorProto *operator->() { return tp_; }
  /** Returns the current tensor's owning graph, or nullptr for function-level tensors. */
  inline GraphProto *graph() const {
    if (positions_.empty())
      return nullptr;
    const auto &pos = positions_.back();
    return pos.layout_tensor_index == 0 ? pos.graph
                                        : pos.layout_tensors[pos.layout_tensor_index - 1].graph;
  }
  /** Returns whether the current tensor belongs to a struct declaration or codec. */
  inline bool requires_embedded_storage() const {
    if (positions_.empty())
      return false;
    const auto &pos = positions_.back();
    return pos.layout_tensor_index != 0 &&
           pos.layout_tensors[pos.layout_tensor_index - 1].embedded_only;
  }
  /**
   * Advances to the next tensor.
   * Returns true when one is found.
   * Rejects deferred sources in unsupported extension-owned tensors.
   */
  bool next();

private:
  /**
   * Stores the current tensor found by the traversal.
   */
  TensorProto *tp_;
  /**
   * Stores the DFS traversal stack.
   */
  std::vector<Position> positions_;
};

//////////////
// Serializing
//////////////

/**
 * The function saves the ONNX model to a binary stream.
 * When external weights are written, temporary external_data metadata is
 * removed by default (clear_external_data=true), so two-file serialization
 * leaves ModelProto unchanged after the call.
 * @tparam T ONNX proto type to serialize.
 * @param stream Output stream.
 * @param options Serialization options.
 * @param clear_external_data If true, removes temporary external_data metadata after
 * serialization.
 */
template <typename T>
inline bool SerializeProtoToStream(T &, utils::BinaryWriteStream &, SerializeOptions &,
                                   bool clear_external_data = true) {
  EXT_THROW("SerializeProtoToStream is not implemented for type ", typeid(T).name(),
            ", clear_external_data=", clear_external_data);
}

/**
 * The function saves the ONNX model to a binary stream.
 * When external weights are written, temporary external_data metadata is
 * removed by default (clear_external_data=true), so two-file serialization
 * leaves ModelProto unchanged after the call.
 * @param model Model to serialize.
 * @param stream Output stream.
 * @param options Serialization options.
 * @param clear_external_data If true, removes temporary external_data metadata after
 * serialization.
 * @return ``false`` when ``options.max_serialized_size_bytes`` is exceeded.
 */
ONNX_LIGHT_PROTO_API bool SerializeModelProtoToStream(ModelProto &model,
                                                      utils::BinaryWriteStream &stream,
                                                      SerializeOptions &options,
                                                      bool clear_external_data = true);

/**
 * Returns ``false`` when ``options.max_serialized_size_bytes`` is non-zero and *total_size*
 * exceeds the configured limit.
 */
ONNX_LIGHT_PROTO_API bool EnforceMaxSerializedSize(const SerializeSizeResult &total_size,
                                                   const SerializeOptions &options,
                                                   const char *context);

/**
 * Specializes SerializeProtoToStream for ModelProto.
 */
template <>
inline bool SerializeProtoToStream(ModelProto &model, utils::BinaryWriteStream &stream,
                                   SerializeOptions &options, bool clear_external_data) {
  return SerializeModelProtoToStream(model, stream, options, clear_external_data);
}

/**
 * Specializes SerializeProtoToStream for a self-contained PipelineProto.
 *
 * External-weight output is intentionally unsupported because a pipeline owns
 * multiple independent models and therefore has no single external-data namespace.
 */
template <>
inline bool SerializeProtoToStream(PipelineProto &pipeline, utils::BinaryWriteStream &stream,
                                   SerializeOptions &options, bool) {
  EXT_ENFORCE(options.format == SerializeFormat::kOnnx,
              "PipelineProto serialization only supports SerializeFormat::kOnnx.");
  EXT_ENFORCE(!stream.ExternalWeights(),
              "PipelineProto serialization does not support external-weight output.");
  if (options.raw_data_callback || options.node_callback) {
    SerializeCallbackRestorer restorer = ApplySerializeRawDataCallback(pipeline, options);
    SerializeOptions local_options = options;
    local_options.raw_data_callback = {};
    local_options.node_callback = {};
    return SerializeProtoToStream(pipeline, stream, local_options, false);
  }
  if (options.is_parallel())
    stream.StartThreadPool(options.num_threads);
  SerializeSizeResult total_size = pipeline.SerializeSize(stream, options);
  if (!EnforceMaxSerializedSize(total_size, options, "SerializePipelineProtoToStream"))
    return false;
  pipeline.SerializeToStream(stream, options);
  if (options.is_parallel())
    stream.WaitForDelayedBlock();
  return true;
}

//////////
// Parsing
//////////

/**
 * Extracts integer payload values from a :cpp:class:`TensorProto`.
 *
 * The function first reads from the type-specific repeated fields
 * (``int64_data``, ``int32_data``, ``uint64_data``) when present, and
 * otherwise falls back to decoding ``raw_data`` in little-endian order,
 * as required by ONNX.
 *
 * Supported element types are INT8/16/32/64 and UINT8/16/32/64.
 *
 * @param tensor_proto Tensor to read integer payload values from.
 * @param out Output vector receiving extracted values in storage order.
 *            Cleared before being filled.
 * @return ``true`` on successful extraction, ``false`` when tensor data
 *         is absent or the tensor type/encoding is not supported.
 */
ONNX_LIGHT_PROTO_API bool ReadIntegerValues(const TensorProto &tensor_proto,
                                            std::vector<int64_t> &out);

/**
 * Extracts floating-point payload values from a TensorProto into ``out``.
 *
 * The function reads from the type-specific repeated field
 * (``float_data`` for FLOAT, ``double_data`` for DOUBLE) when populated
 * and otherwise falls back to ``raw_data`` (little-endian fixed-width,
 * as required by ONNX).
 *
 * Supported element types are FLOAT and DOUBLE.
 *
 * @param tensor_proto Tensor to read floating-point payload values from.
 * @param out Output vector receiving extracted values in storage order.
 *            Cleared before being filled.
 * @return ``true`` on successful extraction, ``false`` when tensor data
 *         is absent or the tensor type/encoding is not supported.
 */
ONNX_LIGHT_PROTO_API bool ReadFloatingValues(const TensorProto &tensor_proto,
                                             std::vector<double> &out);

/**
 * Reads the first element of ``tensor`` as a ``double``.
 *
 * The value is taken from the type-specific repeated field when populated and
 * otherwise decoded from ``raw_data`` in little-endian order, reading only the
 * leading element (no whole-tensor allocation). Numeric element types
 * (FLOAT, DOUBLE, INT8/16/32/64, UINT8/16/32/64 and BOOL) are supported.
 *
 * @param tensor Tensor to read the leading scalar from.
 * @param out Output receiving the decoded value on success; left unchanged
 *            otherwise.
 * @return ``true`` when a value was decoded, ``false`` when the tensor is empty
 *         or its element type is not supported.
 */
ONNX_LIGHT_PROTO_API bool ReadScalarAsDouble(const TensorProto &tensor, double &out);

/**
 * Returns a reference to a shared, permanently empty vector of node pointers.
 *
 * Useful as a canonical empty result for lookups that return
 * ``const std::vector<const NodeProto *> &`` and would otherwise need to
 * materialise a temporary.
 *
 * @return A reference to a static empty vector.
 */
inline const std::vector<const NodeProto *> &EmptyNodeList() {
  static const std::vector<const NodeProto *> empty;
  return empty;
}

/**
 * The function reads the ONNX model from a binary stream.
 * If external weights is triggered, the model is modified to add external data.
 * @tparam T ONNX proto type to parse.
 * @param stream Input stream.
 * @param options Parsing options.
 * @param clear_external_data If true, removes temporary external_data metadata after parsing.
 */
template <typename T>
inline void ParseProtoFromStream(T &, utils::BinaryStream &, ParseOptions &,
                                 bool clear_external_data = true) {
  EXT_THROW("ParseProtoFromStream is not implemented for type ", typeid(T).name(),
            ", clear_external_data=", clear_external_data);
}

/**
 * The function reads the ONNX model from a binary stream.
 * If external weights is triggered, the model is modified to add external data.
 * @param model Model to parse.
 * @param stream Input stream.
 * @param options Parsing options.
 * @param clear_external_data If true, removes temporary external_data metadata after parsing.
 */
ONNX_LIGHT_PROTO_API void ParseModelProtoFromStream(ModelProto &model, utils::BinaryStream &stream,
                                                    ParseOptions &options,
                                                    bool clear_external_data = true);

/**
 * Specializes ParseProtoFromStream for ModelProto.
 */
template <>
inline void ParseProtoFromStream(ModelProto &model, utils::BinaryStream &stream,
                                 ParseOptions &options, bool clear_external_data) {
  ParseModelProtoFromStream(model, stream, options, clear_external_data);
}

/**
 * Parses a pipeline, resolving each stage's weights when the stream provides external data.
 * @param pipeline Pipeline to parse.
 * @param stream Input stream shared by every stage.
 * @param options Parsing options.
 * @param clear_external_data If true, removes external references after loading their bytes.
 */
ONNX_LIGHT_PROTO_API void ParsePipelineProtoFromStream(PipelineProto &pipeline,
                                                       utils::BinaryStream &stream,
                                                       ParseOptions &options,
                                                       bool clear_external_data = true);

/** Specializes ParseProtoFromStream for PipelineProto. */
template <>
inline void ParseProtoFromStream(PipelineProto &pipeline, utils::BinaryStream &stream,
                                 ParseOptions &options, bool clear_external_data) {
  ParsePipelineProtoFromStream(pipeline, stream, options, clear_external_data);
}

////////////////////
// Input/output helpers
////////////////////

/**
 * Appends a batch of input names to ``proto`` in a single call.
 *
 * Works with any ONNX proto exposing an ``add_input`` member that accepts the
 * elements of ``names`` (typically ``NodeProto``, ``FunctionProto`` and
 * any other proto with a ``FIELD_REPEATED_STR(input, ...)`` field). Allows
 * passing an ``std::initializer_list<const char *>``, ``std::vector<std::string>``
 * or any other range whose elements are accepted by ``add_input``.
 *
 * @tparam ProtoT  ONNX proto type with an ``add_input`` member function.
 * @tparam Range   Range whose elements are accepted by ``ProtoT::add_input``.
 * @param  proto   Proto to append names to.
 * @param  names   Range of input names to append, in order.
 */
template <typename ProtoT, typename Range>
inline void AddInputs(ProtoT &proto, const Range &names) {
  for (const auto &name : names) {
    proto.add_input(name);
  }
}

/// initializer_list overload of :ref:`AddInputs` so call sites can pass a
/// brace-enclosed list of names directly (e.g. ``AddInputs(node, {"a", "b"})``)
/// without specifying the template arguments explicitly.
template <typename ProtoT, typename T>
inline void AddInputs(ProtoT &proto, std::initializer_list<T> names) {
  for (const auto &name : names) {
    proto.add_input(name);
  }
}

/**
 * Appends a batch of output names to ``proto`` in a single call. See
 * :ref:`AddInputs` for the requirements on ``ProtoT`` and ``Range``.
 *
 * @tparam ProtoT  ONNX proto type with an ``add_output`` member function.
 * @tparam Range   Range whose elements are accepted by ``ProtoT::add_output``.
 * @param  proto   Proto to append names to.
 * @param  names   Range of output names to append, in order.
 */
template <typename ProtoT, typename Range>
inline void AddOutputs(ProtoT &proto, const Range &names) {
  for (const auto &name : names) {
    proto.add_output(name);
  }
}

/// initializer_list overload of :ref:`AddOutputs`.
template <typename ProtoT, typename T>
inline void AddOutputs(ProtoT &proto, std::initializer_list<T> names) {
  for (const auto &name : names) {
    proto.add_output(name);
  }
}

////////////////////
// Pipeline factory
////////////////////

/**
 * Builds a :class:`PipelineProto` by copying existing model protos.
 *
 * The prefill model is required. Decode, embedding and encoder models are copied when
 * their pointers are non-null. The returned pipeline owns its
 * copies and is therefore independent of the source protos.
 *
 * @param prefill Required prompt-processing model.
 * @param decode Optional token-decoding model.
 * @param embedding Optional token-embedding model.
 * @param encoder Optional one-time encoder model.
 * @return A pipeline containing copies of the supplied protos.
 */
ONNX_LIGHT_PROTO_API PipelineProto MakePipeline(const ModelProto &prefill,
                                                const ModelProto *decode = nullptr,
                                                const ModelProto *embedding = nullptr,
                                                const ModelProto *encoder = nullptr);

////////////////////
// Node factory
////////////////////

/**
 * Builds a :class:`NodeProto` with the given ``op_type``, input and output
 * names, and optional ``domain`` / ``name``. This is the C++ counterpart to
 * :func:`onnx.helper.make_node` and the recommended way to create a node
 * everywhere a single-node proto is needed (test cases, fixtures, fuzzers,
 * shape-inference unit tests, etc.).
 *
 * Inputs and outputs are passed as ``std::vector<std::string>``, which also
 * accepts brace-enclosed lists of string literals
 * (e.g. ``MakeNode("Add", {"a", "b"}, {"c"})``).
 *
 * @param  op_type Operator type (e.g. ``"Conv"``).
 * @param  inputs  Input names, appended in order.
 * @param  outputs Output names, appended in order.
 * @param  domain  Optional operator domain. When ``nullptr`` the field is
 *                 left untouched (i.e. defaults to the empty ``ai.onnx``
 *                 domain).
 * @param  name    Optional node name. When ``nullptr`` the field is left
 *                 untouched.
 * @return A populated :class:`NodeProto`.
 */
ONNX_LIGHT_PROTO_API NodeProto MakeNode(const char *op_type, const std::vector<std::string> &inputs,
                                        const std::vector<std::string> &outputs,
                                        const char *domain = nullptr, const char *name = nullptr);

/**
 * Appends a new node to ``graph`` with the given ``op_type``, input and output
 * names, and optional ``domain`` / ``name``, and returns a reference to the
 * newly added node. This is a thin convenience wrapper combining
 * :ref:`MakeNode` with ``graph.add_node()``; use it instead of
 * ``*graph.add_node() = MakeNode(...)`` when subsequent code needs to attach
 * attributes to the node.
 *
 * @param  graph   Graph to append the node to.
 * @param  op_type Operator type (e.g. ``"Conv"``).
 * @param  inputs  Input names, appended in order.
 * @param  outputs Output names, appended in order.
 * @param  domain  Optional operator domain.
 * @param  name    Optional node name.
 * @return Reference to the newly added node, owned by ``graph``.
 */
ONNX_LIGHT_PROTO_API NodeProto &AddNode(GraphProto &graph, const char *op_type,
                                        const std::vector<std::string> &inputs,
                                        const std::vector<std::string> &outputs,
                                        const char *domain = nullptr, const char *name = nullptr);

////////////////////
// Initializer factory
////////////////////

/**
 * Builds a :class:`TensorProto` initializer named ``name`` carrying the given
 * ``dims`` and ``values``. The :enum:`TensorProto::DataType` of the produced
 * tensor is deduced from ``T`` and the values are stored in the matching
 * typed payload field (``int64_data`` for ``int64_t``, ``float_data`` for
 * ``float``, ...). This is the C++ counterpart to
 * :func:`onnx.helper.make_tensor` and the recommended way to build an
 * initializer everywhere a single :class:`TensorProto` is needed (test cases,
 * fixtures, shape-inference unit tests, etc.).
 *
 * Explicit specializations are provided for ``int64_t``, ``int32_t``,
 * ``uint64_t``, ``uint16_t``, ``float``, ``double`` and ``std::string``.
 * The ``uint16_t`` specialization stores each value as a FLOAT16 bit-pattern
 * in ``int32_data`` (per the ONNX spec for 16-bit element types).
 *
 * The product of ``dims`` is **not** validated against ``values.size()``: a
 * scalar initializer is built by passing an empty ``dims`` vector and a
 * single value (or, for variable-length payloads such as strings, by passing
 * the relevant shape).
 *
 * @tparam T      Element type of ``values``.
 * @param  name   Initializer name written to ``TensorProto::name``.
 * @param  dims   Tensor shape, copied into ``TensorProto::dims``.
 * @param  values Tensor payload, appended to the typed data field matching ``T``.
 * @return A populated :class:`TensorProto`.
 */
template <typename T>
ONNX_LIGHT_PROTO_API TensorProto MakeInitializer(const char *name, const std::vector<int64_t> &dims,
                                                 const std::vector<T> &values);

/**
 * Appends a new initializer to ``graph`` built by :ref:`MakeInitializer` and
 * returns a reference to the newly added initializer. Thin convenience wrapper
 * around ``*graph.add_initializer() = MakeInitializer(...)`` mirroring
 * :ref:`AddNode` / :ref:`MakeNode`. Use it instead of the manual
 * ``add_initializer`` + ``set_name`` + ``set_data_type`` + ``add_dims`` +
 * ``ref_xxx_data().push_back(...)`` boilerplate.
 *
 * @tparam T      Element type of ``values``.
 * @param  graph  Graph to append the initializer to.
 * @param  name   Initializer name.
 * @param  dims   Tensor shape.
 * @param  values Tensor payload.
 * @return Reference to the newly added initializer, owned by ``graph``.
 */
template <typename T>
ONNX_LIGHT_PROTO_API TensorProto &AddInitializer(GraphProto &graph, const char *name,
                                                 const std::vector<int64_t> &dims,
                                                 const std::vector<T> &values);

/**
 * Convenience overload of :ref:`MakeInitializer` for 1-D ``INT64`` "shape"
 * initializers — by far the most common case (e.g. the ``shape`` input of
 * ``Reshape``, the ``axes`` input of ``Unsqueeze`` / ``Squeeze``, the
 * ``starts`` / ``ends`` / ``steps`` inputs of ``Slice``, ...). Equivalent to
 * ``MakeInitializer<int64_t>(name, {values.size()}, values)``.
 *
 * @param  name   Initializer name.
 * @param  values 1-D INT64 payload; the tensor shape is set to
 *                ``{values.size()}``.
 * @return A populated :class:`TensorProto`.
 */
ONNX_LIGHT_PROTO_API TensorProto MakeInitializerShape(const char *name,
                                                      const std::vector<int64_t> &values);

/// Companion of :ref:`MakeInitializerShape` for :ref:`AddInitializer`.
ONNX_LIGHT_PROTO_API TensorProto &AddInitializerShape(GraphProto &graph, const char *name,
                                                      const std::vector<int64_t> &values);

/**
 * Appends a single FLOAT attribute (``name`` -> ``value``) to ``proto``.
 *
 * Works with any ONNX proto exposing an ``add_attribute`` member that returns
 * an ``AttributeProto *`` (typically ``NodeProto``).
 *
 * @tparam ProtoT  ONNX proto type with an ``add_attribute`` member function.
 * @param  proto   Proto to append the attribute to.
 * @param  name    Attribute name.
 * @param  value   Attribute float value.
 */
template <typename ProtoT>
inline void AddFloatAttribute(ProtoT &proto, const char *name, float value) {
  AttributeProto *attr = proto.add_attribute();
  attr->set_name(name);
  attr->set_type(AttributeProto::AttributeType::FLOAT);
  attr->set_f(value);
}

/**
 * Appends the canonical ``axis`` INT attribute to ``node``. Shorthand for the
 * ``axis``-INT attribute that virtually every ONNX op exposing an axis uses
 * (``Concat``, ``Softmax``, ``Gather``, ``Split``, ...). Equivalent
 * to ``AddAttribute<int64_t>(node, "axis", axis)``.
 *
 * @param node Target node.
 * @param axis Axis value (may be negative; the caller is responsible for
 *             passing a valid range for the target op).
 */
inline void AddAxisAttribute(NodeProto &node, int64_t axis) {
  AttributeProto *attr = node.add_attribute();
  attr->set_name("axis");
  attr->set_type(AttributeProto::AttributeType::INT);
  attr->set_i(axis);
}

/////////////
// Attribute
/////////////

/**
 * Appends an AttributeProto carrying ``value`` named ``name`` to ``node`` and
 * returns a pointer to the newly added attribute.  The proto field used and
 * the recorded ``AttributeProto::AttributeType`` are inferred from ``T``.
 * Specializations are provided for the most common attribute payloads
 * (``int64_t``, ``float``, strings, and homogeneous vectors thereof).
 *
 * @tparam T Attribute value type.
 * @param node Target node.
 * @param name Attribute name.
 * @param value Attribute value.
 * @return Pointer to the newly added attribute.
 */
template <typename T>
AttributeProto *AddAttribute(NodeProto &node, const char *name, const T &value);

template <>
inline AttributeProto *AddAttribute(NodeProto &node, const char *name, const int64_t &value) {
  AttributeProto *attr = node.add_attribute();
  attr->set_name(name);
  attr->set_type(AttributeProto::AttributeType::INT);
  attr->set_i(value);
  return attr;
}

template <>
inline AttributeProto *AddAttribute(NodeProto &node, const char *name, const float &value) {
  AttributeProto *attr = node.add_attribute();
  attr->set_name(name);
  attr->set_type(AttributeProto::AttributeType::FLOAT);
  attr->set_f(value);
  return attr;
}

template <>
inline AttributeProto *AddAttribute(NodeProto &node, const char *name, const std::string &value) {
  AttributeProto *attr = node.add_attribute();
  attr->set_name(name);
  attr->set_type(AttributeProto::AttributeType::STRING);
  attr->set_s(value);
  return attr;
}

template <>
inline AttributeProto *AddAttribute(NodeProto &node, const char *name,
                                    const std::vector<int64_t> &values) {
  AttributeProto *attr = node.add_attribute();
  attr->set_name(name);
  attr->set_type(AttributeProto::AttributeType::INTS);
  for (int64_t v : values) {
    attr->ints().push_back(v);
  }
  return attr;
}

template <>
inline AttributeProto *AddAttribute(NodeProto &node, const char *name,
                                    const std::vector<float> &values) {
  AttributeProto *attr = node.add_attribute();
  attr->set_name(name);
  attr->set_type(AttributeProto::AttributeType::FLOATS);
  for (float v : values) {
    attr->floats().push_back(v);
  }
  return attr;
}

template <>
inline AttributeProto *AddAttribute(NodeProto &node, const char *name,
                                    const std::vector<std::string> &values) {
  AttributeProto *attr = node.add_attribute();
  attr->set_name(name);
  attr->set_type(AttributeProto::AttributeType::STRINGS);
  for (const std::string &v : values) {
    *attr->add_strings() = utils::String(v);
  }
  return attr;
}

/**
 * Returns a pointer to the first attribute of ``node`` whose name equals
 * ``name``, or ``nullptr`` when no such attribute exists. The returned
 * pointer is non-owning and remains valid for the lifetime of ``node``.
 *
 * @param node Node to scan.
 * @param name Attribute name to look up (null-terminated C string).
 * @return Pointer to the matching attribute, or ``nullptr`` if absent.
 */
inline const AttributeProto *FindAttribute(const NodeProto &node, const char *name) {
  for (int i = 0; i < node.attribute_size(); ++i) {
    const AttributeProto &attr = node.attribute(i);
    if (attr.ref_name() == name) {
      return &attr;
    }
  }
  return nullptr;
}

/**
 * Returns the value of the scalar attribute ``name`` of ``node``, or
 * ``default_value`` when the attribute is absent. The proto accessor used
 * to read the value is inferred from ``T``. Specializations are provided
 * for ``int64_t``, ``float``, and ``std::string``.
 *
 * @tparam T Attribute scalar type.
 * @param node Node to scan.
 * @param name Attribute name.
 * @param default_value Value returned when the attribute is missing.
 */
template <typename T>
T GetAttributeOr(const NodeProto &node, const char *name, const T &default_value);

template <>
inline int64_t GetAttributeOr(const NodeProto &node, const char *name,
                              const int64_t &default_value) {
  const AttributeProto *attr = FindAttribute(node, name);
  return attr == nullptr ? default_value : attr->ref_i();
}

template <>
inline float GetAttributeOr(const NodeProto &node, const char *name, const float &default_value) {
  const AttributeProto *attr = FindAttribute(node, name);
  return attr == nullptr ? default_value : attr->ref_f();
}

template <>
inline std::string GetAttributeOr(const NodeProto &node, const char *name,
                                  const std::string &default_value) {
  const AttributeProto *attr = FindAttribute(node, name);
  return attr == nullptr ? default_value : std::string(attr->ref_s());
}

/**
 * Reads the repeated INTS attribute ``name`` of ``node``. When present its
 * values are appended to ``out`` in order and the function returns ``true``;
 * otherwise ``out`` is left unchanged and the function returns ``false``.
 *
 * @param node Node to scan.
 * @param name Attribute name.
 * @param out  Destination vector. Values are appended (existing content is
 *             preserved).
 * @return ``true`` when the attribute was found, ``false`` otherwise.
 */
inline bool GetAttributeInts(const NodeProto &node, const char *name, std::vector<int64_t> &out) {
  const AttributeProto *attr = FindAttribute(node, name);
  if (attr == nullptr) {
    return false;
  }
  for (int64_t v : attr->ref_ints()) {
    out.push_back(v);
  }
  return true;
}

/**
 * Returns a reference to the GraphProto carried by the attribute named ``attr_name``
 * on ``node``. Throws ``std::invalid_argument`` when the attribute is missing or
 * does not hold a GraphProto. The optional ``context`` string is prefixed to the
 * thrown error message (e.g. the name of the caller) for diagnostic purposes.
 *
 * @param node      Node to inspect.
 * @param attr_name Name of the attribute to look up.
 * @param context   Optional caller context used as a prefix in error messages.
 * @return Const reference to the GraphProto attribute.
 */
ONNX_LIGHT_PROTO_API const GraphProto &
FindGraphAttribute(const NodeProto &node, const char *attr_name, const char *context = nullptr);

} // namespace ONNX_LIGHT_NAMESPACE
