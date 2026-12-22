// Internal header shared by the translation units implementing AddOnnxPyProto.
#pragma once

#include <nanobind/nanobind.h>

#include "_onnxpy_callback_registry.h"
#include "_onnxpy_dlpack.h"
#include "_onnxpy_node_list.h"
#include "_onnxpyprotoop.h"
#include "onnx.h"
#include "onnx_core/graph/graph_manipulations.h"
#include "onnx_crypt.h"
#include "onnx_helper.h"
#include "onnx_lib/common/platform_helpers.h"
#include "onnx_lib/onnx-data.pb.h"
#include "onnx_verify.h"
#include "stream.h"
#include <algorithm>
#include <cctype>
#include <cstring>
#include <limits>
#include <memory>
#include <nanobind/make_iterator.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/bind_map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unordered_set.h>
#include <nanobind/stl/vector.h>
#include <optional>
#include <type_traits>

namespace nb = nanobind;
using namespace ONNX_LIGHT_NAMESPACE;

namespace onnxpy_proto_internal {
constexpr size_t MAX_SHORT_REPR_LENGTH = 60;

struct ImportedDLPackOwner {
  void *managed = nullptr;
  bool versioned = false;

  ~ImportedDLPackOwner() {
    if (!managed)
      return;
    nb::gil_scoped_acquire gil;
    if (versioned) {
      auto *tensor = static_cast<DLManagedTensorVersioned *>(managed);
      if (tensor->deleter)
        tensor->deleter(tensor);
    } else {
      auto *tensor = static_cast<DLManagedTensor *>(managed);
      if (tensor->deleter)
        tensor->deleter(tensor);
    }
  }
};

utils::ByteSpan::BorrowedStorage PythonBufferStorage(nb::handle array, nb::handle ndarray);

TensorProto TensorProtoFromDLPack(nb::object array, const std::string &name, nb::handle ndarray);

struct TensorProtoDLPackOwner {
  nb::object proto;
  std::shared_ptr<void> buffer;
  std::shared_ptr<void> export_guard;
};

nb::object MakeTensorProtoDLPack(nb::handle self);

struct ReleasedDLPackOwner {
  DLManagedTensor managed{};
  DLManagedTensor *native = nullptr;

  static void Remove(DLManagedTensor *managed) {
    // A consumer may release from a native worker thread. Storage callbacks can own Python objects.
    nb::gil_scoped_acquire gil;
    auto *owner = static_cast<ReleasedDLPackOwner *>(managed->manager_ctx);
    if (owner->native)
      owner->native->deleter(owner->native);
    delete owner;
  }
};

nb::object ReleaseTensorProtoDLPack(TensorProto &tensor);

// Adapts a Python callable to ParseOptions::raw_data_callback. The callable is invoked as
// ``fn(tensor, graph)`` for every parsed TensorProto that has raw_data and must return either
// ``None`` (ownership unchanged) or a zero-argument callable used as the tensor's raw_data
// deleter. ``graph`` is the parent GraphProto or ``None`` when the tensor is parsed on its own.
// The Python object is held by value so the deleter retrieved by std::function::target keeps a
// live reference, and the GIL is reacquired around every Python call.
struct PyRawDataCallback {
  onnxpy_callbacks::PythonCallback fn;
  std::function<void()> operator()(TensorProto &tensor, GraphProto *graph) const {
    nb::gil_scoped_acquire gil;
    nb::object py_graph = graph == nullptr ? nb::none() : nb::cast(graph, nb::rv_policy::reference);
    nb::object result = fn.get()(nb::cast(&tensor, nb::rv_policy::reference), py_graph);
    if (result.is_none()) {
      return {};
    }
    nb::object deleter = result;
    return [deleter]() {
      nb::gil_scoped_acquire gil;
      deleter();
    };
  }
};

// Adapts a Python callable to SerializeOptions::raw_data_callback. The callable is invoked as
// ``fn(tensor, graph, buffer, size_only)``:
// - when ``size_only`` is True, ``buffer`` is None and the callback must return the number of
//   bytes it will write for that tensor;
// - when ``size_only`` is False, ``buffer`` is a writable 1-D uint8 NumPy view owned by
//   onnx-light; the callback may update tensor metadata in place, must write the serialized bytes
//   into that buffer, and must return the same size again.
// ``graph`` is the tensor's parent GraphProto (from a working copy of the model) or ``None``.
// The Python object is held by value so the std::function target keeps the callable alive, and
// the GIL is reacquired around every call.
struct PySerializeRawDataCallback {
  onnxpy_callbacks::PythonCallback fn;
  int64_t operator()(TensorProto &tensor, GraphProto *graph, uint8_t *buffer, size_t buffer_size,
                     bool size_only) const {
    nb::gil_scoped_acquire gil;
    nb::object py_buffer;
    if (size_only || buffer == nullptr) {
      py_buffer = nb::none();
    } else {
      // The writable view borrows C++-managed storage for the duration of the callback only,
      // so the capsule deliberately uses a no-op deleter.
      nb::capsule owner(static_cast<void *>(buffer), [](void *) noexcept {});
      py_buffer =
          nb::cast(nb::ndarray<nb::numpy, uint8_t, nb::ndim<1>>(buffer, {buffer_size}, owner));
    }
    nb::object py_graph = graph == nullptr ? nb::none() : nb::cast(graph, nb::rv_policy::reference);
    return nb::cast<int64_t>(
        fn.get()(nb::cast(&tensor, nb::rv_policy::reference), py_graph, py_buffer, size_only));
  }
};

// Adapts a Python callable to ParseOptions/SerializeOptions::node_callback. The callable is
// invoked as ``fn(node, graph)`` for every NodeProto once it has been parsed (or right before it
// is serialized) and receives the NodeProto and its parent GraphProto by reference so it may
// inspect or edit the node in place and locate its surrounding graph. The Python object is held
// by value so the std::function target keeps the callable alive, and the GIL is reacquired around
// every call.
struct PyNodeCallback {
  onnxpy_callbacks::PythonCallback fn;
  void operator()(NodeProto &node, GraphProto &graph) const {
    nb::gil_scoped_acquire gil;
    fn.get()(nb::cast(&node, nb::rv_policy::reference), nb::cast(&graph, nb::rv_policy::reference));
  }
};

template <class Proto> struct PyProtoCallback {
  onnxpy_callbacks::PythonCallback fn;
  void operator()(Proto &proto) const {
    nb::gil_scoped_acquire gil;
    fn.get()(nb::cast(&proto, nb::rv_policy::reference));
  }
};

// Reusable ``raw_data_callback`` that keeps the default C++ allocation (tensor ownership
// unchanged) while letting users observe parsing progress. When called it optionally forwards
// the freshly parsed TensorProto to a user callable invoked as ``on_tensor(tensor)`` (for
// example to print progress) and always returns ``None``, so the tensor's ``raw_data`` is left
// to the default allocator. Subclasses may override ``__call__`` for richer behavior.
struct RawDataCallback {
  nb::object on_tensor;
};

// --------------------------------------------------------------------------
// Convenience builder helpers exposed as proto methods. The Python-level
// type inference for attributes/tensors lives in ``onnx_light.onnx_proto._helper``
// and ``._numpy_helper``; these wrappers import those modules on demand so we
// don't duplicate the (rich) inference logic in C++ while still exposing the
// helpers as native methods on the bound proto classes.
// --------------------------------------------------------------------------

inline nb::module_ ImportHelper() { return nb::module_::import_("onnx_light.onnx_proto._helper"); }

inline nb::module_ ImportNumpyHelper() {
  return nb::module_::import_("onnx_light.onnx_proto._numpy_helper");
}

// Build a ValueInfoProto from either an existing ValueInfoProto, a bare name,
// or a (name, elem_type, shape) triple via helper.make_tensor_value_info.
ValueInfoProto MakeValueInfoForPy(nb::object name_or_proto, nb::object elem_type, nb::object shape,
                                  nb::object doc_string);

// Build a NodeProto via helper.make_node (forwards **attrs kwargs) and append
// it to the given repeated node field via the macro-generated ``add_node``
// pointer overload, then return a reference to the stored node.
template <typename ProtoT>
NodeProto &AddNodeImpl(ProtoT &proto, nb::object op_type, nb::object inputs, nb::object outputs,
                       const nb::kwargs &kwargs) {
  nb::module_ helper = ImportHelper();
  nb::object built = helper.attr("make_node")(op_type, inputs, outputs, **kwargs);
  NodeProto *stored = proto.add_node(nb::cast<const NodeProto &>(built));
  return *stored;
}

// Applies a single ``field=value`` keyword argument to a proto instance,
// mirroring the behavior of ``google.protobuf.Message(**kwargs)``.
// Repeated fields are populated from the provided iterable (python list/tuple
// or another ``RepeatedField``): the field is reset with ``clear()`` and then
// filled with ``extend()``. Every other field (scalar, string, bytes, enum or
// message) is assigned through its regular attribute setter.
void SetProtoFieldFromKwarg(nb::handle py, const std::string &key, nb::handle value);

} // namespace onnxpy_proto_internal

#define PYDEFINE_PROTO(m, cls)                                                                     \
  nb::class_<cls, Message> nb_##cls(m, #cls, cls::DOC);                                            \
  nb_##cls.def(nb::init<>())

#define PYDEFINE_SUBPROTO(m, cls, subname)                                                         \
  nb::class_<cls::subname, Message> nb_sub_##cls##subname(m, #subname, cls::subname::DOC);         \
  nb_sub_##cls##subname.def(nb::init<>())

#define PYDEFINE_PROTO_WITH_SUBTYPES(m, cls)                                                       \
  nb::class_<cls, Message> nb_##cls(m, #cls, cls::DOC);                                            \
  nb_##cls.def(nb::init<>());

#define PYDEFINE_PROTO_WITH_SUBTYPES2(m, cls, subcls)                                              \
  nb::class_<cls::subcls, Message> nb_sub_##cls##subcls(nb_##cls, #subcls, cls::subcls::DOC);      \
  nb_sub_##cls##subcls.def(nb::init<>());

#define _PYADD_PROTO_SERIALIZATION(cls, name_inst) pyadd_proto_serialization(name_inst);

#define PYADD_PROTO_SERIALIZATION(cls) _PYADD_PROTO_SERIALIZATION(cls, nb_##cls)
#define PYADD_SUBPROTO_SERIALIZATION(cls, sub)                                                     \
  _PYADD_PROTO_SERIALIZATION(cls::sub, nb_sub_##cls##sub)

#define PYFIELD(cls, name)                                                                         \
  def_rw(#name, &cls::name##_, cls::DOC_##name)                                                    \
      .def("has_" #name, &cls::has_##name, "Tells if '" #name "' has a value.")

#define PYFIELD_REPEATED_STR(cls, name)                                                            \
  def_prop_rw(                                                                                     \
      #name, [](cls &self) -> utils::RepeatedField<utils::String> & { return self.name##_; },      \
      [](cls &self, nb::object obj) {                                                              \
        auto &field = self.name##_;                                                                \
        field.clear();                                                                             \
        if (nb::isinstance<utils::RepeatedField<utils::String>>(obj)) {                            \
          field.extend(nb::cast<utils::RepeatedField<utils::String> &>(obj));                      \
        } else {                                                                                   \
          for (auto it : nb::borrow<nb::iterable>(obj)) {                                          \
            if (nb::isinstance<nb::bytes>(it)) {                                                   \
              nanobind::bytes bytes_obj = nb::borrow<nb::bytes>(it);                               \
              std::string st(static_cast<const char *>(bytes_obj.data()), bytes_obj.size());       \
              field.push_back(utils::String(st));                                                  \
            } else {                                                                               \
              field.push_back(utils::String(nb::cast<std::string>(it)));                           \
            }                                                                                      \
          }                                                                                        \
        }                                                                                          \
      },                                                                                           \
      cls::DOC_##name)                                                                             \
      .def("has_" #name, &cls::has_##name, "Tells if '" #name "' has a value.")

#define PYFIELD_STR(cls, name)                                                                     \
  def_prop_rw(                                                                                     \
      #name, [](const cls &self) -> std::string { return self.ref_##name(); },                     \
      [](cls &self, nb::object obj) {                                                              \
        if (obj.is_none()) {                                                                       \
          self.clear_##name();                                                                     \
        } else if (nb::isinstance<nb::str>(obj)) {                                                 \
          std::string st = nb::cast<std::string>(obj);                                             \
          self.set_##name(st);                                                                     \
        } else if (nb::isinstance<nb::bytes>(obj)) {                                               \
          nanobind::bytes bytes_obj = nb::borrow<nb::bytes>(obj);                                  \
          std::string st(static_cast<const char *>(bytes_obj.data()), bytes_obj.size());           \
          self.set_##name(st);                                                                     \
        } else {                                                                                   \
          self.set_##name(nb::cast<cls::name##_t &>(obj));                                         \
        }                                                                                          \
      },                                                                                           \
      cls::DOC_##name, nb::for_setter(nb::arg("value").none()))                                    \
      .def("has_" #name, &cls::has_##name, "Tells if '" #name "' has a value")

#define PYFIELD_STR_AS_BYTES(cls, name)                                                            \
  def_prop_rw(                                                                                     \
      #name,                                                                                       \
      [](const cls &self) -> nb::bytes {                                                           \
        std::string s = self.ref_##name();                                                         \
        return nb::bytes(s.data(), s.size());                                                      \
      },                                                                                           \
      [](cls &self, nb::object obj) {                                                              \
        if (nb::isinstance<nb::str>(obj)) {                                                        \
          std::string st = nb::cast<std::string>(obj);                                             \
          self.set_##name(st);                                                                     \
        } else if (nb::isinstance<nb::bytes>(obj)) {                                               \
          nanobind::bytes bytes_obj = nb::borrow<nb::bytes>(obj);                                  \
          std::string st(static_cast<const char *>(bytes_obj.data()), bytes_obj.size());           \
          self.set_##name(st);                                                                     \
        } else {                                                                                   \
          self.set_##name(nb::cast<cls::name##_t &>(obj));                                         \
        }                                                                                          \
      },                                                                                           \
      cls::DOC_##name)                                                                             \
      .def("has_" #name, &cls::has_##name, "Tells if '" #name "' has a value")

#define _PYFIELD_OPTIONAL_CTYPE(cls, name, ctype)                                                  \
  def_prop_rw(                                                                                     \
      #name,                                                                                       \
      [](cls &self) -> nb::object {                                                                \
        if (!self.has_##name())                                                                    \
          return nb::none();                                                                       \
        return nb::cast(self.ref_##name(), nb::rv_policy::reference);                              \
      },                                                                                           \
      [](cls &self, nb::object obj) {                                                              \
        if (obj.is_none()) {                                                                       \
          self.reset_##name();                                                                     \
        } else if (nb::isinstance<nb::ctype##_>(obj)) {                                            \
          self.set_##name(nb::cast<cls::name##_t>(obj));                                           \
        } else {                                                                                   \
          EXT_THROW("unexpected value type, unable to set '" #name "' for class '" #cls "'.");     \
        }                                                                                          \
      },                                                                                           \
      cls::DOC_##name, nb::for_setter(nb::arg("value").none()))                                    \
      .def("has_" #name, &cls::has_##name, "Tells if '" #name "' has a value.")

#define PYFIELD_OPTIONAL_INT(cls, name) _PYFIELD_OPTIONAL_CTYPE(cls, name, int)
#define PYFIELD_OPTIONAL_FLOAT(cls, name) _PYFIELD_OPTIONAL_CTYPE(cls, name, float)

#define PYFIELD_OPTIONAL_PROTO(cls, name)                                                          \
  def_prop_rw(                                                                                     \
      #name, [](cls & self)->cls::name##_t * {                                                     \
        if (!self.has_##name()) {                                                                  \
          if (self.has_oneof_##name())                                                             \
            return nullptr;                                                                        \
          return self.add_##name();                                                                \
        }                                                                                          \
        return self.mutable_##name();                                                              \
      },                                                                                           \
      [](cls &self, nb::object obj) {                                                              \
        if (obj.is_none()) {                                                                       \
          self.reset_##name();                                                                     \
        } else if (nb::isinstance<cls::name##_t>(obj)) {                                           \
          self.set_##name(nb::cast<cls::name##_t &>(obj));                                         \
        } else {                                                                                   \
          EXT_THROW("unexpected value type, unable to set '" #name "' for class '" #cls "'.");     \
        }                                                                                          \
      },                                                                                           \
      nb::rv_policy::reference_internal, cls::DOC_##name, nb::for_setter(nb::arg("value").none())) \
      .def("has_" #name, &cls::has_##name, "Tells if '" #name "' has a value.")                    \
      .def(                                                                                        \
          "add_" #name, [](cls & self)->cls::name##_t & { return *self.add_##name(); },            \
          nb::rv_policy::reference_internal, "Sets an empty value.")

#define SHORTEN_CODE(cls, dtype)                                                                   \
  def_prop_ro_static(#dtype, [](nb::handle) -> int { return static_cast<int>(cls::dtype); })

#define DECLARE_REPEATED_FIELD(T, inst_name)                                                       \
  nb::class_<utils::RepeatedField<T>> inst_name(m, "RepeatedField" #T, "RepeatedField" #T);

#define DECLARE_REPEATED_FIELD_PROTO(T, inst_name)                                                 \
  nb::class_<utils::RepeatedField<T>> inst_name(m, "RepeatedField" #T, "RepeatedField" #T);        \
  nb::class_<utils::RepeatedProtoField<T>> inst_name##_proto(m, "RepeatedProtoField" #T,           \
                                                             "RepeatedProtoField" #T);

#define DECLARE_REPEATED_FIELD_SUBPROTO(cls, T, inst_name)                                         \
  nb::class_<utils::RepeatedField<cls::T>> inst_name(m, "RepeatedField" #cls #T,                   \
                                                     "RepeatedField" #cls #T);                     \
  nb::class_<utils::RepeatedProtoField<cls::T>> inst_name##_proto(m, "RepeatedProtoField" #cls #T, \
                                                                  "RepeatedProtoField" #cls #T);

namespace onnxpy_proto_internal {

template <typename cls> void pyadd_proto_serialization(nb::class_<cls, Message> &name_inst) {
  name_inst
      .def(
          "__init__",
          [](cls *self, nb::kwargs kwargs) {
            new (self) cls();
            if (kwargs.size() == 0)
              return;
            // The wrapping python object exists but is not yet flagged as
            // ready during ``__init__``; mark it so the regular attribute
            // getters/setters used below can extract the C++ instance.
            nb::object py = nb::find(*self);
            nb::inst_mark_ready(py);
            for (auto item : kwargs) {
              SetProtoFieldFromKwarg(py, nb::cast<std::string>(item.first), item.second);
            }
          },
          "Creates an instance. Keyword arguments are set as fields, following the "
          "protobuf API, e.g. ``TensorProto(dims=[2, 2], data_type=TensorProto.FLOAT)``.")
      .def(
          "Clear", [](cls &self) { self.CopyFrom(cls()); }, "Clears the object.")
      .def(
          "ParseFromString",
          [](cls &self, nb::bytes data, nb::object options) {
            const uint8_t *bytes_ptr = reinterpret_cast<const uint8_t *>(data.data());
            ONNX_LIGHT_NAMESPACE::utils::StringStream stream(bytes_ptr,
                                                             static_cast<int64_t>(data.size()));
            if (nb::isinstance<ParseOptions &>(options)) {
              ParseOptions &parse_options = nb::cast<ParseOptions &>(options);
              if (parse_options.format == SerializeFormat::kOrtFlatbuffers) {
                EXT_ENFORCE(parse_options.max_recursion_depth > 0,
                            "ParseFromString: ParseOptions::max_recursion_depth must be > 0 "
                            "(got ",
                            parse_options.max_recursion_depth, ").");
                EXT_ENFORCE(parse_options.max_tensor_size_bytes >= 0,
                            "ParseFromString: ParseOptions::max_tensor_size_bytes must be "
                            ">= 0 (got ",
                            parse_options.max_tensor_size_bytes,
                            "). Use 0 to disable the limit or a positive value to cap "
                            "tensor allocations.");
                if constexpr (std::is_same_v<cls, ModelProto>) {
                  ParseModelFromOrtFlatbuffers(self, stream, parse_options);
                } else {
                  EXT_THROW("ParseFromString: ORT FlatBuffers parsing requires ModelProto.");
                }
              } else {
                EXT_ENFORCE(parse_options.format == SerializeFormat::kOnnx,
                            "ParseFromString: unrecognised SerializeFormat value ",
                            static_cast<int>(parse_options.format));
                if (parse_options.is_parallel()) {
                  stream.StartThreadPool(parse_options.num_threads);
                }
                self.ParseFromStream(stream, parse_options);
                if (parse_options.is_parallel()) {
                  stream.WaitForDelayedBlock();
                }
              }
            } else {
              ParseOptions opts;
              self.ParseFromStream(stream, opts);
            }
          },
          nb::arg("data"), nb::arg("options") = nb::none(),
          "Parses a sequence of bytes to fill this instance.")
      .def(
          "ParseFromString",
          [](cls &self, const std::string &raw, nb::object options) {
            if (nb::isinstance<ParseOptions &>(options)) {
              EXT_ENFORCE(self.ParseFromString(raw, nb::cast<ParseOptions &>(options)),
                          "ParseFromString: invalid serialized proto data.");
            } else {
              EXT_ENFORCE(self.ParseFromString(raw),
                          "ParseFromString: invalid serialized proto data.");
            }
          },
          nb::arg("data"), nb::arg("options") = nb::none(),
          "Parses a string to fill this instance.")
      .def(
          "ParseFromFile",
          [](cls &self, const std::string &file_path, nb::object options,
             const std::string &external_data_file) {
            std::unique_ptr<utils::BinaryStream> stream;
            const bool has_opts = nb::isinstance<ParseOptions &>(options);
            EXT_ENFORCE(!has_opts || !nb::cast<ParseOptions &>(options).defer_weights ||
                            external_data_file.empty(),
                        "defer_weights does not support an explicit external stream.");
            const bool wants_no_copy = has_opts && nb::cast<ParseOptions &>(options).no_copy;
            const FileLoadMode mode =
                has_opts ? nb::cast<ParseOptions &>(options).file_load_mode : FileLoadMode::kAuto;
            if (!external_data_file.empty()) {
              // TwoFilesStream reads the main model file through a buffered std::ifstream
              // (it derives from FileStream), while the separate weights file is the large
              // payload. On the no_copy=True path the weights file is memory-mapped once and
              // every tensor borrows a zero-copy view of it (see
              // TwoFilesStream::borrow_weights_bytes). file_load_mode=MMAP requests the same
              // model-owned mmap + zero-copy borrow for the weights file even when no_copy is
              // not set; the borrowed views keep the mapping alive, so this is safe here even
              // though it is not for a single-file model.
              auto two_stream = std::make_unique<utils::TwoFilesStream>(
                  file_path, external_data_file, mode == FileLoadMode::kMmap && !wants_no_copy);
              stream.reset(two_stream.release());
            } else if (mode == FileLoadMode::kMmap) {
              // A single-file model is memory-mapped once and, when no_copy is set, every
              // tensor borrows a zero-copy view into the mapping. This is safe because each
              // borrowed span retains the mmap ownership token (MmapFileStream::zero_copy_owner),
              // so the mapping outlives the stream object destroyed when ParseFromFile returns.
              stream.reset(new utils::MmapFileStream(file_path));
            } else {
              // mode == kFileStream or kAuto: use the buffered FileStream. Memory
              // mapping is not the default for AUTO; MmapFileStream is only used when
              // explicitly requested via file_load_mode=MMAP. FileStream::CanNoCopy() is
              // false, so no_copy=True silently falls back to copying inline raw_data,
              // which keeps borrowed pointers from outliving the stream object below.
              stream.reset(new utils::FileStream(file_path));
            }
            if (nb::isinstance<ParseOptions &>(options)) {
              ParseOptions &coptions = nb::cast<ParseOptions &>(options);
              const bool pipeline_external =
                  std::is_same_v<cls, PipelineProto> && stream->ExternalWeights();
              const bool parallel_protobuf = coptions.format == SerializeFormat::kOnnx &&
                                             coptions.is_parallel() && !coptions.defer_weights &&
                                             !pipeline_external;
              if (parallel_protobuf) {
                stream->StartThreadPool(coptions.num_threads);
              }
              ParseProtoFromStream(self, *stream, coptions);
              if (parallel_protobuf) {
                stream->WaitForDelayedBlock();
              }
            } else {
              ParseOptions opts;
              ParseProtoFromStream(self, *stream, opts);
            }
          },
          nb::arg("name"), nb::arg("options") = nb::none(), nb::arg("external_data_file") = "",
          "Parses a binary file to fill this instance.")
      .def(
          "SerializeSize",
          [](cls &self, nb::object options) -> SerializeSizeResult {
            if (nb::isinstance<SerializeOptions &>(options)) {
              auto &opts = nb::cast<SerializeOptions &>(options);
              if constexpr (!std::is_same_v<cls, ModelProto>) {
                EXT_ENFORCE(opts.format == SerializeFormat::kOnnx,
                            "SerializeSize: ORT FlatBuffers serialization requires ModelProto.");
              }
              utils::StringWriteStream out;
              return self.SerializeSize(out, opts);
            } else {
              return self.SerializeSize();
            }
          },
          nb::arg("options") = nb::none(), "Returns the size once serialized without serializing.")
      .def(
          "SerializeToString",
          [](cls &self, nb::object options) {
            std::string out;
            bool ok = false;
            if (nb::isinstance<SerializeOptions &>(options)) {
              ok = self.SerializeToString(out, nb::cast<SerializeOptions &>(options));
            } else {
              SerializeOptions opts;
              ok = self.SerializeToString(out, opts);
            }
            if (!ok) {
              throw std::runtime_error(
                  "SerializeToString: output exceeded SerializeOptions.max_serialized_size_bytes.");
            }
            return nb::bytes(out.data(), out.size());
          },
          nb::arg("options") = nb::none(), "Serializes this instance into a sequence of bytes.")
      .def(
          "ByteSize", [](cls &self) { return self.SerializeSize().size(); },
          "Returns the serialized size in bytes, following the protobuf API.")
      .def(
          "SerializeToFile",
          [](cls &self, const std::string &file_path, nb::object options,
             std::string &external_data_file) {
            if constexpr (!std::is_same_v<cls, ModelProto> && !std::is_same_v<cls, PipelineProto> &&
                          !std::is_same_v<cls, TensorProto>)
              utils::detail::ValidateDeferredSubmessageExport(&self, cls::proto_id);
            if constexpr (std::is_same_v<cls, TensorProto>) {
              EXT_ENFORCE(!self.HasDeferredWeight(),
                          "Standalone deferred tensor export is unsupported; export the owning "
                          "model.");
            }
            if constexpr (std::is_same_v<cls, ModelProto>) {
              self.ValidateWeightSavePath(file_path);
              if (self.HasDeferredWeights()) {
                EXT_ENFORCE(
                    external_data_file.empty() &&
                        (!nb::isinstance<SerializeOptions &>(options) ||
                         nb::cast<SerializeOptions &>(options).format == SerializeFormat::kOnnx),
                    "Models retaining deferred sources support single-file ONNX export "
                    "only.");
                SerializeOptions opts = nb::isinstance<SerializeOptions &>(options)
                                            ? nb::cast<SerializeOptions &>(options)
                                            : SerializeOptions{};
                EXT_ENFORCE(self.SerializeToFile(file_path, opts),
                            "SerializeToFile: output exceeded "
                            "SerializeOptions.max_serialized_size_bytes.");
                return;
              }
            }
            if constexpr (std::is_same_v<cls, PipelineProto>) {
              self.ValidateDeferredExport();
              EXT_ENFORCE(external_data_file.empty(),
                          "PipelineProto serialization does not support external-weight output.");
            }
            if (nb::isinstance<SerializeOptions &>(options) &&
                nb::cast<SerializeOptions &>(options).format == SerializeFormat::kOrtFlatbuffers) {
              EXT_ENFORCE((std::is_same_v<cls, ModelProto>),
                          "SerializeToFile: ORT FlatBuffers serialization requires ModelProto.");
              EXT_ENFORCE(
                  external_data_file.empty(),
                  "ORT FlatBuffers serialization does not support external weights output.");
            }
            if constexpr (!std::is_same_v<cls, ModelProto> && !std::is_same_v<cls, PipelineProto>) {
              EXT_ENFORCE(external_data_file.empty(),
                          "Standalone message serialization does not support external-weight "
                          "output; export the owning model.");
              SerializeOptions opts = nb::isinstance<SerializeOptions &>(options)
                                          ? nb::cast<SerializeOptions &>(options)
                                          : SerializeOptions{};
              utils::StringWriteStream size_stream;
              const auto total_size = self.SerializeSize(size_stream, opts);
              EXT_ENFORCE(EnforceMaxSerializedSize(total_size, opts, "SerializeToFile"),
                          "SerializeToFile: output exceeded "
                          "SerializeOptions.max_serialized_size_bytes.");
              utils::FileWriteStream stream(file_path);
              size_stream.swap_size_cache(stream);
              if (opts.is_parallel())
                stream.StartThreadPool(opts.num_threads);
              self.SerializeToStream(stream, opts);
              if (stream.HasParallelizationStarted())
                stream.WaitForDelayedBlock();
              return;
            }
            SerializeOptions default_options;
            auto &opts = nb::isinstance<SerializeOptions &>(options)
                             ? nb::cast<SerializeOptions &>(options)
                             : default_options;
            if constexpr (std::is_same_v<cls, ModelProto>) {
              if (!external_data_file.empty()) {
                auto owned_copy = utils::detail::MakeExternalDataExportCopy(self);
                EXT_ENFORCE(utils::TwoFilesWriteStream::SerializeModel(owned_copy, file_path,
                                                                       external_data_file, opts),
                            "SerializeToFile: output exceeded "
                            "SerializeOptions.max_serialized_size_bytes.");
                return;
              }
            }
            utils::FileWriteStream stream(file_path);
            EXT_ENFORCE(SerializeProtoToStream(self, stream, opts, false),
                        "SerializeToFile: output exceeded "
                        "SerializeOptions.max_serialized_size_bytes.");
          },
          nb::arg("name"), nb::arg("options") = nb::none(), nb::arg("external_data_file") = "",
          "Serializes this instance into a file. Standalone messages require single-file ONNX "
          "output. If ``external_data_file`` is not empty, big "
          "weights are stored in this (depending on ``options.raw_data_threshold``). "
          "When writing to two files, temporary external-data metadata is cleared so the "
          "model's values and metadata stay unchanged. Borrowed buffers not proven independent "
          "of files are first snapshotted in the source, even if a later write fails; their "
          "addresses and ownership may change.")
      .def(
          "SerializeToFileDescriptor",
          [](cls &self, int fd, nb::object options) {
            bool ok = false;
            if (nb::isinstance<SerializeOptions &>(options)) {
              ok = self.SerializeToFileDescriptor(fd, nb::cast<SerializeOptions &>(options));
            } else {
              ok = self.SerializeToFileDescriptor(fd);
            }
            if (!ok) {
              throw std::runtime_error("SerializeToFileDescriptor: output exceeded "
                                       "SerializeOptions.max_serialized_size_bytes.");
            }
          },
          nb::arg("fd"), nb::arg("options") = nb::none(),
          "Serializes this instance into an open file descriptor without closing it.");

  // Helper lambda for ostream serialization, used by both SerializeToOstream and
  // SerializeToOStream to avoid code duplication
  auto serialize_to_ostream_impl = [](cls &self, nb::object output) {
    if constexpr (!std::is_same_v<cls, ModelProto> && !std::is_same_v<cls, PipelineProto> &&
                  !std::is_same_v<cls, TensorProto>)
      utils::detail::ValidateDeferredSubmessageExport(&self, cls::proto_id);
    if constexpr (std::is_same_v<cls, TensorProto>) {
      EXT_ENFORCE(!self.HasDeferredWeight(),
                  "Standalone deferred tensor export is unsupported; export the owning model.");
    }
    if constexpr (std::is_same_v<cls, ModelProto>) {
      if (self.HasDeferredWeights()) {
        self.ValidateWeightSavePath();
        nb::object io = nb::module_::import_("io");
        if (nb::isinstance(output, io.attr("IOBase")) &&
            !nb::isinstance(output, io.attr("BytesIO"))) {
          self.ValidateWeightSaveDescriptor(nb::cast<int>(output.attr("fileno")()));
        } else {
          EXT_ENFORCE(nb::isinstance(output, io.attr("BytesIO")),
                      "Deferred exports require a file path, a standard binary file, or BytesIO.");
        }
      }
    }
    std::string out;
    SerializeOptions opts;
    bool ok = self.SerializeToString(out, opts);
    if (!ok) {
      throw std::runtime_error("Serialization to ostream failed (likely exceeded size limit).");
    }
    output.attr("write")(nb::bytes(out.data(), out.size()));
  };

  name_inst
      .def("SerializeToOstream", serialize_to_ostream_impl, nb::arg("output"),
           "Serializes this instance to a Python file-like object that has a write() method.")
      .def("SerializeToOStream", serialize_to_ostream_impl, nb::arg("output"),
           "Alias for SerializeToOstream (capital S) for protobuf API compatibility. "
           "Serializes this instance to a Python file-like object that has a write() method.")
      .def(
          "__str__",
          [](cls &self) -> std::string {
            utils::PrintOptions opts;
            std::stringstream ss;
            self.PrintToStringStream(ss, opts);
            return ss.str();
          },
          "Creates a printable string for this class.")
      .def(
          "CopyFrom", [](cls &self, const cls &src) { self.CopyFrom(src); },
          "Copies one instance into this one.")
      .def(
          "Equals", [](const cls &self, const cls &other) { return self.Equals(other); },
          nb::arg("other"), "Compares message fields directly without serialization.")
      .def(
          "ClearField",
          [](nb::handle self, const std::string &field_name) {
            // Mirrors ``google.protobuf.Message.ClearField``: resets a single
            // field to its empty/default state while leaving the others intact.
            nb::object attr = nb::getattr(self, field_name.c_str());
            // Repeated fields are containers (RepeatedField / RepeatedProtoField)
            // exposing a python ``clear`` method; emptying the container clears
            // the field. They are never ``Message`` instances.
            if (!nb::isinstance<Message>(attr) && nb::hasattr(attr, "clear")) {
              attr.attr("clear")();
              return;
            }
            // Optional scalar fields and optional/oneof message fields drop
            // their presence bit when their setter receives ``None``. For the
            // remaining field kinds, nanobind does not expose a compact runtime
            // predicate telling whether the generated setter accepts ``None``,
            // so this try/catch remains the Python-compatibility boundary
            // between protobuf-style ``ClearField`` and the binding layer.
            try {
              nb::setattr(self, field_name.c_str(), nb::none());
            } catch (nb::python_error &) {
              // Always-present scalar, string and message fields reject ``None``;
              // reset them to the default value carried by a freshly constructed
              // message of the same type.
              nb::object fresh = nb::cast(cls());
              nb::setattr(self, field_name.c_str(), nb::getattr(fresh, field_name.c_str()));
            }
          },
          nb::arg("field_name"), "Clears the field ``field_name``, following the protobuf API.")
      .def(
          "__eq__",
          [](const cls &self, const cls &other) -> bool {
            SerializeOptions opts1, opts2;
            std::string s1;
            self.SerializeToString(s1, opts1);
            std::string s2;
            other.SerializeToString(s2, opts2);
            return s1 == s2;
          },
          nb::arg("other"), "Compares the serialized strings.");
}

template <typename cls>
std::string proto_repr_with_short_line(cls &self,
                                       size_t max_short_repr_length = MAX_SHORT_REPR_LENGTH) {
  // Bound the representation while it is being produced: ``PrintToStringStream`` stops writing
  // fields once the rendered text reaches ``max_short_repr_length`` and terminates it with an
  // ellipsis, so the result always stays on a single short line.
  utils::PrintOptions opts;
  opts.max_short_repr_length = max_short_repr_length;
  std::stringstream ss;
  self.PrintToStringStream(ss, opts);
  return ss.str();
}

template <typename T> void define_repeated_field_type(nb::class_<utils::RepeatedField<T>> &nbcls) {
  using ReadField = std::conditional_t<std::is_arithmetic_v<T>, const utils::RepeatedField<T>,
                                       utils::RepeatedField<T>>;
  using ReadElement = std::conditional_t<std::is_arithmetic_v<T>, T, T &>;
  static constexpr auto read_policy = [] {
    if constexpr (std::is_arithmetic_v<T>)
      return nb::rv_policy::copy;
    else
      return nb::rv_policy::reference;
  }();
  static constexpr auto iterator_policy = [] {
    if constexpr (std::is_arithmetic_v<T>)
      return nb::rv_policy::copy;
    else
      return nb::rv_policy::automatic_reference;
  }();
  nbcls.def(nb::init<>())
      .def(
          "__init__",
          [](utils::RepeatedField<T> *self, nb::iterable iterable) {
            new (self) utils::RepeatedField<T>();
            if (nb::isinstance<utils::RepeatedField<T>>(iterable)) {
              self->extend(nb::cast<utils::RepeatedField<T> &>(iterable));
            } else {
              for (auto it : iterable) {
                if constexpr (std::is_same_v<T, utils::String>) {
                  self->push_back(nb::cast<T &>(it));
                } else {
                  self->push_back(nb::cast<T>(it));
                }
              }
            }
          },
          nb::arg("iterable"), "Creates a RepeatedField from an iterable.")
      .def("add", &utils::RepeatedField<T>::add, nb::rv_policy::reference, "Adds an empty element.")
      .def("clear", &utils::RepeatedField<T>::clear, "Removes every element.")
      .def("__len__", &utils::RepeatedField<T>::size, "Returns the number of elements.")
      .def(
          "__repr__",
          [](ReadField &self) -> std::string {
            nb::list values;
            for (auto &it : self) {
              values.append(nb::cast(it, read_policy));
            }
            return nb::cast<std::string>(nb::repr(values));
          },
          "Returns a python-like representation for the list of values.")
      .def(
          "__getitem__",
          [](ReadField &self, int index) -> ReadElement {
            if (index < 0)
              index += static_cast<int>(self.size());
            EXT_ENFORCE(index >= 0 && index < static_cast<int>(self.size()), "index=", index,
                        " out of boundary");
            return self[index];
          },
          read_policy, nb::arg("index"), "Returns the element at position index.")
      .def(
          "__delitem__",
          [](utils::RepeatedField<T> &self, nb::slice slice) {
            auto tup = slice.compute(self.size());
            auto [start, stop, step, slice_length] = tup;
            self.remove_range(start, stop, step);
          },
          "Removes elements.")
      .def(
          "__iter__",
          [](ReadField &self) -> nb::object {
            auto iterator = nb::make_iterator<iterator_policy>(
                nb::type<utils::RepeatedField<T>>(), "iterator", self.begin(), self.end());
            return nb::cast(iterator);
          },
          "Iterates over the elements.")
      .def(
          "__eq__",
          [](ReadField &self, nb::list &obj) -> bool {
            // Compare the size first to avoid materializing the container when
            // the lengths already differ.
            if (self.size() != obj.size())
              return false;
            // Materialize the container into a python list and delegate to the
            // python list comparison so element types (``str``/``bytes``/
            // :class:`String` or numbers) compare as expected.
            nb::list values;
            for (auto &it : self) {
              values.append(nb::cast(it, read_policy));
            }
            return values.equal(obj);
          },
          nb::arg("other"), "Compares the container to a list of values.");
}

template <typename T>
void define_repeated_field_type_extend(nb::class_<utils::RepeatedField<T>> &nbcls) {
  nbcls
      .def(
          "append", [](utils::RepeatedField<T> &self, T v) { self.push_back(v); }, nb::arg("item"),
          "Append one element to the list of values.")
      .def(
          "extend",
          [](utils::RepeatedField<T> &self, nb::iterable iterable) {
            if (nb::isinstance<utils::RepeatedField<T>>(iterable)) {
              self.extend(nb::cast<utils::RepeatedField<T> &>(iterable));
            } else {
              for (auto it : iterable) {
                if constexpr (std::is_same_v<T, utils::String>) {
                  self.push_back(nb::cast<T &>(it));
                } else {
                  self.push_back(nb::cast<T>(it));
                }
              }
            }
          },
          nb::arg("sequence"), "Extends the list of values.");
}

template <>
inline void
define_repeated_field_type_extend(nb::class_<utils::RepeatedField<utils::String>> &nbcls) {
  nbcls
      .def(
          "append",
          [](utils::RepeatedField<utils::String> &self, nb::handle item) {
            if (nb::isinstance<utils::String>(item)) {
              self.push_back(nb::cast<utils::String &>(item));
            } else if (nb::isinstance<nb::bytes>(item)) {
              nanobind::bytes bytes_obj = nb::borrow<nb::bytes>(item);
              std::string st(static_cast<const char *>(bytes_obj.data()), bytes_obj.size());
              self.push_back(utils::String(st));
            } else {
              self.push_back(utils::String(nb::cast<std::string>(item)));
            }
          },
          nb::arg("item"),
          "Append one element to the list of values. Accepts ``str``, ``bytes`` or "
          ":class:`String`.")
      .def(
          "extend",
          [](utils::RepeatedField<utils::String> &self, nb::iterable iterable) {
            if (nb::isinstance<utils::RepeatedField<utils::String>>(iterable)) {
              self.extend(nb::cast<utils::RepeatedField<utils::String> &>(iterable));
            } else {
              std::vector<utils::String> values;
              for (auto it : iterable) {
                if (nb::isinstance<utils::String>(it)) {
                  values.push_back(nb::cast<utils::String &>(it));
                } else if (nb::isinstance<nb::bytes>(it)) {
                  nanobind::bytes bytes_obj = nb::borrow<nb::bytes>(it);
                  std::string st(static_cast<const char *>(bytes_obj.data()), bytes_obj.size());
                  values.push_back(utils::String(st));
                } else {
                  values.emplace_back(utils::String(nb::cast<std::string>(it)));
                }
              }
              self.extend(values);
            }
          },
          nb::arg("sequence"), "Extends the list of values.");
}

template <typename T>
void define_repeated_field_type_proto(nb::class_<utils::RepeatedField<T>> &nbcls,
                                      nb::class_<utils::RepeatedProtoField<T>> &nbcls_proto) {
  define_repeated_field_type(nbcls);
  nbcls
      .def(
          "append", [](utils::RepeatedField<T> &self, const T &v) { self.push_back(v); },
          nb::arg("item"), "Append one element to the list of values.")
      .def(
          "extend",
          [](utils::RepeatedField<T> &self, nb::iterable iterable) {
            if (nb::isinstance<utils::RepeatedField<T>>(iterable)) {
              self.extend(nb::cast<utils::RepeatedField<T> &>(iterable));
            } else {
              for (auto it : iterable) {
                if (nb::isinstance<const T &>(it)) {
                  self.push_back(nb::cast<T>(it));
                } else if (nb::isinstance<T>(it)) {
                  self.push_back(nb::cast<T>(it));
                } else {
                  EXT_THROW("Unable to cast an element of type into ", typeid(T).name());
                }
              }
            }
          },
          nb::arg("sequence"), "Extends the list of values.")
      .def(
          "add",
          [](utils::RepeatedField<T> &self, nb::kwargs kwargs) -> T & {
            T &element = self.add();
            if (kwargs.size() > 0) {
              nb::object py_element = nb::cast(element, nb::rv_policy::reference);
              for (auto item : kwargs) {
                SetProtoFieldFromKwarg(py_element, nb::cast<std::string>(item.first), item.second);
              }
            }
            return element;
          },
          nb::rv_policy::reference,
          "Adds an element with optional keyword arguments set as fields.");
  nbcls_proto.def(nb::init<>())
      .def(
          "add",
          [](utils::RepeatedProtoField<T> &self, nb::kwargs kwargs) -> std::shared_ptr<T> {
            self.add();
            std::shared_ptr<T> element = self.shared_at(self.size() - 1);
            if (kwargs.size() > 0) {
              nb::object py_element = nb::cast(element);
              for (auto item : kwargs) {
                SetProtoFieldFromKwarg(py_element, nb::cast<std::string>(item.first), item.second);
              }
            }
            return element;
          },
          "Adds an element. Keyword arguments are set as fields on the new element.")
      .def("clear", &utils::RepeatedProtoField<T>::clear, "Removes every element.")
      .def("__len__", &utils::RepeatedProtoField<T>::size, "Returns the number of elements.")
      .def(
          "__repr__",
          [](utils::RepeatedProtoField<T> &self) -> std::string {
            nb::list values;
            for (auto &it : self) {
              values.append(nb::cast(it, nb::rv_policy::reference));
            }
            return nb::cast<std::string>(nb::repr(values));
          },
          "Returns a python-like representation for the list of values.")
      .def(
          "__getitem__",
          [](utils::RepeatedProtoField<T> &self, int index) -> std::shared_ptr<T> {
            if (index < 0)
              index += static_cast<int>(self.size());
            EXT_ENFORCE(index >= 0 && index < static_cast<int>(self.size()), "index=", index,
                        " out of boundary");
            return self.shared_at(static_cast<size_t>(index));
          },
          nb::arg("index"), "Returns the element at position index.")
      .def(
          "__setitem__",
          [](utils::RepeatedProtoField<T> &self, int index, const T &value) {
            if (index < 0)
              index += static_cast<int>(self.size());
            EXT_ENFORCE(index >= 0 && index < static_cast<int>(self.size()), "index=", index,
                        " out of boundary");
            self.get(static_cast<size_t>(index)) = std::make_shared<T>(value);
          },
          nb::arg("index"), nb::arg("value"),
          "Replaces the element at position index with a copy of value.")
      .def(
          "__setitem__",
          [](utils::RepeatedProtoField<T> &self, nb::slice slice, nb::iterable values) {
            auto [start, stop, step, slice_length] = slice.compute(self.size());
            // Materialize the replacement elements as shared pointers (copies of
            // the provided values) so they can be spliced into the container.
            std::vector<std::shared_ptr<T>> replacement;
            for (auto it : values) {
              if (nb::isinstance<const T &>(it)) {
                replacement.push_back(std::make_shared<T>(nb::cast<const T &>(it)));
              } else if (nb::isinstance<T>(it)) {
                replacement.push_back(std::make_shared<T>(nb::cast<T>(it)));
              } else {
                EXT_THROW("Unable to cast an element of type into ", typeid(T).name());
              }
            }
            // Extended slices (step != 1) require a replacement of matching length
            // and perform an element-wise assignment, matching Python list semantics.
            if (step != 1) {
              EXT_ENFORCE(replacement.size() == slice_length, "attempt to assign sequence of size ",
                          static_cast<int>(replacement.size()), " to extended slice of size ",
                          static_cast<int>(slice_length));
              Py_ssize_t i = start;
              for (size_t r = 0; r < slice_length; ++r, i += step) {
                self.get(static_cast<size_t>(i)) = replacement[r];
              }
              return;
            }
            // Simple slices (step == 1) may change the container length. Snapshot the
            // existing owning pointers, splice in the replacement, then rebuild the
            // container preserving the identity of the untouched elements.
            std::vector<std::shared_ptr<T>> current;
            current.reserve(self.size());
            for (size_t i = 0; i < self.size(); ++i)
              current.push_back(self.shared_at(i));
            std::vector<std::shared_ptr<T>> result;
            result.reserve(current.size() - slice_length + replacement.size());
            for (Py_ssize_t i = 0; i < start; ++i)
              result.push_back(current[static_cast<size_t>(i)]);
            for (auto &ptr : replacement)
              result.push_back(ptr);
            for (size_t i = static_cast<size_t>(stop); i < current.size(); ++i)
              result.push_back(current[i]);
            self.clear();
            for (auto &ptr : result) {
              self.add();
              self.get(self.size() - 1) = ptr;
            }
          },
          nb::arg("index"), nb::arg("value"),
          "Replaces the elements selected by a slice with copies of the values.")
      .def(
          "__delitem__",
          [](utils::RepeatedProtoField<T> &self, nb::slice slice) {
            auto tup = slice.compute(self.size());
            auto [start, stop, step, slice_length] = tup;
            self.remove_range(start, stop, step);
          },
          "Removes elements.")
      .def(
          "__iter__",
          [](utils::RepeatedProtoField<T> &self) {
            // Materialize a python list of shared_ptr-backed wrappers so each
            // element keeps the underlying C++ object alive independently of
            // the container (e.g. across ``del container[:]`` after iteration
            // has started).
            nb::list values;
            for (size_t i = 0; i < self.size(); ++i) {
              values.append(nb::cast(self.shared_at(i)));
            }
            return nb::iter(values);
          },
          "Iterates over the elements.")
      .def(
          "__eq__",
          [](utils::RepeatedField<T> &self, nb::list &obj) -> bool {
            if (self.size() != obj.size())
              return false;
            for (size_t i = 0; i < self.size(); ++i) {
              if (!nb::isinstance<T &>(obj[i]))
                return false;
              std::string s1, s2;
              self[i].SerializeToString(s1);
              nb::cast<T &>(obj[i]).SerializeToString(s2);
              if (s1 != s2)
                return false;
            }
            return true;
          },
          "Compares the container to a list of objects.")
      .def(
          "append", [](utils::RepeatedProtoField<T> &self, const T &v) { self.push_back(v); },
          nb::arg("item"), "Append one element to the list of values.")
      .def(
          "extend",
          [](utils::RepeatedProtoField<T> &self, nb::iterable iterable) {
            if (nb::isinstance<utils::RepeatedProtoField<T>>(iterable)) {
              self.extend(nb::cast<utils::RepeatedProtoField<T> &>(iterable));
            } else {
              for (auto it : iterable) {
                if (nb::isinstance<const T &>(it)) {
                  self.push_back(nb::cast<const T &>(it));
                } else if (nb::isinstance<T>(it)) {
                  self.push_back(nb::cast<T>(it));
                } else {
                  EXT_THROW("Unable to cast an element of type into ", typeid(T).name());
                }
              }
            }
          },
          nb::arg("sequence"), "Extends the list of values.");
}

/** Registers module functions, parse/serialize options, strings and scalar repeated fields. */
void AddProtoOptions(nb::module_ &m);

/** Registers Message, simple entry protos and tensor shapes. */
void AddProtoMessages(nb::module_ &m);

/** Registers tensors and sparse tensors. */
void AddProtoTensors(nb::module_ &m, const nb::object &ndarray);

/** Registers type protos and structured types. */
void AddProtoTypes(nb::module_ &m);

/** Registers value infos, attributes and nodes. */
void AddProtoNodes(nb::module_ &m);

/** Registers persistent bindings, graphs, rewritings and functions. */
void AddProtoGraphs(nb::module_ &m);

/** Registers models, pipelines, remaining protos and the verify submodule. */
void AddProtoModels(nb::module_ &m);

} // namespace onnxpy_proto_internal
