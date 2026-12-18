#include "_onnxpy_proto_internal.h"

namespace onnxpy_proto_internal {

void AddProtoTensors(nb::module_ &m, const nb::object &ndarray) {
  PYDEFINE_PROTO_WITH_SUBTYPES(m, TensorProto);

  nb::enum_<TensorProto::DataType>(nb_TensorProto, "DataType", nb::is_arithmetic())
      .value("UNDEFINED", TensorProto::DataType::UNDEFINED)
      .value("FLOAT", TensorProto::DataType::FLOAT)
      .value("UINT8", TensorProto::DataType::UINT8)
      .value("INT8", TensorProto::DataType::INT8)
      .value("UINT16", TensorProto::DataType::UINT16)
      .value("INT16", TensorProto::DataType::INT16)
      .value("INT32", TensorProto::DataType::INT32)
      .value("INT64", TensorProto::DataType::INT64)
      .value("TIMESTAMP", TensorProto::DataType::TIMESTAMP)
      .value("DURATION", TensorProto::DataType::DURATION)
      .value("STRING", TensorProto::DataType::STRING)
      .value("BOOL", TensorProto::DataType::BOOL)
      .value("FLOAT16", TensorProto::DataType::FLOAT16)
      .value("DOUBLE", TensorProto::DataType::DOUBLE)
      .value("UINT32", TensorProto::DataType::UINT32)
      .value("UINT64", TensorProto::DataType::UINT64)
      .value("COMPLEX64", TensorProto::DataType::COMPLEX64)
      .value("COMPLEX128", TensorProto::DataType::COMPLEX128)
      .value("BFLOAT16", TensorProto::DataType::BFLOAT16)
      .value("FLOAT8E4M3FN", TensorProto::DataType::FLOAT8E4M3FN)
      .value("FLOAT8E4M3FNUZ", TensorProto::DataType::FLOAT8E4M3FNUZ)
      .value("FLOAT8E5M2", TensorProto::DataType::FLOAT8E5M2)
      .value("FLOAT8E5M2FNUZ", TensorProto::DataType::FLOAT8E5M2FNUZ)
      .value("UINT4", TensorProto::DataType::UINT4)
      .value("INT4", TensorProto::DataType::INT4)
      .value("FLOAT4E2M1", TensorProto::DataType::FLOAT4E2M1)
      .value("FLOAT8E8M0", TensorProto::DataType::FLOAT8E8M0)
      .value("UINT2", TensorProto::DataType::UINT2)
      .value("INT2", TensorProto::DataType::INT2)
      .value("FLOAT6E2M3", TensorProto::DataType::FLOAT6E2M3)
      .value("FLOAT6E3M2", TensorProto::DataType::FLOAT6E3M2)
      .export_values();
  nb::enum_<TensorProto::DataLocation>(nb_TensorProto, "DataLocation", nb::is_arithmetic())
      .value("DEFAULT", TensorProto::DataLocation::DEFAULT)
      .value("EXTERNAL", TensorProto::DataLocation::EXTERNAL)
      .export_values();
  nb_TensorProto.SHORTEN_CODE(TensorProto::DataType, UNDEFINED)
      .SHORTEN_CODE(TensorProto::DataType, FLOAT)
      .SHORTEN_CODE(TensorProto::DataType, UINT8)
      .SHORTEN_CODE(TensorProto::DataType, INT8)
      .SHORTEN_CODE(TensorProto::DataType, UINT16)
      .SHORTEN_CODE(TensorProto::DataType, INT16)
      .SHORTEN_CODE(TensorProto::DataType, INT32)
      .SHORTEN_CODE(TensorProto::DataType, INT64)
      .SHORTEN_CODE(TensorProto::DataType, TIMESTAMP)
      .SHORTEN_CODE(TensorProto::DataType, DURATION)
      .SHORTEN_CODE(TensorProto::DataType, STRING)
      .SHORTEN_CODE(TensorProto::DataType, BOOL)
      .SHORTEN_CODE(TensorProto::DataType, FLOAT16)
      .SHORTEN_CODE(TensorProto::DataType, DOUBLE)
      .SHORTEN_CODE(TensorProto::DataType, UINT32)
      .SHORTEN_CODE(TensorProto::DataType, UINT64)
      .SHORTEN_CODE(TensorProto::DataType, COMPLEX64)
      .SHORTEN_CODE(TensorProto::DataType, COMPLEX128)
      .SHORTEN_CODE(TensorProto::DataType, BFLOAT16)
      .SHORTEN_CODE(TensorProto::DataType, FLOAT8E4M3FN)
      .SHORTEN_CODE(TensorProto::DataType, FLOAT8E4M3FNUZ)
      .SHORTEN_CODE(TensorProto::DataType, FLOAT8E5M2)
      .SHORTEN_CODE(TensorProto::DataType, FLOAT8E5M2FNUZ)
      .SHORTEN_CODE(TensorProto::DataType, UINT4)
      .SHORTEN_CODE(TensorProto::DataType, INT4)
      .SHORTEN_CODE(TensorProto::DataType, FLOAT4E2M1)
      .SHORTEN_CODE(TensorProto::DataType, FLOAT8E8M0)
      .SHORTEN_CODE(TensorProto::DataType, UINT2)
      .SHORTEN_CODE(TensorProto::DataType, INT2)
      .SHORTEN_CODE(TensorProto::DataType, FLOAT6E2M3)
      .SHORTEN_CODE(TensorProto::DataType, FLOAT6E3M2)
      .PYFIELD(TensorProto, dims)
      .def_prop_rw(
          "data_type",
          [](const TensorProto &self) -> TensorProto::DataType { return self.data_type_; },
          [](TensorProto &self, nb::object obj) {
            if (nb::isinstance<nb::int_>(obj)) {
              self.data_type_ = static_cast<TensorProto::DataType>(nb::cast<int>(obj));
            } else {
              self.data_type_ = nb::cast<TensorProto::DataType>(obj);
            }
          },
          TensorProto::DOC_data_type)
      .def_prop_rw(
          "data_location",
          [](const TensorProto &self) -> TensorProto::DataLocation {
            return self.has_data_location() ? *self.data_location_
                                            : TensorProto::DataLocation::DEFAULT;
          },
          [](TensorProto &self, nb::object obj) {
            if (nb::isinstance<nb::int_>(obj)) {
              self.data_location_ = static_cast<TensorProto::DataLocation>(nb::cast<int>(obj));
            } else {
              self.data_location_ = nb::cast<TensorProto::DataLocation>(obj);
            }
          },
          TensorProto::DOC_data_location)
      .PYFIELD_STR(TensorProto, name)
      .PYFIELD_STR(TensorProto, doc_string)
      .PYFIELD(TensorProto, external_data)
      .PYFIELD(TensorProto, metadata_props)
      .PYFIELD(TensorProto, dims)
      .PYFIELD(TensorProto, double_data)
      .PYFIELD(TensorProto, float_data)
      .PYFIELD(TensorProto, int64_data)
      .PYFIELD(TensorProto, int32_data)
      .PYFIELD(TensorProto, uint64_data)
      .PYFIELD_REPEATED_STR(TensorProto, string_data)
      .def_prop_rw(
          "raw_data",
          [](const TensorProto &self) -> nb::bytes {
            return nb::bytes(reinterpret_cast<const char *>(self.raw_data_.data()),
                             self.raw_data_.size());
          },
          [](TensorProto &self, nb::bytes data) {
            std::string raw(static_cast<const char *>(data.data()), data.size());
            const uint8_t *ptr = reinterpret_cast<const uint8_t *>(raw.data());
            self.raw_data_.resize(raw.size());
            memcpy(self.raw_data_.data(), ptr, raw.size());
          },
          TensorProto::DOC_raw_data)
      .def(
          "_set_raw_data_from_buffer",
          [ndarray](TensorProto &self, nb::handle array) {
            auto buffer = std::shared_ptr<Py_buffer>(new Py_buffer{}, [](Py_buffer *buffer) {
              nb::gil_scoped_acquire gil;
              PyBuffer_Release(buffer);
              delete buffer;
            });
            if (PyObject_GetBuffer(array.ptr(), buffer.get(), PyBUF_CONTIG_RO) < 0)
              throw nb::python_error();
            // ByteSpan uses nullptr for absence, including for zero-length payloads.
            static const uint8_t empty_data = 0;
            const auto *data =
                buffer->buf ? static_cast<const uint8_t *>(buffer->buf) : &empty_data;
            const size_t size = static_cast<size_t>(buffer->len);
            const auto storage = PythonBufferStorage(array, ndarray);
            self.ref_raw_data().assign_borrowed(data, size, std::move(buffer), storage);
          },
          nb::arg("array"),
          "Borrows a contiguous buffer as raw_data and retains its exporter until final release.")
      .def_static(
          "from_dlpack",
          [ndarray](nb::object array, const std::string &name) {
            return TensorProtoFromDLPack(std::move(array), name, ndarray);
          },
          nb::arg("array"), nb::arg("name") = "",
          "Constructs a zero-copy tensor from a compact, native-endian CPU DLPack array. "
          "Borrows read-only raw_data and retains the producer's managed allocation. "
          "Uses stream=None; asynchronous synchronization and copying are unsupported.")
      .def(
          "__copy__",
          [](const TensorProto &self) {
            TensorProto result;
            result.CopyFrom(self);
            return result;
          },
          "Copies tensor metadata and shares managed borrowed raw_data; copies other payloads.")
      .def(
          "__dlpack__",
          [](nb::handle self, nb::object stream, std::optional<std::pair<int, int>> /*max_version*/,
             std::optional<std::pair<int, int>> dl_device, std::optional<bool> copy) {
            if (!stream.is_none()) {
              throw nb::value_error("TensorProto.__dlpack__: CPU stream must be None.");
            }
            if (dl_device && *dl_device != std::make_pair(1, 0)) {
              throw nb::buffer_error(
                  "TensorProto.__dlpack__: only CPU device (1, 0) is supported.");
            }
            if (copy.value_or(false)) {
              throw nb::buffer_error("TensorProto.__dlpack__: copy=True is not supported.");
            }
            return MakeTensorProtoDLPack(self);
          },
          nb::arg("stream") = nb::none(), nb::kw_only(), nb::arg("max_version") = nb::none(),
          nb::arg("dl_device") = nb::none(), nb::arg("copy") = nb::none(),
          "Returns a zero-copy CPU DLPack capsule over dense raw_data, retaining the proto and "
          "its borrowed owner. Requires native little-endian, element-aligned whole-byte data. "
          "Does not load, convert, or copy payloads. Consumers must not write to the buffer. "
          "Mutable access, byte assignment and resizing of owned storage raise ValueError "
          "while a view exists; release all views before writing. Clearing the tensor "
          "retains the original allocation for existing views. "
          "Always returns a legacy capsule, including when max_version is supplied.")
      .def("release_dlpack", &ReleaseTensorProtoDLPack,
           R"pbdoc(Transfers raw_data to a single-consumption CPU DLPack capsule.

.. warning::

   DESTRUCTIVE: unlike ``__dlpack__``, this immediately removes the source payload.
   The tensor and any initializer/model containing it cannot use that payload until
   ``raw_data`` is reassigned. All other proto fields remain unchanged.

The descriptor snapshots shape/type and owns storage independently of the source, so it
survives source destruction or reuse. Its deleter never accesses the source. User-supplied
storage callbacks must likewise not reference a destroyed source.
Uniquely owned storage, including aligned storage, transfers without copying its bytes.
Shared owned storage requires a full buffer copy before transfer to preserve other tensor
copies; the additional buffer-sized allocation can fail. Borrowed storage transfers without
copying its bytes and requires a lifetime owner, which the capsule retains.
Validation and allocation failures leave the source unchanged. The same dtype, shape,
alignment and endian restrictions as ``__dlpack__`` apply. Consumers must
not write to the buffer. Owned storage with active ``__dlpack__`` consumers cannot
be transferred: release those consumers first. Borrowed exports retain their shared owner.
The result is a legacy ``dltensor`` capsule, not an array.)pbdoc")
      .def(
          "__dlpack_device__",
          [](const TensorProto &self) {
            DLPackDtypeFromOnnx(self.data_type(), "TensorProto");
            return std::make_pair(1, 0);
          },
          "Returns the DLPack CPU device (1, 0), rejecting unsupported element types.")
      .def_prop_ro(
          "size",
          [](const TensorProto &self) -> int64_t {
            int64_t size = 1;
            for (auto &it : self.ref_dims()) {
              size *= static_cast<int64_t>(it);
            }
            return size;
          },
          "Returns the number of elements in the tensor.")
      .def("has_deferred_weight", &TensorProto::HasDeferredWeight,
           "Returns whether this tensor retains an immutable deferred backing source.")
      .def(
          "load_external_data",
          [](TensorProto &self, const std::string &base_dir) { self.LoadExternalData(base_dir); },
          nb::arg("base_dir") = std::string(),
          "Loads the raw bytes of this tensor from the external file described by its "
          "``external_data`` field into ``raw_data``. The ``external_data`` and ``data_location`` "
          "fields are preserved.")
      .def(
          "HasField",
          [](const TensorProto &self, const std::string &field_name) -> bool {
            if (field_name == "dims")
              return self.has_dims();
            if (field_name == "data_type")
              return self.has_data_type();
            if (field_name == "segment")
              return self.has_segment();
            if (field_name == "float_data")
              return self.has_float_data();
            if (field_name == "int32_data")
              return self.has_int32_data();
            if (field_name == "string_data")
              return self.has_string_data();
            if (field_name == "int64_data")
              return self.has_int64_data();
            if (field_name == "name")
              return self.has_name();
            if (field_name == "raw_data")
              return self.has_raw_data();
            if (field_name == "double_data")
              return self.has_double_data();
            if (field_name == "uint64_data")
              return self.has_uint64_data();
            if (field_name == "doc_string")
              return self.has_doc_string();
            if (field_name == "external_data")
              return self.has_external_data();
            if (field_name == "data_location")
              return self.has_data_location();
            if (field_name == "metadata_props")
              return self.has_metadata_props();
            throw nb::attribute_error(
                ("Protocol message has no field named '" + field_name + "'").c_str());
          },
          nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  PYADD_PROTO_SERIALIZATION(TensorProto);
  DECLARE_REPEATED_FIELD_PROTO(TensorProto, rep_tp);
  define_repeated_field_type_proto(rep_tp, rep_tp_proto);

  PYDEFINE_PROTO(m, SparseTensorProto)
      .PYFIELD(SparseTensorProto, values)
      .PYFIELD(SparseTensorProto, indices)
      .PYFIELD(SparseTensorProto, dims);
  PYADD_PROTO_SERIALIZATION(SparseTensorProto);
  nb_SparseTensorProto.def(
      "HasField",
      [](const SparseTensorProto &self, const std::string &field_name) -> bool {
        if (field_name == "values")
          return self.has_values();
        if (field_name == "indices")
          return self.has_indices();
        if (field_name == "dims")
          return self.has_dims();
        throw nb::attribute_error(
            ("Protocol message has no field named '" + field_name + "'").c_str());
      },
      nb::arg("field_name"), "Checks if a field is set, following the protobuf HasField API.");
  DECLARE_REPEATED_FIELD_PROTO(SparseTensorProto, rep_tsp);
  define_repeated_field_type_proto(rep_tsp, rep_tsp_proto);
}

} // namespace onnxpy_proto_internal
