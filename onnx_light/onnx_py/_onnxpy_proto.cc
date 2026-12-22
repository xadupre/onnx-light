#include "_onnxpy_proto_internal.h"

namespace onnxpy_proto_internal {

utils::ByteSpan::BorrowedStorage PythonBufferStorage(nb::handle array, nb::handle ndarray) {
  if (PyBytes_CheckExact(array.ptr()) || PyByteArray_CheckExact(array.ptr()))
    return utils::ByteSpan::BorrowedStorage::kMemory;
  nb::object base = nb::borrow<nb::object>(array);
  while (reinterpret_cast<PyObject *>(Py_TYPE(base.ptr())) == ndarray.ptr()) {
    if (nb::cast<bool>(base.attr("flags").attr("owndata")))
      return utils::ByteSpan::BorrowedStorage::kMemory;
    base = base.attr("base");
  }
  return utils::ByteSpan::BorrowedStorage::kUnknown;
}

TensorProto TensorProtoFromDLPack(nb::object array, const std::string &name, nb::handle ndarray) {
  if (!nb::hasattr(array, "__dlpack__") || !nb::hasattr(array, "__dlpack_device__"))
    throw nb::type_error("TensorProto.from_dlpack requires the DLPack array protocol.");
  const auto device = nb::cast<std::pair<int, int>>(array.attr("__dlpack_device__")());
  if (device != std::make_pair(1, 0))
    throw nb::buffer_error("TensorProto.from_dlpack supports only CPU device (1, 0).");
  nb::object capsule;
  try {
    capsule = array.attr("__dlpack__")(nb::arg("stream") = nb::none(),
                                       nb::arg("max_version") = nb::make_tuple(1, 0),
                                       nb::arg("copy") = false);
  } catch (const nb::python_error &error) {
    // Older producers do not accept the version/copy negotiation keywords.
    if (!error.matches(PyExc_TypeError) ||
        !std::strstr(error.what(), "unexpected keyword argument") ||
        (!std::strstr(error.what(), "'max_version'") && !std::strstr(error.what(), "'copy'")))
      throw;
    capsule = array.attr("__dlpack__")(nb::arg("stream") = nb::none());
  }
  const bool versioned = PyCapsule_IsValid(capsule.ptr(), "dltensor_versioned");
  if (!versioned && !PyCapsule_IsValid(capsule.ptr(), "dltensor"))
    throw nb::value_error("TensorProto.from_dlpack requires an unconsumed DLPack capsule.");
  auto owner = std::make_shared<ImportedDLPackOwner>();
  void *managed =
      PyCapsule_GetPointer(capsule.ptr(), versioned ? "dltensor_versioned" : "dltensor");
  if (PyCapsule_SetName(capsule.ptr(), versioned ? "used_dltensor_versioned" : "used_dltensor") < 0)
    throw nb::python_error();
  owner->managed = managed;
  owner->versioned = versioned;
  const DLTensor *source;
  if (versioned) {
    const auto *tensor = static_cast<DLManagedTensorVersioned *>(managed);
    if (tensor->version.major != 1)
      throw nb::buffer_error("TensorProto.from_dlpack: unsupported DLPack major version.");
    if (tensor->flags & ~uint64_t(DLPACK_FLAG_BITMASK_READ_ONLY))
      throw nb::buffer_error("TensorProto.from_dlpack: copied storage or unsupported flags.");
    source = &tensor->dl_tensor;
  } else {
    source = &static_cast<DLManagedTensor *>(managed)->dl_tensor;
  }
  if (source->device.device_type != kDLCPU || source->device.device_id != 0)
    throw nb::buffer_error("TensorProto.from_dlpack: exported device must be CPU (1, 0).");
  if (source->ndim < 0 || source->ndim > 128 || (source->ndim && !source->shape))
    throw nb::value_error("TensorProto.from_dlpack: invalid rank or missing shape.");

  TensorProto result;
  result.set_name(name);
  for (const auto type :
       {TensorProto::FLOAT,          TensorProto::DOUBLE,         TensorProto::FLOAT16,
        TensorProto::BFLOAT16,       TensorProto::UINT8,          TensorProto::INT8,
        TensorProto::UINT16,         TensorProto::INT16,          TensorProto::UINT32,
        TensorProto::INT32,          TensorProto::UINT64,         TensorProto::INT64,
        TensorProto::BOOL,           TensorProto::COMPLEX64,      TensorProto::COMPLEX128,
        TensorProto::FLOAT8E4M3FN,   TensorProto::FLOAT8E4M3FNUZ, TensorProto::FLOAT8E5M2,
        TensorProto::FLOAT8E5M2FNUZ, TensorProto::FLOAT8E8M0}) {
    const auto dtype = DLPackDataTypeFromOnnx(type);
    if (source->dtype.code == dtype.code && source->dtype.bits == dtype.bits &&
        source->dtype.lanes == dtype.lanes) {
      result.set_data_type(type);
      break;
    }
  }
  if (result.data_type() == TensorProto::UNDEFINED)
    throw nb::value_error("TensorProto.from_dlpack: unsupported dtype or lanes.");
  const uint64_t limit =
      std::min<uint64_t>(std::numeric_limits<size_t>::max(), std::numeric_limits<int64_t>::max());
  uint64_t elements = 1;
  bool empty = false;
  for (int32_t i = 0; i < source->ndim; ++i) {
    const int64_t dim = source->shape[i];
    if (dim < 0)
      throw nb::value_error("TensorProto.from_dlpack: dimensions must be non-negative.");
    const uint64_t extent = std::max<int64_t>(dim, 1);
    if (extent > limit / elements)
      throw nb::value_error("TensorProto.from_dlpack: shape or strides overflow.");
    elements *= extent;
    empty |= dim == 0;
    result.add_dims(dim);
  }
  if (source->strides && !empty) {
    int64_t stride = 1;
    for (int32_t i = source->ndim; i-- > 0;) {
      if (source->shape[i] > 1 && source->strides[i] != stride)
        throw nb::buffer_error("TensorProto.from_dlpack requires compact row-major strides.");
      stride *= source->shape[i];
    }
  }
  const size_t itemsize = source->dtype.bits / 8;
  if (elements > limit / itemsize)
    throw nb::value_error("TensorProto.from_dlpack: payload byte count overflows.");
  const size_t size = empty ? 0 : static_cast<size_t>(elements * itemsize);
  const uintptr_t base = reinterpret_cast<uintptr_t>(source->data);
  if ((!base && (size || source->byte_offset)) ||
      source->byte_offset > std::numeric_limits<uintptr_t>::max() - base ||
      size > std::numeric_limits<uintptr_t>::max() - (base + source->byte_offset) ||
      source->byte_offset % itemsize)
    throw nb::buffer_error("TensorProto.from_dlpack: invalid data pointer or byte offset.");
  // ByteSpan uses a null pointer to mark absence; an empty tensor still retains its owner.
  static const uint8_t empty_data = 0;
  const auto *data =
      size ? reinterpret_cast<const uint8_t *>(base + source->byte_offset) : &empty_data;
  auto storage = PythonBufferStorage(array, ndarray);
  if (nb::isinstance<TensorProto>(array)) {
    const auto &raw = nb::cast<const TensorProto &>(array).ref_raw_data();
    if (raw.is_memory_borrowed() && raw.data() == data && raw.size() == size)
      storage = utils::ByteSpan::BorrowedStorage::kMemory;
  }
  result.ref_raw_data().assign_borrowed(data, size, std::move(owner), storage);
  try {
    ValidateDLPack(result);
  } catch (const DLPackBufferError &error) {
    throw nb::buffer_error(error.what());
  }
  return result;
}

nb::object MakeTensorProtoDLPack(nb::handle self) {
  const auto &tensor = nb::cast<const TensorProto &>(self);
  DLPackMetadata metadata;
  try {
    metadata = ValidateDLPack(tensor);
  } catch (const DLPackBufferError &error) {
    throw nb::buffer_error(error.what());
  }
  const nb::dlpack::dtype dtype{metadata.dtype.code, metadata.dtype.bits, metadata.dtype.lanes};
  const std::vector<size_t> shape(metadata.shape.begin(), metadata.shape.end());
  const auto &raw = tensor.ref_raw_data();
  // Retain the token independently: a borrowed span may be cleared or replaced
  // while a consumer still holds the old buffer. Never copy the ByteSpan itself.
  auto state = std::make_unique<TensorProtoDLPackOwner>(TensorProtoDLPackOwner{
      nb::borrow<nb::object>(self), raw.owner(), raw.acquire_export_guard()});
  nb::capsule owner(state.get(), [](void *ptr) noexcept {
    nb::gil_scoped_acquire gil;
    delete static_cast<TensorProtoDLPackOwner *>(ptr);
  });
  state.release();
  nb::ndarray<nb::ro> array(raw.data(), shape.size(), shape.data(), owner, nullptr, dtype,
                            nb::device::cpu::value, 0);
  return nb::cast(std::move(array));
}

nb::object ReleaseTensorProtoDLPack(TensorProto &tensor) {
  auto owner = std::make_unique<ReleasedDLPackOwner>();
  owner->managed.manager_ctx = owner.get();
  owner->managed.deleter = ReleasedDLPackOwner::Remove;
  // Allocate the Python capsule before the destructive native call, too.
  PyObject *object = PyCapsule_New(&owner->managed, "dltensor", [](PyObject *capsule) {
    if (PyCapsule_IsValid(capsule, "dltensor")) {
      auto *managed = static_cast<DLManagedTensor *>(PyCapsule_GetPointer(capsule, "dltensor"));
      managed->deleter(managed);
    }
  });
  if (!object)
    throw nb::python_error();
  nb::object capsule = nb::steal<nb::object>(object);
  auto *state = owner.release();
  try {
    state->native = ReleaseDLPack(tensor);
  } catch (const DLPackBufferError &error) {
    throw nb::buffer_error(error.what());
  }
  state->managed.dl_tensor = state->native->dl_tensor;
  return capsule;
}

ValueInfoProto MakeValueInfoForPy(nb::object name_or_proto, nb::object elem_type, nb::object shape,
                                  nb::object doc_string) {
  if (nb::isinstance<ValueInfoProto>(name_or_proto)) {
    if (!elem_type.is_none() || !shape.is_none()) {
      throw nb::value_error("elem_type and shape must be None when a ValueInfoProto is passed.");
    }
    return nb::cast<ValueInfoProto>(name_or_proto);
  }
  if (elem_type.is_none()) {
    ValueInfoProto vi;
    vi.set_name(nb::cast<std::string>(name_or_proto));
    if (!doc_string.is_none()) {
      vi.set_doc_string(nb::cast<std::string>(doc_string));
    }
    return vi;
  }
  nb::module_ helper = ImportHelper();
  nb::object py_doc = doc_string.is_none() ? nb::cast(std::string()) : doc_string;
  nb::object built = helper.attr("make_tensor_value_info")(name_or_proto, elem_type, shape,
                                                           nb::arg("doc_string") = py_doc);
  return nb::cast<ValueInfoProto>(built);
}

void SetProtoFieldFromKwarg(nb::handle py, const std::string &key, nb::handle value) {
  const bool repeated_like = nb::hasattr(value, "__iter__") && !nb::isinstance<nb::str>(value) &&
                             !nb::isinstance<nb::bytes>(value) && !nb::isinstance<Message>(value);
  if (repeated_like) {
    nb::object attr = nb::getattr(py, key.c_str());
    attr.attr("clear")();
    if (nb::hasattr(attr, "update"))
      attr.attr("update")(value);
    else
      attr.attr("extend")(value);
  } else {
    nb::setattr(py, key.c_str(), value);
  }
}

} // namespace onnxpy_proto_internal

void AddOnnxPyProto(nb::module_ &m) {
  m.doc() = "onnx from python without protobuf but using the same format";
  m.attr("IR_VERSION") = static_cast<int>(IR_VERSION);
  const nb::object ndarray = nb::module_::import_("numpy").attr("ndarray");

  onnxpy_callbacks::InstallExitHook();
  onnxpy_proto_internal::AddProtoOptions(m);
  onnxpy_proto_internal::AddProtoMessages(m);
  onnxpy_proto_internal::AddProtoTensors(m, ndarray);
  onnxpy_proto_internal::AddProtoTypes(m);
  onnxpy_proto_internal::AddProtoNodes(m);
  onnxpy_proto_internal::AddProtoGraphs(m);
  onnxpy_proto_internal::AddProtoModels(m);

  // Registers every repeated field container as a virtual subclass of
  // collections.abc.Sequence so that ``isinstance(repeated_field, Sequence)``
  // returns True, matching the behaviour of protobuf repeated containers.
  nb::object sequence_abc = nb::module_::import_("collections.abc").attr("Sequence");
  nb::dict module_dict = nb::borrow<nb::dict>(m.attr("__dict__"));
  for (auto item : module_dict) {
    std::string name = nb::cast<std::string>(item.first);
    if (name.rfind("RepeatedField", 0) == 0 || name.rfind("RepeatedProtoField", 0) == 0)
      sequence_abc.attr("register")(item.second);
  }
}
