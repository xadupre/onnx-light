// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "_onnxpy_dlpack.h"
#include "onnx_core/runtime/memory/device_arena.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/symbolic/sym_tensor.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/trampoline.h>

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE {

/**
 * Retains CUDA memory exported through DLPack by a Python producer such as a
 * PyTorch tensor. The runtime never dereferences the pointer on the host.
 */
class PythonDLPackStorage final : public core::runtime::DeviceStorage {
public:
  PythonDLPackStorage(nanobind::handle producer, void *managed, bool versioned, void *data,
                      size_t bytes, core::symbolic::Device device)
      : producer_(producer.ptr()), managed_(managed), versioned_(versioned), data_(data),
        bytes_(bytes), device_(device) {
    Py_INCREF(producer_);
  }

  ~PythonDLPackStorage() override {
    // Python objects cannot be released once the interpreter is finalizing.
    if (!nanobind::is_alive())
      return;
    nanobind::gil_scoped_acquire gil;
    DeleteManaged(managed_, versioned_);
    Py_DECREF(producer_);
  }

  PythonDLPackStorage(const PythonDLPackStorage &) = delete;
  PythonDLPackStorage &operator=(const PythonDLPackStorage &) = delete;

  core::symbolic::Device device() const noexcept override { return device_; }
  void *data() const noexcept override { return data_; }
  size_t size_bytes() const noexcept override { return bytes_; }
  /// Returns the Python object that exported the memory.
  nanobind::handle producer() const noexcept { return producer_; }

  static void DeleteManaged(void *managed, bool versioned) noexcept {
    if (managed == nullptr)
      return;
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

private:
  PyObject *producer_;
  void *managed_;
  bool versioned_;
  void *data_;
  size_t bytes_;
  core::symbolic::Device device_;
};

/// Describes a dense CUDA tensor imported from a DLPack producer without copying.
struct ImportedCudaTensor {
  std::shared_ptr<PythonDLPackStorage> storage;
  int32_t data_type = 0;
  core::runtime::Shape shape;
};

/**
 * Imports a dense, writable, row-major CUDA DLPack tensor without copying it.
 * Requests synchronization with the legacy default CUDA stream (``stream=None``).
 * Rejects host memory, copied or read-only exports, unsupported dtypes and
 * non-contiguous strides.
 */
inline ImportedCudaTensor ImportCudaDLPack(nanobind::handle producer, const std::string &where) {
  namespace nb = nanobind;
  if (!nb::hasattr(producer, "__dlpack__") || !nb::hasattr(producer, "__dlpack_device__"))
    throw nb::type_error((where + " requires an object implementing the DLPack protocol.").c_str());
  const auto device = nb::cast<std::pair<int, int>>(producer.attr("__dlpack_device__")());
  if (device.first != kDLCUDA)
    throw nb::buffer_error(
        (where + " supports CUDA device memory only (DLPack device type 2).").c_str());
  nb::object capsule;
  try {
    capsule = producer.attr("__dlpack__")(nb::arg("stream") = nb::none(),
                                          nb::arg("max_version") = nb::make_tuple(1, 0),
                                          nb::arg("copy") = false);
  } catch (const nb::python_error &error) {
    // Older producers do not accept the version/copy negotiation keywords.
    if (!error.matches(PyExc_TypeError) ||
        !std::strstr(error.what(), "unexpected keyword argument") ||
        (!std::strstr(error.what(), "'max_version'") && !std::strstr(error.what(), "'copy'")))
      throw;
    capsule = producer.attr("__dlpack__")(nb::arg("stream") = nb::none());
  }
  const bool versioned = PyCapsule_IsValid(capsule.ptr(), "dltensor_versioned");
  if (!versioned && !PyCapsule_IsValid(capsule.ptr(), "dltensor"))
    throw nb::value_error((where + " requires an unconsumed DLPack capsule.").c_str());
  void *managed =
      PyCapsule_GetPointer(capsule.ptr(), versioned ? "dltensor_versioned" : "dltensor");
  if (PyCapsule_SetName(capsule.ptr(), versioned ? "used_dltensor_versioned" : "used_dltensor") < 0)
    throw nb::python_error();
  // Releases the descriptor if validation fails before the storage adopts it.
  struct ManagedGuard {
    void *managed;
    bool versioned;
    ~ManagedGuard() { PythonDLPackStorage::DeleteManaged(managed, versioned); }
  } guard{managed, versioned};

  const DLTensor *source;
  if (versioned) {
    const auto *tensor = static_cast<DLManagedTensorVersioned *>(managed);
    if (tensor->version.major != 1)
      throw nb::buffer_error((where + ": unsupported DLPack major version.").c_str());
    if (tensor->flags != 0)
      throw nb::buffer_error((where + ": copied or read-only DLPack storage is rejected.").c_str());
    source = &tensor->dl_tensor;
  } else {
    source = &static_cast<DLManagedTensor *>(managed)->dl_tensor;
  }
  if (source->device.device_type != kDLCUDA || source->device.device_id != device.second ||
      source->device.device_id < 0 || source->device.device_id > core::symbolic::kMaxGPUIndex)
    throw nb::buffer_error((where + ": exported device does not match __dlpack_device__.").c_str());
  if (source->ndim < 0 || source->ndim > static_cast<int32_t>(core::runtime::Shape::kMaxRank) ||
      (source->ndim != 0 && source->shape == nullptr))
    throw nb::value_error((where + ": invalid rank or missing shape.").c_str());

  int32_t data_type = TensorProto::UNDEFINED;
  for (const auto type :
       {TensorProto::FLOAT, TensorProto::DOUBLE, TensorProto::FLOAT16, TensorProto::BFLOAT16,
        TensorProto::UINT8, TensorProto::INT8, TensorProto::UINT16, TensorProto::INT16,
        TensorProto::UINT32, TensorProto::INT32, TensorProto::UINT64, TensorProto::INT64,
        TensorProto::BOOL, TensorProto::COMPLEX64, TensorProto::COMPLEX128}) {
    const auto dtype = DLPackDataTypeFromOnnx(type);
    if (source->dtype.code == dtype.code && source->dtype.bits == dtype.bits &&
        source->dtype.lanes == dtype.lanes) {
      data_type = type;
      break;
    }
  }
  if (data_type == TensorProto::UNDEFINED)
    throw nb::value_error((where + ": unsupported dtype or lanes.").c_str());

  std::vector<int64_t> dims(source->shape, source->shape + source->ndim);
  core::runtime::Shape shape(dims);
  const int64_t count = shape.product(0, shape.size(), where);
  const size_t bytes = core::runtime::PackedByteSize(data_type, count);
  if (source->strides != nullptr && count != 0) {
    int64_t expected = 1;
    for (int32_t i = source->ndim - 1; i >= 0; --i) {
      if (dims[i] != 1 && source->strides[i] != expected)
        throw nb::value_error((where + ": only C-contiguous tensors are supported.").c_str());
      expected *= dims[i];
    }
  }
  void *data = nullptr;
  if (bytes != 0) {
    const uintptr_t base = reinterpret_cast<uintptr_t>(source->data);
    if (base == 0)
      throw nb::value_error((where + ": non-empty tensor has a null data pointer.").c_str());
    if (source->byte_offset > std::numeric_limits<uintptr_t>::max() - base ||
        bytes > std::numeric_limits<uintptr_t>::max() - (base + source->byte_offset))
      throw nb::buffer_error((where + ": invalid data pointer or byte offset.").c_str());
    data = reinterpret_cast<void *>(base + source->byte_offset);
  }
  auto storage = std::make_shared<PythonDLPackStorage>(
      producer, managed, versioned, data, bytes,
      core::symbolic::MakeGPUDevice(source->device.device_id));
  guard.managed = nullptr;
  return {std::move(storage), data_type, std::move(shape)};
}

/**
 * Exports a device-resident tensor as a writable CUDA DLPack capsule without
 * copying it. The capsule retains the storage independently of the tensor.
 */
inline nanobind::object ExportCudaDLPack(const core::runtime::Tensor &tensor) {
  namespace nb = nanobind;
  const nb::dlpack::dtype dtype = DLPackDtypeFromOnnx(tensor.data_type);
  std::vector<size_t> shape;
  shape.reserve(tensor.shape.size());
  for (int64_t dim : tensor.shape) {
    EXT_ENFORCE_INVALID(dim >= 0 &&
                            static_cast<uint64_t>(dim) <= std::numeric_limits<size_t>::max(),
                        "Tensor.__dlpack__: invalid shape dimension ", dim, ".");
    shape.push_back(static_cast<size_t>(dim));
  }
  // ``shape`` and ``data_type`` are writable from Python, so the exported view
  // is checked against the storage again.
  const size_t bytes = core::runtime::PackedByteSize(
      tensor.data_type, tensor.shape.product(0, tensor.shape.size(), "Tensor.__dlpack__"));
  EXT_ENFORCE_INVALID(bytes <= tensor.size_bytes(), "Tensor.__dlpack__: shape and data type need ",
                      bytes, " bytes but the device storage holds ", tensor.size_bytes(), ".");
  auto *retained = new std::shared_ptr<core::runtime::DeviceStorage>(tensor.device_storage());
  nb::capsule owner(retained, [](void *pointer) noexcept {
    delete static_cast<std::shared_ptr<core::runtime::DeviceStorage> *>(pointer);
  });
  nb::ndarray<> array(tensor.device_data(), shape.size(), shape.data(), owner, /*strides=*/nullptr,
                      dtype, nb::device::cuda::value, core::symbolic::GPUIndex(tensor.device()));
  return nb::cast(std::move(array));
}

/// Backend block holding a CUDA DLPack producer returned by a Python arena.
class PythonDeviceBlock final : public core::runtime::DeviceBlock {
public:
  explicit PythonDeviceBlock(std::shared_ptr<PythonDLPackStorage> storage)
      : storage_(std::move(storage)) {}

  ~PythonDeviceBlock() override {
    // Dropping the storage may release Python objects, which requires the GIL.
    if (!nanobind::is_alive())
      return;
    nanobind::gil_scoped_acquire gil;
    storage_.reset();
  }

  void *data() const noexcept override { return storage_->data(); }
  size_t size_bytes() const noexcept override { return storage_->size_bytes(); }
  /// Returns the Python object passed to ``copy_block``.
  nanobind::handle producer() const noexcept { return storage_->producer(); }

private:
  std::shared_ptr<PythonDLPackStorage> storage_;
};

/**
 * Device arena whose backend is implemented in Python. Subclasses implement
 * ``allocate_block(nbytes)``, returning a dense CUDA DLPack producer of at
 * least ``nbytes`` bytes on the arena device. They may implement
 * ``copy_block(destination, source, nbytes)``, copying between two producers
 * previously returned by ``allocate_block``; without it, device tensors of the
 * arena cannot be copied. They may implement ``fill_block(destination, value,
 * nbytes)`` to fill a producer; without it, device tensors of the arena cannot
 * be filled. Reuse is handled by the base
 * arena, which only calls ``allocate_block`` when no retained block fits.
 */
class PythonDeviceArena : public core::runtime::DeviceArena {
public:
  using core::runtime::DeviceArena::DeviceArena;

  /// Returns a CUDA DLPack producer of at least ``bytes`` bytes.
  virtual nanobind::object allocate_block(size_t bytes) = 0;
  /// Copies ``bytes`` bytes between two producers returned by ``allocate_block``.
  /// The default implementation throws, so the arena's tensors cannot be copied.
  virtual void copy_block(nanobind::object, nanobind::object, size_t) {
    throw std::invalid_argument(
        "DeviceArena.copy_block is not implemented by this arena, its tensors cannot be copied.");
  }
  /// Fills ``bytes`` of a producer returned by ``allocate_block`` with ``value``.
  virtual void fill_block(nanobind::object, uint8_t, size_t) {
    throw std::invalid_argument(
        "DeviceArena.fill_block is not implemented by this arena, its tensors cannot be filled.");
  }
  /// Returns the bytes the backend keeps cached for the arena outside its blocks.
  virtual size_t backend_cached_size() const { return 0; }

protected:
  std::unique_ptr<core::runtime::DeviceBlock> AllocateBlock(size_t bytes) override {
    nanobind::gil_scoped_acquire gil;
    ImportedCudaTensor buffer =
        ImportCudaDLPack(allocate_block(bytes), "DeviceArena.allocate_block");
    EXT_ENFORCE_INVALID(buffer.storage->device() == device() &&
                            buffer.storage->size_bytes() >= bytes,
                        "DeviceArena.allocate_block must return at least ", bytes, " bytes on ",
                        core::symbolic::DeviceName(device()), ".");
    return std::make_unique<PythonDeviceBlock>(std::move(buffer.storage));
  }

  void CopyBlock(core::runtime::DeviceBlock &destination, const core::runtime::DeviceBlock &source,
                 size_t bytes) override {
    nanobind::gil_scoped_acquire gil;
    copy_block(nanobind::borrow(static_cast<PythonDeviceBlock &>(destination).producer()),
               nanobind::borrow(static_cast<const PythonDeviceBlock &>(source).producer()), bytes);
  }

  size_t BackendCachedSize() const noexcept override {
    nanobind::gil_scoped_acquire gil;
    // HeldSize must not throw: a failing Python override is reported as
    // unraisable and the cache is counted as empty.
    try {
      return backend_cached_size();
    } catch (nanobind::python_error &error) {
      error.discard_as_unraisable("DeviceArena.backend_cached_size");
    } catch (const std::exception &error) {
      PyErr_SetString(PyExc_RuntimeError, error.what());
      PyErr_WriteUnraisable(nullptr);
    }
    return 0;
  }

  void FillBlock(core::runtime::DeviceBlock &destination, uint8_t value, size_t bytes) override {
    nanobind::gil_scoped_acquire gil;
    fill_block(nanobind::borrow(static_cast<PythonDeviceBlock &>(destination).producer()), value,
               bytes);
  }
};

/// Forwards the pure virtual methods of PythonDeviceArena to a Python subclass.
class PyDeviceArena final : public PythonDeviceArena {
public:
  NB_TRAMPOLINE(PythonDeviceArena);

  nanobind::object allocate_block(size_t bytes) override {
    NB_OVERRIDE_PURE_NAME("allocate_block", allocate_block, bytes);
  }

  void copy_block(nanobind::object destination, nanobind::object source, size_t bytes) override {
    NB_OVERRIDE_NAME("copy_block", copy_block, destination, source, bytes);
  }

  void fill_block(nanobind::object destination, uint8_t value, size_t bytes) override {
    NB_OVERRIDE_NAME("fill_block", fill_block, destination, value, bytes);
  }

  size_t backend_cached_size() const override {
    NB_OVERRIDE_NAME("backend_cached_size", backend_cached_size);
  }
};

/**
 * Copies tensors received as a Python list. Bindings take ``const Tensor *``
 * elements so that copies, which may throw for device tensors, run outside
 * nanobind's noexcept argument conversion.
 */
inline std::vector<core::runtime::Tensor>
CopyTensorList(const std::vector<const core::runtime::Tensor *> &elements, const char *where) {
  std::vector<core::runtime::Tensor> values;
  values.reserve(elements.size());
  for (const core::runtime::Tensor *element : elements) {
    if (element == nullptr)
      throw nanobind::type_error((std::string(where) + ": None is not a Tensor.").c_str());
    values.push_back(*element);
  }
  return values;
}

} // namespace ONNX_LIGHT_NAMESPACE
