// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "_onnxpy_dlpack.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/symbolic/sym_tensor.h"

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE {

/// Counts the live and peak bytes retained by one Python device allocator.
struct PythonDeviceAllocationStats {
  std::atomic<size_t> live{0};
  std::atomic<size_t> peak{0};

  void Add(size_t bytes) {
    size_t current = live.load();
    do {
      EXT_ENFORCE_INVALID(bytes <= std::numeric_limits<size_t>::max() - current,
                          "Python device allocator: live byte count overflows.");
    } while (!live.compare_exchange_weak(current, current + bytes));
    const size_t updated = current + bytes;
    size_t previous = peak.load();
    while (previous < updated && !peak.compare_exchange_weak(previous, updated)) {
    }
  }
};

/**
 * Retains CUDA memory exported through DLPack by a Python producer such as a
 * PyTorch tensor. The runtime never dereferences the pointer on the host.
 * Clone delegates the device-to-device copy to the producer's ``clone()``.
 */
class PythonDLPackStorage final : public core::runtime::DeviceStorage {
public:
  PythonDLPackStorage(nanobind::handle producer, void *managed, bool versioned, void *data,
                      size_t bytes, core::symbolic::Device device,
                      std::shared_ptr<PythonDeviceAllocationStats> stats)
      : producer_(producer.ptr()), managed_(managed), versioned_(versioned), data_(data),
        bytes_(bytes), device_(device), stats_(std::move(stats)) {
    if (stats_)
      stats_->Add(bytes_);
    Py_INCREF(producer_);
  }

  ~PythonDLPackStorage() override {
    if (stats_)
      stats_->live.fetch_sub(bytes_);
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
  std::shared_ptr<core::runtime::DeviceStorage> Clone() const override;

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
  std::shared_ptr<PythonDeviceAllocationStats> stats_;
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
inline ImportedCudaTensor
ImportCudaDLPack(nanobind::handle producer, const std::string &where,
                 std::shared_ptr<PythonDeviceAllocationStats> stats = {}) {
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
    if (source->data == nullptr)
      throw nb::value_error((where + ": non-empty tensor has a null data pointer.").c_str());
    data = static_cast<uint8_t *>(source->data) + source->byte_offset;
  }
  auto storage = std::make_shared<PythonDLPackStorage>(
      producer, managed, versioned, data, bytes,
      core::symbolic::MakeGPUDevice(source->device.device_id), std::move(stats));
  guard.managed = nullptr;
  return {std::move(storage), data_type, std::move(shape)};
}

inline std::shared_ptr<core::runtime::DeviceStorage> PythonDLPackStorage::Clone() const {
  namespace nb = nanobind;
  nb::gil_scoped_acquire gil;
  nb::handle producer(producer_);
  if (!nb::hasattr(producer, "clone"))
    throw nb::type_error("Tensor copy: the CUDA producer does not implement clone().");
  ImportedCudaTensor copy = ImportCudaDLPack(producer.attr("clone")(), "Tensor copy", stats_);
  EXT_ENFORCE_INVALID(copy.storage->device() == device_ && copy.storage->size_bytes() == bytes_ &&
                          (bytes_ == 0 || copy.storage->data() != data_),
                      "Tensor copy: clone() did not return an independent copy on the same GPU.");
  return copy.storage;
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
  auto *retained = new std::shared_ptr<core::runtime::DeviceStorage>(tensor.device_storage());
  nb::capsule owner(retained, [](void *pointer) noexcept {
    delete static_cast<std::shared_ptr<core::runtime::DeviceStorage> *>(pointer);
  });
  nb::ndarray<> array(tensor.device_data(), shape.size(), shape.data(), owner, /*strides=*/nullptr,
                      dtype, nb::device::cuda::value, core::symbolic::GPUIndex(tensor.device()));
  return nb::cast(std::move(array));
}

/**
 * Allocates runtime device storage through a Python callable returning a CUDA
 * DLPack producer of exactly the requested byte size, for example
 * ``lambda n: torch.empty(n, dtype=torch.uint8, device="cuda")``.
 */
class PythonDeviceAllocator final : public core::runtime::DeviceAllocator {
public:
  PythonDeviceAllocator(nanobind::callable allocate, core::symbolic::Device device)
      : allocate_(new nanobind::callable(std::move(allocate)),
                  [](nanobind::callable *value) {
                    if (!nanobind::is_alive()) {
                      value->release();
                      delete value;
                      return;
                    }
                    nanobind::gil_scoped_acquire gil;
                    delete value;
                  }),
        device_(device) {}

  core::symbolic::Device device() const noexcept override { return device_; }

  std::shared_ptr<core::runtime::DeviceStorage> Allocate(size_t bytes) override {
    nanobind::gil_scoped_acquire gil;
    ImportedCudaTensor buffer = ImportCudaDLPack((*allocate_)(bytes), "device_allocator", stats_);
    EXT_ENFORCE_INVALID(buffer.storage->device() == device_ &&
                            buffer.storage->size_bytes() == bytes,
                        "device_allocator must return ", bytes, " bytes on ",
                        core::symbolic::DeviceName(device_), ".");
    return buffer.storage;
  }

  size_t TotalAllocatedSize() const noexcept override { return stats_->live.load(); }
  size_t PeakAllocatedSize() const noexcept override { return stats_->peak.load(); }

private:
  std::shared_ptr<nanobind::callable> allocate_;
  core::symbolic::Device device_;
  std::shared_ptr<PythonDeviceAllocationStats> stats_ =
      std::make_shared<PythonDeviceAllocationStats>();
};

} // namespace ONNX_LIGHT_NAMESPACE
