// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <nanobind/nanobind.h>

#include "_onnxpy_callback_registry.h"
#include "_onnxpy_device.h"
#include "_onnxpy_node_list.h"
#include "_onnxpy_numpy_api.h"
#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/compute/execute_action.h"
#include "onnx_core/compute/execution_plan.h"
#include "onnx_core/compute/raw_buffer_allocator.h"
#include "onnx_core/runtime/generation.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/cast_sub_byte.h"
#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/kernels/random.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/kernels/tensor_statistics.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/persistent_value_state.h"
#include "onnx_core/runtime/quantization.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_core/runtime/runtime_session_loader.h"
#include "onnx_core/runtime/tuning/kernel_tuning_cache.h"
#include "onnx_core/shapes/shapes_context.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_extensions/patterns/dispatch_table.h"
#include "onnx_op/operator_sets.h"

#include <algorithm>
#include <array>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <nanobind/ndarray.h>
#include <nanobind/stl/function.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/unordered_map.h>
#include <nanobind/stl/unordered_set.h>
#include <nanobind/stl/vector.h>
#include <sstream>
#include <stdexcept>
#include <type_traits>
#include <unordered_set>

namespace nb = nanobind;
using namespace ONNX_LIGHT_NAMESPACE;
using core::runtime::CpuAffinityPolicy;
using core::runtime::CpuExecutionPolicy;
using core::runtime::CpuExecutor;
using core::runtime::CpuExecutorCounters;
using core::runtime::CpuExecutorKey;
using core::runtime::CpuLogicalProcessor;
using core::runtime::CpuSpinPolicy;
using core::runtime::ExecuteAction;
using core::runtime::ExecuteActionKind;
using core::runtime::ExecutionArena;
using core::runtime::ExecutionPlan;
using core::runtime::HardwareCounterStatusName;
using core::runtime::IOArena;
using core::runtime::KernelContext;
using core::runtime::Map;
using core::runtime::OpsetId;
using core::runtime::ParallelRegionCollector;
using core::runtime::ParallelRegionReport;
using core::runtime::ParallelRegionReportEvent;
using core::runtime::PersistentValueState;
using core::runtime::RawBufferAllocator;
using core::runtime::ResolvedCpuExecutionPolicy;
using core::runtime::ResolvedSpinPolicy;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeParameters;
using core::runtime::RuntimeSession;
using core::runtime::RuntimeSessionOptions;
using core::runtime::RuntimeValue;
using core::runtime::RuntimeValueMap;
using core::runtime::Sequence;
using core::runtime::Shape;
using core::runtime::SimpleRawBufferAllocator;
using core::runtime::Tensor;
using core::runtime::Tensors;

void AddOnnxPyKernels(nb::module_ &m);
void AddOnnxPyRuntime(nb::module_ &m);
void AddOnnxPyCompressedTensors(nb::module_ &m);
void AddOnnxPyGguf(nb::module_ &m);
void AddOnnxPyTuning(nb::module_ &m);

namespace {

constexpr const char *kRetentionPolicyDoc = "Active retention policy: ``unbounded``, ``fixed``, "
                                            "``shrink_after_run``, ``run_peak`` or ``frozen``.";
constexpr const char *kSetRetentionPolicyDoc =
    "Selects how much freed memory the arena keeps. ``unbounded`` keeps every freed buffer, "
    "like onnxruntime. ``fixed`` keeps at most ``retention_cap`` bytes. ``shrink_after_run`` "
    "releases every free buffer when a run ends. ``frozen`` keeps every buffer and raises "
    "instead of allocating or resizing. ``run_peak`` keeps as much as the previous "
    "run held beyond what was live when it started.";

/// Adds the retention-policy accessors shared by every arena binding.
template <typename Arena, typename Class> Class &BindArenaRetention(Class &cls) {
  return cls
      .def_prop_ro(
          "retention_policy",
          [](const Arena &arena) {
            return std::string(core::runtime::ArenaRetentionName(arena.retention_policy()));
          },
          kRetentionPolicyDoc)
      .def(
          "set_retention_policy",
          [](Arena &arena, const std::string &policy, size_t retention_cap) {
            arena.SetRetentionPolicy(core::runtime::ParseArenaRetention(policy), retention_cap);
          },
          nb::arg("policy"), nb::arg("retention_cap") = 0, kSetRetentionPolicyDoc);
}

struct KeepBorrowedModelAlive {
  static void precall(PyObject **, size_t, nb::detail::cleanup_list *) {}

  template <size_t N>
  static void postcall(PyObject **args, std::integral_constant<size_t, N> nargs,
                       PyObject *&result) {
    // Both model constructors have rewriting as their last argument.
    if (args[N - 1] == Py_None)
      nb::detail::process_postcall(args, nargs, result,
                                   static_cast<nb::keep_alive<1, 2> *>(nullptr));
  }
};

core::runtime::ContextualCustomKernelFn PythonCustomKernel(nb::callable fn,
                                                           bool with_opset = false) {
  onnxpy_callbacks::PythonCallback callable(std::move(fn));
  return [callable, with_opset](const NodeProto &node, RuntimeContext &context,
                                const KernelContext &kernel_context) {
    nb::gil_scoped_acquire gil;
    EXT_ENFORCE(callable.valid(), "The Python custom kernel was released at interpreter exit.");
    nb::object fn = callable.get();
    if (with_opset)
      fn(nb::cast(&node, nb::rv_policy::reference), nb::cast(&context, nb::rv_policy::reference),
         kernel_context.opset.version);
    else
      fn(nb::cast(&node, nb::rv_policy::reference), nb::cast(&context, nb::rv_policy::reference));
  };
}

core::runtime::RuntimeEventKind ParseRuntimeEventKind(const std::string &kind) {
  if (kind == "unknown")
    return core::runtime::RuntimeEventKind::kUnknown;
  if (kind == "initializer")
    return core::runtime::RuntimeEventKind::kInitializer;
  if (kind == "input")
    return core::runtime::RuntimeEventKind::kInput;
  if (kind == "intermediate")
    return core::runtime::RuntimeEventKind::kIntermediate;
  if (kind == "output")
    return core::runtime::RuntimeEventKind::kOutput;
  EXT_THROW_INVALID("RuntimeContext: unknown tensor event kind '", kind,
                    "' (expected one of: unknown, initializer, input, intermediate, output).");
}

int32_t OnnxTypeFromNumpyDtype(OnnxLightNumpyDtype *dtype) {
  const char kind = OnnxLightNumpyDtypeKind(dtype);
  const std::ptrdiff_t item_size = OnnxLightNumpyDtypeSize(dtype);
  if (kind == 'b' && item_size == 1)
    return static_cast<int32_t>(TensorProto::BOOL);
  if (kind == 'i') {
    if (item_size == 1)
      return static_cast<int32_t>(TensorProto::INT8);
    if (item_size == 2)
      return static_cast<int32_t>(TensorProto::INT16);
    if (item_size == 4)
      return static_cast<int32_t>(TensorProto::INT32);
    if (item_size == 8)
      return static_cast<int32_t>(TensorProto::INT64);
  }
  if (kind == 'u') {
    if (item_size == 1)
      return static_cast<int32_t>(TensorProto::UINT8);
    if (item_size == 2)
      return static_cast<int32_t>(TensorProto::UINT16);
    if (item_size == 4)
      return static_cast<int32_t>(TensorProto::UINT32);
    if (item_size == 8)
      return static_cast<int32_t>(TensorProto::UINT64);
  }
  if (kind == 'f') {
    if (item_size == 2)
      return static_cast<int32_t>(TensorProto::FLOAT16);
    if (item_size == 4)
      return static_cast<int32_t>(TensorProto::FLOAT);
    if (item_size == 8)
      return static_cast<int32_t>(TensorProto::DOUBLE);
  }
  if (kind == 'c') {
    if (item_size == 8)
      return static_cast<int32_t>(TensorProto::COMPLEX64);
    if (item_size == 16)
      return static_cast<int32_t>(TensorProto::COMPLEX128);
  }
  if (kind == 'O' || kind == 'S' || kind == 'U')
    return static_cast<int32_t>(TensorProto::STRING);

  const std::string dtype_name =
      nb::cast<std::string>(nb::str(nb::handle(OnnxLightNumpyDtypeObject(dtype))));
  if (dtype_name == "bfloat16")
    return static_cast<int32_t>(TensorProto::BFLOAT16);
  if (dtype_name == "float8_e4m3fn")
    return static_cast<int32_t>(TensorProto::FLOAT8E4M3FN);
  if (dtype_name == "float8_e4m3fnuz")
    return static_cast<int32_t>(TensorProto::FLOAT8E4M3FNUZ);
  if (dtype_name == "float8_e5m2")
    return static_cast<int32_t>(TensorProto::FLOAT8E5M2);
  if (dtype_name == "float8_e5m2fnuz")
    return static_cast<int32_t>(TensorProto::FLOAT8E5M2FNUZ);
  if (dtype_name == "float8_e8m0fnu")
    return static_cast<int32_t>(TensorProto::FLOAT8E8M0);
  if (dtype_name == "int4")
    return static_cast<int32_t>(TensorProto::INT4);
  if (dtype_name == "uint4")
    return static_cast<int32_t>(TensorProto::UINT4);
  if (dtype_name == "float4_e2m1fn")
    return static_cast<int32_t>(TensorProto::FLOAT4E2M1);
  if (dtype_name == "int2")
    return static_cast<int32_t>(TensorProto::INT2);
  if (dtype_name == "uint2")
    return static_cast<int32_t>(TensorProto::UINT2);
  if (dtype_name == "float6_e2m3fn")
    return static_cast<int32_t>(TensorProto::FLOAT6E2M3);
  if (dtype_name == "float6_e3m2fn")
    return static_cast<int32_t>(TensorProto::FLOAT6E3M2);
  return static_cast<int32_t>(TensorProto::UNDEFINED);
}

bool IsSubByteType(int32_t data_type) {
  switch (static_cast<TensorProto::DataType>(data_type)) {
  case TensorProto::INT4:
  case TensorProto::UINT4:
  case TensorProto::FLOAT4E2M1:
  case TensorProto::INT2:
  case TensorProto::UINT2:
  case TensorProto::FLOAT6E2M3:
  case TensorProto::FLOAT6E3M2:
    return true;
  default:
    return false;
  }
}

std::string StringFromNumpyElement(OnnxLightNumpyArray *array, char *pointer) {
  PyObject *item_pointer = OnnxLightNumpyArrayGetItem(array, pointer);
  if (item_pointer == nullptr)
    throw nb::python_error();
  nb::object item = nb::steal<nb::object>(item_pointer);
  if (PyUnicode_Check(item.ptr()))
    return nb::cast<std::string>(item);
  if (PyBytes_Check(item.ptr())) {
    char *data = nullptr;
    Py_ssize_t size = 0;
    if (PyBytes_AsStringAndSize(item.ptr(), &data, &size) != 0)
      throw nb::python_error();
    return std::string(data, static_cast<size_t>(size));
  }
  throw nb::type_error("String tensors require NumPy string, bytes, or object arrays of strings.");
}

Tensor TensorFromNumpy(nb::handle value, std::vector<nb::object> &owners) {
  PyObject *array_pointer = OnnxLightNumpyFromAny(value.ptr());
  if (array_pointer == nullptr)
    throw nb::python_error();
  nb::object array_owner = nb::steal<nb::object>(array_pointer);
  auto *array = OnnxLightNumpyArrayCast(array_pointer);
  const int32_t data_type = OnnxTypeFromNumpyDtype(OnnxLightNumpyArrayDtype(array));
  if (data_type == static_cast<int32_t>(TensorProto::UNDEFINED))
    throw nb::type_error("Unsupported NumPy dtype for an ONNX tensor.");

  const int rank = OnnxLightNumpyArrayRank(array);
  if (rank > static_cast<int>(Shape::kMaxRank)) {
    throw std::invalid_argument("Tensor rank " + std::to_string(rank) +
                                " exceeds the maximum supported rank of " +
                                std::to_string(Shape::kMaxRank) + ".");
  }
  Shape shape;
  for (int dimension = 0; dimension < rank; ++dimension)
    shape.push_back(static_cast<int64_t>(OnnxLightNumpyArrayDimension(array, dimension)));
  const int64_t element_count = static_cast<int64_t>(OnnxLightNumpyArraySize(array));

  if (static_cast<TensorProto::DataType>(data_type) == TensorProto::STRING) {
    std::vector<std::string> values;
    values.reserve(static_cast<size_t>(element_count));
    char *data = static_cast<char *>(OnnxLightNumpyArrayData(array));
    const std::ptrdiff_t stride = OnnxLightNumpyArrayItemSize(array);
    for (int64_t index = 0; index < element_count; ++index)
      values.push_back(StringFromNumpyElement(array, data + index * stride));
    return Tensor::FromStrings(shape, values);
  }

  const auto *data = static_cast<const uint8_t *>(OnnxLightNumpyArrayData(array));
  if (IsSubByteType(data_type)) {
    core::runtime::RawByteBuffer packed(core::runtime::PackedByteSize(data_type, element_count),
                                        uint8_t{0});
    const auto tensor_type = static_cast<TensorProto::DataType>(data_type);
    const int bits =
        tensor_type == TensorProto::INT2 || tensor_type == TensorProto::UINT2
            ? 2
            : (tensor_type == TensorProto::FLOAT6E2M3 || tensor_type == TensorProto::FLOAT6E3M2
                   ? 6
                   : 4);
    for (int64_t index = 0; index < element_count; ++index) {
      if (bits == 2)
        core::runtime::Write2BitElement(packed.data(), index, data[index]);
      else if (bits == 6)
        core::runtime::Write6BitElement(packed.data(), index, data[index]);
      else
        core::runtime::Write4BitElement(packed.data(), index, data[index]);
    }
    return Tensor::FromRawBytes(data_type, std::move(shape), std::move(packed));
  }

  const size_t byte_count = static_cast<size_t>(OnnxLightNumpyArrayByteSize(array));
  if (shape.empty()) {
    core::runtime::RawByteBuffer owned(data, data + byte_count);
    return Tensor::FromRawBytes(data_type, std::move(shape), std::move(owned));
  }
  owners.push_back(std::move(array_owner));
  return Tensor::Borrow(data_type, std::move(shape), data, byte_count);
}

Tensor TensorFromPythonInput(const std::string &name, nb::handle value,
                             std::vector<nb::object> &owners, int32_t declared_type) {
  Tensor input;
  if (!nb::isinstance<Tensor>(value)) {
    input = TensorFromNumpy(value, owners);
  } else {
    const Tensor &source = nb::cast<const Tensor &>(value);
    if (static_cast<TensorProto::DataType>(source.data_type) == TensorProto::STRING) {
      input = Tensor::BorrowStrings(source.shape, source.AsStrings());
    } else if (source.shape.empty()) {
      input = source.ToOwned();
    } else {
      input = Tensor::Borrow(source.data_type, source.shape, source.bytes(), source.size_bytes());
    }
    owners.emplace_back(nb::borrow<nb::object>(value));
  }
  if (declared_type == TensorProto::TIMESTAMP || declared_type == TensorProto::DURATION) {
    EXT_ENFORCE_INVALID(input.data_type == TensorProto::INT64 || input.data_type == declared_type,
                        "Temporal input '", name, "' requires INT64 nanosecond counts.");
    input.data_type = declared_type;
  }
  return input;
}

std::shared_ptr<void> RetainFeedbackOwner(nb::handle value) {
  return std::shared_ptr<nb::object>(new nb::object(nb::borrow<nb::object>(value)),
                                     [](nb::object *owner) {
                                       if (!nb::is_alive()) {
                                         owner->release();
                                         delete owner;
                                         return;
                                       }
                                       nb::gil_scoped_acquire gil;
                                       delete owner;
                                     });
}

int32_t FeedbackDtype(nb::dlpack::dtype dtype) {
  using Code = nb::dlpack::dtype_code;
  EXT_ENFORCE_INVALID(dtype.lanes == 1, "Feedback arrays require scalar element types.");
  switch (static_cast<Code>(dtype.code)) {
  case Code::Int:
    switch (dtype.bits) {
    case 8:
      return TensorProto::INT8;
    case 16:
      return TensorProto::INT16;
    case 32:
      return TensorProto::INT32;
    case 64:
      return TensorProto::INT64;
    }
    break;
  case Code::UInt:
    switch (dtype.bits) {
    case 8:
      return TensorProto::UINT8;
    case 16:
      return TensorProto::UINT16;
    case 32:
      return TensorProto::UINT32;
    case 64:
      return TensorProto::UINT64;
    }
    break;
  case Code::Float:
    switch (dtype.bits) {
    case 16:
      return TensorProto::FLOAT16;
    case 32:
      return TensorProto::FLOAT;
    case 64:
      return TensorProto::DOUBLE;
    }
    break;
  case Code::Bfloat:
    if (dtype.bits == 16)
      return TensorProto::BFLOAT16;
    break;
  case Code::Complex:
    if (dtype.bits == 64)
      return TensorProto::COMPLEX64;
    if (dtype.bits == 128)
      return TensorProto::COMPLEX128;
    break;
  case Code::Bool:
    if (dtype.bits == 8)
      return TensorProto::BOOL;
    break;
  case Code::Float8_E4M3FN:
    if (dtype.bits == 8)
      return TensorProto::FLOAT8E4M3FN;
    break;
  case Code::Float8_E4M3FNUZ:
    if (dtype.bits == 8)
      return TensorProto::FLOAT8E4M3FNUZ;
    break;
  case Code::Float8_E5M2:
    if (dtype.bits == 8)
      return TensorProto::FLOAT8E5M2;
    break;
  case Code::Float8_E5M2FNUZ:
    if (dtype.bits == 8)
      return TensorProto::FLOAT8E5M2FNUZ;
    break;
  case Code::Float8_E8M0FNU:
    if (dtype.bits == 8)
      return TensorProto::FLOAT8E8M0;
    break;
  default:
    break;
  }
  EXT_THROW_INVALID(
      "Feedback arrays have an unsupported DLPack dtype; no conversion is performed.");
}

Tensor FeedbackTensorFromArray(nb::handle value) {
  if (nb::isinstance(value, nb::module_::import_("numpy").attr("ndarray"))) {
    if (!nb::cast<bool>(value.attr("dtype").attr("isnative")))
      throw nb::value_error("Feedback arrays require native byte order; byte swapping would copy.");
    auto *numpy_array = OnnxLightNumpyArrayCast(value.ptr());
    if (OnnxTypeFromNumpyDtype(OnnxLightNumpyArrayDtype(numpy_array)) == TensorProto::BFLOAT16 &&
        OnnxLightNumpyArrayIsContiguousAligned(numpy_array)) {
      Shape shape;
      const int rank = OnnxLightNumpyArrayRank(numpy_array);
      EXT_ENFORCE_INVALID(rank <= static_cast<int>(Shape::kMaxRank),
                          "Feedback array rank is too large.");
      for (int i = 0; i < rank; ++i)
        shape.push_back(static_cast<int64_t>(OnnxLightNumpyArrayDimension(numpy_array, i)));
      const size_t bytes = static_cast<size_t>(OnnxLightNumpyArrayByteSize(numpy_array));
      const auto *data = static_cast<const uint8_t *>(OnnxLightNumpyArrayData(numpy_array));
      EXT_ENFORCE_INVALID(bytes == 0 ||
                              (data != nullptr && reinterpret_cast<uintptr_t>(data) % 2 == 0),
                          "Feedback array storage is null or unaligned.");
      return Tensor::Borrow(TensorProto::BFLOAT16, std::move(shape), data, bytes,
                            RetainFeedbackOwner(value));
    }
  }
  nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu> array;
  if (!nb::try_cast(value, array, false))
    throw nb::type_error("Feedback inputs require a contiguous CPU array with a supported "
                         "buffer or DLPack representation; implicit copying is disabled.");
  EXT_ENFORCE_INVALID(array.ndim() <= Shape::kMaxRank, "Feedback array rank is too large.");
  Shape shape;
  for (size_t i = 0; i < array.ndim(); ++i) {
    EXT_ENFORCE_INVALID(array.shape(i) <= static_cast<size_t>(INT64_MAX),
                        "Feedback array dimension overflows.");
    shape.push_back(static_cast<int64_t>(array.shape(i)));
  }
  const int32_t dtype = FeedbackDtype(array.dtype());
  const auto count = shape.product(0, shape.size(), "FeedbackTensorFromArray");
  const size_t bytes =
      core::runtime::PackedByteSize(static_cast<TensorProto::DataType>(dtype), count);
  const size_t alignment =
      array.dtype().code == static_cast<uint8_t>(nb::dlpack::dtype_code::Complex)
          ? array.itemsize() / 2
          : array.itemsize();
  EXT_ENFORCE_INVALID(bytes == 0 || (array.data() != nullptr &&
                                     reinterpret_cast<uintptr_t>(array.data()) % alignment == 0),
                      "Feedback array storage is null or unaligned.");
  nb::object owner = nb::cast(array);
  return Tensor::Borrow(dtype, std::move(shape), static_cast<const uint8_t *>(array.data()), bytes,
                        RetainFeedbackOwner(owner));
}

RuntimeValue FeedbackValueFromPython(
    const std::string &name, nb::handle value, size_t depth = 0, const ModelProto *model = nullptr,
    std::shared_ptr<const core::runtime::QuantizationParameterCatalogue> *parameters = nullptr) {
  EXT_ENFORCE_INVALID(depth <= RuntimeValue::kMaxDepth,
                      "Feedback value exceeds the maximum nesting depth.");
  if (nb::isinstance<nb::dict>(value)) {
    RuntimeValueMap fields;
    for (auto [key, field] : nb::borrow<nb::dict>(value)) {
      std::string field_name = nb::cast<std::string>(key);
      fields.emplace(field_name,
                     FeedbackValueFromPython(field_name, field, depth + 1, model, parameters));
    }
    return RuntimeValue(std::move(fields));
  }
  if (nb::isinstance<nb::list>(value)) {
    std::vector<RuntimeValue> elements;
    for (nb::handle element : nb::borrow<nb::list>(value))
      elements.push_back(FeedbackValueFromPython(name, element, depth + 1, model, parameters));
    return RuntimeValue(std::move(elements));
  }
  if (nb::isinstance<ViewProto>(value)) {
    const auto &view = nb::cast<const ViewProto &>(value);
    for (const ViewProto *level = &view; level != nullptr;
         level = level->has_column_index() ? &level->column_index() : nullptr)
      for (const auto &block : level->blocks())
        EXT_ENFORCE_INVALID(!block.has_initializer(), "Feedback view '", name,
                            "' must hold its block data inline.");
    ViewProto copy;
    copy.CopyFrom(view);
    return RuntimeValue(std::move(copy));
  }
  if (nb::isinstance<EncodedValueProto>(value)) {
    RuntimeValue result = RuntimeValue::FromEncodedView(nb::cast<const EncodedValueProto &>(value),
                                                        RetainFeedbackOwner(value));
    if (model && parameters && result.Encoded().has_parameter_ref()) {
      if (!*parameters)
        *parameters = core::runtime::QuantizationParameterCatalogue::Build(*model);
      StructTypeCatalogue catalogue;
      catalogue.Build(*model);
      (*parameters)->Validate(result.Encoded(), catalogue);
      result.quantization_parameters = *parameters;
    }
    return result;
  }
  if (nb::isinstance<PagedCacheProto>(value)) {
    StructTypeCatalogue catalogue;
    if (model)
      catalogue.Build(*model);
    if (model && parameters && !*parameters)
      *parameters = core::runtime::QuantizationParameterCatalogue::Build(*model);
    return RuntimeValue::FromPagedCache(nb::cast<const PagedCacheProto &>(value), catalogue,
                                        parameters ? *parameters : nullptr);
  }
  if (nb::isinstance<RuntimeValue>(value)) {
    RuntimeValue result = nb::cast<const RuntimeValue &>(value).BorrowView();
    if (model && parameters && result.kind == RuntimeValue::Kind::kEncoded &&
        result.Encoded().has_parameter_ref()) {
      if (!*parameters)
        *parameters = core::runtime::QuantizationParameterCatalogue::Build(*model);
      StructTypeCatalogue catalogue;
      catalogue.Build(*model);
      (*parameters)->Validate(result.Encoded(), catalogue);
      result.quantization_parameters = *parameters;
    }
    return result;
  }
  if (nb::isinstance<Tensor>(value)) {
    const Tensor &source = nb::cast<const Tensor &>(value);
    if (source.data_type == TensorProto::STRING) {
      Tensor tensor = source.ToOwned();
      return RuntimeValue(std::move(tensor));
    }
    auto owner = source.is_initializer_view() ? RetainFeedbackOwner(value)
                 : source.has_allocation()    ? std::shared_ptr<void>{}
                 : source.is_borrowed()       ? source.borrowed_owner()
                                              : RetainFeedbackOwner(value);
    Tensor tensor = Tensor::Borrow(source.data_type, source.shape, source.bytes(),
                                   source.size_bytes(), std::move(owner));
    return RuntimeValue(std::move(tensor));
  }
  return RuntimeValue(FeedbackTensorFromArray(value));
}

RuntimeValueMap FeedbackValuesFromPython(nb::dict values, const ModelProto *model = nullptr) {
  RuntimeValueMap result;
  std::shared_ptr<const core::runtime::QuantizationParameterCatalogue> parameters;
  for (auto [key, value] : values) {
    std::string name = nb::cast<std::string>(key);
    result.emplace(name, FeedbackValueFromPython(name, value, 0, model, &parameters));
  }
  return result;
}

RuntimeValueMap GenerationValuesFromPython(nb::dict values, const ModelProto &prefill,
                                           const ModelProto *embedding,
                                           const ModelProto *decode = nullptr,
                                           const ModelProto *encoder = nullptr) {
  RuntimeValueMap result;
  std::shared_ptr<const core::runtime::QuantizationParameterCatalogue> prefill_parameters;
  std::shared_ptr<const core::runtime::QuantizationParameterCatalogue> embedding_parameters;
  std::shared_ptr<const core::runtime::QuantizationParameterCatalogue> decode_parameters;
  std::shared_ptr<const core::runtime::QuantizationParameterCatalogue> encoder_parameters;
  const auto has_input = [](const ModelProto &model, const std::string &name) {
    return std::any_of(model.graph().input().begin(), model.graph().input().end(),
                       [&](const ValueInfoProto &input) { return input.name() == name; });
  };
  for (auto [key, value] : values) {
    std::string name = nb::cast<std::string>(key);
    const ModelProto *model = &prefill;
    auto *parameters = &prefill_parameters;
    if (!has_input(prefill, name)) {
      if (embedding && has_input(*embedding, name)) {
        model = embedding;
        parameters = &embedding_parameters;
      } else if (decode && has_input(*decode, name)) {
        model = decode;
        parameters = &decode_parameters;
      } else if (encoder && has_input(*encoder, name)) {
        model = encoder;
        parameters = &encoder_parameters;
      }
    }
    result.emplace(name, FeedbackValueFromPython(name, value, 0, model, parameters));
  }
  return result;
}

RuntimeValueMap GenerationValuesFromPython(nb::dict values, const PipelineProto &pipeline) {
  return GenerationValuesFromPython(values, pipeline.prefill(),
                                    pipeline.has_embedding() ? &pipeline.embedding() : nullptr,
                                    pipeline.has_decode() ? &pipeline.decode() : nullptr,
                                    pipeline.has_encoder() ? &pipeline.encoder() : nullptr);
}

nb::object FeedbackValueToPython(RuntimeValue value, const StructTypeCatalogue &catalogue = {},
                                 nb::handle model = {}) {
  if (value.HasPagedCacheStructure())
    return nb::cast(value.ToPagedCache("", catalogue));
  if (value.kind == RuntimeValue::Kind::kSequence) {
    nb::list elements;
    for (const auto &element : value.elements)
      elements.append(FeedbackValueToPython(element.BorrowView(), catalogue, model));
    return elements;
  }
  if (value.kind == RuntimeValue::Kind::kTensor) {
    if (value.tensor.is_initializer_view()) {
      if (model.is_valid())
        value.tensor =
            Tensor::Borrow(value.tensor.data_type, value.tensor.shape, value.tensor.bytes(),
                           value.tensor.size_bytes(), RetainFeedbackOwner(model));
      else
        value.tensor = value.tensor.ToOwned();
    }
    return nb::cast(std::move(value.tensor));
  }
  if (value.kind == RuntimeValue::Kind::kView) {
    ViewProto copy;
    copy.CopyFrom(value.View());
    return nb::cast(std::move(copy));
  }
  if (value.kind == RuntimeValue::Kind::kChart) {
    ChartProto copy;
    copy.CopyFrom(value.Chart());
    return nb::cast(std::move(copy));
  }
  if (value.kind == RuntimeValue::Kind::kEncoded) {
    if (value.encoded.use_count() == 0) {
      if (model.is_valid())
        value.encoded = std::shared_ptr<const EncodedValueProto>(RetainFeedbackOwner(model),
                                                                 value.encoded.get());
      else
        value = value.DeepCopy();
    }
    if (value.quantization_parameters && value.Encoded().has_parameter_ref())
      return nb::cast(std::move(value));
    return nb::cast(std::move(value.encoded));
  }
  nb::dict fields;
  for (auto &[name, field] : value.fields)
    fields[nb::str(name.c_str())] = FeedbackValueToPython(std::move(field), catalogue, model);
  return fields;
}

nb::dict FeedbackValuesToPython(RuntimeValueMap values, const StructTypeCatalogue &catalogue = {},
                                nb::handle model = {}) {
  nb::dict result;
  for (auto &[name, value] : values)
    result[nb::str(name.c_str())] = FeedbackValueToPython(std::move(value), catalogue, model);
  return result;
}

template <typename Function>
auto WithQuantizedValue(nb::handle value, const ModelProto *model, Function function) {
  StructTypeCatalogue catalogue;
  if (model)
    catalogue.Build(*model);
  if (nb::isinstance<RuntimeValue>(value)) {
    const auto &runtime_value = nb::cast<const RuntimeValue &>(value);
    if (!runtime_value.Encoded().has_parameter_ref())
      return function(runtime_value.Encoded(), catalogue);
    return function(core::runtime::MaterializeQuantizedValue(runtime_value, catalogue),
                    StructTypeCatalogue{});
  }
  const auto &encoded = nb::cast<const EncodedValueProto &>(value);
  if (!encoded.has_parameter_ref())
    return function(encoded, catalogue);
  auto parameters = model ? core::runtime::QuantizationParameterCatalogue::Build(*model) : nullptr;
  return function(core::runtime::MaterializeQuantizedValue(encoded, parameters.get(), catalogue),
                  StructTypeCatalogue{});
}

void PutMapFromDict(RuntimeContext &rt, uint32_t slot, nb::dict dictionary) {
  int64_t size = static_cast<int64_t>(dictionary.size());
  if (size == 0) {
    rt.PutMap(slot, Map(Tensor{}, Tensor{}));
    return;
  }
  auto iterator = dictionary.begin();
  nb::handle first_key = (*iterator).first;
  nb::handle first_value = (*iterator).second;
  bool string_keys = nb::isinstance<nb::str>(first_key);
  bool integer_keys = nb::isinstance<nb::int_>(first_key) &&
                      !nb::isinstance<nb::bool_>(first_key) &&
                      !nb::isinstance<nb::float_>(first_key);
  bool string_values = nb::isinstance<nb::str>(first_value);
  bool float_values = nb::isinstance<nb::float_>(first_value);
  bool integer_values = nb::isinstance<nb::int_>(first_value) &&
                        !nb::isinstance<nb::bool_>(first_value) &&
                        !nb::isinstance<nb::float_>(first_value);
  if (!string_keys && !integer_keys) {
    throw std::invalid_argument("put_map: unsupported key type in dict - keys must be int or str.");
  }
  if (!string_values && !float_values && !integer_values) {
    throw std::invalid_argument(
        "put_map: unsupported value type in dict - values must be int, float, or str.");
  }

  std::vector<std::string> string_key_buffer, string_value_buffer;
  std::vector<int64_t> integer_key_buffer, integer_value_buffer;
  std::vector<float> float_value_buffer;
  const auto reserve_size = static_cast<size_t>(size);
  if (string_keys)
    string_key_buffer.reserve(reserve_size);
  else
    integer_key_buffer.reserve(reserve_size);
  if (string_values)
    string_value_buffer.reserve(reserve_size);
  else if (float_values)
    float_value_buffer.reserve(reserve_size);
  else
    integer_value_buffer.reserve(reserve_size);
  for (auto [key, value] : dictionary) {
    if (string_keys)
      string_key_buffer.push_back(nb::cast<std::string>(key));
    else
      integer_key_buffer.push_back(nb::cast<int64_t>(key));
    if (string_values)
      string_value_buffer.push_back(nb::cast<std::string>(value));
    else if (float_values)
      float_value_buffer.push_back(nb::cast<float>(value));
    else
      integer_value_buffer.push_back(nb::cast<int64_t>(value));
  }
  Tensor keys = string_keys ? Tensor::FromStrings({size}, string_key_buffer)
                            : Tensor::FromInt64({size}, integer_key_buffer);
  Tensor values = string_values  ? Tensor::FromStrings({size}, string_value_buffer)
                  : float_values ? Tensor::FromFloat({size}, float_value_buffer)
                                 : Tensor::FromInt64({size}, integer_value_buffer);
  rt.PutMap(slot, Map(std::move(keys), std::move(values)));
}

const char *NumpyDtypeName(int32_t data_type) {
  switch (static_cast<TensorProto::DataType>(data_type)) {
  case TensorProto::BFLOAT16:
    return "bfloat16";
  case TensorProto::FLOAT8E4M3FN:
    return "float8_e4m3fn";
  case TensorProto::FLOAT8E4M3FNUZ:
    return "float8_e4m3fnuz";
  case TensorProto::FLOAT8E5M2:
    return "float8_e5m2";
  case TensorProto::FLOAT8E5M2FNUZ:
    return "float8_e5m2fnuz";
  case TensorProto::FLOAT8E8M0:
    return "float8_e8m0fnu";
  case TensorProto::INT4:
    return "int4";
  case TensorProto::UINT4:
    return "uint4";
  case TensorProto::FLOAT4E2M1:
    return "float4_e2m1fn";
  case TensorProto::INT2:
    return "int2";
  case TensorProto::UINT2:
    return "uint2";
  case TensorProto::FLOAT6E2M3:
    return "float6_e2m3fn";
  case TensorProto::FLOAT6E3M2:
    return "float6_e3m2fn";
  default:
    return nullptr;
  }
}

OnnxLightNumpyDtype *NumpyDtype(int32_t data_type) {
  if (const char *name = NumpyDtypeName(data_type)) {
    OnnxLightNumpyDtype *dtype = OnnxLightNumpyDtypeFromName(name);
    if (dtype == nullptr)
      throw nb::python_error();
    return dtype;
  }

  OnnxLightNumpyType numpy_type;
  switch (static_cast<TensorProto::DataType>(data_type)) {
  case TensorProto::FLOAT:
    numpy_type = OnnxLightNumpyType::kFloat32;
    break;
  case TensorProto::DOUBLE:
    numpy_type = OnnxLightNumpyType::kFloat64;
    break;
  case TensorProto::FLOAT16:
    numpy_type = OnnxLightNumpyType::kFloat16;
    break;
  case TensorProto::INT8:
    numpy_type = OnnxLightNumpyType::kInt8;
    break;
  case TensorProto::INT16:
    numpy_type = OnnxLightNumpyType::kInt16;
    break;
  case TensorProto::INT32:
    numpy_type = OnnxLightNumpyType::kInt32;
    break;
  case TensorProto::INT64:
  case TensorProto::TIMESTAMP:
  case TensorProto::DURATION:
    numpy_type = OnnxLightNumpyType::kInt64;
    break;
  case TensorProto::UINT8:
    numpy_type = OnnxLightNumpyType::kUint8;
    break;
  case TensorProto::UINT16:
    numpy_type = OnnxLightNumpyType::kUint16;
    break;
  case TensorProto::UINT32:
    numpy_type = OnnxLightNumpyType::kUint32;
    break;
  case TensorProto::UINT64:
    numpy_type = OnnxLightNumpyType::kUint64;
    break;
  case TensorProto::BOOL:
    numpy_type = OnnxLightNumpyType::kBool;
    break;
  case TensorProto::COMPLEX64:
    numpy_type = OnnxLightNumpyType::kComplex64;
    break;
  case TensorProto::COMPLEX128:
    numpy_type = OnnxLightNumpyType::kComplex128;
    break;
  default:
    throw std::invalid_argument("Unsupported ONNX tensor data type " + std::to_string(data_type) +
                                " for NumPy conversion.");
  }
  OnnxLightNumpyDtype *dtype = OnnxLightNumpyDtypeFromType(numpy_type);
  if (dtype == nullptr)
    throw nb::python_error();
  return dtype;
}

nb::object NewNumpyArray(OnnxLightNumpyDtype *dtype, const Shape &shape, void *data,
                         nb::object owner = nb::object()) {
  std::vector<int64_t> dimensions(shape.begin(), shape.end());
  PyObject *owner_pointer = owner.is_valid() ? owner.release().ptr() : nullptr;
  PyObject *array_pointer = OnnxLightNumpyNewArray(dtype, dimensions, data, owner_pointer);
  if (array_pointer == nullptr)
    throw nb::python_error();
  return nb::steal<nb::object>(array_pointer);
}

struct AllocatedNumpyOwner {
  nb::object runtime;
  core::runtime::AllocationHandle allocation;
};

nb::object TensorToNumpy(Tensor &tensor, RuntimeContext &rt, nb::handle source = {}) {
  if (static_cast<TensorProto::DataType>(tensor.data_type) == TensorProto::STRING) {
    OnnxLightNumpyDtype *object_dtype = OnnxLightNumpyDtypeFromType(OnnxLightNumpyType::kObject);
    if (object_dtype == nullptr)
      throw nb::python_error();
    nb::object array = NewNumpyArray(object_dtype, tensor.shape, nullptr);
    auto *numpy_array = OnnxLightNumpyArrayCast(array.ptr());
    const std::vector<std::string> values = tensor.AsStrings();
    for (size_t index = 0; index < values.size(); ++index) {
      PyObject *value = PyUnicode_DecodeUTF8(
          values[index].data(), static_cast<Py_ssize_t>(values[index].size()), "surrogateescape");
      if (value == nullptr)
        throw nb::python_error();
      if (OnnxLightNumpyArraySetItem(numpy_array,
                                     static_cast<char *>(OnnxLightNumpyArrayData(numpy_array)) +
                                         static_cast<std::ptrdiff_t>(index) *
                                             OnnxLightNumpyArrayItemSize(numpy_array),
                                     value) != 0) {
        Py_DECREF(value);
        throw nb::python_error();
      }
      Py_DECREF(value);
    }
    return array;
  }

  if (IsSubByteType(tensor.data_type)) {
    nb::object array = NewNumpyArray(NumpyDtype(tensor.data_type), tensor.shape, nullptr);
    auto *data =
        static_cast<uint8_t *>(OnnxLightNumpyArrayData(OnnxLightNumpyArrayCast(array.ptr())));
    const uint8_t *packed = tensor.bytes();
    const int64_t element_count = tensor.element_count();
    const auto tensor_type = static_cast<TensorProto::DataType>(tensor.data_type);
    for (int64_t index = 0; index < element_count; ++index) {
      if (tensor_type == TensorProto::INT2 || tensor_type == TensorProto::UINT2)
        data[index] = core::runtime::Read2BitElement(packed, index);
      else if (tensor_type == TensorProto::FLOAT6E2M3 || tensor_type == TensorProto::FLOAT6E3M2)
        data[index] = core::runtime::Read6BitElement(packed, index);
      else
        data[index] = core::runtime::Read4BitElement(packed, index);
    }
    return array;
  }

  nb::object owner;
  uint8_t *data = const_cast<uint8_t *>(tensor.bytes());
  if (tensor.has_allocation()) {
    core::runtime::AllocationHandle handle = tensor.ReleaseAllocation();
    if (auto *io_arena = dynamic_cast<core::runtime::IOArena *>(handle.owner());
        io_arena != nullptr) {
      handle = io_arena->ExportHandle(std::move(handle));
      auto *array_owner = new core::runtime::AllocationHandle(std::move(handle));
      owner = nb::capsule(array_owner, [](void *pointer) noexcept {
        delete static_cast<core::runtime::AllocationHandle *>(pointer);
      });
    } else {
      auto *array_owner =
          new AllocatedNumpyOwner{nb::cast(&rt, nb::rv_policy::reference), std::move(handle)};
      owner = nb::capsule(array_owner, [](void *pointer) noexcept {
        delete static_cast<AllocatedNumpyOwner *>(pointer);
      });
    }
  } else if (tensor.is_initializer_view() && source.is_valid()) {
    owner = nb::borrow<nb::object>(source);
  } else if (tensor.borrowed_owner().use_count() != 0) {
    auto *storage = new std::shared_ptr<void>(tensor.borrowed_owner());
    owner = nb::capsule(storage, [](void *pointer) noexcept {
      delete static_cast<std::shared_ptr<void> *>(pointer);
    });
  } else if (data == tensor.data.data()) {
    auto *owned = new core::runtime::RawByteBuffer(tensor.data.release());
    data = owned->data();
    owner = nb::capsule(owned, [](void *pointer) noexcept {
      delete static_cast<core::runtime::RawByteBuffer *>(pointer);
    });
  } else if (tensor.is_borrowed()) {
    // An ownerless view (a view operator output shares the buffer of an
    // intermediate) does not outlive the next run: the array gets a copy.
    nb::object array = NewNumpyArray(NumpyDtype(tensor.data_type), tensor.shape, nullptr);
    if (tensor.size_bytes() != 0)
      std::memcpy(OnnxLightNumpyArrayData(OnnxLightNumpyArrayCast(array.ptr())), data,
                  tensor.size_bytes());
    return array;
  } else {
    owner = nb::cast(&rt, nb::rv_policy::reference);
  }

  return NewNumpyArray(NumpyDtype(tensor.data_type), tensor.shape, data, std::move(owner));
}

std::vector<core::schema::LightOpSchema> LookupRuntimeModelSchemas(const std::string &op_type) {
  return onnx_op::GetAllOnnxOpSchemasWithHistory(op_type, false);
}

nb::tuple PrepareRuntimeModel(nb::object proto, nb::handle rewriting, nb::handle optimize) {
  using core::builder::ModelOptimizationOptions;
  const bool default_optimization = optimize.is(nb::bool_(true));
  if (!optimize.is_none() && !default_optimization &&
      !nb::isinstance<ModelOptimizationOptions>(optimize))
    throw nb::type_error("optimize must be None, True, or ModelOptimizationOptions.");
  if (!rewriting.is_none() && !nb::isinstance<nb::str>(rewriting))
    throw nb::type_error("rewriting must be a string or None.");
  if (!nb::isinstance<ModelProto>(proto)) {
    if (!rewriting.is_none())
      throw nb::type_error("Rewriting selection requires a ModelProto.");
    if (!optimize.is_none())
      throw nb::type_error("Optimization requires a ModelProto.");
    return nb::make_tuple(std::move(proto), nb::tuple());
  }

  const ModelOptimizationOptions defaults;
  const ModelOptimizationOptions *options = nullptr;
  if (!optimize.is_none()) {
    options =
        default_optimization ? &defaults : &nb::cast<const ModelOptimizationOptions &>(optimize);
    onnx_patterns::RegisterPatterns();
  }
  auto prepared = RuntimeSession::PrepareModel(nb::cast<const ModelProto &>(proto),
                                               nb::cast<std::optional<std::string>>(rewriting),
                                               options, LookupRuntimeModelSchemas);
  if (prepared.model)
    proto = nb::cast(std::move(*prepared.model));
  return nb::make_tuple(std::move(proto), nb::tuple(nb::cast(prepared.rewriting_names)));
}

class ReferenceEvaluatorRunner {
public:
  ReferenceEvaluatorRunner(ModelProto &model, std::vector<std::string> input_names,
                           std::unordered_set<std::string> map_inputs,
                           std::unordered_set<std::string> sequence_inputs,
                           std::vector<std::string> output_names, RuntimeSessionOptions options)
      : ReferenceEvaluatorRunner(model.graph(), std::move(input_names), std::move(map_inputs),
                                 std::move(sequence_inputs), std::move(output_names),
                                 std::move(options)) {
    model_ = &model;
  }

  ReferenceEvaluatorRunner(const GraphProto &graph, std::vector<std::string> input_names,
                           std::unordered_set<std::string> map_inputs,
                           std::unordered_set<std::string> sequence_inputs,
                           std::vector<std::string> output_names, RuntimeSessionOptions options)
      : graph_(&graph), input_names_(std::move(input_names)), map_inputs_(std::move(map_inputs)),
        sequence_inputs_(std::move(sequence_inputs)), output_names_(std::move(output_names)),
        output_names_set_(output_names_.begin(), output_names_.end()),
        options_(std::move(options)) {}

  ReferenceEvaluatorRunner(const FunctionProto &function, std::vector<std::string> input_names,
                           std::unordered_set<std::string> map_inputs,
                           std::unordered_set<std::string> sequence_inputs,
                           std::vector<std::string> output_names, RuntimeSessionOptions options)
      : function_(&function), input_names_(std::move(input_names)),
        map_inputs_(std::move(map_inputs)), sequence_inputs_(std::move(sequence_inputs)),
        output_names_(std::move(output_names)),
        output_names_set_(output_names_.begin(), output_names_.end()),
        options_(std::move(options)) {}

  void Reset() {
    if (session_ != nullptr && session_->consumed_initializer_bytes() != 0)
      throw std::invalid_argument("Cannot reset a session after consuming initializer payloads.");
    session_.reset();
    plan_.reset();
  }

  std::vector<std::string> UsedKernels() const {
    return session_ == nullptr ? std::vector<std::string>() : session_->used_kernels();
  }

  const CpuExecutionPolicy &CpuExecutionPolicyRequest() {
    EnsureSession();
    return session_->cpu_execution_policy();
  }

  const ResolvedCpuExecutionPolicy &CpuExecutionResolution() {
    EnsureSession();
    return session_->cpu_executor()->policy();
  }

  const CpuExecutorKey &CpuExecutionIdentity() {
    EnsureSession();
    return session_->cpu_executor()->key();
  }

  CpuExecutorCounters CpuExecutionCounters() {
    EnsureSession();
    return session_->cpu_executor()->counters();
  }

  uint64_t CpuExecutorInstanceId() {
    EnsureSession();
    return session_->cpu_executor()->instance_id();
  }

  const std::shared_ptr<CpuExecutor> &CpuExecutorLease() {
    EnsureSession();
    return session_->cpu_executor();
  }

  nb::list Run(RuntimeContext &rt, nb::object requested_outputs, nb::dict feeds,
               bool release_intermediates) {
    std::vector<std::string> outputs = requested_outputs.is_none()
                                           ? output_names_
                                           : nb::cast<std::vector<std::string>>(requested_outputs);
    for (const std::string &name : input_names_) {
      if (!feeds.contains(name.c_str())) {
        throw std::invalid_argument("Missing input '" + name + "' for ReferenceEvaluator.run.");
      }
    }

    bool outputs_are_declared =
        std::all_of(outputs.begin(), outputs.end(),
                    [this](const std::string &name) { return output_names_set_.contains(name); });
    // Initializer views seeded by this session's previous run stay in place.
    rt.ResetInvocation();
    rt.ClearEvents();
    input_owners_.clear();
    rt.set_release_intermediates(release_intermediates && outputs_are_declared);

    EnsureSession();
    // Symbolic dimensions bound by the view inputs, shared by every input.
    std::unordered_map<std::string, int64_t> view_dimensions;
    bool has_view_feeds = false;
    std::vector<std::pair<std::string, std::vector<int64_t>>> tensor_feeds;
    for (auto [key, value] : feeds) {
      std::string name = nb::cast<std::string>(key);
      auto slot = session_->FindInvocationSlot(rt, name);
      if (slot == RuntimeContext::kMissingSlot)
        slot = core::runtime::BindValueSlot(rt, name);
      if (map_inputs_.contains(name)) {
        nb::object map_value = nb::borrow<nb::object>(value);
        if (!nb::isinstance<nb::dict>(map_value) && nb::hasattr(map_value, "dtype") &&
            nb::cast<size_t>(map_value.attr("size")) == 1) {
          map_value = map_value.attr("item")();
        }
        if (!nb::isinstance<nb::dict>(map_value))
          throw nb::type_error(("Map input '" + name + "' must be a Python dict.").c_str());
        PutMapFromDict(rt, slot, nb::cast<nb::dict>(map_value));
      } else if (sequence_inputs_.contains(name)) {
        if (!nb::isinstance<nb::list>(value) && !nb::isinstance<nb::tuple>(value))
          throw nb::type_error(("Sequence input '" + name + "' must be a list or tuple.").c_str());
        Tensors tensors;
        for (nb::handle element : nb::borrow<nb::sequence>(value))
          tensors.push_back(
              TensorFromPythonInput(name, element, input_owners_, DeclaredTensorInputType(name)));
        int32_t element_type =
            tensors.empty() ? 0 : static_cast<int32_t>(tensors.front().data_type);
        rt.PutSequence(slot, Sequence(element_type, std::move(tensors)));
      } else if (nb::isinstance<ViewProto>(value)) {
        StructTypeCatalogue catalogue;
        if (model_ != nullptr)
          catalogue.Build(*model_);
        const auto &view = nb::cast<const ViewProto &>(value);
        catalogue.ValidateView(view, model_ != nullptr);
        if (const TypeProto *declared = DeclaredInputType(name); declared != nullptr) {
          if (!declared->has_view_type())
            throw std::invalid_argument("Input '" + name +
                                        "' receives a ViewProto but is not declared as a view.");
          core::shapes::ValidateViewAgainstType(view, declared->view_type(), view_dimensions,
                                                "ReferenceEvaluator");
          has_view_feeds = true;
        }
        rt.PutValue(slot, FeedbackValueFromPython(name, value));
      } else {
        Tensor tensor =
            TensorFromPythonInput(name, value, input_owners_, DeclaredTensorInputType(name));
        tensor_feeds.emplace_back(name,
                                  std::vector<int64_t>(tensor.shape.begin(), tensor.shape.end()));
        rt.Set(slot, std::move(tensor));
      }
    }
    // The tensor axes share their symbols with the views, whatever the order of the feeds.
    if (has_view_feeds)
      for (const auto &[name, shape] : tensor_feeds) {
        const TypeProto *declared = DeclaredInputType(name);
        if (declared == nullptr || !declared->has_tensor_type() ||
            !declared->tensor_type().has_shape() ||
            static_cast<size_t>(declared->tensor_type().shape().dim().size()) != shape.size())
          continue;
        const auto &dims = declared->tensor_type().shape().dim();
        for (size_t axis = 0; axis < shape.size(); ++axis) {
          const auto &dim = dims[axis];
          if (!dim.has_dim_param() || dim.dim_param().empty())
            continue;
          const std::string symbol(dim.dim_param());
          const auto [found, inserted] = view_dimensions.emplace(symbol, shape[axis]);
          if (!inserted && found->second != shape[axis])
            throw std::invalid_argument("ReferenceEvaluator: inconsistent symbolic dimension '" +
                                        symbol + "' (" + std::to_string(found->second) + " and " +
                                        std::to_string(shape[axis]) + ") for input '" + name +
                                        "'.");
        }
      }

    session_->Run(rt);

    nb::list results;
    std::unordered_map<std::string, nb::object> exported_outputs;
    for (const std::string &name : outputs) {
      const auto exported = exported_outputs.find(name);
      if (exported != exported_outputs.end()) {
        results.append(exported->second);
        continue;
      }
      nb::object result;
      const auto slot = session_->FindInvocationSlot(rt, name);
      if (rt.Has(slot)) {
        result = TensorToNumpy(rt.GetTensor(slot), rt, nb::cast(this, nb::rv_policy::reference));
      } else if (auto *stored = rt.Find<Sequence>(slot)) {
        nb::list sequence;
        for (Tensor &tensor : stored->values)
          sequence.append(TensorToNumpy(tensor, rt, nb::cast(this, nb::rv_policy::reference)));
        result = std::move(sequence);
      } else if (const auto *view = rt.Find<RuntimeValue>(slot);
                 view != nullptr && view->kind == RuntimeValue::Kind::kView) {
        ViewProto copy;
        copy.CopyFrom(view->View());
        result = nb::cast(std::move(copy));
      } else if (const auto *chart = rt.Find<RuntimeValue>(slot);
                 chart != nullptr && chart->kind == RuntimeValue::Kind::kChart) {
        ChartProto copy;
        copy.CopyFrom(chart->Chart());
        result = nb::cast(std::move(copy));
      } else {
        throw std::runtime_error("Output '" + name + "' was not produced by the graph.");
      }
      exported_outputs.emplace(name, result);
      results.append(std::move(result));
    }
    return results;
  }

private:
  /// Returns the declared type of a graph input, nullptr if it is unknown.
  const TypeProto *DeclaredInputType(const std::string &name) const {
    if (graph_ == nullptr)
      return nullptr;
    const auto value_info =
        std::find_if(graph_->input().begin(), graph_->input().end(),
                     [&name](const ValueInfoProto &input) { return input.name() == name; });
    if (value_info == graph_->input().end() || !value_info->has_type())
      return nullptr;
    return &value_info->type();
  }

  int32_t DeclaredTensorInputType(const std::string &name) const {
    const TypeProto *type = DeclaredInputType(name);
    if (type == nullptr)
      return TensorProto::UNDEFINED;
    if (type->has_sequence_type() && type->sequence_type().has_elem_type())
      type = &type->sequence_type().elem_type();
    return type->has_tensor_type() ? type->tensor_type().elem_type() : TensorProto::UNDEFINED;
  }

  void EnsureSession() {
    if (session_)
      return;
    if (model_ != nullptr) {
      session_ = std::make_unique<RuntimeSession>(*model_, options_);
    } else if (graph_ != nullptr) {
      plan_ = std::make_unique<ExecutionPlan>(*graph_);
      session_ = std::make_unique<RuntimeSession>(*plan_, options_);
      session_->SetDeclaredShapes(*graph_);
      session_->SetInitializers(*graph_);
    } else {
      session_ = std::make_unique<RuntimeSession>(*function_, options_);
    }
  }

  ModelProto *model_ = nullptr;
  const GraphProto *graph_ = nullptr;
  const FunctionProto *function_ = nullptr;
  std::vector<std::string> input_names_;
  std::unordered_set<std::string> map_inputs_;
  std::unordered_set<std::string> sequence_inputs_;
  std::vector<std::string> output_names_;
  std::unordered_set<std::string> output_names_set_;
  RuntimeSessionOptions options_;
  // Keeps borrowed NumPy buffers alive while the persistent RuntimeContext may
  // still expose its input tensors after Run returns.
  std::vector<nb::object> input_owners_;
  std::unique_ptr<ExecutionPlan> plan_;
  std::unique_ptr<RuntimeSession> session_;
};

} // namespace

NB_MODULE(_onnxpykernels, m) {
  if (OnnxLightImportNumpy() < 0)
    throw nb::python_error();

  m.doc() = "onnx_light kernels bindings: deterministic pseudo-random helpers "
            "backing _onnxpybackend_test, plus the RunNode dispatcher "
            "(and the RuntimeSession every node list, including a whole model, is run "
            "through) and its supporting RuntimeContext/KernelContext types.";

  AddOnnxPyKernels(m);
  AddOnnxPyRuntime(m);

  // Register all built-in onnx_kernels operator factories with the
  // core::runtime dispatch table so that RunNode/RuntimeSession work as
  // soon as the module is imported.
  onnx_kernels::RegisterKernelFunctions();
  core::runtime::KernelTuningCacheOptions tuning_cache_options;
  tuning_cache_options.execution = core::runtime::CpuExecutionDescriptor{
      core::platform::GetCpuDescriptor(),
      static_cast<uint32_t>(core::runtime::RuntimeParameters().EffectiveNumThreads())};
  const core::runtime::KernelTuningCacheLoadReport tuning_cache =
      core::runtime::LoadKernelTuningCache({}, tuning_cache_options);
  if (tuning_cache.status == core::runtime::KernelTuningCacheLoadStatus::kUnreadable ||
      tuning_cache.status == core::runtime::KernelTuningCacheLoadStatus::kMalformed) {
    std::string message = "Unable to load the default onnx-light kernel tuning cache.";
    if (!tuning_cache.diagnostics.empty()) {
      message += " " + tuning_cache.diagnostics.front();
    }
    nb::module_::import_("warnings")
        .attr("warn")(message, nb::module_::import_("builtins").attr("RuntimeWarning"));
  }
}

void AddOnnxPyKernels(nb::module_ &m) {
  // -----------------------------------------------------------------------
  // Submodule `backend`
  // Deterministic pseudo-random helpers backing ``onnx_light.backend``.
  // -----------------------------------------------------------------------
  auto backend_mod = m.def_submodule("backend");
  backend_mod.doc() =
      "Deterministic pseudo-random helpers (SplitMix64) used by onnx_light.backend.";

  backend_mod.def(
      "next_uint64", [](uint64_t state) { return core::runtime::NextUint64(state); },
      nb::arg("state"), "Returns ``(next_state, value)`` for the SplitMix64 generator.");

  backend_mod.def(
      "rand",
      [](const std::vector<int64_t> &shape, std::optional<uint64_t> seed) {
        return core::runtime::Rand(shape, seed);
      },
      nb::arg("shape"), nb::arg("seed") = nb::none(),
      "Returns ``prod(shape)`` deterministic uniform values in ``[0, 1)`` as a flat list.");

  backend_mod.def(
      "randint",
      [](int64_t low, int64_t high, const std::vector<int64_t> &shape,
         std::optional<uint64_t> seed) { return core::runtime::RandInt(low, high, shape, seed); },
      nb::arg("low"), nb::arg("high"), nb::arg("shape"), nb::arg("seed") = nb::none(),
      "Returns ``prod(shape)`` deterministic integers in ``[low, high)`` as a flat list.");

  backend_mod.def(
      "randn",
      [](const std::vector<int64_t> &shape, std::optional<uint64_t> seed) {
        return core::runtime::Randn(shape, seed);
      },
      nb::arg("shape"), nb::arg("seed") = nb::none(),
      "Returns ``prod(shape)`` approximately normal-distributed values (Irwin-Hall) "
      "as a flat list.");
}

void AddOnnxPyRuntime(nb::module_ &m) {
  // -----------------------------------------------------------------------
  // Submodule `runtime`
  // Exposes the C++ RunNode dispatcher and RuntimeSession (used to run any
  // node list, including a whole model's graph paired with
  // RegisterModelFunctions) together with their supporting RuntimeContext /
  // KernelContext / OpsetId types and the TensorFromProto helper.
  // -----------------------------------------------------------------------
  auto rt_mod = m.def_submodule("runtime");
  rt_mod.attr("Shape") =
      nb::module_::import_("onnx_light.onnx_py._onnxpycore").attr("shape_inference").attr("Shape");
  rt_mod.attr("Tensor") =
      nb::module_::import_("onnx_light.onnx_py._onnxpybackend").attr("backend_test").attr("Tensor");

  nb::class_<core::runtime::TensorStatistics>(rt_mod, "TensorStatistics",
                                              "Describes a numeric or quantized tensor.")
      .def_ro("dtype", &core::runtime::TensorStatistics::dtype)
      .def_ro("shape", &core::runtime::TensorStatistics::shape)
      .def_ro("size_bytes", &core::runtime::TensorStatistics::size_bytes)
      .def_ro("count", &core::runtime::TensorStatistics::count)
      .def_ro("min", &core::runtime::TensorStatistics::min)
      .def_ro("max", &core::runtime::TensorStatistics::max)
      .def_ro("mean", &core::runtime::TensorStatistics::mean)
      .def_ro("distinct_count", &core::runtime::TensorStatistics::distinct_count)
      .def_ro("distribution", &core::runtime::TensorStatistics::distribution)
      .def_ro("bin_edges", &core::runtime::TensorStatistics::bin_edges)
      .def_ro("quantiles", &core::runtime::TensorStatistics::quantiles)
      .def_ro("median", &core::runtime::TensorStatistics::median)
      .def_ro("rectangle_map", &core::runtime::TensorStatistics::rectangle_map)
      .def_ro("rectangle_shape", &core::runtime::TensorStatistics::rectangle_shape);
  rt_mod.def(
      "compute_tensor_statistics",
      [](nb::handle value, int64_t bins, const std::vector<double> &quantiles, bool median,
         const std::vector<int64_t> &rectangle_shape, const ModelProto *model,
         size_t max_output_bytes) {
        core::runtime::ValidateTensorStatisticsOptions(bins, quantiles, median, rectangle_shape,
                                                       max_output_bytes);
        if (nb::isinstance<RuntimeValue>(value)) {
          const auto &runtime_value = nb::cast<const RuntimeValue &>(value);
          if (runtime_value.kind == RuntimeValue::Kind::kTensor)
            return core::runtime::ComputeTensorStatistics(runtime_value, bins, quantiles, median,
                                                          rectangle_shape, max_output_bytes);
          EXT_ENFORCE_INVALID(
              runtime_value.kind == RuntimeValue::Kind::kEncoded,
              "Tensor statistics requires a tensor or encoded tensor RuntimeValue.");
          EXT_ENFORCE_INVALID(runtime_value.encoded,
                              "Encoded RuntimeValue has no encoded payload.");
        }
        if (nb::isinstance<EncodedValueProto>(value) || nb::isinstance<RuntimeValue>(value)) {
          const size_t size_bytes =
              nb::isinstance<RuntimeValue>(value)
                  ? nb::cast<const RuntimeValue &>(value).Encoded().raw_data().size()
                  : nb::cast<const EncodedValueProto &>(value).raw_data().size();
          auto result = WithQuantizedValue(
              value, model,
              [&](const EncodedValueProto &encoded, const StructTypeCatalogue &catalogue) {
                return core::runtime::ComputeTensorStatistics(
                    encoded, bins, quantiles, median, rectangle_shape, catalogue, max_output_bytes);
              });
          result.size_bytes = size_bytes;
          return result;
        }
        if (nb::isinstance<TensorProto>(value))
          return core::runtime::ComputeTensorStatistics(
              core::runtime::TensorFromProto(nb::cast<const TensorProto &>(value)), bins, quantiles,
              median, rectangle_shape, max_output_bytes);
        if (nb::isinstance<Tensor>(value))
          return core::runtime::ComputeTensorStatistics(nb::cast<const Tensor &>(value), bins,
                                                        quantiles, median, rectangle_shape,
                                                        max_output_bytes);
        std::vector<nb::object> owners;
        return core::runtime::ComputeTensorStatistics(TensorFromNumpy(value, owners), bins,
                                                      quantiles, median, rectangle_shape,
                                                      max_output_bytes);
      },
      nb::arg("value"), nb::kw_only(), nb::arg("bins") = 0,
      nb::arg("quantiles") = std::vector<double>{}, nb::arg("median") = false,
      nb::arg("rectangle_shape") = std::vector<int64_t>{}, nb::arg("model").none() = nullptr,
      nb::arg("max_output_bytes") = core::runtime::kTensorStatisticsMaxOutputBytes,
      "Computes tensor statistics in C++; see onnx_light.onnx_core.tensor_statistics.");

  using BlockScaleMethod = core::runtime::BlockQuantizationScaleMethod;
  nb::enum_<BlockScaleMethod>(rt_mod, "BlockQuantizationScaleMethod")
      .value("ABSMAX", BlockScaleMethod::kAbsmax)
      .value("ABSMAX_FULL_RANGE", BlockScaleMethod::kAbsmaxFullRange)
      .value("LEAST_SQUARES", BlockScaleMethod::kLeastSquares)
      .value("ALTERNATING", BlockScaleMethod::kAlternating)
      .value("GRID", BlockScaleMethod::kGrid)
      .value("EXACT", BlockScaleMethod::kExact);
  nb::enum_<core::runtime::QuantizationMethod>(rt_mod, "QuantizationMethod")
      .value("AFFINE", core::runtime::QuantizationMethod::kAffine)
      .value("CODEBOOK", core::runtime::QuantizationMethod::kCodebook)
      .value("CAST", core::runtime::QuantizationMethod::kCast);
  nb::enum_<core::runtime::QuantizationFormat>(rt_mod, "QuantizationFormat")
      .value("INT8", core::runtime::QuantizationFormat::kInt8)
      .value("INT8_PER_CHANNEL", core::runtime::QuantizationFormat::kInt8PerChannel)
      .value("INT4", core::runtime::QuantizationFormat::kInt4)
      .value("GPTQ", core::runtime::QuantizationFormat::kGptq)
      .value("AWQ", core::runtime::QuantizationFormat::kAwq)
      .value("EETQ", core::runtime::QuantizationFormat::kEetq)
      .value("MATMULNBITS", core::runtime::QuantizationFormat::kMatmulnbits)
      .value("HQQ", core::runtime::QuantizationFormat::kHqq)
      .value("EXL2", core::runtime::QuantizationFormat::kExl2)
      .value("EXL3", core::runtime::QuantizationFormat::kExl3)
      .value("NF4", core::runtime::QuantizationFormat::kNf4)
      .value("BINARY", core::runtime::QuantizationFormat::kBinary)
      .value("TERNARY", core::runtime::QuantizationFormat::kTernary)
      .value("BITNET", core::runtime::QuantizationFormat::kBitnet)
      .value("PARETOQ", core::runtime::QuantizationFormat::kParetoq)
      .value("TEQUILA", core::runtime::QuantizationFormat::kTequila)
      .value("STQ1_0", core::runtime::QuantizationFormat::kStq10)
      .value("AQLM", core::runtime::QuantizationFormat::kAqlm)
      .value("QUIP_SHARP", core::runtime::QuantizationFormat::kQuipSharp)
      .value("SPQR", core::runtime::QuantizationFormat::kSpqr)
      .value("SQUEEZELLM", core::runtime::QuantizationFormat::kSqueezellm)
      .value("LOG", core::runtime::QuantizationFormat::kLog)
      .value("FP6_LLM", core::runtime::QuantizationFormat::kFp6Llm)
      .value("FP8_E4M3", core::runtime::QuantizationFormat::kFp8E4m3)
      .value("MXFP4", core::runtime::QuantizationFormat::kMxfp4)
      .value("MXFP6", core::runtime::QuantizationFormat::kMxfp6)
      .value("MXFP8", core::runtime::QuantizationFormat::kMxfp8)
      .value("MXFP6_E2M3", core::runtime::QuantizationFormat::kMxfp6E2m3)
      .value("Q4_0", core::runtime::QuantizationFormat::kQ40)
      .value("Q8_0", core::runtime::QuantizationFormat::kQ80)
      .value("Q4_K", core::runtime::QuantizationFormat::kQ4K)
      .value("Q5_K", core::runtime::QuantizationFormat::kQ5K)
      .value("Q6_K", core::runtime::QuantizationFormat::kQ6K)
      .value("Q2_K", core::runtime::QuantizationFormat::kQ2K)
      .value("Q3_K", core::runtime::QuantizationFormat::kQ3K)
      .value("IQ4_NL", core::runtime::QuantizationFormat::kIq4Nl)
      .value("IQ1_S", core::runtime::QuantizationFormat::kIq1S)
      .value("TQ1_0", core::runtime::QuantizationFormat::kTq10)
      .value("TQ2_0", core::runtime::QuantizationFormat::kTq20)
      .value("NVFP4", core::runtime::QuantizationFormat::kNvfp4)
      .value("QUAROT", core::runtime::QuantizationFormat::kQuarot)
      .value("SMOOTHQUANT", core::runtime::QuantizationFormat::kSmoothquant)
      .value("TILED_FLOAT", core::runtime::QuantizationFormat::kTiledFloat)
      .value("COLUMN_MAJOR", core::runtime::QuantizationFormat::kColumnMajor)
      .value("ORT_MATMULNBITS_INT2", core::runtime::QuantizationFormat::kOrtMatmulnbitsInt2)
      .value("ORT_MATMULNBITS_INT4", core::runtime::QuantizationFormat::kOrtMatmulnbitsInt4)
      .value("ORT_MATMULNBITS_INT8", core::runtime::QuantizationFormat::kOrtMatmulnbitsInt8);
  nb::class_<core::runtime::QuantizationBlockLayout>(rt_mod, "QuantizationBlockLayout")
      .def(nb::init<>())
      .def_rw("count", &core::runtime::QuantizationBlockLayout::count)
      .def_rw("method", &core::runtime::QuantizationBlockLayout::method)
      .def_rw("bits", &core::runtime::QuantizationBlockLayout::bits)
      .def_rw("signed_codes", &core::runtime::QuantizationBlockLayout::signed_codes)
      .def_rw("books", &core::runtime::QuantizationBlockLayout::books)
      .def_rw("entries", &core::runtime::QuantizationBlockLayout::entries)
      .def_rw("vector_size", &core::runtime::QuantizationBlockLayout::vector_size)
      .def_rw("base3", &core::runtime::QuantizationBlockLayout::base3)
      .def_rw("cast_type", &core::runtime::QuantizationBlockLayout::cast_type);
  nb::class_<core::runtime::QuantizationBlockParameters>(rt_mod, "QuantizationBlockParameters")
      .def(nb::init<>())
      .def_rw("scale", &core::runtime::QuantizationBlockParameters::scale)
      .def_rw("zero_point", &core::runtime::QuantizationBlockParameters::zero_point)
      .def_rw("offset", &core::runtime::QuantizationBlockParameters::offset)
      .def_rw("codebook", &core::runtime::QuantizationBlockParameters::codebook);
  nb::class_<core::runtime::QuantizationRun>(rt_mod, "QuantizationRun")
      .def(nb::init<>())
      .def_rw("layout", &core::runtime::QuantizationRun::layout)
      .def_rw("blocks", &core::runtime::QuantizationRun::blocks, nb::rv_policy::copy)
      .def(
          "block",
          [](const core::runtime::QuantizationRun &self, size_t index) {
            EXT_ENFORCE_INVALID(index < self.blocks.size(),
                                "Quantization block index out of range.");
            return self.blocks[index];
          },
          nb::arg("index"), "Returns an owned copy; uses set_block to replace it.")
      .def(
          "set_block",
          [](core::runtime::QuantizationRun &self, size_t index,
             const core::runtime::QuantizationBlockParameters &value) {
            EXT_ENFORCE_INVALID(index < self.blocks.size(),
                                "Quantization block index out of range.");
            self.blocks[index] = value;
          },
          nb::arg("index"), nb::arg("block"), "Replaces a block with an owned copy.");
  nb::class_<core::runtime::QuantizationPlan>(rt_mod, "QuantizationPlan")
      .def(nb::init<>())
      .def_rw("reconstruction_dtype", &core::runtime::QuantizationPlan::reconstruction_dtype)
      .def_rw("format", &core::runtime::QuantizationPlan::format,
              nb::for_setter(nb::arg("value").noconvert()))
      .def_rw("runs", &core::runtime::QuantizationPlan::runs, nb::rv_policy::copy)
      .def_prop_rw(
          "matrix_shape",
          [](core::runtime::QuantizationPlan &plan) -> Shape & { return plan.matrix_shape; },
          [](core::runtime::QuantizationPlan &plan, nb::handle shape) {
            if (nb::isinstance<Shape>(shape))
              plan.matrix_shape = nb::cast<const Shape &>(shape);
            else {
              std::vector<int64_t> dims;
              if (!nb::try_cast(shape, dims))
                throw nb::type_error("matrix_shape requires a Shape or an integer sequence.");
              plan.matrix_shape = dims;
            }
          },
          nb::rv_policy::reference_internal,
          "Mutable Shape describing [K, N]; assignment accepts Shape or an integer sequence.")
      .def_rw("permutation", &core::runtime::QuantizationPlan::permutation)
      .def_rw("transform_size", &core::runtime::QuantizationPlan::transform_size)
      .def_rw("forward", &core::runtime::QuantizationPlan::forward)
      .def_rw("inverse", &core::runtime::QuantizationPlan::inverse)
      .def_rw("outliers", &core::runtime::QuantizationPlan::outliers)
      .def(
          "run",
          [](const core::runtime::QuantizationPlan &self, size_t index) {
            EXT_ENFORCE_INVALID(index < self.runs.size(), "Quantization run index out of range.");
            return self.runs[index];
          },
          nb::arg("index"), "Returns an owned copy; uses set_run to replace it.")
      .def(
          "set_run",
          [](core::runtime::QuantizationPlan &self, size_t index,
             const core::runtime::QuantizationRun &value) {
            EXT_ENFORCE_INVALID(index < self.runs.size(), "Quantization run index out of range.");
            self.runs[index] = value;
          },
          nb::arg("index"), nb::arg("run"), "Replaces a run with an owned copy.");
  rt_mod.def(
      "quantization_formats",
      []() {
        constexpr auto formats = core::runtime::QuantizationFormats();
        return std::vector<core::runtime::QuantizationFormat>(formats.begin(), formats.end());
      },
      "Returns all supported quantization formats, including native GGML storage.");
  rt_mod.def("is_gguf_quantization_format", &core::runtime::IsGgufQuantizationFormat,
             "Returns whether the format uses exact native GGML block storage.");
  rt_mod.def("quantization_format_name", &core::runtime::QuantizationFormatName, nb::arg("format"),
             "Returns the stable wire name of a profile.");
  rt_mod.def("parse_quantization_format", &core::runtime::ParseQuantizationFormat, nb::arg("name"),
             "Parses a stable profile name; rejects unknown names.");
  rt_mod.def("make_quantization_plan", &core::runtime::MakeQuantizationPlan,
             nb::arg("format").noconvert(), nb::arg("count"), nb::arg("block_size") = 128,
             "Creates block defaults; requires supplied learned codebooks and transforms.");
  rt_mod.def("make_quantization_type", &core::runtime::MakeQuantizationType, nb::arg("plan"),
             "Returns a portable plan's StructTypeProto without requiring trained parameters.");
  rt_mod.def("_pack_quantization_codes", [](nb::bytes codes, uint32_t bits) {
    auto result = core::runtime::PackQuantizationCodes(
        {static_cast<const char *>(codes.data()), codes.size()}, bits);
    return nb::bytes(result.data(), result.size());
  });
  rt_mod.def("_unpack_quantization_codes", [](nb::bytes packed, size_t count, uint32_t bits) {
    auto result = core::runtime::UnpackQuantizationCodes(
        {static_cast<const char *>(packed.data()), packed.size()}, count, bits);
    return nb::bytes(result.data(), result.size());
  });
  rt_mod.def("_pack_compressed_tensor_int32", [](nb::bytes codes, size_t rows, size_t columns,
                                                 uint32_t bits, uint32_t axis) {
    auto result = core::runtime::PackCompressedTensorInt32(
        {static_cast<const char *>(codes.data()), codes.size()}, rows, columns, bits, axis);
    return nb::bytes(result.data(), result.size());
  });
  rt_mod.def("_unpack_compressed_tensor_int32", [](nb::bytes packed, size_t rows, size_t columns,
                                                   uint32_t bits, uint32_t axis) {
    auto result = core::runtime::UnpackCompressedTensorInt32(
        {static_cast<const char *>(packed.data()), packed.size()}, rows, columns, bits, axis);
    return nb::bytes(result.data(), result.size());
  });
  rt_mod.def("_validate_compressed_tensor_affine",
             [](nb::bytes codes, float scale, int32_t zero_point) {
               core::runtime::ValidateCompressedTensorAffine(
                   {static_cast<const char *>(codes.data()), codes.size()}, scale, zero_point);
             });
  rt_mod.def("make_matmul_nbits_plan", &core::runtime::MakeMatMulNBitsPlan,
             nb::arg("format").noconvert(), nb::arg("k"), nb::arg("n"), nb::arg("block_size") = 128,
             "Creates an ORT-compatible MatMulNBits input-packing plan for [K,N] weights.");
  nb::class_<core::runtime::MatMulNBitsInputs>(rt_mod, "MatMulNBitsInputs")
      .def(nb::init<uint64_t, uint64_t, uint64_t, uint32_t, TensorProto, TensorProto,
                    std::optional<TensorProto>>(),
           nb::arg("k"), nb::arg("n"), nb::arg("block_size"), nb::arg("bits"), nb::arg("weights"),
           nb::arg("scales"), nb::arg("zero_points").none() = nb::none())
      .def_ro("k", &core::runtime::MatMulNBitsInputs::k)
      .def_ro("n", &core::runtime::MatMulNBitsInputs::n)
      .def_ro("bits", &core::runtime::MatMulNBitsInputs::bits)
      .def_ro("block_size", &core::runtime::MatMulNBitsInputs::block_size)
      .def_ro("weights", &core::runtime::MatMulNBitsInputs::weights)
      .def_ro("scales", &core::runtime::MatMulNBitsInputs::scales)
      .def_ro("zero_points", &core::runtime::MatMulNBitsInputs::zero_points);
  rt_mod.def(
      "export_matmul_nbits_inputs",
      [](nb::handle value, const ModelProto *model) {
        return WithQuantizedValue(value, model, core::runtime::ExportMatMulNBitsInputs);
      },
      nb::arg("value"), nb::arg("model").none() = nullptr,
      "Extracts owned ORT input tensors and attributes without dequantizing.");
  nb::class_<core::runtime::Nvfp4Weights>(rt_mod, "Nvfp4Weights")
      .def(nb::init<>())
      .def_rw("weight_packed", &core::runtime::Nvfp4Weights::weight_packed)
      .def_rw("weight_scale", &core::runtime::Nvfp4Weights::weight_scale)
      .def_rw("weight_global_scale", &core::runtime::Nvfp4Weights::weight_global_scale);
  nb::class_<core::runtime::Mxfp4Weights>(rt_mod, "Mxfp4Weights")
      .def(nb::init<>())
      .def_rw("weight_packed", &core::runtime::Mxfp4Weights::weight_packed)
      .def_rw("weight_scale", &core::runtime::Mxfp4Weights::weight_scale);
  rt_mod.def("quantize_mxfp4_weights", &core::runtime::QuantizeMxfp4Weights, nb::arg("tensor"),
             "Encodes FLOAT matrix weights with E8M0 group scales.");
  rt_mod.def(
      "export_mxfp4_weights",
      [](nb::handle value, const ModelProto *model) {
        return WithQuantizedValue(value, model, core::runtime::ExportMxfp4Weights);
      },
      nb::arg("value"), nb::arg("model").none() = nullptr,
      "Exports owned packed weights and E8M0 scale bytes without numerical conversion.");
  rt_mod.def("import_mxfp4_weights", &core::runtime::ImportMxfp4Weights, nb::arg("weights"),
             "Serializes complete MXFP4 weight parameters without requantization.");
  nb::class_<core::runtime::Mxfp8Weights>(rt_mod, "Mxfp8Weights")
      .def(nb::init<>())
      .def_rw("weight", &core::runtime::Mxfp8Weights::weight)
      .def_rw("weight_scale", &core::runtime::Mxfp8Weights::weight_scale);
  rt_mod.def("quantize_mxfp8_weights", &core::runtime::QuantizeMxfp8Weights, nb::arg("tensor"),
             "Encodes FLOAT matrix weights as E4M3FN bytes with automatic E8M0 group scales.");
  rt_mod.def(
      "export_mxfp8_weights",
      [](nb::handle value, const ModelProto *model) {
        return WithQuantizedValue(value, model, core::runtime::ExportMxfp8Weights);
      },
      nb::arg("value"), nb::arg("model").none() = nullptr,
      "Exports owned E4M3FN weights and E8M0 scale bytes without numerical conversion.");
  rt_mod.def("import_mxfp8_weights", &core::runtime::ImportMxfp8Weights, nb::arg("weights"),
             "Serializes complete MXFP8 weight parameters without requantization.");
  nb::class_<core::runtime::Mxfp6E2m3Weights>(rt_mod, "Mxfp6E2m3Weights")
      .def(nb::init<>())
      .def_rw("weight_packed", &core::runtime::Mxfp6E2m3Weights::weight_packed)
      .def_rw("weight_scale", &core::runtime::Mxfp6E2m3Weights::weight_scale);
  rt_mod.def("quantize_mxfp6_e2m3_weights", &core::runtime::QuantizeMxfp6E2m3Weights,
             nb::arg("tensor"), "Encodes E2M3 weights with automatic group-32 E8M0 scales.");
  rt_mod.def(
      "export_mxfp6_e2m3_weights",
      [](nb::handle value, const ModelProto *model) {
        return WithQuantizedValue(value, model, core::runtime::ExportMxfp6E2m3Weights);
      },
      nb::arg("value"), nb::arg("model").none() = nullptr,
      "Exports owned compressed-tensors packed E2M3 weights and E8M0 scale bytes.");
  rt_mod.def("import_mxfp6_e2m3_weights", &core::runtime::ImportMxfp6E2m3Weights,
             nb::arg("weights"), "Serializes E2M3 weight parameters without requantization.");
  rt_mod.def("quantize_nvfp4_weights", &core::runtime::QuantizeNvfp4Weights, nb::arg("tensor"),
             nb::arg("local_scales"), nb::arg("global_scale"),
             "Encodes FLOAT matrix weights with FP8 local scales and a FLOAT global scale.");
  rt_mod.def(
      "export_nvfp4_weights",
      [](nb::handle value, const ModelProto *model) {
        return WithQuantizedValue(value, model, core::runtime::ExportNvfp4Weights);
      },
      nb::arg("value"), nb::arg("model").none() = nullptr,
      "Exports owned packed weights and both scale levels without numerical conversion.");
  rt_mod.def("import_nvfp4_weights", &core::runtime::ImportNvfp4Weights, nb::arg("weights"),
             "Serializes complete NVFP4 weight parameters without requantization.");
  rt_mod.def("quantize_tensor_proto", &core::runtime::QuantizeTensorProto, nb::arg("tensor"),
             nb::arg("plan"), "Quantizes a loaded TensorProto into an owned EncodedValueProto.");
  rt_mod.def(
      "dequantize_tensor_proto",
      [](nb::handle value, const ModelProto *model) {
        return WithQuantizedValue(value, model, core::runtime::DequantizeTensorProto);
      },
      nb::arg("value"), nb::arg("model").none() = nullptr,
      "Dequantizes an EncodedValueProto, optionally resolving a model's type catalogue.");
  rt_mod.def(
      "quantize_tensor",
      [](const Tensor &tensor, const core::runtime::QuantizationPlan &plan) {
        return FeedbackValueToPython(core::runtime::QuantizeTensor(tensor, plan));
      },
      nb::arg("tensor"), nb::arg("plan"),
      "Quantizes a Tensor; represents the encoded RuntimeValue as EncodedValueProto in Python.");
  rt_mod.def(
      "dequantize_tensor",
      [](nb::handle value, const ModelProto *model) {
        return WithQuantizedValue(
            value, model,
            [](const EncodedValueProto &encoded, const StructTypeCatalogue &catalogue) {
              return core::runtime::DequantizeTensor(encoded, catalogue);
            });
      },
      nb::arg("value"), nb::arg("model").none() = nullptr,
      "Dequantizes an encoded runtime value into a Tensor.");
  nb::class_<RuntimeValue>(rt_mod, "RuntimeValue")
      .def(nb::init<Tensor>())
      .def_prop_ro("encoded",
                   [](const RuntimeValue &value) {
                     EncodedValueProto result;
                     result.ParseFromString(value.Encoded().SerializeAsString());
                     return result;
                   })
      .def_prop_ro(
          "parameter_ref",
          [](const RuntimeValue &value) { return value.Encoded().parameter_ref().value(); })
      .def_prop_ro("raw_data", [](const RuntimeValue &value) {
        const auto &raw = value.Encoded().raw_data();
        return nb::bytes(raw.data(), raw.size());
      });
  rt_mod.attr("SharedQuantizedValue") = rt_mod.attr("RuntimeValue");
  rt_mod.def(
      "materialize_quantized_value",
      [](nb::handle value, const ModelProto *model) {
        return WithQuantizedValue(
            value, model,
            [](const EncodedValueProto &encoded, const StructTypeCatalogue &catalogue) {
              return core::runtime::MaterializeQuantizedValue(encoded, nullptr, catalogue);
            });
      },
      nb::arg("value"), nb::arg("model").none() = nullptr);
  rt_mod.def(
      "make_shared_quantization_type",
      [](const ModelProto &model, const std::string &name) {
        return core::runtime::QuantizationParameterCatalogue::Build(model)->Get(name).local_type;
      },
      nb::arg("model"), nb::arg("name"));
  rt_mod.def(
      "quantize_tensor_shared",
      [](const Tensor &tensor, const ModelProto &model, const std::string &name) {
        auto parameters = core::runtime::QuantizationParameterCatalogue::Build(model);
        return FeedbackValueToPython(core::runtime::QuantizeTensorShared(
            tensor, parameters->Get(name).storage_type, name, parameters));
      },
      nb::arg("tensor"), nb::arg("model"), nb::arg("name"));
  rt_mod.doc() = "C++ kernel dispatcher exposed to Python. RunNode and "
                 "RuntimeSession evaluate one or more nodes through the static "
                 "KernelDispatchTable (with transparent dispatch to model-local "
                 "FunctionProto's) using a name-keyed RuntimeContext for tensor I/O.";
  AddOnnxPyTuning(rt_mod);
  rt_mod.def(
      "registered_kernels",
      []() {
        std::vector<std::string> identifiers;
        identifiers.reserve(core::runtime::KernelDispatchTable().size());
        for (const auto &entry : core::runtime::KernelDispatchTable()) {
          identifiers.push_back(entry.first);
        }
        std::sort(identifiers.begin(), identifiers.end());
        return identifiers;
      },
      "Returns the sorted identifiers of all registered native kernels.");

  // OpsetId — (domain, version) opset identifier consumed by KernelContext.
  nb::class_<OpsetId>(rt_mod, "OpsetId",
                      "(domain, version) opset identifier. The empty string denotes the "
                      "default ai.onnx domain.")
      .def(nb::init<>())
      .def(nb::init<std::string, int64_t>(), nb::arg("domain"), nb::arg("version"))
      .def_rw("domain", &OpsetId::domain)
      .def_rw("version", &OpsetId::version)
      .def("__repr__", [](const OpsetId &o) {
        return "OpsetId(domain='" + o.domain + "', version=" + std::to_string(o.version) + ")";
      });

  rt_mod.def(
      "default_opset", [](int64_t version) { return core::runtime::DefaultOpset(version); },
      nb::arg("version"),
      "Returns an :class:`OpsetId` for the default ai.onnx domain at ``version``.");

  // KernelContext — construction-time context passed to each kernel.
  nb::class_<KernelContext>(rt_mod, "KernelContext",
                            "Construction-time context shared by every kernel invoked through "
                            ":func:`RunNode`. Bundles the target opset.")
      .def(nb::init<>())
      .def(nb::init<OpsetId>(), nb::arg("opset"))
      .def_rw("opset", &KernelContext::opset)
      .def("__repr__", [](const KernelContext &k) {
        return "KernelContext(opset=OpsetId(domain='" + k.opset.domain +
               "', version=" + std::to_string(k.opset.version) + "))";
      });

  // RuntimeEventAction — enum classifying a RuntimeEvent record.
  // Mirrors :cpp:enum:`core::runtime::RuntimeEventAction`.
  nb::enum_<core::runtime::RuntimeEventAction>(rt_mod, "RuntimeEventAction", nb::is_arithmetic(),
                                               "Action kind recorded in a :class:`RuntimeEvent`. "
                                               "``kAdd`` / ``kReplace`` / ``kRemove`` mark tensor "
                                               "map mutations; ``kRunNode`` marks the dispatch of "
                                               "a single kernel; ``kPersistentStorage`` audits "
                                               "persistent-storage allocation, copying or reuse.")
      .value("kAdd", core::runtime::RuntimeEventAction::kAdd,
             "A new tensor was inserted into the runtime tensor map.")
      .value("kReplace", core::runtime::RuntimeEventAction::kReplace,
             "An existing tensor in the runtime map was replaced.")
      .value("kRemove", core::runtime::RuntimeEventAction::kRemove,
             "A tensor was removed from the runtime tensor map.")
      .value("kRunNode", core::runtime::RuntimeEventAction::kRunNode,
             "A kernel was dispatched for a node.")
      .value("kPersistentStorage", core::runtime::RuntimeEventAction::kPersistentStorage,
             "Persistent storage was allocated, copied or reused.");

  // RuntimeEvent — append-only runtime log entry.
  // Mirrors :cpp:class:`core::runtime::RuntimeEvent`; ``values`` / ``string_values``
  // expose the populated prefix of the underlying fixed-size buffer as Python
  // lists of length ``value_count``.
  nb::class_<core::runtime::RuntimeThreadStatistics>(
      rt_mod, "RuntimeThreadStatistics",
      "Parallel regions executed while one node was dispatched. Top-level regions are "
      "launched by the kernel itself; nested regions run inside one of them.")
      .def_ro("regions", &core::runtime::RuntimeThreadStatistics::regions,
              "Number of recorded parallel regions, nested regions included.")
      .def_ro("nested_inline_regions",
              &core::runtime::RuntimeThreadStatistics::nested_inline_regions,
              "Number of nested regions run inline on their calling thread.")
      .def_ro("dropped_regions", &core::runtime::RuntimeThreadStatistics::dropped_regions,
              "Number of regions the collector could not store.")
      .def_ro("total_iterations", &core::runtime::RuntimeThreadStatistics::total_iterations,
              "Iterations scheduled by top-level regions.")
      .def_ro("max_requested_threads",
              &core::runtime::RuntimeThreadStatistics::max_requested_threads,
              "Largest participant count requested by a region.")
      .def_ro("max_admitted_threads", &core::runtime::RuntimeThreadStatistics::max_admitted_threads,
              "Largest participant count admitted by a region.")
      .def_ro("max_observed_threads", &core::runtime::RuntimeThreadStatistics::max_observed_threads,
              "Largest number of distinct threads that executed blocks of a region.")
      .def_ro("wall_time_ns", &core::runtime::RuntimeThreadStatistics::wall_time_ns,
              "Sum of the wall-clock times of top-level regions, in nanoseconds.")
      .def_ro("process_cpu_time_ns", &core::runtime::RuntimeThreadStatistics::process_cpu_time_ns,
              "Sum of the process CPU times of top-level regions, in nanoseconds; zero when "
              "unavailable.")
      .def(
          "as_dict",
          [](const core::runtime::RuntimeThreadStatistics &statistics) {
            nb::dict d;
            d["regions"] = statistics.regions;
            d["nested_inline_regions"] = statistics.nested_inline_regions;
            d["dropped_regions"] = statistics.dropped_regions;
            d["total_iterations"] = statistics.total_iterations;
            d["max_requested_threads"] = statistics.max_requested_threads;
            d["max_admitted_threads"] = statistics.max_admitted_threads;
            d["max_observed_threads"] = statistics.max_observed_threads;
            d["wall_time_ns"] = statistics.wall_time_ns;
            d["process_cpu_time_ns"] = statistics.process_cpu_time_ns;
            return d;
          },
          "Returns the statistics as a plain Python ``dict``.");

  nb::class_<core::runtime::RuntimeEvent>(
      rt_mod, "RuntimeEvent",
      "One entry of the :meth:`RuntimeContext.events` log describing a tensor map "
      "mutation (``add`` / ``replace`` / ``remove``), a node dispatch (``run_node``), "
      "or a persistent-storage audit (``persistent_storage``). For ``add`` and "
      "``replace`` events the first ``value_count`` element values of the tensor "
      "are captured inline (``values`` for numeric dtypes, ``string_values`` for "
      "``STRING``); the underlying buffer is fixed-size (capped at 8 entries). "
      "For tensors with more than 8 elements only the first 8 are kept, "
      "``data_type`` is set to ``-1`` and ``shape`` is empty to signal the "
      "truncated payload. ``remove`` events carry ``data_type = UNDEFINED``, "
      "empty ``shape`` and ``value_count = 0`` (the tensor is already gone). "
      "Persistent-storage events report work in their storage_* fields; "
      "allocator live/peak bytes keep their usual meaning.")
      .def_prop_ro(
          "action", [](const core::runtime::RuntimeEvent &ev) { return ev.action; },
          ":class:`RuntimeEventAction` member describing the event kind: "
          "``kAdd``, ``kReplace``, ``kRemove``, ``kRunNode`` or ``kPersistentStorage``.")
      .def_prop_ro(
          "kind",
          [](const core::runtime::RuntimeEvent &ev) {
            return std::string(core::runtime::RuntimeEventKindName(ev.kind));
          },
          "Tensor role: ``\"unknown\"``, ``\"initializer\"``, ``\"input\"``, "
          "``\"intermediate\"`` or ``\"output\"``.")
      .def_ro("timestamp_ns", &core::runtime::RuntimeEvent::timestamp_ns,
              "Nanoseconds since the Unix epoch (``std::chrono::system_clock``).")
      .def_ro("name", &core::runtime::RuntimeEvent::name, "Tensor name targeted by the mutation.")
      .def_ro("data_type", &core::runtime::RuntimeEvent::data_type,
              "``TensorProto.DataType`` integer of the tensor, or ``-1`` when "
              "the payload was truncated (more than 8 elements).")
      .def_ro("shape", &core::runtime::RuntimeEvent::shape,
              "Tensor shape, or empty list when truncated / for ``remove`` events.")
      .def_ro("value_count", &core::runtime::RuntimeEvent::value_count,
              "Number of populated entries in :attr:`values` / :attr:`string_values` "
              "(``min(element_count, 8)``, ``0`` for ``remove``, ``run_node`` and "
              "``persistent_storage`` events).")
      .def_ro("op_domain", &core::runtime::RuntimeEvent::op_domain,
              "For ``run_node`` events: normalised ONNX op domain of the dispatched "
              "node (default domain reported as ``\"ai.onnx\"``). Empty for other "
              "event actions.")
      .def_ro("op_type", &core::runtime::RuntimeEvent::op_type,
              "For ``run_node`` events: ONNX ``op_type`` of the dispatched node. "
              "Empty for other event actions.")
      .def_ro("inputs", &core::runtime::RuntimeEvent::inputs,
              "For ``run_node`` events: ordered list of input names consumed by the "
              "node (matching ``NodeProto.input``). Empty for other event actions.")
      .def_ro("duration_ns", &core::runtime::RuntimeEvent::duration_ns,
              "For ``run_node`` events: wall-clock duration of the kernel dispatch in "
              "nanoseconds (``std::chrono::steady_clock``). ``0`` for other event "
              "actions.")
      .def_ro("cpu_executor_instance_id", &core::runtime::RuntimeEvent::cpu_executor_instance_id,
              "Process-local identity of the CPU executor that dispatched this node. "
              "Compatible sessions sharing one executor report the same non-zero value. "
              "``0`` for non-``run_node`` events or execution without a session executor.")
      .def_ro("cpu_effective_threads", &core::runtime::RuntimeEvent::cpu_effective_threads,
              "Effective CPU executor participants for this node, including the caller. "
              "``0`` for non-``run_node`` events or execution without a session executor.")
      .def_ro("node_index", &core::runtime::RuntimeEvent::node_index,
              "Index of the node this event is associated with: ``-1`` for graph "
              "inputs, ``-2`` for initializers, and the ``>= 0`` position of the "
              "producing / dispatched node otherwise.")
      .def_ro("device", &core::runtime::RuntimeEvent::device,
              "Device the tensor lives on: ``-1`` for the CPU and ``0``–``8192`` for "
              "a GPU device index. The CPU reference runtime always reports ``-1``.")
      .def_ro("subgraph_node_index", &core::runtime::RuntimeEvent::subgraph_node_index,
              "Index of the control-flow node in the parent graph whose attribute subgraph "
              "produced this event. ``-1`` for top-level-graph events.")
      .def_ro("subgraph_attr_name", &core::runtime::RuntimeEvent::subgraph_attr_name,
              "Attribute name of the subgraph within the owning control-flow node "
              "(``\"body\"``, ``\"then_branch\"``, ``\"else_branch\"``, etc.). "
              "Empty for top-level-graph events.")
      .def_ro("allocated_bytes", &core::runtime::RuntimeEvent::allocated_bytes,
              "Total number of bytes held by every live buffer in the "
              ":class:`RuntimeContext`'s allocator right after the action that "
              "produced this event (the runtime's live memory footprint). ``0`` "
              "when no allocator is attached to the context.")
      .def_ro("peak_bytes", &core::runtime::RuntimeEvent::peak_bytes,
              "Peak value ever reached by :attr:`allocated_bytes` up to the moment "
              "this event was recorded. ``0`` when no allocator is attached.")
      .def_ro("storage_allocations", &core::runtime::RuntimeEvent::storage_allocations,
              "Number of storage allocations reported by this event; zero for other actions.")
      .def_ro("storage_allocated_bytes", &core::runtime::RuntimeEvent::storage_allocated_bytes,
              "Requested storage capacity in bytes, distinct from allocator live bytes.")
      .def_ro("storage_prefix_copied_bytes",
              &core::runtime::RuntimeEvent::storage_prefix_copied_bytes,
              "Bytes copied from an existing persistent prefix.")
      .def_ro("storage_append_copied_bytes",
              &core::runtime::RuntimeEvent::storage_append_copied_bytes,
              "Bytes copied from newly appended values.")
      .def_ro("storage_reuse_count", &core::runtime::RuntimeEvent::storage_reuse_count,
              "Number of storage reservations reused without allocation.")
      .def_ro("node_name", &core::runtime::RuntimeEvent::node_name,
              "For ``run_node`` events: name of the dispatched node, empty when unnamed.")
      .def_ro("outputs", &core::runtime::RuntimeEvent::outputs,
              "For ``run_node`` events: ordered output names of the dispatched node.")
      .def_ro("input_types", &core::runtime::RuntimeEvent::input_types,
              "For ``run_node`` events: ``TensorProto.DataType`` of each input, ``0`` for an "
              "empty optional input, a non-tensor value or a tensor the context does not hold.")
      .def_ro("input_shapes", &core::runtime::RuntimeEvent::input_shapes,
              "For ``run_node`` events: untruncated shape of each input.")
      .def_ro("output_types", &core::runtime::RuntimeEvent::output_types,
              "For ``run_node`` events: ``TensorProto.DataType`` of each output.")
      .def_ro("output_shapes", &core::runtime::RuntimeEvent::output_shapes,
              "For ``run_node`` events: untruncated shape of each output.")
      .def_ro("input_bytes", &core::runtime::RuntimeEvent::input_bytes,
              "For ``run_node`` events: total storage bytes of the tensor inputs, string payloads "
              "included.")
      .def_ro("output_bytes", &core::runtime::RuntimeEvent::output_bytes,
              "For ``run_node`` events: total storage bytes of the tensor outputs, string payloads "
              "included.")
      .def_ro("start_allocated_bytes", &core::runtime::RuntimeEvent::start_allocated_bytes,
              "For ``run_node`` events: :attr:`allocated_bytes` when the dispatch started.")
      .def_ro("arena_allocated_bytes", &core::runtime::RuntimeEvent::arena_allocated_bytes,
              "Live bytes across the arenas, the I/O arenas holding graph outputs included.")
      .def_ro("start_arena_allocated_bytes",
              &core::runtime::RuntimeEvent::start_arena_allocated_bytes,
              "For ``run_node`` events: :attr:`arena_allocated_bytes` when the dispatch started.")
      .def_ro("reserved_bytes", &core::runtime::RuntimeEvent::reserved_bytes,
              "Storage capacity held by the arenas, live or retained for reuse: the device "
              "arena, or the host allocator and I/O arenas; ``0`` for other allocators.")
      .def_ro("thread_statistics", &core::runtime::RuntimeEvent::thread_statistics,
              "For ``run_node`` events: :class:`RuntimeThreadStatistics` of the dispatch.")
      .def_prop_ro(
          "values",
          [](const core::runtime::RuntimeEvent &ev) {
            nb::list out;
            if (static_cast<core::runtime::DataType>(ev.data_type) !=
                core::runtime::DataType::STRING) {
              for (int32_t i = 0; i < ev.value_count; ++i) {
                out.append(ev.values[i]);
              }
            }
            return out;
          },
          "First ``value_count`` numeric values of the tensor (empty for ``STRING`` "
          "tensors and ``remove`` events).")
      .def_prop_ro(
          "string_values",
          [](const core::runtime::RuntimeEvent &ev) {
            nb::list out;
            if (static_cast<core::runtime::DataType>(ev.data_type) ==
                core::runtime::DataType::STRING) {
              for (int32_t i = 0; i < ev.value_count; ++i) {
                out.append(ev.string_values[i]);
              }
            }
            return out;
          },
          "First ``value_count`` string values of the tensor (empty for non-``STRING`` "
          "tensors and ``remove`` events).")
      .def(
          "as_dict",
          [](const core::runtime::RuntimeEvent &ev) {
            nb::dict d;
            d["action"] = std::string(core::runtime::RuntimeEventActionName(ev.action));
            d["kind"] = std::string(core::runtime::RuntimeEventKindName(ev.kind));
            d["timestamp_ns"] = ev.timestamp_ns;
            d["name"] = ev.name;
            d["data_type"] = ev.data_type;
            d["shape"] = ev.shape;
            d["value_count"] = ev.value_count;
            d["op_domain"] = ev.op_domain;
            d["op_type"] = ev.op_type;
            d["inputs"] = ev.inputs;
            d["duration_ns"] = ev.duration_ns;
            d["cpu_executor_instance_id"] = ev.cpu_executor_instance_id;
            d["cpu_effective_threads"] = ev.cpu_effective_threads;
            d["node_index"] = ev.node_index;
            d["device"] = ev.device;
            d["subgraph_node_index"] = ev.subgraph_node_index;
            d["subgraph_attr_name"] = ev.subgraph_attr_name;
            d["allocated_bytes"] = ev.allocated_bytes;
            d["peak_bytes"] = ev.peak_bytes;
            d["reserved_bytes"] = ev.reserved_bytes;
            d["arena_allocated_bytes"] = ev.arena_allocated_bytes;
            if (ev.action == core::runtime::RuntimeEventAction::kRunNode) {
              d["node_name"] = ev.node_name;
              d["outputs"] = ev.outputs;
              d["input_types"] = ev.input_types;
              d["input_shapes"] = ev.input_shapes;
              d["output_types"] = ev.output_types;
              d["output_shapes"] = ev.output_shapes;
              d["input_bytes"] = ev.input_bytes;
              d["output_bytes"] = ev.output_bytes;
              d["start_allocated_bytes"] = ev.start_allocated_bytes;
              d["start_arena_allocated_bytes"] = ev.start_arena_allocated_bytes;
              d["thread_statistics"] = nb::cast(ev.thread_statistics).attr("as_dict")();
            }
            if (ev.action == core::runtime::RuntimeEventAction::kPersistentStorage) {
              d["storage_allocations"] = ev.storage_allocations;
              d["storage_allocated_bytes"] = ev.storage_allocated_bytes;
              d["storage_prefix_copied_bytes"] = ev.storage_prefix_copied_bytes;
              d["storage_append_copied_bytes"] = ev.storage_append_copied_bytes;
              d["storage_reuse_count"] = ev.storage_reuse_count;
            }
            const int32_t n = ev.value_count;
            if (static_cast<core::runtime::DataType>(ev.data_type) ==
                core::runtime::DataType::STRING) {
              nb::list svals;
              for (int32_t i = 0; i < n; ++i) {
                svals.append(ev.string_values[i]);
              }
              d["string_values"] = std::move(svals);
              d["values"] = nb::list();
            } else {
              nb::list nvals;
              for (int32_t i = 0; i < n; ++i) {
                nvals.append(ev.values[i]);
              }
              d["values"] = std::move(nvals);
              d["string_values"] = nb::list();
            }
            return d;
          },
          "Returns the event fields as a plain Python ``dict`` (trivially "
          "renderable as a table, serialisable, etc.). Only ``kPersistentStorage`` "
          "events include ``storage_allocations``, ``storage_allocated_bytes``, "
          "``storage_prefix_copied_bytes``, ``storage_append_copied_bytes`` and "
          "``storage_reuse_count`` as top-level integers. Only ``run_node`` events "
          "include ``node_name``, ``outputs``, ``input_types``, ``input_shapes``, "
          "``output_types``, ``output_shapes``, ``input_bytes``, ``output_bytes``, "
          "``start_allocated_bytes``, ``start_arena_allocated_bytes`` and "
          "``thread_statistics`` (a ``dict``). "
          "``allocated_bytes`` and ``peak_bytes`` remain allocator live/peak bytes.")
      .def("summary", &core::runtime::RuntimeEvent::summary,
           "Returns a concise, human-readable one-line summary of the event: the "
           "action / kind, the tensor name (or ``op_type(inputs)`` for ``run_node`` "
           "events), the node index, dispatch duration and CPU executor identity "
           "(for ``run_node`` events), and the allocator's live (``allocated_bytes``) "
           "and peak (``peak_bytes``) memory.")
      .def("__repr__", [](const core::runtime::RuntimeEvent &ev) {
        return std::string("RuntimeEvent(action='") +
               core::runtime::RuntimeEventActionName(ev.action) + "', kind='" +
               core::runtime::RuntimeEventKindName(ev.kind) + "', name='" + ev.name +
               "', data_type=" + std::to_string(ev.data_type) +
               ", value_count=" + std::to_string(ev.value_count) +
               ", cpu_executor_instance_id=" + std::to_string(ev.cpu_executor_instance_id) +
               ", cpu_effective_threads=" + std::to_string(ev.cpu_effective_threads) +
               ", node_index=" + std::to_string(ev.node_index) +
               ", device=" + std::to_string(ev.device) +
               ", subgraph_node_index=" + std::to_string(ev.subgraph_node_index) +
               ", subgraph_attr_name='" + ev.subgraph_attr_name +
               "', allocated_bytes=" + std::to_string(ev.allocated_bytes) +
               ", peak_bytes=" + std::to_string(ev.peak_bytes) + ")";
      });

  // ExecuteActionKind — kind of a single ExecuteAction.
  nb::enum_<ExecuteActionKind>(rt_mod, "ExecuteActionKind", nb::is_arithmetic(),
                               "Kind of a single :class:`ExecuteAction` scheduled by an "
                               ":class:`ExecutionPlan`.")
      .value("kLockInitializer", ExecuteActionKind::kLockInitializer,
             "Locks an initializer so it stays alive while still referenced.")
      .value("kUnlockInitializer", ExecuteActionKind::kUnlockInitializer,
             "Unlocks an initializer once no remaining node references it.")
      .value("kLockInput", ExecuteActionKind::kLockInput,
             "Locks an input so it stays alive while still referenced.")
      .value("kUnlockInput", ExecuteActionKind::kUnlockInput,
             "Unlocks an input once no remaining node references it.")
      .value("kAllocateBuffer", ExecuteActionKind::kAllocateBuffer,
             "Allocates a buffer for a named result.")
      .value("kRemoveBuffer", ExecuteActionKind::kRemoveBuffer,
             "Removes a named result (frees its buffer).")
      .value("kTransfer", ExecuteActionKind::kTransfer,
             "Transfers a named result to another named result.")
      .value("kExecuteNode", ExecuteActionKind::kExecuteNode, "Executes a node.")
      .value("kCreateShape", ExecuteActionKind::kCreateShape,
             "Creates the shape of a named result.")
      .value("kRemoveShape", ExecuteActionKind::kRemoveShape,
             "Removes the shape of a named result.")
      .value("kAllocateTemporaryBuffer", ExecuteActionKind::kAllocateTemporaryBuffer,
             "Allocates a temporary buffer to handle a kernel memory peak.")
      .value("kRemoveTemporaryBuffer", ExecuteActionKind::kRemoveTemporaryBuffer,
             "Deallocates a temporary buffer once the kernel(s) are done.")
      .value("kRemoveSequence", ExecuteActionKind::kRemoveSequence,
             "Removes a named sequence result (frees the sequence it holds).")
      .value("kRemoveMap", ExecuteActionKind::kRemoveMap,
             "Removes a named map result (frees the map it holds).");

  // ExecuteAction — single step of an ExecutionPlan.
  nb::class_<ExecuteAction>(
      rt_mod, "ExecuteAction",
      "Single step of an :class:`ExecutionPlan`: one memory-management or "
      "node-execution operation (lock / unlock an input or initializer, "
      "allocate / delete a named result or temporary buffer, create / delete a "
      "shape, transfer a named result, or execute a node).")
      .def(nb::init<>())
      .def(nb::init<ExecuteActionKind, std::string>(), nb::arg("kind"), nb::arg("name"),
           "Builds an action of ``kind`` targeting ``name``.")
      .def_prop_ro(
          "kind", [](const ExecuteAction &a) { return a.kind(); },
          "Kind of the action (:class:`ExecuteActionKind`).")
      .def_prop_ro(
          "kind_name", [](const ExecuteAction &a) { return std::string(a.kind_name()); },
          "Stable, human-readable name of :attr:`kind`.")
      .def_prop_ro(
          "name", [](const ExecuteAction &a) { return a.name(); },
          "Primary named result / input / initializer the action operates on.")
      .def_prop_ro(
          "target", [](const ExecuteAction &a) { return a.target(); },
          "Destination named result of a ``kTransfer`` action, or the input "
          "buffer reused by an in-place ``kAllocateBuffer`` (empty otherwise).")
      .def_prop_ro(
          "node_index", [](const ExecuteAction &a) { return a.node_index(); },
          "Index of the node for a ``kExecuteNode`` action (``0`` otherwise).")
      .def_prop_ro(
          "size", [](const ExecuteAction &a) { return a.size(); },
          "Number of bytes for buffer allocations (``0`` when unknown).")
      .def_prop_ro(
          "is_inplace", [](const ExecuteAction &a) { return a.is_inplace(); },
          "Whether a ``kAllocateBuffer`` action reuses an input buffer in place "
          "instead of allocating fresh memory.")
      .def_prop_ro(
          "inplace_output_index", [](const ExecuteAction &a) { return a.inplace().output_index; },
          "Output index of the in-place reuse decision (negative when the action "
          "is not an in-place allocation).")
      .def_prop_ro(
          "inplace_input_index", [](const ExecuteAction &a) { return a.inplace().input_index; },
          "Input index reused in place (negative when the action is not an "
          "in-place allocation).")
      .def(
          "summary", [](const ExecuteAction &a) { return a.summary(); },
          "Returns a concise, human-readable one-line summary of the action, "
          "including only the fields relevant to its :attr:`kind`.")
      .def("__repr__", [](const ExecuteAction &a) {
        return std::string("ExecuteAction(kind='") + a.kind_name() + "', name='" + a.name() +
               "', target='" + a.target() + "', node_index=" + std::to_string(a.node_index()) +
               ", size=" + std::to_string(a.size()) +
               ", is_inplace=" + (a.is_inplace() ? "True" : "False") + ")";
      });

  // ExecutionPlan — precomputed per-graph execution / release schedule.
  nb::class_<ExecutionPlan>(
      rt_mod, "ExecutionPlan",
      "Precomputed per-graph execution schedule used by :class:`RuntimeSession` "
      "when :attr:`RuntimeContext.release_intermediates` is enabled. Captures the "
      "structural set of names that must never be released (:func:`keep`) and "
      "the ordered list of :class:`ExecuteAction` steps (:func:`actions`) "
      "derived from the in-place / lifetime metadata written to each node by "
      "the in-place reuse pass. Depends only on graph topology / metadata, so a "
      "single plan can be reused across every invocation of the same model.")
      .def(nb::init<>())
      .def(nb::init<const GraphProto &>(), nb::arg("graph"), nb::keep_alive<1, 2>(),
           "Builds the plan for ``graph``. ``keep`` is seeded with the graph's "
           "declared inputs, initializers and declared outputs. This binding keeps "
           "``graph`` alive for at least as long as the plan, since the plan's node "
           "list holds non-owning pointers into it.")
      .def(nb::init<const FunctionProto &>(), nb::arg("func"), nb::keep_alive<1, 2>(),
           "Builds the plan for ``func``. ``keep`` is seeded with the function's "
           "declared inputs and outputs. This binding keeps ``func`` alive for at "
           "least as long as the plan, since the plan's node list holds non-owning "
           "pointers into it.")
      .def(
          "keep", [](const ExecutionPlan &plan) { return plan.keep(); },
          "Returns the structural set of names that must never be released.")
      .def_prop_ro(
          "num_nodes", [](const ExecutionPlan &plan) { return plan.num_nodes(); },
          "Number of nodes covered by this plan.")
      .def(
          "actions", [](const ExecutionPlan &plan) { return plan.actions(); },
          "Returns the ordered list of :class:`ExecuteAction` steps the runtime "
          "performs while executing the underlying node sequence.")
      .def(
          "release_after",
          [](const ExecutionPlan &plan, const NodeProto &node, RuntimeContext &rt) {
            plan.ReleaseAfter(node, rt);
          },
          nb::arg("node"), nb::arg("rt"),
          "Releases from ``rt`` every intermediate whose last use falls at "
          "``node``. ``node`` must be one of the nodes the plan was built from "
          "(lookup is by identity); otherwise this is a no-op.");

  nb::enum_<CpuSpinPolicy>(rt_mod, "CpuSpinPolicy", "Worker spin-before-park policy.")
      .value("ADAPTIVE", CpuSpinPolicy::kAdaptive)
      .value("FIXED_ITERATIONS", CpuSpinPolicy::kFixedIterations)
      .value("FIXED_DURATION", CpuSpinPolicy::kFixedDuration)
      .value("PARK_IMMEDIATELY", CpuSpinPolicy::kParkImmediately);

  nb::enum_<CpuAffinityPolicy>(rt_mod, "CpuAffinityPolicy", "CPU participant placement policy.")
      .value("NONE", CpuAffinityPolicy::kNone)
      .value("PHYSICAL_CORES", CpuAffinityPolicy::kPhysicalCores)
      .value("PERFORMANCE_CORES", CpuAffinityPolicy::kPerformanceCores)
      .value("PHYSICAL_THEN_SMT", CpuAffinityPolicy::kPhysicalThenSmt)
      .value("EXPLICIT", CpuAffinityPolicy::kExplicit);

  nb::class_<CpuLogicalProcessor>(rt_mod, "CpuLogicalProcessor",
                                  "Stable operating-system logical processor identifier.")
      .def(nb::init<>())
      .def(nb::init<uint32_t, uint16_t>(), nb::arg("id"), nb::arg("group") = 0)
      .def_rw("id", &CpuLogicalProcessor::id)
      .def_rw("group", &CpuLogicalProcessor::group);

  nb::class_<CpuExecutionPolicy>(rt_mod, "CpuExecutionPolicy",
                                 "Mutable requested per-session CPU execution policy.")
      .def(nb::init<>())
      .def_rw("num_threads", &CpuExecutionPolicy::num_threads)
      .def_rw("spin_policy", &CpuExecutionPolicy::spin_policy)
      .def_rw("spin_budget", &CpuExecutionPolicy::spin_budget)
      .def_rw("affinity_policy", &CpuExecutionPolicy::affinity_policy)
      .def_rw("cpu_set", &CpuExecutionPolicy::cpu_set)
      .def_rw("allow_nested_parallelism", &CpuExecutionPolicy::allow_nested_parallelism);

  nb::class_<ResolvedSpinPolicy>(rt_mod, "ResolvedSpinPolicy",
                                 "Immutable resolved spin-before-park behavior.")
      .def_prop_ro("policy", [](const ResolvedSpinPolicy &spin) { return spin.policy; })
      .def_prop_ro("iterations", [](const ResolvedSpinPolicy &spin) { return spin.iterations; })
      .def_prop_ro("duration_ns", [](const ResolvedSpinPolicy &spin) { return spin.duration_ns; });

  nb::class_<ResolvedCpuExecutionPolicy>(
      rt_mod, "ResolvedCpuExecutionPolicy",
      "Immutable CPU execution policy resolved against process-visible topology.")
      .def_prop_ro("request",
                   [](const ResolvedCpuExecutionPolicy &policy) { return policy.request; })
      .def_prop_ro(
          "effective_threads",
          [](const ResolvedCpuExecutionPolicy &policy) { return policy.effective_threads; })
      .def_prop_ro("caller_processor",
                   [](const ResolvedCpuExecutionPolicy &policy) { return policy.caller_processor; })
      .def_prop_ro(
          "worker_processors",
          [](const ResolvedCpuExecutionPolicy &policy) { return policy.worker_processors; })
      .def_prop_ro("uses_smt",
                   [](const ResolvedCpuExecutionPolicy &policy) { return policy.uses_smt; })
      .def_prop_ro(
          "uses_efficiency_cores",
          [](const ResolvedCpuExecutionPolicy &policy) { return policy.uses_efficiency_cores; })
      .def_prop_ro("spin", [](const ResolvedCpuExecutionPolicy &policy) { return policy.spin; })
      .def_prop_ro(
          "allow_nested_parallelism",
          [](const ResolvedCpuExecutionPolicy &policy) { return policy.allow_nested_parallelism; })
      .def_prop_ro("diagnostics",
                   [](const ResolvedCpuExecutionPolicy &policy) { return policy.diagnostics; });

  nb::class_<CpuExecutorKey>(rt_mod, "CpuExecutorKey",
                             "Immutable behavior key used to share compatible executors.")
      .def_prop_ro("effective_threads",
                   [](const CpuExecutorKey &key) { return key.effective_threads; })
      .def_prop_ro("caller_processor",
                   [](const CpuExecutorKey &key) { return key.caller_processor; })
      .def_prop_ro("worker_processors",
                   [](const CpuExecutorKey &key) { return key.worker_processors; })
      .def_prop_ro("spin", [](const CpuExecutorKey &key) { return key.spin; })
      .def_prop_ro("explicit_no_affinity",
                   [](const CpuExecutorKey &key) { return key.explicit_no_affinity; })
      .def_prop_ro("allow_nested_parallelism",
                   [](const CpuExecutorKey &key) { return key.allow_nested_parallelism; });

  nb::class_<CpuExecutorCounters>(rt_mod, "CpuExecutorCounters",
                                  "Snapshot of optional executor dispatch counters.")
      .def_prop_ro("dispatches",
                   [](const CpuExecutorCounters &counters) { return counters.dispatches; })
      .def_prop_ro(
          "nested_inline_dispatches",
          [](const CpuExecutorCounters &counters) { return counters.nested_inline_dispatches; })
      .def_prop_ro("limited_inline_dispatches", [](const CpuExecutorCounters &counters) {
        return counters.limited_inline_dispatches;
      });

  rt_mod.def("resolve_cpu_execution_policy", &core::runtime::ResolveCpuExecutionPolicy,
             nb::arg("policy"),
             "Validates and resolves a requested policy against process-visible topology.");

  nb::class_<ParallelRegionReportEvent>(
      rt_mod, "ParallelRegionReportEvent",
      "Immutable event copied from a bounded parallel-region profiling collector.")
      .def_prop_ro("region_id",
                   [](const ParallelRegionReportEvent &event) { return event.region_id; })
      .def_prop_ro("parent_region_id",
                   [](const ParallelRegionReportEvent &event) { return event.parent_region_id; })
      .def_prop_ro("run_id", [](const ParallelRegionReportEvent &event) { return event.run_id; })
      .def_prop_ro("calling_thread_id",
                   [](const ParallelRegionReportEvent &event) {
                     std::ostringstream stream;
                     stream << event.calling_thread_id;
                     return stream.str();
                   })
      .def_prop_ro("label", [](const ParallelRegionReportEvent &event) { return event.label; })
      .def_prop_ro("file_name",
                   [](const ParallelRegionReportEvent &event) { return event.file_name; })
      .def_prop_ro("function_name",
                   [](const ParallelRegionReportEvent &event) { return event.function_name; })
      .def_prop_ro("line", [](const ParallelRegionReportEvent &event) { return event.line; })
      .def_prop_ro("column", [](const ParallelRegionReportEvent &event) { return event.column; })
      .def_prop_ro("total_iterations",
                   [](const ParallelRegionReportEvent &event) { return event.total_iterations; })
      .def_prop_ro("grain_size",
                   [](const ParallelRegionReportEvent &event) { return event.grain_size; })
      .def_prop_ro("requested_threads",
                   [](const ParallelRegionReportEvent &event) { return event.requested_threads; })
      .def_prop_ro("admitted_threads",
                   [](const ParallelRegionReportEvent &event) { return event.admitted_threads; })
      .def_prop_ro("observed_threads",
                   [](const ParallelRegionReportEvent &event) { return event.observed_threads; })
      .def_prop_ro("wall_time_ns",
                   [](const ParallelRegionReportEvent &event) { return event.wall_time_ns; })
      .def_prop_ro("process_cpu_time_ns",
                   [](const ParallelRegionReportEvent &event) { return event.process_cpu_time_ns; })
      .def_prop_ro("cpu_utilization",
                   [](const ParallelRegionReportEvent &event) { return event.cpu_utilization; })
      .def_prop_ro("counter_status",
                   [](const ParallelRegionReportEvent &event) {
                     return HardwareCounterStatusName(event.counter_status);
                   })
      .def_prop_ro("cpu_cycles",
                   [](const ParallelRegionReportEvent &event) { return event.cpu_cycles; })
      .def_prop_ro(
          "retired_instructions",
          [](const ParallelRegionReportEvent &event) { return event.retired_instructions; })
      .def_prop_ro("llc_references",
                   [](const ParallelRegionReportEvent &event) { return event.llc_references; })
      .def_prop_ro("llc_misses",
                   [](const ParallelRegionReportEvent &event) { return event.llc_misses; })
      .def_prop_ro(
          "counter_time_enabled",
          [](const ParallelRegionReportEvent &event) { return event.counter_time_enabled; })
      .def_prop_ro(
          "counter_time_running",
          [](const ParallelRegionReportEvent &event) { return event.counter_time_running; })
      .def_prop_ro("ipc", [](const ParallelRegionReportEvent &event) { return event.ipc; })
      .def_prop_ro("llc_miss_rate",
                   [](const ParallelRegionReportEvent &event) { return event.llc_miss_rate; })
      .def_prop_ro(
          "executor_instance_id",
          [](const ParallelRegionReportEvent &event) { return event.executor_instance_id; })
      .def_prop_ro("nested_inline",
                   [](const ParallelRegionReportEvent &event) { return event.nested_inline; });

  nb::class_<ParallelRegionReport>(
      rt_mod, "ParallelRegionReport",
      "Immutable snapshot of bounded parallel-region profiling events and dropped count.")
      .def_prop_ro("events", [](const ParallelRegionReport &report) { return report.events(); })
      .def_prop_ro("dropped_events", &ParallelRegionReport::dropped_events);

  nb::class_<ParallelRegionCollector>(
      rt_mod, "ParallelRegionCollector",
      "Fixed-capacity parallel-region collector. Inspect data through report snapshots.")
      .def(nb::init<size_t, bool>(), nb::arg("capacity"), nb::arg("hardware_counters") = false)
      .def_prop_ro("capacity", &ParallelRegionCollector::capacity)
      .def("report", &ParallelRegionCollector::Report,
           "Returns an immutable owning snapshot of the events collected so far.");

  // RuntimeSessionOptions — bundled construction knobs for RuntimeSession.
  nb::class_<RuntimeSessionOptions>(
      rt_mod, "RuntimeSessionOptions",
      "Bundled construction options for :class:`RuntimeSession`, grouping the "
      "per-session CPU policy and runtime knobs.")
      .def(
          "__init__",
          [](RuntimeSessionOptions *self, nb::object parameters_obj,
             std::optional<CpuExecutionPolicy> cpu_execution, bool cpu_execution_counters,
             std::shared_ptr<ParallelRegionCollector> parallel_region_collector, int verbose,
             bool check_shapes, bool allow_external_output_allocators,
             size_t persistent_tensor_initial_capacity) {
            RuntimeParameters parameters = parameters_obj.is_none()
                                               ? RuntimeParameters()
                                               : nb::cast<RuntimeParameters>(parameters_obj);
            new (self) RuntimeSessionOptions{
                .parameters = std::move(parameters),
                .cpu_execution = std::move(cpu_execution),
                .cpu_execution_counters = cpu_execution_counters,
                .parallel_region_collector = std::move(parallel_region_collector),
                .verbose = verbose,
                .check_shapes = check_shapes,
                .allow_external_output_allocators = allow_external_output_allocators,
                .persistent_tensor_initial_capacity = persistent_tensor_initial_capacity,
            };
          },
          nb::kw_only(), nb::arg("parameters").none() = nb::none(),
          nb::arg("cpu_execution").none() = nb::none(), nb::arg("cpu_execution_counters") = false,
          nb::arg("parallel_region_collector").none() = nb::none(), nb::arg("verbose") = 0,
          nb::arg("check_shapes") = false, nb::arg("allow_external_output_allocators") = false,
          nb::arg("persistent_tensor_initial_capacity") = 32,
          "Builds the options bundle. All fields are keyword-only and optional; each "
          "defaults to the same value :class:`RuntimeSession` uses when the field is "
          "omitted.")
      .def_rw("parameters", &RuntimeSessionOptions::parameters,
              "Model-independent execution parameters applied to the nodes the session runs.")
      .def_rw("cpu_execution", &RuntimeSessionOptions::cpu_execution,
              "Explicit CPU execution policy, or ``None`` to derive it from parameters.")
      .def_rw("cpu_execution_counters", &RuntimeSessionOptions::cpu_execution_counters,
              "Enables optional executor dispatch counters.")
      .def_rw("parallel_region_collector", &RuntimeSessionOptions::parallel_region_collector,
              "Optional bounded collector enabling parallel-region profiling.")
      .def_rw("verbose", &RuntimeSessionOptions::verbose,
              "Verbosity level requested for :func:`RuntimeSession.run`.")
      .def_rw("check_shapes", &RuntimeSessionOptions::check_shapes,
              "When ``True``, :func:`RuntimeSession.run` validates concrete tensor shapes "
              "against the declared (possibly symbolic) shapes.")
      .def_rw("allow_external_output_allocators",
              &RuntimeSessionOptions::allow_external_output_allocators,
              "When ``True``, :func:`RuntimeSession.run` does not require a node's "
              "allocator-backed outputs to be owned by the session's unique allocator.")
      .def_rw("consume_initializers", &RuntimeSessionOptions::consume_initializers,
              "Grants exclusive ownership of initializer payloads to preparations.")
      .def_rw("persistent_tensor_initial_capacity",
              &RuntimeSessionOptions::persistent_tensor_initial_capacity,
              "Sets the initial capacity along a kernel's append axis for contiguous persistent "
              "tensors in :class:`PersistentValueState` (32 by default; tokens for Attention). "
              "Zero disables append reservations. Does not affect stateless RuntimeSession runs.");

  // RuntimeSession — reusable execution session binding an ExecutionPlan.
  // Every node list the runtime executes (a graph, a function body, a
  // subgraph, ...) is run through one of these sessions; there is no
  // standalone "run this node list" function.
  nb::class_<RuntimeSession>(
      rt_mod, "RuntimeSession",
      "Reusable execution session binding a precomputed :class:`ExecutionPlan`. "
      "The first call to :func:`run` resolves, builds, and caches the kernel "
      "instance for every scheduled node against the supplied "
      ":class:`RuntimeContext`; subsequent calls reuse those cached instances. When "
      ":attr:`RuntimeContext.release_intermediates` is enabled, :func:`run` also "
      "frees each intermediate whose last reference has been reached.")
      .def_static("prepare_model", &PrepareRuntimeModel, nb::arg("proto"),
                  nb::arg("rewriting").none() = nb::none(), nb::arg("optimize").none() = nb::none(),
                  "Returns the prepared execution model and its original variant names.")
      .def(
          "__init__",
          [](RuntimeSession *self, const ModelProto &model, nb::object parameters_obj, int verbose,
             std::optional<CpuExecutionPolicy> cpu_execution, bool check_shapes,
             bool allow_external_output_allocators, const std::optional<std::string> &rewriting) {
            RuntimeParameters parameters = parameters_obj.is_none()
                                               ? RuntimeParameters()
                                               : nb::cast<RuntimeParameters>(parameters_obj);
            RuntimeSessionOptions options{
                .parameters = std::move(parameters),
                .cpu_execution = std::move(cpu_execution),
                .verbose = verbose,
                .check_shapes = check_shapes,
                .allow_external_output_allocators = allow_external_output_allocators,
            };
            if (rewriting)
              new (self)
                  RuntimeSession(model, *rewriting, std::move(options), LookupRuntimeModelSchemas);
            else
              new (self) RuntimeSession(model, std::move(options));
          },
          nb::arg("model"), nb::kw_only(), nb::arg("parameters").none() = nb::none(),
          nb::arg("verbose") = 0, nb::arg("cpu_execution").none() = nb::none(),
          nb::arg("check_shapes") = false, nb::arg("allow_external_output_allocators") = false,
          nb::arg("rewriting").none() = nb::none(), nb::call_policy<KeepBorrowedModelAlive>(),
          "Builds a session over an :class:`ExecutionPlan` the session owns, "
          "built from ``model.graph`` or its named ``rewriting``. "
          "Without a rewriting, the binding keeps ``model`` alive for the borrowed graph.")
      .def(
          "__init__",
          [](RuntimeSession *self, const ExecutionPlan &plan, nb::object parameters_obj,
             int verbose, std::optional<CpuExecutionPolicy> cpu_execution, bool check_shapes,
             bool allow_external_output_allocators) {
            RuntimeParameters parameters = parameters_obj.is_none()
                                               ? RuntimeParameters()
                                               : nb::cast<RuntimeParameters>(parameters_obj);
            new (self) RuntimeSession(
                plan, core::runtime::RuntimeSessionOptions{
                          .parameters = std::move(parameters),
                          .cpu_execution = std::move(cpu_execution),
                          .verbose = verbose,
                          .check_shapes = check_shapes,
                          .allow_external_output_allocators = allow_external_output_allocators,
                      });
          },
          nb::arg("plan"), nb::kw_only(), nb::arg("parameters").none() = nb::none(),
          nb::arg("verbose") = 0, nb::arg("cpu_execution").none() = nb::none(),
          nb::arg("check_shapes") = false, nb::arg("allow_external_output_allocators") = false,
          nb::keep_alive<1, 2>(),
          "Builds a session over ``plan``. ``plan`` (and the graph / function it "
          "was built from) must outlive the session; this binding keeps ``plan`` "
          "alive for at least as long as the session.")
      .def(
          "__init__",
          [](RuntimeSession *self, ModelProto &model, const RuntimeSessionOptions &options,
             const std::optional<std::string> &rewriting) {
            if (rewriting)
              new (self) RuntimeSession(model, *rewriting, options, LookupRuntimeModelSchemas);
            else
              new (self) RuntimeSession(model, options);
          },
          nb::arg("model"), nb::arg("options"), nb::kw_only(),
          nb::arg("rewriting").none() = nb::none(), nb::call_policy<KeepBorrowedModelAlive>(),
          "Builds a session over an :class:`ExecutionPlan` the session owns, built "
          "from ``model.graph``, using a :class:`RuntimeSessionOptions` bundle. "
          "If ``rewriting`` is provided, the session materializes and owns that named variant. "
          "Otherwise this binding keeps ``model`` alive for the borrowed graph.")
      .def(
          "__init__",
          [](RuntimeSession *self, const ExecutionPlan &plan,
             const RuntimeSessionOptions &options) { new (self) RuntimeSession(plan, options); },
          nb::arg("plan"), nb::arg("options"), nb::keep_alive<1, 2>(),
          "Builds a session over ``plan`` using a :class:`RuntimeSessionOptions` "
          "bundle. ``plan`` must outlive the session; this binding keeps it alive.")
      .def("run", nb::overload_cast<RuntimeContext &>(&RuntimeSession::Run), nb::arg("rt"),
           "Executes the plan once against ``rt``, resolving, building, and caching "
           "kernel instances on the first call. Safe to call repeatedly on the same session.")
      .def(
          "__init__",
          [](RuntimeSession *self, const ModelProto &model, nb::dict initial,
             RuntimeSessionOptions options) {
            new (self) RuntimeSession(model, FeedbackValuesFromPython(initial, &model), options);
          },
          nb::arg("model"), nb::arg("initial"), nb::arg("options") = RuntimeSessionOptions{},
          nb::keep_alive<1, 2>(),
          "Builds a session owning persistent values initialized from whole graph inputs.")
      .def_prop_ro("persistent_state", nb::overload_cast<>(&RuntimeSession::persistent_state),
                   nb::rv_policy::reference_internal, "Returns the session-owned persistent state.")
      .def(
          "reset",
          [](RuntimeSession &self, nb::dict initial) {
            self.Reset(FeedbackValuesFromPython(initial, &self.persistent_state().model()));
          },
          nb::arg("initial"),
          "Replaces persistent values to start a new sequence while retaining cached kernels.")
      .def(
          "_retain_context", [](RuntimeSession &, RuntimeContext &) {}, nb::keep_alive<1, 2>())
      .def(
          "run",
          [](RuntimeSession &self, RuntimeContext &context, nb::dict feeds,
             const core::runtime::TaskCompletion *completion) {
            const auto &state = self.persistent_state();
            RuntimeValueMap inputs = FeedbackValuesFromPython(feeds, &state.model());
            nb::cast(&self, nb::rv_policy::reference)
                .attr("_retain_context")(nb::cast(&context, nb::rv_policy::reference));
            RuntimeValueMap outputs;
            {
              nb::gil_scoped_release release;
              outputs = self.Run(context, inputs, completion);
            }
            return FeedbackValuesToPython(std::move(outputs), state.struct_type_catalogue(),
                                          nb::cast(&state.model(), nb::rv_policy::reference));
          },
          nb::arg("context"), nb::arg("feeds"), nb::arg("completion").none() = nb::none(),
          "Runs in context and commits persistent feedback only after successful validation.")
      .def_prop_ro("parameters", &RuntimeSession::parameters,
                   "Model-independent execution parameters applied to the nodes this "
                   "session runs.")
      .def_prop_ro("cpu_execution_policy", &RuntimeSession::cpu_execution_policy,
                   "Requested CPU execution policy.")
      .def_prop_ro(
          "cpu_execution_resolution",
          [](RuntimeSession &session) -> const ResolvedCpuExecutionPolicy & {
            return session.cpu_executor()->policy();
          },
          nb::rv_policy::reference_internal,
          "Immutable CPU execution policy resolved for this session.")
      .def_prop_ro(
          "cpu_execution_identity",
          [](RuntimeSession &session) -> const CpuExecutorKey & {
            return session.cpu_executor()->key();
          },
          nb::rv_policy::reference_internal, "Behavior key shared by compatible executor leases.")
      .def_prop_ro(
          "cpu_execution_counters",
          [](RuntimeSession &session) { return session.cpu_executor()->counters(); },
          "Snapshot of optional executor dispatch counters.")
      .def_prop_ro(
          "cpu_executor_instance_id",
          [](RuntimeSession &session) { return session.cpu_executor()->instance_id(); },
          "Process-local identity shared by sessions leasing this exact CPU executor.")
      .def_prop_ro("check_shapes", &RuntimeSession::check_shapes,
                   "When ``True``, :func:`run` validates that the concrete shape of every "
                   "tensor carrying a declared (possibly symbolic) shape — the graph "
                   "inputs, outputs and ``value_info`` — is consistent with that "
                   "declaration: concrete dimensions must match exactly and every symbolic "
                   "``dim_param`` must resolve to the same value everywhere it appears "
                   "during a single run. Declared shapes are populated automatically when "
                   "the session is built from a model; a session built from an "
                   ":class:`ExecutionPlan` must call :func:`set_declared_shapes` first. "
                   "Disabled by default.")
      .def_prop_ro("allow_external_output_allocators",
                   &RuntimeSession::allow_external_output_allocators,
                   "When ``True``, :func:`run` does not require a node's allocator-backed "
                   "outputs to be owned by the session's unique allocator, so a kernel may "
                   "return an output allocated outside the common allocator. When ``False`` "
                   "(the default), such an output is rejected.")
      .def("parallel_region_report", &RuntimeSession::parallel_region_report,
           "Returns an immutable owning snapshot of parallel-region profiling data. The report "
           "is empty when profiling is disabled.")
      .def("set_declared_shapes", &RuntimeSession::SetDeclaredShapes, nb::arg("graph"),
           "Records the declared (possibly symbolic) shapes carried by ``graph``'s "
           "inputs, outputs and ``value_info`` so that, when :attr:`check_shapes` is "
           "enabled, :func:`run` can validate concrete tensor shapes against them.")
      .def_prop_ro("verbose", &RuntimeSession::verbose,
                   "Verbosity level requested for :func:`run`. When non-zero, it overrides "
                   "the :class:`RuntimeContext` verbosity for this session's progress "
                   "lines without mutating the context itself.")
      .def_prop_ro("required_inputs", &RuntimeSession::required_inputs,
                   "Returns the external input names the scheduled nodes read. Populated "
                   "during kernel initialization; empty until the first :func:`run`.")
      .def("used_kernels", &RuntimeSession::used_kernels,
           "Returns the normalized ``'<domain>:<op_type>'`` identifiers of the resolved "
           "kernels in execution order. Repeated operators are preserved. Returns an "
           "empty list until the first :func:`run`.");

  rt_mod.def("prepare_generation_model", &core::runtime::PrepareGenerationModel, nb::arg("model"),
             nb::arg("logits_name") = "logits",
             "Prepares an explicitly generation-only model in place, selecting the final "
             "hidden-state row before its LM-head projection. Changes logits from [B,S,V] "
             "to [B,1,V]. Call before creating sessions or exporting; unsupported or shared "
             "heads are rejected. Does not consume initializer storage.");

  nb::class_<core::runtime::GenerationOptions>(rt_mod, "GenerationOptions",
                                               "Configures autoregressive token generation.")
      .def(nb::init<>())
      .def_rw("max_new_tokens", &core::runtime::GenerationOptions::max_new_tokens)
      .def_rw("temperature", &core::runtime::GenerationOptions::temperature)
      .def_rw("top_k", &core::runtime::GenerationOptions::top_k)
      .def_rw("top_p", &core::runtime::GenerationOptions::top_p)
      .def_rw("seed", &core::runtime::GenerationOptions::seed)
      .def_rw("eos_token_ids", &core::runtime::GenerationOptions::eos_token_ids)
      .def_rw("pad_token_id", &core::runtime::GenerationOptions::pad_token_id)
      .def_rw("input_ids_name", &core::runtime::GenerationOptions::input_ids_name)
      .def_rw("logits_name", &core::runtime::GenerationOptions::logits_name)
      .def_rw("attention_mask_name", &core::runtime::GenerationOptions::attention_mask_name)
      .def_rw("position_ids_name", &core::runtime::GenerationOptions::position_ids_name)
      .def_rw("position_axes", &core::runtime::GenerationOptions::position_axes)
      .def_rw("prefill_only_inputs", &core::runtime::GenerationOptions::prefill_only_inputs);

  nb::class_<core::runtime::LoadedRuntimePipeline>(
      rt_mod, "LoadedRuntimePipeline",
      "Loads a PipelineProto file and prepares its stage sessions once. Generation requests "
      "reuse its static preparation store and create fresh request-local state.")
      .def(
          "__init__",
          [](core::runtime::LoadedRuntimePipeline *self, const std::string &path,
             RuntimeContext &context, RuntimeSessionOptions session_options) {
            nb::gil_scoped_release release;
            new (self)
                core::runtime::LoadedRuntimePipeline(path, context, std::move(session_options));
          },
          nb::arg("path"), nb::arg("context"), nb::arg("session_options") = RuntimeSessionOptions{})
      .def(
          "generate",
          [](const core::runtime::LoadedRuntimePipeline &self, RuntimeContext &context,
             nb::dict feeds, std::optional<core::runtime::GenerationOptions> options) {
            auto inputs = GenerationValuesFromPython(feeds, self.pipeline());
            nb::gil_scoped_release release;
            return options ? core::runtime::Generate(self, context, inputs, *options)
                           : core::runtime::Generate(self, context, inputs);
          },
          nb::arg("context"), nb::arg("feeds"), nb::arg("options") = nb::none(),
          "Generates INT64 token IDs including the prompt, using the stored pipeline settings "
          "unless options are given.");

  nb::class_<core::runtime::GenerationState>(
      rt_mod, "GenerationState",
      "Retains an exclusive generation request. Models, context and allocator owners must "
      "remain unchanged. Resume accepts only a token budget, never replacement prompt feeds; "
      "append_prompt starts a new turn. Execution failures require reset.")
      .def(
          "__init__",
          [](core::runtime::GenerationState *self, const ModelProto &model, RuntimeContext &context,
             nb::dict feeds, const core::runtime::GenerationOptions &options,
             RuntimeSessionOptions session_options) {
            auto inputs = FeedbackValuesFromPython(feeds, &model);
            nb::gil_scoped_release release;
            new (self) core::runtime::GenerationState(model, context, inputs, options,
                                                      std::move(session_options));
          },
          nb::arg("model"), nb::arg("context"), nb::arg("feeds"),
          nb::arg("options") = core::runtime::GenerationOptions{},
          nb::arg("session_options") = RuntimeSessionOptions{}, nb::keep_alive<1, 2>(),
          nb::keep_alive<1, 3>())
      .def(
          "__init__",
          [](core::runtime::GenerationState *self,
             const core::runtime::LoadedRuntimePipeline &pipeline, RuntimeContext &context,
             nb::dict feeds, std::optional<core::runtime::GenerationOptions> options) {
            auto inputs = GenerationValuesFromPython(feeds, pipeline.pipeline());
            nb::gil_scoped_release release;
            if (options)
              new (self) core::runtime::GenerationState(pipeline, context, inputs, *options);
            else
              new (self) core::runtime::GenerationState(pipeline, context, inputs);
          },
          nb::arg("pipeline"), nb::arg("context"), nb::arg("feeds"),
          nb::arg("options") = nb::none(), nb::keep_alive<1, 2>(), nb::keep_alive<1, 3>())
      .def("prepare", &core::runtime::GenerationState::Prepare,
           nb::call_guard<nb::gil_scoped_release>(),
           "Prepares prefill kernels and any encoder feeds without generating tokens.")
      .def(
          "generate",
          [](core::runtime::GenerationState &self, int64_t max_new_tokens) {
            nb::gil_scoped_release release;
            return self.Generate(max_new_tokens);
          },
          nb::arg("max_new_tokens"),
          "Appends up to this many tokens and returns the complete sequence. Zero performs no "
          "model invocation. RNG and pending tokens continue from the preceding call.")
      .def(
          "append_prompt",
          [](core::runtime::GenerationState &self, nb::handle suffix) {
            std::vector<nb::object> owners;
            const Tensor tokens = TensorFromNumpy(suffix, owners);
            nb::gil_scoped_release release;
            self.AppendPrompt(tokens);
          },
          nb::arg("suffix"),
          "Starts a new turn with an INT64 [batch, sequence] array of new prompt tokens. The next "
          "generate call evaluates only the pending token and this suffix, reusing the caches. "
          "Finished rows are cleared and the RNG continues. Invalid input raises before any "
          "change.")
      .def("reset", &core::runtime::GenerationState::Reset,
           "Restarts the original prompt and seed, retaining encoder feeds and prepared sessions.");

  rt_mod.def(
      "generate",
      [](const ModelProto &model, RuntimeContext &context, nb::dict feeds,
         const core::runtime::GenerationOptions &options, RuntimeSessionOptions session_options) {
        auto inputs = FeedbackValuesFromPython(feeds, &model);
        nb::gil_scoped_release release;
        return core::runtime::Generate(model, context, inputs, options, std::move(session_options));
      },
      nb::arg("model"), nb::arg("context"), nb::arg("feeds"),
      nb::arg("options") = core::runtime::GenerationOptions{},
      nb::arg("session_options") = RuntimeSessionOptions{},
      "Generates INT64 token IDs including the prompt. Zero temperature selects greedy decoding; "
      "positive temperature samples softmax-scaled logits. Graph persistent bindings enable cached "
      "decoding; other models evaluate the full prefix. State is local to this call.");

  rt_mod.def(
      "generate_pipeline",
      [](const ModelProto &model, RuntimeContext &context, ReferenceEvaluatorRunner &runner,
         nb::dict feeds, const core::runtime::GenerationOptions &options,
         RuntimeSessionOptions session_options, nb::object embedding, nb::object encoder) {
        // The call-local context creates its own arenas: they follow the
        // retention policies of the caller's execution and I/O arenas.
        auto policy_of = [](const core::runtime::RawBufferAllocator *allocator,
                            std::optional<core::runtime::ArenaRetention> &retention, size_t &cap) {
          if (const auto *arena = dynamic_cast<const core::runtime::ExecutionArena *>(allocator)) {
            retention = arena->retention_policy();
            cap = arena->retention_cap();
          } else if (const auto *io_arena =
                         dynamic_cast<const core::runtime::IOArena *>(allocator)) {
            retention = io_arena->retention_policy();
            cap = io_arena->retention_cap();
          }
        };
        std::optional<core::runtime::ArenaRetention> arena_retention = context.arena_retention();
        size_t arena_retention_cap = context.arena_retention_cap();
        policy_of(context.execution_allocator(), arena_retention, arena_retention_cap);
        std::optional<core::runtime::ArenaRetention> io_arena_retention = arena_retention;
        size_t io_arena_retention_cap = arena_retention_cap;
        policy_of(context.io_allocator(), io_arena_retention, io_arena_retention_cap);
        RuntimeContext execution_context(
            context, core::runtime::RuntimeContextOptions{
                         .events_enabled = context.events_enabled(),
                         .verbose = context.verbose(),
                         .release_intermediates = context.release_intermediates(),
                         .device = context.device(),
                         .cpu_executor = runner.CpuExecutorLease().get(),
                         .arena_retention = arena_retention,
                         .arena_retention_cap = arena_retention_cap,
                         .io_arena_retention = io_arena_retention,
                         .io_arena_retention_cap = io_arena_retention_cap,
                     });
        const ModelProto *embedding_model =
            embedding.is_none() ? nullptr : &nb::cast<const ModelProto &>(embedding);
        const ModelProto *encoder_model =
            encoder.is_none() ? nullptr : &nb::cast<const ModelProto &>(encoder);
        auto inputs =
            GenerationValuesFromPython(feeds, model, embedding_model, nullptr, encoder_model);
        nb::gil_scoped_release release;
        return core::runtime::Generate(model, embedding_model, execution_context, inputs, options,
                                       std::move(session_options), encoder_model);
      },
      nb::arg("model"), nb::arg("context"), nb::arg("runner"), nb::arg("feeds"), nb::arg("options"),
      nb::arg("session_options"), nb::arg("embedding").none(),
      nb::arg("encoder").none() = nb::none(),
      "Generates tokens with graphs connected by name and a single shared runtime context.");

  nb::class_<core::runtime::TaskCompletion>(
      rt_mod, "TaskCompletion", "Shares a single-use task completion and cancellation gate.")
      .def(
          "__init__",
          [](core::runtime::TaskCompletion *self, uint64_t task_id) {
            new (self) core::runtime::TaskCompletion(core::runtime::TaskId{task_id});
          },
          nb::arg("task_id") = 0)
      .def("cancel", &core::runtime::TaskCompletion::Cancel, nb::arg("message") = "",
           "Cancels a pending task before feedback publication.")
      .def("is_ready", &core::runtime::TaskCompletion::IsReady,
           "Returns whether the task reached a terminal state.");

  nb::class_<PersistentValueState>(
      rt_mod, "PersistentValueState",
      "Carries graph-declared persistent values between model calls.\n\n"
      "Each run:\n"
      "1. Binds retained values to persistent inputs and adds current feeds.\n"
      "2. Executes the model, reusing eligible buffers or allocating new ones.\n"
      "3. Validates outputs and checks cancellation.\n"
      "4. Publishes the next state only on success.\n\n"
      "Views share tensor data but keep separate names and shapes. "
      "Failure leaves the previous logical state unchanged.")
      .def(
          "__init__",
          [](PersistentValueState *self, const ModelProto &model, nb::dict initial,
             RuntimeSessionOptions options) {
            new (self)
                PersistentValueState(model, FeedbackValuesFromPython(initial, &model), options);
          },
          nb::arg("model"), nb::arg("initial"), nb::arg("options") = RuntimeSessionOptions{},
          nb::keep_alive<1, 2>(),
          "Initializes state from model.graph.persistent_bindings without copying payloads. "
          "Dictionary keys are literal graph input names, never field paths. "
          "The model must remain immutable. Inputs and retained/returned buffers can alias; "
          "callers must not mutate them while shared or retained.")
      .def(
          "reset",
          [](PersistentValueState &self, nb::dict initial) {
            self.Reset(FeedbackValuesFromPython(initial, &self.model()));
          },
          nb::arg("initial"), "Replaces retained state with explicitly supplied initial values.")
      .def_prop_ro("model", &PersistentValueState::model, nb::rv_policy::reference_internal)
      .def_prop_ro(
          "values",
          [](const PersistentValueState &self) {
            return FeedbackValuesToPython(self.Values(), self.struct_type_catalogue(),
                                          nb::cast(&self.model(), nb::rv_policy::reference));
          },
          "Returns shared read-only payload views keyed by exact retained graph input names.");

  nb::class_<ReferenceEvaluatorRunner>(
      rt_mod, "ReferenceEvaluatorRunner",
      "Native hot path used by ReferenceEvaluator.run to adapt Python values, execute a "
      "cached RuntimeSession, and expose its outputs in one Python-to-C++ call.")
      .def(
          "__init__",
          [](ReferenceEvaluatorRunner *self, ModelProto &model,
             std::vector<std::string> input_names, std::unordered_set<std::string> map_inputs,
             std::unordered_set<std::string> sequence_inputs, std::vector<std::string> output_names,
             RuntimeSessionOptions options) {
            new (self) ReferenceEvaluatorRunner(model, std::move(input_names),
                                                std::move(map_inputs), std::move(sequence_inputs),
                                                std::move(output_names), std::move(options));
          },
          nb::arg("model"), nb::arg("input_names"), nb::arg("map_inputs"),
          nb::arg("sequence_inputs"), nb::arg("output_names"),
          nb::arg("options") = RuntimeSessionOptions{}, nb::keep_alive<1, 2>())
      .def(
          "__init__",
          [](ReferenceEvaluatorRunner *self, const GraphProto &graph,
             std::vector<std::string> input_names, std::unordered_set<std::string> map_inputs,
             std::unordered_set<std::string> sequence_inputs, std::vector<std::string> output_names,
             RuntimeSessionOptions options) {
            new (self) ReferenceEvaluatorRunner(graph, std::move(input_names),
                                                std::move(map_inputs), std::move(sequence_inputs),
                                                std::move(output_names), std::move(options));
          },
          nb::arg("graph"), nb::arg("input_names"), nb::arg("map_inputs"),
          nb::arg("sequence_inputs"), nb::arg("output_names"),
          nb::arg("options") = RuntimeSessionOptions{}, nb::keep_alive<1, 2>())
      .def(
          "__init__",
          [](ReferenceEvaluatorRunner *self, const FunctionProto &function,
             std::vector<std::string> input_names, std::unordered_set<std::string> map_inputs,
             std::unordered_set<std::string> sequence_inputs, std::vector<std::string> output_names,
             RuntimeSessionOptions options) {
            new (self) ReferenceEvaluatorRunner(function, std::move(input_names),
                                                std::move(map_inputs), std::move(sequence_inputs),
                                                std::move(output_names), std::move(options));
          },
          nb::arg("function"), nb::arg("input_names"), nb::arg("map_inputs"),
          nb::arg("sequence_inputs"), nb::arg("output_names"),
          nb::arg("options") = RuntimeSessionOptions{}, nb::keep_alive<1, 2>())
      .def("run", &ReferenceEvaluatorRunner::Run, nb::arg("runtime_context"),
           nb::arg("output_names").none() = nb::none(), nb::arg("feed_inputs"),
           nb::arg("release_intermediates") = true,
           "Runs one inference entirely through the native input/execution/output path.")
      .def("used_kernels", &ReferenceEvaluatorRunner::UsedKernels,
           "Returns the normalized identifiers of the kernels used by the cached session.")
      .def_prop_ro("cpu_execution_policy", &ReferenceEvaluatorRunner::CpuExecutionPolicyRequest,
                   nb::rv_policy::reference_internal, "Requested CPU execution policy.")
      .def_prop_ro("cpu_execution_resolution", &ReferenceEvaluatorRunner::CpuExecutionResolution,
                   nb::rv_policy::reference_internal,
                   "Immutable CPU execution policy resolved for the cached session.")
      .def_prop_ro("cpu_execution_identity", &ReferenceEvaluatorRunner::CpuExecutionIdentity,
                   nb::rv_policy::reference_internal,
                   "Behavior key shared by compatible executor leases.")
      .def_prop_ro("cpu_execution_counters", &ReferenceEvaluatorRunner::CpuExecutionCounters,
                   "Snapshot of optional executor dispatch counters.")
      .def_prop_ro("cpu_executor_instance_id", &ReferenceEvaluatorRunner::CpuExecutorInstanceId,
                   "Process-local identity of the cached session's exact CPU executor.")
      .def("reset", &ReferenceEvaluatorRunner::Reset,
           "Drops the cached execution plan and RuntimeSession so kernels resolve again.");

  // RuntimeParameters — model-independent execution knobs (parallelism, ...).
  nb::class_<RuntimeParameters>(
      rt_mod, "RuntimeParameters",
      "Model-independent execution settings shared across the nodes of a graph "
      "evaluated through :func:`run_node` / :class:`RuntimeSession`. Currently carries only "
      "the requested degree of parallelism, :attr:`num_threads`.")
      .def(nb::init<>())
      .def(nb::init<int32_t>(), nb::arg("num_threads"))
      .def_rw("num_threads", &RuntimeParameters::num_threads,
              "Number of threads used to parallelize the execution of a graph. ``0`` "
              "(default) uses the number of CPU cores, ``1`` disables parallelization, "
              "``> 1`` uses exactly that many worker threads, and any negative value is "
              "treated like ``0``.")
      .def("effective_num_threads", &RuntimeParameters::EffectiveNumThreads,
           "Resolves :attr:`num_threads` to a concrete count: ``0`` and negative values "
           "become the number of CPU cores (falling back to ``1``); every other value is "
           "returned unchanged. The result is always ``>= 1``.")
      .def("is_parallel", &RuntimeParameters::is_parallel,
           "Returns ``True`` when the graph should run with more than one thread, i.e. "
           "when :meth:`effective_num_threads` is greater than ``1``.");

  nb::class_<RawBufferAllocator>(
      rt_mod, "RawBufferAllocator",
      "Abstract allocator interface accepted by :class:`RuntimeContext`.");

  // SimpleRawBufferAllocator — fixed-capacity pool allocator exposing live and
  // peak memory so RuntimeEvent.allocated_bytes / peak_bytes become non-zero.
  nb::class_<SimpleRawBufferAllocator, RawBufferAllocator>(
      rt_mod, "SimpleRawBufferAllocator",
      "Fixed-capacity pool allocator for the runtime's raw buffers. Attach one "
      "to a :class:`RuntimeContext` via the :class:`RuntimeContext` constructor so "
      "the runtime routes tensor storage through it; every recorded "
      ":class:`RuntimeEvent` then carries the allocator's live "
      "(:attr:`RuntimeEvent.allocated_bytes`) and peak "
      "(:attr:`RuntimeEvent.peak_bytes`) memory. ``capacity`` is the maximum "
      "number of buffers that may be alive at the same time.")
      .def(nb::init<size_t>(), nb::arg("capacity"))
      .def_prop_ro("total_allocated_size", &SimpleRawBufferAllocator::TotalAllocatedSize,
                   "Total number of bytes across all currently live buffers.")
      .def_prop_ro("peak_allocated_size", &SimpleRawBufferAllocator::PeakAllocatedSize,
                   "Maximum value ever reached by :attr:`total_allocated_size` since "
                   "construction or the last :meth:`reset_peak`.")
      .def_prop_ro("allocated_count", &SimpleRawBufferAllocator::allocated_count,
                   "Number of buffer slots currently in use.")
      .def_prop_ro("capacity", &SimpleRawBufferAllocator::capacity,
                   "Maximum number of buffers that may be alive at the same time.")
      .def("reset_peak", &SimpleRawBufferAllocator::ResetPeak,
           "Resets the memory peak to the current :attr:`total_allocated_size`.");

  auto execution_arena_class =
      nb::class_<ExecutionArena, RawBufferAllocator>(
          rt_mod, "ExecutionArena",
          "Fixed-slot allocator that retains freed storage and reuses the smallest "
          "sufficient capacity for execution buffers.")
          .def(nb::init<size_t, size_t>(), nb::arg("capacity"),
               nb::arg("retention_cap") = std::numeric_limits<size_t>::max())
          .def_prop_ro("total_allocated_size", &ExecutionArena::TotalAllocatedSize,
                       "Logical bytes held by currently live buffers.")
          .def_prop_ro("peak_allocated_size", &ExecutionArena::PeakAllocatedSize,
                       "Peak logical live-byte count since construction or reset.")
          .def_prop_ro("allocated_count", &ExecutionArena::allocated_count,
                       "Number of currently live buffers.")
          .def_prop_ro("capacity", &ExecutionArena::capacity,
                       "Maximum number of simultaneously live buffers.")
          .def_prop_ro("retained_size", &ExecutionArena::RetainedSize,
                       "Total capacity of free retained buffers.")
          .def_prop_ro("held_size", &ExecutionArena::HeldSize,
                       "Storage capacity of every buffer, live or retained.")
          .def_prop_ro("retained_count", &ExecutionArena::retained_count,
                       "Number of free retained buffers.")
          .def_prop_rw("retention_cap", &ExecutionArena::retention_cap,
                       &ExecutionArena::SetRetentionCap,
                       "Maximum total capacity kept on the retained free lists. Lowering it "
                       "evicts the least-recently-freed buffers until the retained capacity "
                       "fits; live buffers are never evicted.")
          .def("reset_peak", &ExecutionArena::ResetPeak,
               "Resets the memory peak to the current :attr:`total_allocated_size`.")
          .def("trim", &ExecutionArena::Trim,
               "Releases the storage retained by every free buffer and returns the "
               "number of bytes released. Live buffers are left untouched.");
  BindArenaRetention<ExecutionArena>(execution_arena_class);

  auto io_arena_class =
      nb::class_<IOArena, RawBufferAllocator>(
          rt_mod, "IOArena",
          "Fixed-slot allocator for graph outputs and other I/O buffers. It retains "
          "freed storage like :class:`ExecutionArena` and keeps exported NumPy "
          "outputs pinned through reference-counted leases.")
          .def(nb::new_([](size_t capacity, size_t retention_cap) {
                 return IOArena::Create(capacity, retention_cap);
               }),
               nb::arg("capacity"), nb::arg("retention_cap") = std::numeric_limits<size_t>::max())
          .def_prop_ro("total_allocated_size", &IOArena::TotalAllocatedSize,
                       "Logical bytes held by currently live and leased buffers.")
          .def_prop_ro("peak_allocated_size", &IOArena::PeakAllocatedSize,
                       "Peak logical live-byte count since construction or reset.")
          .def_prop_ro("allocated_count", &IOArena::allocated_count,
                       "Number of buffers currently live in the arena, excluding buffers "
                       "pinned by exported leases.")
          .def_prop_ro("leased_count", &IOArena::leased_count,
                       "Number of buffers currently pinned by exported owners.")
          .def_prop_ro("capacity", &IOArena::capacity,
                       "Maximum number of simultaneously live or leased buffers.")
          .def_prop_ro("retained_size", &IOArena::RetainedSize,
                       "Total capacity of free retained buffers.")
          .def_prop_ro("held_size", &IOArena::HeldSize,
                       "Storage capacity of every buffer, live, leased or retained.")
          .def_prop_ro("retained_count", &IOArena::retained_count,
                       "Number of free retained buffers.")
          .def_prop_rw("retention_cap", &IOArena::retention_cap, &IOArena::SetRetentionCap,
                       "Maximum total capacity kept on the retained free lists. Lowering it "
                       "evicts the least-recently-freed buffers until the retained capacity "
                       "fits; live and leased buffers are never evicted.")
          .def("reset_peak", &IOArena::ResetPeak,
               "Resets the memory peak to the current :attr:`total_allocated_size`.")
          .def("trim", &IOArena::Trim,
               "Releases the storage retained by every free buffer and returns the "
               "number of bytes released. Live and leased buffers are left untouched.");
  BindArenaRetention<IOArena>(io_arena_class);

  auto device_arena_class =
      nb::class_<PythonDeviceArena, PyDeviceArena>(
          rt_mod, "DeviceArena",
          "Reusing arena for the memory of one GPU. Subclass it and implement "
          "``allocate_block(nbytes)``, returning a dense CUDA DLPack object of at least "
          "``nbytes`` bytes on the arena device. Implement ``copy_block(destination, source, "
          "nbytes)``, copying the first ``nbytes`` bytes between two objects returned by "
          "``allocate_block``, only if device tensors must be copied. Implement "
          "``fill_block(destination, value, nbytes)`` if device tensors must be filled. "
          "The arena reuses the smallest "
          "retained block that fits and only "
          "calls ``allocate_block`` when none does; released tensors return their block to the "
          "arena. Pass it to :class:`RuntimeContext` as ``device_arena``.")
          .def(
              "__init__",
              [](PythonDeviceArena *self, const std::string &device, size_t retention_cap) {
                const auto resolved = core::symbolic::DeviceFromName(device);
                EXT_ENFORCE_INVALID(core::symbolic::IsGPU(resolved), "DeviceArena: '", device,
                                    "' is not a GPU device (expected 'GPU<index>').");
                new (static_cast<PyDeviceArena *>(self)) PyDeviceArena(resolved, retention_cap);
              },
              nb::arg("device"), nb::arg("retention_cap") = std::numeric_limits<size_t>::max(),
              "Creates an arena for ``device``, for example ``\"GPU0\"``. ``retention_cap`` bounds "
              "the total capacity kept on the free lists.")
          .def("allocate_block", &PythonDeviceArena::allocate_block, nb::arg("nbytes"),
               "Returns a CUDA DLPack object of at least ``nbytes`` bytes. Implemented by "
               "subclasses and called by the arena only.")
          .def("copy_block", &PythonDeviceArena::copy_block, nb::arg("destination"),
               nb::arg("source"), nb::arg("nbytes"),
               "Copies ``nbytes`` bytes between two blocks returned by :meth:`allocate_block`. "
               "Optionally implemented by subclasses and called by the arena only when a device "
               "tensor is copied. The default implementation raises :class:`ValueError`.")
          .def("fill_block", &PythonDeviceArena::fill_block, nb::arg("destination"),
               nb::arg("value"), nb::arg("nbytes"),
               "Fills ``nbytes`` bytes of a block returned by :meth:`allocate_block` with "
               "``value``. "
               "Optionally implemented by subclasses and called by the arena when a device tensor "
               "is "
               "filled. The default implementation raises :class:`ValueError`.")
          .def_prop_ro(
              "device",
              [](const PythonDeviceArena &arena) {
                return core::symbolic::DeviceName(arena.device());
              },
              "Device whose memory the arena manages.")
          .def_prop_ro("total_allocated_size", &PythonDeviceArena::TotalAllocatedSize,
                       "Logical bytes held by currently live tensors.")
          .def_prop_ro("peak_allocated_size", &PythonDeviceArena::PeakAllocatedSize,
                       "Peak logical live-byte count since construction or reset.")
          .def_prop_ro("reserved_size", &PythonDeviceArena::ReservedSize,
                       "Capacity of every block held by the arena, live or retained.")
          .def_prop_ro("retained_size", &PythonDeviceArena::RetainedSize,
                       "Total capacity of free retained blocks.")
          .def_prop_ro("held_size", &PythonDeviceArena::HeldSize,
                       "Storage capacity held for the arena: :attr:`reserved_size` plus "
                       ":meth:`backend_cached_size`.")
          .def("backend_cached_size", &PythonDeviceArena::backend_cached_size,
               "Returns the bytes the backend keeps cached for the arena outside its blocks, such "
               "as a device memory pool. Optionally implemented by subclasses; must not raise. "
               "The default implementation returns ``0``.")
          .def_prop_ro("retained_count", &PythonDeviceArena::retained_count,
                       "Number of free retained blocks.")
          .def_prop_ro("allocated_count", &PythonDeviceArena::allocated_count,
                       "Number of live allocations.")
          .def_prop_ro("block_allocation_count", &PythonDeviceArena::block_allocation_count,
                       "Number of calls to :meth:`allocate_block` since construction.")
          .def_prop_rw("retention_cap", &PythonDeviceArena::retention_cap,
                       &PythonDeviceArena::SetRetentionCap,
                       "Maximum total capacity kept on the retained free lists. Lowering it "
                       "evicts the least-recently-freed blocks until the retained capacity fits.")
          .def("reset_peak", &PythonDeviceArena::ResetPeak,
               "Resets the memory peak to the current :attr:`total_allocated_size`.")
          .def("trim", &PythonDeviceArena::Trim,
               "Returns every free retained block to the backend and returns the number of "
               "bytes released.");
  BindArenaRetention<PythonDeviceArena>(device_arena_class);

  // RuntimeContext exposes names at the Python boundary, independently of slot storage.
  nb::class_<RuntimeContext>(
      rt_mod, "RuntimeContext",
      "Per-invocation runtime state passed to :func:`RunNode` / "
      ":class:`RuntimeSession`. Owns the name-keyed "
      "tensor map carrying graph inputs/initializers and every intermediate value "
      "produced by previously executed nodes.")
      .def(nb::init<>())
      .def(
          "__init__",
          [](RuntimeContext *self, KernelContext kernel_ctx, bool events_enabled, int verbose,
             bool release_intermediates, RawBufferAllocator *allocator,
             RawBufferAllocator *io_allocator, std::optional<std::string> device,
             std::shared_ptr<PythonDeviceArena> device_arena, bool allow_host_tensors) {
            auto resolved_device = core::symbolic::Device::kUndefined;
            if (device) {
              resolved_device = core::symbolic::DeviceFromName(*device);
              EXT_ENFORCE_INVALID(resolved_device != core::symbolic::Device::kUndefined ||
                                      *device == "Undefined",
                                  "RuntimeContext: unknown device '", *device,
                                  "' (expected 'CPU' or 'GPU<index>').");
            }
            EXT_ENFORCE_INVALID(!device_arena || core::symbolic::IsGPU(resolved_device),
                                "RuntimeContext: device_arena requires a GPU device.");
            new (self) RuntimeContext(std::move(kernel_ctx),
                                      core::runtime::RuntimeContextOptions{
                                          .allocator = allocator,
                                          .io_allocator = io_allocator,
                                          .events_enabled = events_enabled,
                                          .verbose = verbose,
                                          .release_intermediates = release_intermediates,
                                          .device = resolved_device,
                                          .device_arena = std::move(device_arena),
                                          .allow_host_tensors = allow_host_tensors,
                                      });
          },
          nb::arg("kernel_ctx") = KernelContext{}, nb::kw_only(), nb::arg("events_enabled") = false,
          nb::arg("verbose") = 0, nb::arg("release_intermediates") = false,
          nb::arg("allocator").none() = nullptr, nb::arg("io_allocator").none() = nullptr,
          nb::arg("device").none() = nb::none(), nb::arg("device_arena").none() = nullptr,
          nb::arg("allow_host_tensors") = false, nb::keep_alive<1, 6>(), nb::keep_alive<1, 7>(),
          "Creates a runtime context. ``device`` selects device-qualified kernels, for example "
          "``\"GPU0\"``. ``device_arena``, a :class:`DeviceArena` for that GPU, keeps every "
          "tensor on the device: outputs and temporaries are allocated from the arena, which "
          "reuses released blocks. Set ``allow_host_tensors=True`` to accept CPU control "
          "tensors and CPU metadata outputs alongside device tensors. No implicit transfers "
          "are performed.")
      .def_prop_ro(
          "device",
          [](const RuntimeContext &rt) { return core::symbolic::DeviceName(rt.device()); },
          "Execution device name, such as ``\"CPU\"`` or ``\"GPU0\"``.")
      .def(
          "allocate_device_tensor",
          [](RuntimeContext &rt, int32_t data_type, std::vector<int64_t> dims) {
            EXT_ENFORCE_INVALID(rt.device_arena() != nullptr,
                                "RuntimeContext.allocate_device_tensor requires a device "
                                "arena.");
            const Shape shape(dims);
            const int64_t count = shape.product(0, shape.size(), "allocate_device_tensor");
            return rt.MakeTemporaryTensor(data_type, shape,
                                          core::runtime::PackedByteSize(data_type, count));
          },
          nb::arg("data_type"), nb::arg("shape"),
          "Allocates an uninitialized tensor from the context's device arena. Export it "
          "with ``torch.from_dlpack`` to write a kernel result in place.")
      .def_prop_ro(
          "device_arena_retention",
          [](const RuntimeContext &rt) {
            EXT_ENFORCE_INVALID(rt.device_arena() != nullptr,
                                "RuntimeContext.device_arena_retention requires a device arena.");
            const auto &arena = *rt.device_arena();
            return nb::make_tuple(
                std::string(core::runtime::ArenaRetentionName(arena.retention_policy())),
                arena.retention_cap());
          },
          "``(policy, retention_cap)`` of the context's device arena, including a native "
          "arena created outside Python. See :meth:`DeviceArena.set_retention_policy`.")
      .def(
          "set_device_arena_retention",
          [](RuntimeContext &rt, const std::string &policy, size_t retention_cap) {
            EXT_ENFORCE_INVALID(rt.device_arena() != nullptr,
                                "RuntimeContext.set_device_arena_retention requires a device "
                                "arena.");
            rt.device_arena()->SetRetentionPolicy(core::runtime::ParseArenaRetention(policy),
                                                  retention_cap);
          },
          nb::arg("policy"), nb::arg("retention_cap") = 0,
          "Selects the retention policy of the context's device arena, including a native "
          "arena created outside Python. See :meth:`DeviceArena.set_retention_policy`.")
      .def_prop_ro(
          "execution_allocator",
          [](RuntimeContext &rt) -> RawBufferAllocator * { return rt.execution_allocator(); },
          nb::rv_policy::reference_internal,
          "Allocator used for run-local intermediates and workspaces.")
      .def_prop_ro(
          "io_allocator",
          [](RuntimeContext &rt) -> RawBufferAllocator * { return rt.io_allocator(); },
          nb::rv_policy::reference_internal,
          "Allocator used for declared graph outputs when supplied.")
      .def_prop_ro(
          "events_enabled", [](const RuntimeContext &rt) { return rt.events_enabled(); },
          "When ``True``, :func:`set` / :func:`put` / :func:`remove` and "
          ":func:`run_node` record events (incl. clock reads and value decoding), "
          "and kernels record persistent-storage allocation/copy/reuse audit events. "
          "Default is ``False`` for maximum throughput; enable only when profiling "
          "is required.")
      .def_prop_ro(
          "verbose", [](const RuntimeContext &rt) { return rt.verbose(); },
          "Verbosity level used by :func:`run_node` to print execution progress to "
          "``stdout`` while the graph runs. ``0`` disables printing.")
      .def_prop_rw(
          "release_intermediates",
          [](const RuntimeContext &rt) { return rt.release_intermediates(); },
          [](RuntimeContext &rt, bool v) { rt.set_release_intermediates(v); },
          "When ``True``, :class:`RuntimeSession` (used to run any node list, including "
          "a whole model's graph) remove an intermediate tensor (or sequence) from the runtime "
          "context as soon as the last node that references it has finished — emitting a "
          "``kRemove`` event when :attr:`events_enabled` is ``True``. Graph / function "
          "outputs and names already present in the context before the run are always "
          "preserved. Default is ``False`` so that intermediate values stay observable "
          "after the run.")
      .def_prop_ro(
          "kernel_ctx", [](RuntimeContext &rt) -> KernelContext & { return rt.kernel_ctx(); },
          nb::rv_policy::reference_internal, "Kernel construction context (opset).")
      .def_prop_ro("kernel_usage_enabled", &RuntimeContext::kernel_usage_enabled,
                   "Whether backend kernel usage recording is enabled.")
      .def_prop_ro("dim_hint_overflows", &RuntimeContext::dim_hint_overflows,
                   "Number of observed tensor axes above their advisory maxima.")
      .def_prop_ro("dim_preallocated_bytes", &RuntimeContext::dim_preallocated_bytes,
                   "Largest buffer warmed by dimension-based planning.")
      .def("set_kernel_usage_enabled", &RuntimeContext::set_kernel_usage_enabled,
           nb::arg("enabled"),
           "Enables or disables backend kernel usage recording without clearing "
           "existing entries.")
      .def("get_kernel_usage", &RuntimeContext::GetKernelUsage,
           "Returns an independent snapshot of recorded backend kernel names.")
      .def("clear_kernel_usage", &RuntimeContext::ClearKernelUsage,
           "Clears recorded backend kernel names without disabling recording.")
      .def("has", nb::overload_cast<const std::string &>(&RuntimeContext::Has, nb::const_),
           nb::arg("name"), "Returns ``True`` if a tensor named ``name`` is currently held.")
      .def("remove", nb::overload_cast<const std::string &>(&RuntimeContext::Remove),
           nb::arg("name"),
           "Removes any value stored under ``name``. Returns ``True`` if "
           "an entry was erased.")
      .def(
          "set",
          [](RuntimeContext &rt, const std::string &name, const Tensor &tensor,
             const std::string &kind) {
            // Device tensors share their storage with the Python object instead of copying VRAM.
            rt.Set(name, tensor.is_device_resident() ? tensor.BorrowView() : Tensor(tensor),
                   ParseRuntimeEventKind(kind));
          },
          nb::arg("name"), nb::arg("tensor"), nb::arg("kind") = "input",
          "Inserts ``tensor`` under ``name``. Raises if any value category already uses the name. "
          "Records an ``add`` event in :func:`events` with the supplied ``kind`` "
          "(default ``\"input\"``). Device tensors are shared without copying.")
      .def(
          "put",
          [](RuntimeContext &rt, const std::string &name, const Tensor &tensor,
             const std::string &kind) {
            rt.Put(name, tensor.is_device_resident() ? tensor.BorrowView() : Tensor(tensor),
                   ParseRuntimeEventKind(kind));
          },
          nb::arg("name"), nb::arg("tensor"), nb::arg("kind") = "intermediate",
          "Stores a tensor under ``name``, replacing any previous category. Records an ``add`` "
          "or ``replace`` event in :func:`events` with the supplied ``kind`` "
          "(default ``\"intermediate\"``). Device tensors are shared without copying.")
      .def(
          "get",
          [](RuntimeContext &rt, const std::string &name) -> Tensor & { return rt.Get(name); },
          nb::arg("name"), nb::rv_policy::reference_internal,
          "Returns the tensor stored under ``name``. Raises if absent.")
      .def(
          "names",
          [](const RuntimeContext &rt) {
            std::vector<std::string> out;
            for (uint32_t slot = 0; slot < rt.value_slot_count(); ++slot)
              if (rt.Has(slot))
                out.push_back(rt.ValueName(slot));
            return out;
          },
          "Returns the list of tensor names currently held by the context.")
      .def("has_sequence",
           nb::overload_cast<const std::string &>(&RuntimeContext::HasSequence, nb::const_),
           nb::arg("name"),
           "Returns ``True`` if a sequence named ``name`` is currently held by the context.")
      .def(
          "sequence_names",
          [](const RuntimeContext &rt) {
            std::vector<std::string> out;
            for (uint32_t slot = 0; slot < rt.value_slot_count(); ++slot)
              if (rt.HasSequence(slot))
                out.push_back(rt.ValueName(slot));
            return out;
          },
          "Returns the list of sequence names currently held by the context.")
      .def(
          "get_sequence",
          [](const RuntimeContext &rt, const std::string &name) {
            const Tensors &values = rt.GetSequence(name).values;
            return std::vector<Tensor>(values.begin(), values.end());
          },
          nb::arg("name"),
          "Returns the tensors in the sequence stored under ``name`` as a list of "
          ":class:`Tensor` objects. Raises ``std::out_of_range`` if absent.")
      .def(
          "put_sequence",
          [](RuntimeContext &rt, const std::string &name, std::vector<const Tensor *> elements) {
            // Copies happen here rather than in nanobind's noexcept list conversion
            // because a device tensor copy may throw.
            std::vector<Tensor> values = CopyTensorList(elements, "put_sequence");
            // The element type is shared by every tensor of a sequence; infer it
            // from the first element and fall back to ``UNDEFINED`` (``0``) for an
            // empty sequence.
            int32_t elem_type = values.empty() ? 0 : static_cast<int32_t>(values.front().data_type);
            rt.PutSequence(name, Sequence(elem_type, std::move(values)));
          },
          nb::arg("name"), nb::arg("values"),
          "Inserts or overwrites the sequence stored under ``name`` from a list of "
          ":class:`Tensor` objects. The sequence element type is inferred from the "
          "first tensor (``UNDEFINED`` when the list is empty).")
      .def("has_map", nb::overload_cast<const std::string &>(&RuntimeContext::HasMap, nb::const_),
           nb::arg("name"),
           "Returns ``True`` if a map named ``name`` is currently held by the context.")
      .def(
          "get_value",
          [](RuntimeContext &rt, const std::string &name) {
            if (rt.Has(name))
              return FeedbackValueToPython(RuntimeValue(
                  rt.Get(name).borrowed_owner().use_count() != 0 ? rt.Get(name).BorrowView()
                                                                 : rt.Get(name).ToOwned()));
            return FeedbackValueToPython(rt.GetValue(name), rt.struct_type_catalogue());
          },
          nb::arg("name"),
          "Returns the current tensor, struct or encoded value as a read-only value, "
          "sharing existing owners or copying "
          "unretained tensor storage without modifying its source.")
      .def(
          "put_value",
          [](RuntimeContext &rt, const std::string &name, nb::handle value) {
            rt.PutValue(name, FeedbackValueFromPython(name, value));
          },
          nb::arg("name"), nb::arg("value"),
          "Stores an owning tensor, struct or encoded value, replacing any previous category.")
      .def(
          "map_names",
          [](const RuntimeContext &rt) {
            std::vector<std::string> out;
            for (uint32_t slot = 0; slot < rt.value_slot_count(); ++slot)
              if (rt.HasMap(slot))
                out.push_back(rt.ValueName(slot));
            return out;
          },
          "Returns the list of map names currently held by the context.")
      .def(
          "put_map",
          [](RuntimeContext &rt, const std::string &name, nb::dict d) {
            int64_t n = static_cast<int64_t>(d.size());
            if (n == 0) {
              // Empty dict: store an empty map with default-constructed tensors.
              rt.PutMap(name, Map(Tensor{}, Tensor{}));
              return;
            }
            auto it = d.begin();
            nb::handle first_key = (*it).first;
            nb::handle first_val = (*it).second;

            // Detect key and value scalar types from the first entry.
            // In Python, bool is a subclass of int, so exclude it explicitly.
            bool str_keys = nb::isinstance<nb::str>(first_key);
            bool int_keys = nb::isinstance<nb::int_>(first_key) &&
                            !nb::isinstance<nb::bool_>(first_key) &&
                            !nb::isinstance<nb::float_>(first_key);
            bool str_vals = nb::isinstance<nb::str>(first_val);
            bool float_vals = nb::isinstance<nb::float_>(first_val);
            bool int_vals = nb::isinstance<nb::int_>(first_val) &&
                            !nb::isinstance<nb::bool_>(first_val) &&
                            !nb::isinstance<nb::float_>(first_val);

            if (!str_keys && !int_keys) {
              throw std::invalid_argument(
                  "put_map: unsupported key type in dict - keys must be int or str scalars.");
            }
            if (!str_vals && !float_vals && !int_vals) {
              throw std::invalid_argument(
                  "put_map: unsupported value type in dict - values must be "
                  "int, float, or str scalars (all entries must share the same type).");
            }

            // Allocate storage and iterate once to populate both keys and values.
            std::vector<std::string> str_key_buf, str_val_buf;
            std::vector<int64_t> int_key_buf, int_val_buf;
            std::vector<float> float_val_buf;

            if (str_keys)
              str_key_buf.reserve(static_cast<size_t>(n));
            else
              int_key_buf.reserve(static_cast<size_t>(n));
            if (str_vals)
              str_val_buf.reserve(static_cast<size_t>(n));
            else if (float_vals)
              float_val_buf.reserve(static_cast<size_t>(n));
            else
              int_val_buf.reserve(static_cast<size_t>(n));

            for (auto [k, v] : d) {
              if (str_keys)
                str_key_buf.push_back(nb::cast<std::string>(k));
              else
                int_key_buf.push_back(nb::cast<int64_t>(k));
              if (str_vals)
                str_val_buf.push_back(nb::cast<std::string>(v));
              else if (float_vals)
                float_val_buf.push_back(nb::cast<float>(v));
              else
                int_val_buf.push_back(nb::cast<int64_t>(v));
            }

            Tensor keys_t = str_keys ? Tensor::FromStrings({n}, str_key_buf)
                                     : Tensor::FromInt64({n}, int_key_buf);
            Tensor vals_t = str_vals     ? Tensor::FromStrings({n}, str_val_buf)
                            : float_vals ? Tensor::FromFloat({n}, float_val_buf)
                                         : Tensor::FromInt64({n}, int_val_buf);

            rt.PutMap(name, Map(std::move(keys_t), std::move(vals_t)));
          },
          nb::arg("name"), nb::arg("d"),
          "Inserts or overwrites the map stored under ``name`` from a Python ``dict``. "
          "Keys must be ``int`` or ``str`` scalars; values must be ``int``, ``float``, or "
          "``str`` scalars (all entries must share the same key type and value type). "
          "An empty dict stores a map with empty tensors. "
          "The map key/value types are inferred from the first dict entry.")
      .def(
          "events",
          [](const RuntimeContext &rt) {
            // Returns a copy of the append-only log as a list of
            // :class:`RuntimeEvent` instances. Use :meth:`RuntimeEvent.as_dict`
            // to materialise an individual entry as a plain ``dict`` (e.g.
            // for serialisation or tabular rendering).
            return rt.events();
          },
          "Returns the append-only log of tensor map mutations, node dispatches "
          "and persistent-storage audits "
          "as a list of :class:`RuntimeEvent` instances. Each entry carries "
          "``action`` (:class:`RuntimeEventAction` enum), ``kind`` "
          "(``\"unknown\"`` / ``\"initializer\"`` / ``\"input\"`` / "
          "``\"intermediate\"`` / ``\"output\"``), ``timestamp_ns`` "
          "(``int`` nanoseconds since the Unix epoch), ``name``, ``data_type`` "
          "(``TensorProto.DataType`` integer), ``shape``, ``value_count``, and "
          "the first ``value_count`` element values from the tensor (``values`` "
          "for numeric dtypes, ``string_values`` for ``STRING``). The value "
          "buffer is fixed-size (capped at 8 entries); for tensors with more "
          "than 8 elements only the first 8 are kept, ``data_type`` is set to "
          "``-1`` and ``shape`` is empty to signal the truncated payload. Node "
          "dispatch events also identify the exact process-local CPU executor and "
          "its effective participants. Persistent-storage events carry read-only "
          "``storage_*`` fields describing allocation, copying and reuse; "
          "they are recorded only when :attr:`events_enabled` is true. Call "
          ":meth:`RuntimeEvent.as_dict` to convert an individual entry to a "
          "plain Python ``dict``. Child contexts record directly in the same log. "
          "Reads require that no related context is recording or clearing events.")
      .def("clear_events", &RuntimeContext::ClearEvents,
           "Empties the shared event log for this context and its children without "
           "otherwise touching their tensor maps.")
      .def("clear", &RuntimeContext::Clear,
           "Resets the per-invocation state so the context can be reused for a fresh "
           "run: clears all value stores and the event log, and resets "
           "the current node index. The kernel context, registered model-local "
           "functions and custom kernels, the cached execution plans and the "
           ":attr:`events_enabled` / :attr:`release_intermediates` settings are "
           "preserved, so the execution-plan cache is amortised across repeated runs "
           "of the same model.")
      .def(
          "register_custom_kernel",
          [](RuntimeContext &rt, const std::string &domain, const std::string &op_type,
             nb::callable fn, bool with_opset) {
            rt.RegisterCustomKernel(domain, op_type, PythonCustomKernel(std::move(fn), with_opset));
          },
          nb::arg("domain"), nb::arg("op_type"), nb::arg("fn"), nb::kw_only(),
          nb::arg("with_opset") = false,
          "Registers a custom kernel for ``(domain, op_type)``. The empty domain "
          "is normalised to ``ai.onnx``. ``fn`` is a Python callable invoked as "
          "``fn(node, ctx)`` where ``node`` is the :class:`NodeProto` being "
          "dispatched and ``ctx`` is this :class:`RuntimeContext`. The callable "
          "receives the effective per-node opset version as a third argument "
          "when ``with_opset=True``, using the owning model or function's imports. "
          "The callable must read its inputs from ``ctx`` (via :meth:`get` / :meth:`get_sequence`) "
          "and write its outputs back into ``ctx`` (via :meth:`put` / "
          ":meth:`put_sequence`) under the names declared by ``node.output``. "
          "Custom kernels override any built-in entry with the same key, but "
          "model-local functions and the built-in control-flow operators "
          "(``If``, ``Loop``, ``Scan``, ``SequenceMap``) still take precedence. "
          "Registration creates a factory; each resolved node owns one callback "
          "adapter for the session lifetime, including across input shape changes. "
          "Replacement or removal affects future resolutions only.")
      .def("unregister_custom_kernel", &RuntimeContext::UnregisterCustomKernel, nb::arg("domain"),
           nb::arg("op_type"),
           "Removes a custom kernel registration for ``(domain, op_type)``. "
           "The empty domain is normalised to ``ai.onnx``. Returns ``True`` "
           "when an entry was removed.")
      .def("clear_custom_kernels", &RuntimeContext::ClearCustomKernels,
           "Removes every custom kernel registration from the runtime context.")
      .def(
          "get_execution_plan",
          [](RuntimeContext &rt, const GraphProto &graph) -> const ExecutionPlan & {
            return rt.GetExecutionPlan(graph);
          },
          nb::arg("graph"), nb::rv_policy::reference_internal, nb::keep_alive<1, 2>(),
          "Returns the cached :class:`ExecutionPlan` for ``graph``, building it on "
          "first use. The plan is keyed by the identity of ``graph`` and reused "
          "across subsequent runs of the same model, so the analysis is paid only "
          "once for the lifetime of this :class:`RuntimeContext`. This binding keeps "
          "``graph`` alive for at least as long as ``self``, since the cached plan "
          "holds non-owning pointers into it beyond the lifetime of the returned "
          "wrapper.")
      .def(
          "get_execution_plan",
          [](RuntimeContext &rt, const FunctionProto &func) -> const ExecutionPlan & {
            return rt.GetExecutionPlan(func);
          },
          nb::arg("func"), nb::rv_policy::reference_internal, nb::keep_alive<1, 2>(),
          "Returns the cached :class:`ExecutionPlan` for ``func``, building it on "
          "first use. Same caching semantics as the ``GraphProto`` overload — the "
          "structural keep set consists of the function's declared inputs and "
          "outputs. This binding keeps ``func`` alive for at least as long as "
          "``self``, for the same reason as the ``graph`` overload.")
      .def("clear_execution_plans", &RuntimeContext::ClearExecutionPlans,
           "Clears every cached :class:`ExecutionPlan`. Useful when the owning model "
           "has been mutated in place (rare).")
      .def_static(
          "collect_external_inputs",
          [](nb::handle nodes) {
            return WithNodeList(nodes, [](const utils::RepeatedProtoField<NodeProto> &typed_nodes) {
              return core::runtime::RuntimeSession::CollectExternalInputs(typed_nodes);
            });
          },
          nb::arg("nodes"),
          "Returns the list of input names referenced by ``nodes`` that are not "
          "produced as outputs by any node in the same list. Names captured by "
          "subgraph attributes (``GRAPH`` / ``GRAPHS``) are inspected recursively: "
          "for every subgraph, names read by its nodes that are neither produced "
          "inside the subgraph (formal inputs, initializers, intermediate node "
          "outputs) nor produced by the outer ``nodes`` are appended. The returned "
          "list preserves first-seen order and contains no duplicates; empty input "
          "names (optional inputs left unbound) are skipped.");

  // Top-level run helper. Only single-node dispatch (``run_node``) is
  // exposed as a standalone helper; running any node list (a bare graph, a
  // function body, or a whole model's graph) is done by building an
  // :class:`ExecutionPlan` (via :func:`RuntimeContext.get_execution_plan`)
  // and driving it through a :class:`RuntimeSession`. For a ``ModelProto``,
  // call :func:`register_model_functions` first so nodes referring to
  // model-local functions resolve correctly.
  rt_mod.def(
      "run_node",
      [](const NodeProto &node, RuntimeContext &rt) { core::runtime::RunNode(node, rt); },
      nb::arg("node"), nb::arg("rt"),
      "Runs the kernel registered for ``node`` and stores its outputs in ``rt``. "
      "``rt`` must already contain entries for every input referenced by ``node``; "
      "on return it also contains entries for every output declared by ``node``.");

  rt_mod.def(
      "register_model_functions",
      [](const ModelProto &model, RuntimeContext &rt) {
        core::runtime::RegisterModelFunctions(model, rt);
      },
      nb::arg("model"), nb::arg("rt"), nb::keep_alive<2, 1>(),
      "Registers every ``FunctionProto`` in ``model.functions`` in ``rt``'s "
      "function registry so nodes referring to model-local functions by "
      "``(domain, op_type, overload)`` are dispatched transparently. Call this "
      "once before building ``model.graph``'s :class:`ExecutionPlan` and driving "
      "it through a :class:`RuntimeSession`. Keeps ``model`` alive for at least "
      "as long as ``rt``, since ``rt`` stores non-owning pointers into it.");

  rt_mod.def(
      "run_model",
      [](const ModelProto &model, std::vector<std::pair<std::string, const Tensor *>> inputs,
         int verbose) {
        std::vector<const Tensor *> values;
        values.reserve(inputs.size());
        for (const auto &input : inputs)
          values.push_back(input.second);
        std::vector<Tensor> copies = CopyTensorList(values, "run_model");
        core::runtime::NamedTensors named;
        named.reserve(inputs.size());
        for (size_t i = 0; i < inputs.size(); ++i)
          named.emplace_back(inputs[i].first, std::move(copies[i]));
        Tensors outputs = core::runtime::RunModel(model, std::move(named), verbose);
        std::vector<Tensor> results;
        results.reserve(outputs.size());
        for (Tensor &t : outputs)
          results.push_back(std::move(t));
        return results;
      },
      nb::arg("model"), nb::arg("inputs"), nb::arg("verbose") = 0,
      "Runs ``model``'s graph end-to-end and returns its outputs as :class:`Tensor` "
      "objects, in the graph's declared output order. ``inputs`` is a list of "
      "``(name, tensor)`` pairs, each binding a :class:`Tensor` to the graph input "
      "``name`` it feeds. This convenience helper "
      "derives the default-domain opset from ``model.opset_import``, registers every "
      "model-local function, seeds the graph's initializers, builds a "
      ":class:`RuntimeSession` over ``model.graph`` and runs it once. The returned "
      "tensors own their bytes, so they remain valid after ``model`` is released.");

  rt_mod.def(
      "tensor_from_proto",
      [](const TensorProto &tp) {
        // ``TensorFromProto`` returns a borrowed (zero-copy) view into
        // ``tp.raw_data()`` when raw data is used. That view becomes
        // dangling as soon as ``tp`` is garbage-collected on the Python
        // side, so we materialize an owned ``Tensor`` here.
        Tensor t = core::runtime::TensorFromProto(tp);
        if (t.data.empty() && t.size_bytes() > 0) {
          core::runtime::RawByteBuffer owned(t.bytes(), t.bytes() + t.size_bytes());
          return Tensor::FromRawBytes(t.data_type, t.shape, std::move(owned));
        }
        return t;
      },
      nb::arg("tp"),
      "Converts a ``TensorProto`` to a :class:`Tensor`. Supports all numeric data "
      "types stored either in the typed repeated fields or in the raw little-endian "
      "``raw_data`` field; ``STRING`` tensors are read from ``string_data``. The "
      "returned tensor owns its bytes, so it remains valid after ``tp`` is "
      "garbage-collected.");

  rt_mod.def(
      "tensor_to_proto",
      [](const Tensor &t, const std::string &name) {
        // Materializes a ``TensorProto`` from a runtime ``Tensor``. For the
        // raw-data path the proto's ``raw_data`` borrows the tensor's byte
        // buffer (zero-copy) instead of copying it; ``nb::keep_alive<0, 1>``
        // ties the source tensor's lifetime to the returned proto so the
        // borrowed view never dangles.
        TensorProto tp;
        if (!name.empty())
          tp.set_name(name);
        tp.set_data_type(t.data_type);
        tp.ref_dims().reserve(t.shape.size());
        for (int64_t d : t.shape)
          tp.ref_dims().push_back(static_cast<uint64_t>(d));
        if (static_cast<TensorProto::DataType>(t.data_type) == TensorProto::DataType::STRING) {
          tp.ref_string_data().reserve(t.AsStrings().size());
          for (const std::string &s : t.AsStrings())
            tp.add_string_data(utils::String(s));
        } else {
          // ``assign_borrowed`` stores a non-owning view over the tensor's
          // bytes; ``nb::keep_alive<0, 1>`` (below) keeps the source tensor
          // alive for the proto's lifetime so the view never dangles.
          tp.ref_raw_data().assign_borrowed(t.bytes(), t.size_bytes());
        }
        return tp;
      },
      nb::keep_alive<0, 1>(), nb::arg("t"), nb::arg("name") = "",
      "Converts a runtime :class:`Tensor` to a ``TensorProto``. For non-``STRING`` "
      "tensors the proto's ``raw_data`` borrows the tensor's byte buffer (zero-copy); "
      "the source tensor is kept alive for the lifetime of the returned proto so the "
      "borrowed view never dangles. ``STRING`` tensors are written to ``string_data``. ``name`` "
      "sets the proto name when not empty.");

  rt_mod.def(
      "tensor_to_numpy",
      [](nb::handle t_obj, bool steal) {
        // Builds a 1-D ``uint8`` NumPy array over the tensor's raw byte buffer.
        //
        // By default (``steal=False``) the array borrows the bytes (no copy)
        // and keeps the source tensor (``t_obj``) alive for as long as the view
        // lives, so the borrowed span never dangles.
        //
        // When ``steal=True`` *and* the tensor owns its bytes inline (an
        // canonical raw-byte buffer that is neither allocator-backed nor a
        // borrowed span) the buffer's ownership is transferred to NumPy: the
        // byte vector is moved into a capsule that frees it when the array (and
        // any array derived from it) is garbage-collected. This DLPack-style
        // hand-off lets a runtime graph producing owned outputs be released
        // while the arrays live on, at the cost of emptying the source tensor.
        // Stealing is skipped for allocator-backed tensors (their bytes belong
        // to the allocator pool and must be returned to it) and for borrowed
        // views (they reference external memory), which fall back to borrowing.
        Tensor &t = nb::cast<Tensor &>(t_obj);
        EXT_ENFORCE_INVALID(
            !(static_cast<TensorProto::DataType>(t.data_type) == TensorProto::DataType::STRING),
            "tensor_to_numpy: STRING tensors have no raw byte buffer; use "
            "tensor_to_proto instead.");
        const size_t n = t.size_bytes();
        // Inline-owned when there is no allocator backing and ``bytes()``
        // resolves to the inline ``data`` buffer (borrowed tensors keep
        // ``data`` empty and read from an external span instead).
        if (steal && !t.has_allocation() && n > 0 && t.bytes() == t.data.data()) {
          auto *owned = new core::runtime::RawByteBuffer(t.data.release());
          nb::capsule owner(owned, [](void *p) noexcept {
            delete static_cast<core::runtime::RawByteBuffer *>(p);
          });
          return nb::ndarray<nb::numpy, const uint8_t, nb::ndim<1>>(owned->data(), {n}, owner);
        }
        return nb::ndarray<nb::numpy, const uint8_t, nb::ndim<1>>(t.bytes(), {n}, t_obj);
      },
      nb::arg("t"), nb::arg("steal") = false,
      "Returns a 1-D ``uint8`` NumPy array over the runtime tensor's raw "
      "little-endian byte buffer. By default the array is a zero-copy view whose "
      "source tensor is kept alive for the lifetime of the returned array (it is "
      "the array's ``base``) so the borrowed view never dangles. When ``steal`` is "
      "``True`` and the tensor owns its bytes inline (not allocator-backed and not "
      "a borrowed view), the buffer's ownership is transferred to NumPy "
      "(DLPack-style) — the array owns the bytes through a capsule, the source "
      "tensor is emptied, and it is no longer kept alive. Callers reinterpret the "
      "bytes via ``ndarray.view(dtype).reshape(shape)``. ``STRING`` tensors have no "
      "raw buffer and must go through :func:`tensor_to_proto`.");

  rt_mod.def(
      "tensor_from_numpy",
      [](int32_t data_type, std::vector<int64_t> shape,
         nb::ndarray<const uint8_t, nb::ndim<1>, nb::c_contig> raw, bool copy) {
        // Converts a contiguous NumPy uint8 buffer into a runtime tensor.
        // ``copy=True`` preserves the existing behaviour: bytes are copied
        // into owned tensor storage. ``copy=False`` builds a borrowed tensor
        // view over the NumPy memory (zero-copy); ``keep_alive<0, 3>`` below
        // guarantees the source array outlives the returned tensor.
        const uint8_t *ptr = raw.data();
        size_t n = raw.shape(0);
        if (!copy) {
          return Tensor::Borrow(data_type, std::move(shape), ptr, n);
        }
        core::runtime::RawByteBuffer owned(ptr, ptr + n);
        return Tensor::FromRawBytes(data_type, std::move(shape), std::move(owned));
      },
      nb::keep_alive<0, 3>(), nb::arg("data_type"), nb::arg("shape"), nb::arg("raw"),
      nb::arg("copy") = true,
      "Constructs a :class:`Tensor` from raw element bytes in a contiguous 1-D "
      "``uint8`` NumPy array with an explicit ONNX data type. When ``copy=True`` "
      "(default), bytes are copied into owned tensor storage. When ``copy=False``, "
      "the tensor borrows the NumPy buffer (zero-copy). Use this overload for "
      "bfloat16, float8, and sub-byte packed types.");

  // --- global (process-wide) custom kernels -------------------------------
  // Module-level counterparts of RuntimeContext.register_custom_kernel that
  // install a kernel once for *every* RuntimeContext instead of a single one.
  rt_mod.def(
      "register_custom_kernel",
      [](const std::string &domain, const std::string &op_type, nb::callable fn) {
        core::runtime::RegisterGlobalCustomKernel(domain, op_type,
                                                  PythonCustomKernel(std::move(fn)));
      },
      nb::arg("domain"), nb::arg("op_type"), nb::arg("fn"),
      "Registers a process-wide (global) custom kernel for ``(domain, op_type)``. "
      "Unlike :meth:`RuntimeContext.register_custom_kernel`, which affects a single "
      "context, a global kernel is picked up by every :class:`RuntimeContext`. The "
      "empty domain is normalised to ``ai.onnx``. ``fn`` is a Python callable "
      "invoked as ``fn(node, ctx)`` (see "
      ":meth:`RuntimeContext.register_custom_kernel`). A per-context registration "
      "for the same key overrides the global one; both override any built-in entry, "
      "but model-local functions and the built-in control-flow operators (``If``, "
      "``Loop``, ``Scan``, ``SequenceMap``) still take precedence. Like local "
      "registrations, callbacks are adapted to session-owned kernels; replacement "
      "or removal affects future resolutions only.");
  rt_mod.def("unregister_custom_kernel", &core::runtime::UnregisterGlobalCustomKernel,
             nb::arg("domain"), nb::arg("op_type"),
             "Removes a process-wide custom kernel registration for "
             "``(domain, op_type)``. The empty domain is normalised to ``ai.onnx``. "
             "Returns ``True`` when an entry was removed.");
  rt_mod.def("clear_custom_kernels", &core::runtime::ClearGlobalCustomKernels,
             "Removes every process-wide custom kernel registration.");
  nb::module_::import_("atexit").attr("register")(rt_mod.attr("clear_custom_kernels"));
  onnxpy_callbacks::InstallExitHook();
  AddOnnxPyCompressedTensors(rt_mod);
  AddOnnxPyGguf(rt_mod);
}
