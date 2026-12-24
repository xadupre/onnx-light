// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <nanobind/nanobind.h>

#include "_onnxpy_device.h"
#include "_onnxpy_dlpack.h"
#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/runtime/kernels/random.h"
#include "onnx_core/runtime/memory/simple_tensor.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <nanobind/ndarray.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <regex>
#include <stdexcept>
#include <vector>

namespace nb = nanobind;
using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::DataSet;
using core::backend_test::TestCase;
using core::backend_test::TestCaseKind;
using core::backend_test::TestCaseKindName;
using core::backend_test::TestCaseTag;
using core::backend_test::TestCaseTagName;
using core::backend_test::TestMode;
using core::runtime::Map;
using core::runtime::Tensor;

void AddOnnxPyBackend(nb::module_ &m);
void AddOnnxPyBackendTest(nb::module_ &m);

namespace {

/// Builds a zero-copy DLPack-capable ``nb::ndarray`` view over ``owner``'s
/// element bytes. ``owner`` is the Python ``Tensor`` wrapper; passing it as the
/// array owner keeps the source tensor alive for as long as the view lives. The
/// view is read-only because the tensor's byte buffer is logically immutable
/// (and may be a borrowed/non-owning span).
nb::object MakeTensorNdarray(nb::handle owner) {
  const Tensor &t = nb::cast<const Tensor &>(owner);
  nb::dlpack::dtype dtype = DLPackDtypeFromOnnx(t.data_type);
  std::vector<size_t> shape;
  shape.reserve(t.shape.size());
  for (size_t i = 0; i < t.shape.size(); ++i) {
    int64_t dim = t.shape[i];
    EXT_ENFORCE_INVALID(dim >= 0, "Tensor.__dlpack__: shape dimension at index ", i,
                        " must be non-negative, got ", dim);
    // Compare in a fixed unsigned width so 32-bit ``size_t`` platforms reject
    // large ``int64_t`` dimensions before any narrowing conversion occurs.
    EXT_ENFORCE_INVALID(static_cast<uint64_t>(dim) <= std::numeric_limits<size_t>::max(),
                        "Tensor.__dlpack__: shape dimension at index ", i,
                        " does not fit in the platform size type, got ", dim);
    shape.push_back(static_cast<size_t>(dim));
  }
  nb::ndarray<nb::ro> array(t.bytes(), shape.size(), shape.data(), owner,
                            /*strides=*/nullptr, dtype, nb::device::cpu::value, /*device_id=*/0);
  return nb::cast(std::move(array));
}

} // namespace

NB_MODULE(_onnxpybackend, m) {
  m.doc() = "onnx_light backend bindings: deterministic pseudo-random helpers and "
            "ONNX backend-test case utilities.";

  AddOnnxPyBackendTest(m);
}

void AddOnnxPyBackendTest(nb::module_ &m) {
  // -----------------------------------------------------------------------
  // Submodule `backend_test`
  // Exposes the C++-implemented backend test node cases.
  // -----------------------------------------------------------------------
  auto bt_mod = m.def_submodule("backend_test");
  bt_mod.doc() = "C++-generated backend test node cases (mirrors the data model used by "
                 "onnx_light.backend.test.case).";

  nb::class_<Tensor>(bt_mod, "Tensor",
                     "A runtime tensor used by C++ backend test cases. Distinct from "
                     "TensorProto: stores raw little-endian row-major bytes.")
      .def(nb::init<>())
      .def_rw("data_type", &Tensor::data_type)
      .def_prop_rw(
          "shape", [](const Tensor &t) -> std::vector<int64_t> { return t.shape; },
          [](Tensor &t, std::vector<int64_t> s) { t.shape = std::move(s); },
          "Tensor shape as a list of ``int64`` dimension values.")
      .def("element_count", &Tensor::element_count)
      .def("element_size", &Tensor::element_size)
      .def(
          "raw_data", [](const Tensor &t) { return nb::bytes(t.bytes(), t.size_bytes()); },
          "Returns the raw element bytes as a Python ``bytes`` object.")
      .def(
          "string_data", [](const Tensor &t) { return t.string_data; },
          "Returns the string element values (only populated when "
          "``data_type == TensorProto::DataType::STRING``).")
      .def_static(
          "from_dlpack",
          [](nb::handle array) {
            ImportedCudaTensor imported = ImportCudaDLPack(array, "Tensor.from_dlpack");
            return Tensor::FromDeviceStorage(imported.data_type, std::move(imported.shape),
                                             std::move(imported.storage));
          },
          nb::arg("array"),
          "Wraps a dense, C-contiguous CUDA DLPack tensor, such as a PyTorch CUDA tensor, "
          "without copying it. The tensor keeps the producer alive and stays in device memory; "
          "host accessors such as :meth:`raw_data` raise. Host arrays are rejected.")
      .def_prop_ro(
          "device", [](const Tensor &t) { return core::symbolic::DeviceName(t.device()); },
          "Physical storage device, such as ``\"CPU\"`` or ``\"GPU0\"``.")
      .def(
          "__dlpack__",
          [](nb::handle self, nb::kwargs kwargs) {
            // Export a zero-copy DLPack capsule so consumers such as NumPy or
            // PyTorch can adopt the tensor's buffer via ``from_dlpack``. The
            // nanobind ndarray view (built with the framework-agnostic export
            // path) yields the capsule directly and keeps the source ``Tensor``
            // alive through its owner handle. The standard keyword arguments
            // (``stream``/``max_version``/``dl_device``/``copy``) are accepted
            // for protocol compatibility; the buffer is always returned as-is
            // on its own device. Device storage is retained by the capsule.
            const Tensor &t = nb::cast<const Tensor &>(self);
            if (t.is_device_resident()) {
              // The export never copies and cannot synchronize CUDA streams:
              // the runtime orders device tensors on the legacy default stream.
              if (kwargs.contains("copy") && !kwargs["copy"].is_none() &&
                  nb::cast<bool>(kwargs["copy"]))
                throw nb::buffer_error("Tensor.__dlpack__: copy=True is not supported for "
                                       "device tensors, the export is zero-copy.");
              if (kwargs.contains("stream") && !kwargs["stream"].is_none()) {
                const nb::object stream = kwargs["stream"];
                const bool ordered =
                    nb::isinstance<nb::int_>(stream) && nb::cast<int64_t>(stream) == 1;
                if (!ordered)
                  throw nb::buffer_error(
                      "Tensor.__dlpack__: device tensors are ordered on the legacy default "
                      "CUDA stream; only stream=None or 1 is supported.");
              }
              return ExportCudaDLPack(t);
            }
            return MakeTensorNdarray(self);
          },
          "Returns a DLPack capsule sharing the tensor's element buffer (zero-copy). "
          "Implements the ``__dlpack__`` exchange protocol. CUDA tensors are exported "
          "writable on their GPU; they are ordered on the legacy default CUDA stream, so "
          "``stream`` must be ``None`` or ``1``, and ``copy=True`` raises "
          "``BufferError``. Raises ``ValueError`` for "
          "``STRING`` and sub-byte packed data types.")
      .def(
          "__dlpack_device__",
          [](const Tensor &t) {
            // Validate the data type so unsupported tensors fail consistently
            // with ``__dlpack__``.
            DLPackDtypeFromOnnx(t.data_type);
            if (t.is_device_resident())
              return std::make_pair(static_cast<int>(nb::device::cuda::value),
                                    core::symbolic::GPUIndex(t.device()));
            return std::make_pair(static_cast<int>(nb::device::cpu::value), 0);
          },
          "Returns the ``(device_type, device_id)`` pair for the DLPack protocol: "
          "``kDLCPU`` for host tensors and ``kDLCUDA`` for GPU tensors.")
      .def(
          "has_borrowed_data", [](const Tensor &t) { return t.is_borrowed(); },
          "Returns whether the tensor is a non-owning (borrowed) view over external "
          "memory (for example a zero-copy view into a ``TensorProto``'s ``raw_data``) "
          "rather than owning its bytes inline. Borrowed tensors keep no ownership of "
          "their backing storage, which must outlive the tensor.")
      .def("__repr__", [](const Tensor &t) {
        std::string r = "Tensor(data_type=";
        r += TensorProto::DataType_Name(static_cast<TensorProto::DataType>(t.data_type));
        r += ", shape=[";
        for (size_t i = 0; i < t.shape.size(); ++i) {
          if (i > 0)
            r += ", ";
          r += std::to_string(t.shape[i]);
        }
        r += "]";
        if (t.is_device_resident())
          r += ", device=" + core::symbolic::DeviceName(t.device());
        r += ")";
        return r;
      });

  nb::class_<Map>(bt_mod, "Map", "A map-typed value: parallel keys + values tensors.")
      .def_rw("key_type", &Map::key_type)
      .def_rw("value_type", &Map::value_type)
      .def_rw("keys", &Map::keys)
      .def_rw("values", &Map::values)
      .def("__repr__", [](const Map &m) { return "Map(size=" + std::to_string(m.size()) + ")"; });

  nb::class_<DataSet>(bt_mod, "DataSet",
                      "A single (inputs, expected outputs) data set of a TestCase.")
      .def_prop_rw(
          "inputs", [](DataSet &ds) -> std::vector<Tensor> & { return ds.inputs; },
          [](DataSet &ds, std::vector<const Tensor *> v) {
            ds.inputs = CopyTensorList(v, "DataSet.inputs");
          },
          nb::rv_policy::reference_internal)
      .def_prop_rw(
          "outputs", [](DataSet &ds) -> std::vector<Tensor> & { return ds.outputs; },
          [](DataSet &ds, std::vector<const Tensor *> v) {
            ds.outputs = CopyTensorList(v, "DataSet.outputs");
          },
          nb::rv_policy::reference_internal)
      .def_rw("input_names", &DataSet::input_names,
              "Graph input name fed by each tensor of ``inputs``, in the same order.")
      .def_rw("output_names", &DataSet::output_names,
              "Graph output name of each tensor of ``outputs``, in the same order.")
      .def_ro("expected_outputs_generated", &DataSet::expected_outputs_generated,
              "Whether expected outputs were generated for this data set.")
      .def_rw("maps", &DataSet::maps)
      .def_rw("map_names", &DataSet::map_names,
              "Graph input name of each map of ``maps``, in the same order.")
      .def("__repr__", [](const DataSet &ds) {
        return "DataSet(inputs=" + std::to_string(ds.inputs.size()) +
               ", outputs=" + std::to_string(ds.outputs.size()) + ")";
      });

  // ``ModelProto`` is exposed by the sibling ``_onnxpyprotoop`` extension.
  // Because ``lib_onnx_proto`` is a shared library linked by both extensions
  // (see CMakeLists.txt), the ``&typeid(ModelProto)`` resolved here is the
  // same as the one used by ``_onnxpyprotoop`` and nanobind's cross-module
  // type registry finds the existing ``nb::class_<ModelProto>`` binding
  // automatically. Callers must therefore have imported ``_onnxpyprotoop``
  // before accessing ``TestCase.model``; the package ``_onnxpy.py`` shim
  // guarantees that ordering.
  nb::enum_<TestCaseKind>(bt_mod, "TestCaseKind", "Identifies the scope of a backend test case.")
      .value("NODE", TestCaseKind::NODE)
      .value("MODEL", TestCaseKind::MODEL);

  nb::enum_<TestCaseTag>(bt_mod, "TestCaseTag",
                         "Identifies a backend test family or operator domain.")
      .value("NONE", TestCaseTag::NONE)
      .value("AI_ONNX_ML", TestCaseTag::AI_ONNX_ML)
      .value("AI_ONNX_PREVIEW", TestCaseTag::AI_ONNX_PREVIEW)
      .value("AI_ONNX_PREVIEW_TRAINING", TestCaseTag::AI_ONNX_PREVIEW_TRAINING)
      .value("AI_RT", TestCaseTag::AI_RT)
      .value("AI_TIME", TestCaseTag::AI_TIME)
      .value("FRAME_ONNX", TestCaseTag::FRAME_ONNX)
      .value("CONSTANT", TestCaseTag::CONSTANT)
      .value("EMPTY_SHAPE", TestCaseTag::EMPTY_SHAPE)
      .value("INFERENCE", TestCaseTag::INFERENCE)
      .value("INPLACE", TestCaseTag::INPLACE)
      .value("LOCAL_FUNCTION", TestCaseTag::LOCAL_FUNCTION)
      .value("NAN_INF", TestCaseTag::NAN_INF)
      .value("PEAK_MEMORY", TestCaseTag::PEAK_MEMORY)
      .value("RELEASE", TestCaseTag::RELEASE)
      .value("SHAPE_TAG", TestCaseTag::SHAPE_TAG);

  bt_mod.def("test_case_kind_name",
             [](TestCaseKind kind) { return std::string(TestCaseKindName(kind)); });
  bt_mod.def("test_case_tag_name",
             [](TestCaseTag tag) { return std::string(TestCaseTagName(tag)); });

  nb::class_<TestCase>(bt_mod, "TestCase",
                       "A single C++-generated backend test case (mirrors "
                       "onnx_light.backend.test.case.base.TestCase).")
      .def(nb::init<std::string, std::string, TestCaseKind, TestCaseTag, double, double>(),
           nb::arg("name"), nb::arg("model_name") = std::string(),
           nb::arg("kind") = TestCaseKind::NODE, nb::arg("tag") = TestCaseTag::NONE,
           nb::arg("atol") = 1e-7, nb::arg("rtol") = 1e-3)
      .def_ro("name", &TestCase::name)
      .def_ro("model_name", &TestCase::model_name)
      .def_ro("kind", &TestCase::kind)
      .def_ro("tag", &TestCase::tag)
      .def_rw("rtol", &TestCase::rtol)
      .def_rw("atol", &TestCase::atol)
      .def_prop_ro("has_expected_outputs", &TestCase::has_expected_outputs,
                   "Returns whether this case has generated expected outputs.")
      .def_prop_ro("data_sets", &TestCase::data_set_handles,
                   "Returns the input/output data sets of this test case, materializing "
                   "them first for lazily-built cases.")
      .def_prop_ro("model", &TestCase::model_handle,
                   "Returns the ``ModelProto`` of this test case, resolved against the "
                   "binding registered by ``_onnxpyprotoop``. Built on demand for "
                   "lazily-built (benchmark) cases.")
      .def_prop_ro("materialized", &TestCase::materialized,
                   "Returns whether this case currently retains a materialized payload.")
      .def("unload", &TestCase::unload,
           "Releases this collected case's cached model, data sets, and build-time "
           "resources such as captured kernel instances. The case is rebuilt on the next "
           "``model`` or ``data_sets`` access, while existing Python references remain valid.")
      .def("__repr__", [](const TestCase &tc) {
        return "TestCase(name='" + tc.name + "', kind=TestCaseKind." +
               std::string(tc.kind == TestCaseKind::NODE ? "NODE" : "MODEL") + ")";
      });

  nb::enum_<TestMode>(bt_mod, "TestMode",
                      "Selects how backend test cases are generated. ``TEST`` (the "
                      "default) yields the standard correctness cases. ``BENCHMARK`` "
                      "yields large-input cases sized so a single kernel evaluation "
                      "runs long enough to be timed (~0.1 s), for categories that "
                      "support it.")
      .value("TEST", TestMode::TEST)
      .value("BENCHMARK", TestMode::BENCHMARK);

  bt_mod.def(
      "make_qwen3_like_model",
      [](int num_hidden_layers, int64_t hidden_size, int64_t intermediate_size,
         int64_t num_attention_heads, int64_t num_key_value_heads, int64_t head_dim,
         int64_t vocab_size) {
        core::backend_test::Qwen3ModelOptions options;
        options.num_hidden_layers = num_hidden_layers;
        options.hidden_size = hidden_size;
        options.intermediate_size = intermediate_size;
        options.num_attention_heads = num_attention_heads;
        options.num_key_value_heads = num_key_value_heads;
        options.head_dim = head_dim;
        options.vocab_size = vocab_size;
        return core::backend_test::MakeQwen3LikeModel(options);
      },
      nb::arg("num_hidden_layers") = 4, nb::arg("hidden_size") = 1024,
      nb::arg("intermediate_size") = 3072, nb::arg("num_attention_heads") = 16,
      nb::arg("num_key_value_heads") = 8, nb::arg("head_dim") = 128, nb::arg("vocab_size") = 32000);

  bt_mod.def(
      "collect_test_cases",
      [](const std::string &op_type_or_cat, bool include_big, TestMode mode,
         bool generate_benchmark_expected_outputs) {
        return core::backend_test::CollectTestCases(op_type_or_cat, include_big, mode,
                                                    generate_benchmark_expected_outputs);
      },
      nb::arg("op_type_or_cat") = std::string(), nb::arg("include_big") = false,
      nb::arg("mode") = TestMode::TEST, nb::arg("generate_benchmark_expected_outputs") = false,
      "Returns the list of C++-implemented backend test node cases. When "
      "``op_type_or_cat`` is non-empty, only cases whose top-level graph "
      "contains a node with that operator type are returned. It can also "
      "be 'shape', 'inference', 'nan_inf' to get other backend tests "
      "not testing a specific operator but specific issues in one "
      "algorithm. Test cases whose name contains ``'_big_'`` are excluded "
      "by default; pass ``include_big=True`` to include them. Pass "
      "``mode=TestMode.BENCHMARK`` to emit large benchmark-sized cases "
      "instead of the standard correctness cases where supported.");

  bt_mod.def(
      "collect_test_cases_by_name",
      [](const std::string &name_regex, bool include_big, TestMode mode,
         bool generate_benchmark_expected_outputs) {
        try {
          return core::backend_test::CollectTestCasesByName(name_regex, include_big, mode,
                                                            generate_benchmark_expected_outputs);
        } catch (const std::regex_error &e) {
          throw nb::value_error(e.what());
        }
      },
      nb::arg("name_regex") = std::string(), nb::arg("include_big") = false,
      nb::arg("mode") = TestMode::TEST, nb::arg("generate_benchmark_expected_outputs") = false,
      "Returns the C++-implemented backend test node cases whose ``name`` matches "
      "the ECMAScript regular expression ``name_regex`` (``std::regex_search`` "
      "semantics: substring match by default; anchor with ``^...$`` to require a "
      "full match). An empty pattern returns every case. Test cases whose name "
      "contains ``'_big_'`` are excluded by default; pass ``include_big=True`` "
      "to include them. Pass ``mode=TestMode.BENCHMARK`` to emit large "
      "benchmark-sized cases instead of the standard correctness cases where "
      "supported. Raises ``ValueError`` if ``name_regex`` is not a valid "
      "regular expression.");

  bt_mod.def(
      "get_test_case_by_name",
      [](const std::string &name, bool include_big, TestMode mode,
         bool generate_benchmark_expected_outputs) {
        return core::backend_test::GetTestCaseByName(name, include_big, mode,
                                                     generate_benchmark_expected_outputs);
      },
      nb::arg("name"), nb::arg("include_big") = false, nb::arg("mode") = TestMode::TEST,
      nb::arg("generate_benchmark_expected_outputs") = false,
      "Returns the single C++-implemented backend test case whose ``name`` "
      "matches exactly, as a list of at most one element. An empty list signals "
      "that no case with the requested name was found. More efficient than "
      "``collect_test_cases_by_name`` for exact-name lookups because it avoids "
      "regex compilation and stops at the first match.");
}
