// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx.h"
#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/memory/simple_map.h"
#include "onnx_core/runtime/memory/simple_tensor.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

// Marks the per-operator ``Register*Cases`` helpers as internal to
// ``lib_onnx_backend_test``. They are only ever invoked from the ``Collect*``
// aggregators inside the library, so on ELF/Mach-O we give them hidden
// visibility to keep them out of the shared library's dynamic symbol table.
// The public ``Collect*`` entry points keep the compiler's default (visible)
// visibility. On MSVC the macro is empty (symbols are exported via
// WINDOWS_EXPORT_ALL_SYMBOLS).
#if defined(__GNUC__) || defined(__clang__)
#define ONNX_LIGHT_BACKEND_TEST_LOCAL __attribute__((visibility("hidden")))
#else
#define ONNX_LIGHT_BACKEND_TEST_LOCAL
#endif

namespace ONNX_LIGHT_NAMESPACE::core::backend_test {

using namespace ::onnx_light::core::runtime;

/**
 * Selects how a ``Register*Cases`` / ``Collect*`` helper generates its cases.
 *
 * - ``TEST`` (the default) produces the standard correctness cases with small,
 *   fixed inputs. The generated cases are byte-for-byte unchanged from before
 *   this mode existed.
 * - ``BENCHMARK`` produces cases whose inputs are enlarged so a single kernel
 *   evaluation processes enough elements to run long enough (~0.1 s) to be
 *   timed reliably. By default these are input-only performance cases; callers
 *   may explicitly request reference outputs when validating correctness. The
 *   exact sizes are hand-tuned per operator.
 */
enum class TestMode { TEST, BENCHMARK };

/// Identifies whether a backend test exercises one node or a complete model.
enum class TestCaseKind { NODE, MODEL };

/// Identifies the family or operator domain associated with a backend test.
enum class TestCaseTag {
  NONE,
  AI_ONNX_ML,
  AI_ONNX_PREVIEW,
  AI_ONNX_PREVIEW_TRAINING,
  AI_RT,
  CONSTANT,
  EMPTY_SHAPE,
  INFERENCE,
  INPLACE,
  LOCAL_FUNCTION,
  NAN_INF,
  PEAK_MEMORY,
  RELEASE,
  SHAPE_TAG,
  AI_TIME,
  FRAME_ONNX,
};

/// Returns the stable string representation of a test-case kind.
std::string_view TestCaseKindName(TestCaseKind kind);

/// Returns the stable string representation of a test-case tag.
std::string_view TestCaseTagName(TestCaseTag tag);

/// A single (inputs, expected outputs) data set associated with a TestCase.
struct DataSet {
  Tensors inputs;
  Tensors outputs;
  /// Graph input name fed by each entry of ``inputs`` (same length). Runtime
  /// tensors carry no name, so the case keeps them here. Left empty by a case
  /// builder, it is filled from the model's tensor graph inputs (map inputs
  /// excluded) in declaration order when the case is materialized.
  std::vector<std::string> input_names;
  /// Graph output name of each entry of ``outputs`` (same length). Filled from
  /// the model's graph outputs in declaration order when left empty.
  std::vector<std::string> output_names;
  /// Whether ``outputs`` contains generated reference values. False explicitly
  /// marks an input-only performance data set.
  bool expected_outputs_generated = true;
  /// Map-typed inputs.
  std::vector<Map> maps;
  /// Graph input name of each entry of ``maps`` (same length).
  std::vector<std::string> map_names;
};

struct TestCase;

/**
 * Product of a lazily-built :ref:`TestCase`: the single-node ``ModelProto``
 * together with its input/output data sets. A ``TestCase`` stores a builder
 * returning this so that constructing the (potentially large) model and
 * running the short-lived reference kernel that computes expected outputs is
 * deferred until a consumer actually needs them. Neither the builder nor an
 * unmaterialized case owns a kernel or ``KernelContext``. Collecting a large
 * family of cases (in
 * particular the ``BENCHMARK`` cases whose inputs contain millions of
 * elements) therefore stays cheap.
 */
struct BuiltCase {
  ModelProto model;
  std::vector<DataSet> data_sets;
  /// Optional owner of the resources the payload borrows from. Kernels such as
  /// ``Constant`` return tensors that are non-owning views over the builder's
  /// captured tensors, so the data sets stay valid only while the producing
  /// builder lives. A builder that outlives its own scope (for example the
  /// collector-backed rebuild fallback, which discards the temporary
  /// ``TestCase`` it rebuilt) stores it here so the borrowed bytes remain
  /// alive for as long as the payload does.
  std::shared_ptr<void> retained;
};

/**
 * A backend test case mirroring ``onnx_light.backend.test.case.base.TestCase``.
 * It bundles a single-node ``ModelProto`` together with the expected input/
 * output data sets a runtime must reproduce.
 *
 * The model is not stored directly. Every case built through :func:`Expect`
 * (both the correctness ``TEST`` cases and the ``BENCHMARK`` cases) is *lazy*:
 * it carries a ``build`` closure that produces the :ref:`BuiltCase` — the
 * ``ModelProto`` and its ``data_sets`` — on first access via :func:`model` /
 * :func:`data_sets` / :func:`Materialize`. Manually-assembled cases
 * (control-flow, sequence, ...) use the same lazy builder model so collection
 * never computes expected outputs. Every case records
 * ``declared_input_element_counts`` /
 * ``declared_output_element_counts`` so its sizing can be checked without
 * running the (potentially expensive) builder.
 *
 * The metadata fields (``name``, ``model_name``, ``kind``, ``tag``) are
 * declared ``const`` and must therefore be supplied at construction time.
 * ``tag`` is an optional label used to group families of cases
 * (e.g. ``"empty_shape"``, ``"nan_inf"``, ``"inference"``); it defaults to
 * the empty string for the ordinary node cases in the default ``ai.onnx``
 * domain. For test cases whose underlying node belongs to a non-default
 * operator domain (e.g. ``"ai.onnx.ml"``, ``"ai.onnx.preview.training"``),
 * :func:`Expect` defaults the tag to the node's domain string when the
 * caller does not provide an explicit one.
 */
struct TestCase {
  const std::string name;
  const std::string model_name;
  const TestCaseKind kind;
  const TestCaseTag tag;
  double rtol = 1e-3;
  double atol = 1e-7;
  /// Optional builder producing the model + data sets on demand. When set the
  /// case is *lazy*: ``data_sets`` starts empty and the model is unbuilt until
  /// :func:`Materialize` / :func:`model` / :func:`data_sets` runs the builder
  /// once.
  std::function<BuiltCase(bool)> build;

  /// Whether this case retains generated reference outputs. Benchmark
  /// collection may disable these to build input-only performance cases.
  bool expected_outputs_generated = true;

  /// Declared element count of each input/output, recorded without
  /// materializing tensor data. Used to validate the sizing of a case (in
  /// particular the large benchmark cases) without running ``build``.
  std::vector<int64_t> declared_input_element_counts;
  std::vector<int64_t> declared_output_element_counts;

  TestCase() : kind(TestCaseKind::NODE), tag(TestCaseTag::NONE) {}
  explicit TestCase(std::string name_, std::string model_name_ = "",
                    TestCaseKind kind_ = TestCaseKind::NODE, TestCaseTag tag_ = TestCaseTag::NONE,
                    double atol_ = 1e-7, double rtol_ = 1e-3)
      : name(std::move(name_)), model_name(std::move(model_name_)), kind(kind_), tag(tag_),
        rtol(rtol_), atol(atol_) {}
  // Explicit move constructor. Required because the ``const std::string``
  // name members would otherwise cause the implicit move constructor to fall
  // back to ``std::string`` copy construction (and therefore not be
  // ``noexcept``), which in turn forces ``std::vector<TestCase>`` to
  // copy-construct existing elements on reallocation — impossible because the
  // ``std::unique_ptr`` model cache is move-only. The ``const_cast`` is
  // well-defined here: every ``TestCase`` is originally allocated as a
  // non-const object, so casting away the member-level ``const`` to invoke
  // ``std::string``'s move constructor on the moved-from source does not
  // modify an actually-const object.
  TestCase(TestCase &&other) noexcept;

  TestCase(const TestCase &) = delete;
  TestCase &operator=(const TestCase &) = delete;
  TestCase &operator=(TestCase &&) = delete;

  /// Creates (if needed) and returns the mutable model cache. Used by eager
  /// case builders that populate the ``ModelProto`` in place. Clears any
  /// previously-built cache.
  ModelProto &emplace_model();

  /// Stores an already-built model into the cache.
  void set_model(ModelProto model);

  /// Returns whether the case has already been materialized (its model cache
  /// exists). Introspection helper that does *not* trigger materialization.
  bool materialized() const { return model_ != nullptr; }

  /// Returns whether the case has generated expected outputs.
  bool has_expected_outputs() const { return expected_outputs_generated; }

  /// Installs a lightweight fallback that recreates the case after unloading.
  void set_rebuild(std::function<BuiltCase(bool)> rebuild);

  /// Configures whether the case retains expected outputs.
  void set_expected_outputs_generated(bool value);

  /// Runs the ``build`` closure once (if the case is lazy and not yet built),
  /// materializing the model cache and ``data_sets``. No-op for eager cases and
  /// for already-materialized cases.
  void Materialize();

  /// Releases the cached payload and, for collected cases, the primary build
  /// closure together with any captured input-generation state.
  /// Existing Python references retain shared ownership of released models or
  /// data sets. Eager cases without a rebuild fallback reject unloading.
  void unload();

  /// Moves the cached model and data sets out of a materialized case.
  /// Used by collector-backed rebuild closures after recreating a formerly
  /// eager case. The case is left unmaterialized.
  BuiltCase take_materialized();

  /// Returns a shared model handle for bindings that must preserve its lifetime.
  std::shared_ptr<ModelProto> model_handle();

  /// Returns shared data set handles for bindings that must preserve their lifetimes.
  std::vector<std::shared_ptr<DataSet>> data_set_handles();

  /// Lazily builds (once) and returns the model.
  ModelProto &model();

  /// Const overload. Materializes the case (model *and* data sets) on first
  /// access via the same builder, so ``data_sets`` is consistent in const
  /// contexts as well.
  const ModelProto &model() const;

  /// Lazily builds (once) and returns the mutable data sets. Eager producers
  /// also use this to append their data sets (``build`` is unset, so
  /// materialization is a no-op).
  std::vector<DataSet> &data_sets();

  /// Const overload. Materializes the case on first access.
  const std::vector<DataSet> &data_sets() const;

private:
  std::shared_ptr<std::vector<DataSet>> data_sets_handle();

  /// Data sets. Empty until the ``build`` closure has run (for lazy cases) or
  /// until an eager producer appends them directly via :func:`data_sets`.
  mutable std::shared_ptr<std::vector<DataSet>> data_sets_;
  mutable std::shared_ptr<ModelProto> model_;
  /// Keeps alive whatever the materialized payload borrows from (see
  /// ``BuiltCase::retained``). Released together with the payload.
  mutable std::shared_ptr<void> retained_;
  std::function<BuiltCase(bool)> rebuild_;

  // Materializes through a const accessor. The object is never truly const
  // (every ``TestCase`` is allocated non-const), so casting away ``const`` to
  // run the builder and populate the caches is well-defined.
  void EnsureMaterialized() const;
};

/**
 * Initializes ``model`` with ``ir_version``, ``producer_name`` and the given
 * ``opset_imports`` (default ai.onnx domain when an entry's ``domain`` is
 * empty). Mirrors the boilerplate that opens every manually-built backend
 * test case model so callers don't have to repeat it.
 */
void InitModel(ModelProto &model, int64_t ir_version, const std::vector<OpsetId> &opset_imports,
               const std::string &producer_name = "backend-test");

/**
 * Describes one tensor dimension entry used to build a ValueInfoProto.
 * - ``DimSpec(int64_t v)`` (``v >= 0``): concrete ``dim_value``.
 * - ``DimSpec("name")`` / ``DimSpec(std::string)``: symbolic ``dim_param``.
 * - ``DimSpec()``: unannotated dim (neither ``dim_value`` nor ``dim_param``).
 */
struct DimSpec {
  int64_t value = -1;
  std::string param;

  DimSpec() = default;
  DimSpec(int v) : value(v) {}
  DimSpec(int64_t v) : value(v) {}
  DimSpec(const char *p) : param(p) {}
  DimSpec(std::string p) : param(std::move(p)) {}
};

/**
 * Fills ``vi`` with a tensor-typed ValueInfo (``name``, ``elem_type`` and the
 * concrete dimension values from ``shape``). Mirrors the boilerplate every
 * manually-built graph repeats when declaring graph inputs / ``value_info``
 * / outputs for which a literal shape is already known (e.g. the gallery
 * shapes used by the shape-inference cases). For Tensor-backed metadata see
 * the ``FillValueInfo(const std::string&, const Tensor&, ValueInfoProto&)`` overload in
 * ``simple_tensor.h``.
 */
void AppendValueInfo(ValueInfoProto &vi, const std::string &name, int32_t elem_type,
                     const std::vector<int64_t> &shape);

/**
 * Overload of :ref:`AppendValueInfo` accepting a mix of concrete
 * (``DimSpec(int64_t)``), symbolic (``DimSpec("name")``) and unannotated
 * (``DimSpec()``) dimensions. Used by the shape-inference cases to declare
 * symbolic ``batch``/``seq``/``d_model``/``nnz`` dims without repeating the
 * ``TypeProto::Tensor::add_shape()`` + ``add_dim()`` boilerplate.
 */
void AppendValueInfo(ValueInfoProto &vi, const std::string &name, int32_t elem_type,
                     const std::vector<DimSpec> &dims);

/**
 * Overload of :ref:`AppendValueInfo` accepting a mix of concrete
 * (``DimSpec(int64_t)``), symbolic (``DimSpec("name")``) and unannotated
 * (``DimSpec()``) dimensions. Used by the shape-inference cases to declare
 * symbolic ``batch``/``seq``/``d_model``/``nnz`` dims without repeating the
 * ``TypeProto::Tensor::add_shape()`` + ``add_dim()`` boilerplate.
 */
void AppendValueInfo(ValueInfoProto &vi, const std::string &name, TensorProto::DataType elem_type,
                     const std::vector<DimSpec> &dims);

/**
 * Describes an ONNX value type for a graph value-info, supporting the
 * container kinds the backend test cases need: a plain ``Tensor``, a
 * ``Sequence`` or ``Optional`` of an element type, or a ``Map`` from a key
 * type to a value type. Built via the factory helpers :func:`TensorTypeSpec`,
 * :func:`SequenceTypeSpec`, :func:`OptionalTypeSpec` and :func:`MapTypeSpec` and consumed by
 * :func:`AppendValueInfo` / :func:`Expect` to emit value-infos whose declared
 * schema type differs from the materialized ``Tensor`` representation (e.g.
 * sequence- or map-valued outputs).
 */
struct TypeSpec {
  enum class Kind { kTensor, kSequence, kOptional, kMap };

  Kind kind = Kind::kTensor;
  /// For ``kTensor``: the tensor element type. For ``kMap``: the key type.
  int32_t elem_type = 0;
  /// For ``kTensor`` only: whether a (possibly empty) shape is declared.
  bool has_shape = false;
  /// For ``kTensor`` only: the concrete dimension values of the shape.
  std::vector<int64_t> shape;
  /// Nested element type. For ``kSequence`` the single sequence element type,
  /// for ``kMap`` the single map value type; empty for ``kTensor``.
  std::vector<TypeSpec> children;
};

/// Returns a ``TypeSpec`` describing a ``Tensor`` of ``elem_type`` with no
/// declared shape (used e.g. for map value types).
TypeSpec TensorTypeSpec(int32_t elem_type);

/// Returns a ``TypeSpec`` describing a ``Tensor`` of ``elem_type`` whose
/// declared shape has the given concrete dimension values (an empty ``shape``
/// declares a rank-0 / scalar shape).
TypeSpec TensorTypeSpec(int32_t elem_type, std::vector<int64_t> shape);

/// Returns a ``TypeSpec`` describing a ``Sequence`` whose elements have type
/// ``elem``.
TypeSpec SequenceTypeSpec(TypeSpec elem);

/// Returns a ``TypeSpec`` describing an ``Optional`` whose element has type
/// ``elem``.
TypeSpec OptionalTypeSpec(TypeSpec elem);

/// Returns a ``TypeSpec`` describing a ``Map`` from ``key_type`` keys to
/// ``value`` values.
TypeSpec MapTypeSpec(int32_t key_type, TypeSpec value);

/// Fills ``vi`` with ``name`` and the type described by ``spec``.
void AppendValueInfo(ValueInfoProto &vi, const std::string &name, const TypeSpec &spec);

/**
 * Appends a new ``DataSet`` to ``tc.data_sets()`` populated with the given
 * ``inputs`` and ``outputs``. Saves the
 * ``DataSet ds; ds.inputs.push_back(...); ds.outputs.push_back(...);
 * tc.data_sets().emplace_back(std::move(ds));`` boilerplate that every
 * manually-built TestCase otherwise repeats.
 */
void AppendDataSet(TestCase &tc, Tensors inputs, Tensors outputs);

/// Function pointer registering one or more :ref:`TestCase` entries into the
/// caller-supplied ``registry``. Used by ``Collect*TestCases`` dispatch tables.
using RegisterCasesFn = void (*)(std::vector<TestCase> &);

/// Per-category dispatch table: maps an ``op_type`` to the function that
/// registers its test cases. Built once per ``Collect*TestCases`` as a
/// function-local ``static const`` so lookup is amortised O(1).
using OpRegisterMap = std::unordered_map<std::string_view, RegisterCasesFn>;

/// Mode-aware variant of :ref:`RegisterCasesFn`. In addition to the output
/// ``registry`` it receives a :ref:`TestMode` selecting standard (``TEST``) or
/// benchmark-sized (``BENCHMARK``) case generation.
using RegisterCasesModeFn = void (*)(std::vector<TestCase> &, TestMode);

/// Mode-aware variant of :ref:`OpRegisterMap` whose values are
/// :ref:`RegisterCasesModeFn`.
using OpRegisterModeMap = std::unordered_map<std::string_view, RegisterCasesModeFn>;

/// Invokes the ``Register*Cases`` functions declared in ``entries``.
/// When ``op_type`` is empty, every entry is invoked (order is unspecified).
/// Otherwise, only the entry whose key matches ``op_type`` (case-sensitive)
/// is invoked; if no entry matches, no registration occurs. Used by
/// per-category ``Collect*TestCases`` helpers to dispatch via a hash map
/// instead of an explicit ``if`` chain or linear scan.
void DispatchRegisterByOpType(std::vector<TestCase> &registry, const std::string &op_type,
                              const OpRegisterMap &entries);

/// Mode-aware overload of :ref:`DispatchRegisterByOpType`. Forwards ``mode`` to
/// each invoked :ref:`RegisterCasesModeFn` so a category can generate either the
/// standard (``TestMode::TEST``) or benchmark-sized (``TestMode::BENCHMARK``)
/// cases.
void DispatchRegisterByOpType(std::vector<TestCase> &registry, const std::string &op_type,
                              const OpRegisterModeMap &entries, TestMode mode);

/**
 * Collects all C++-implemented backend test node cases. Each call is
 * deterministic and independent: the result owns its ``ModelProto``s and
 * ``Tensor`` data.
 *
 * Iterates the collector functions registered via
 * :func:`RegisterTestCasesCollector` (typically every ``Collect*TestCases``
 * category in ``lib_onnx_backend_test``).
 *
 * @param op_type    Optional operator type filter. When non-empty, only test
 *                   cases whose top-level graph contains a node with this
 *                   ``op_type`` are returned.
 * @param include_big When ``false`` (the default), test cases whose name
 *                   contains the substring ``"_big_"`` are excluded from the
 *                   result. Pass ``true`` to include them; the big models are
 *                   intentionally opt-in because they carry large weight
 *                   tensors that make exhaustive test loops slow.
 * @param mode       When :cpp:enumerator:`TestMode::BENCHMARK`, categories that
 *                   support it emit benchmark-sized cases (large inputs) instead
 *                   of the standard correctness cases. Benchmark cases are
 *                   input-only unless ``generate_benchmark_expected_outputs``
 *                   is true. Defaults to :cpp:enumerator:`TestMode::TEST`.
 * @param generate_benchmark_expected_outputs Generate reference outputs for
 *                   benchmark cases. Ignored for ``TEST``, whose outputs are
 *                   always generated.
 *
 * @return A fresh registry of test cases (Abs, Add equal-shape, Add scalar
 *         broadcast).
 */
std::vector<TestCase> CollectTestCases(const std::string &op_type = "", bool include_big = false,
                                       TestMode mode = TestMode::TEST,
                                       bool generate_benchmark_expected_outputs = false);

/// Dimensions of the fused, shape-only Qwen3-like backend model.
struct Qwen3ModelOptions {
  int num_hidden_layers = 4;
  int64_t hidden_size = 1024;
  int64_t intermediate_size = 3072;
  int64_t num_attention_heads = 16;
  int64_t num_key_value_heads = 8;
  int64_t head_dim = 128;
  int64_t vocab_size = 32000;
};

/// Returns a fused Qwen3-like model with synthetic, metadata-only weights.
/// Dimensions must be positive, head_dim must be even, and the number of
/// attention heads must be divisible by the number of key/value heads.
ModelProto MakeQwen3LikeModel(const Qwen3ModelOptions &options = {});

/**
 * Collects C++-implemented backend test node cases whose
 * :attr:`TestCase::name` matches a regular expression. Uses
 * ``std::regex_search`` semantics (substring match by default; anchor with
 * ``^...$`` to require a full match).
 *
 * @param name_regex  ECMAScript regular expression matched against each
 *                    test case name. An empty string matches every case
 *                    (equivalent to :func:`CollectTestCases`).
 * @param include_big When ``false`` (the default), test cases whose name
 *                    contains ``"_big_"`` are excluded before the regex
 *                    filter is applied. Pass ``true`` to include them.
 * @param mode        Forwarded to :func:`CollectTestCases`; selects standard
 *                    or benchmark-sized case generation.
 *
 * @return The subset of cases whose ``name`` matches ``name_regex``,
 *         in the same registration order as :func:`CollectTestCases`.
 *
 * @throws std::regex_error if ``name_regex`` is not a valid ECMAScript
 *         regular expression.
 */
std::vector<TestCase> CollectTestCasesByName(const std::string &name_regex,
                                             bool include_big = false,
                                             TestMode mode = TestMode::TEST,
                                             bool generate_benchmark_expected_outputs = false);

/**
 * Returns the single C++-implemented backend test case whose
 * :attr:`TestCase::name` equals ``name`` exactly, or an empty optional if no
 * such case exists.
 *
 * Unlike :func:`CollectTestCasesByName` this performs a plain string
 * comparison instead of compiling a ``std::regex`` and avoids copying all
 * non-matching cases. It is therefore the most efficient way to retrieve a
 * single known case by name.
 *
 * @param name        The exact test case name to look up (e.g.
 *                    ``"test_cc_abs"``).
 * @param include_big When ``false`` (the default), a case whose name contains
 *                    ``"_big_"`` is excluded even if it matches ``name``.
 * @param mode        Forwarded to :func:`CollectTestCases`; selects standard
 *                    or benchmark-sized case generation.
 *
 * @return A vector containing at most one :class:`TestCase`. An empty vector
 *         signals that no case with the requested name was found.
 */
std::vector<TestCase> GetTestCaseByName(const std::string &name, bool include_big = false,
                                        TestMode mode = TestMode::TEST,
                                        bool generate_benchmark_expected_outputs = false);

} // namespace ONNX_LIGHT_NAMESPACE::core::backend_test
