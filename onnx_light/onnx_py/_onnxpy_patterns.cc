// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include <nanobind/nanobind.h>

#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/builder/model_diagnostic.h"
#include "onnx_core/builder/pattern_registry.h"
#include "onnx_extensions/patterns/algebra/common_pattern.h"
#include "onnx_extensions/patterns/algebra/mul_pattern.h"
#include "onnx_extensions/patterns/algebra/range_pattern.h"
#include "onnx_extensions/patterns/algebra/reduce_pattern.h"
#include "onnx_extensions/patterns/algebra/shape_pattern.h"
#include "onnx_extensions/patterns/algebra/sub_pattern.h"
#include "onnx_extensions/patterns/attention/attention_pattern.h"
#include "onnx_extensions/patterns/canonicalization/cast_pattern.h"
#include "onnx_extensions/patterns/canonicalization/clip_pattern.h"
#include "onnx_extensions/patterns/canonicalization/constant_pattern.h"
#include "onnx_extensions/patterns/canonicalization/conv_pattern.h"
#include "onnx_extensions/patterns/canonicalization/dropout_pattern.h"
#include "onnx_extensions/patterns/canonicalization/identity_pattern.h"
#include "onnx_extensions/patterns/canonicalization/if_pattern.h"
#include "onnx_extensions/patterns/canonicalization/initializer_unsqueeze_cast_pattern.h"
#include "onnx_extensions/patterns/canonicalization/not_pattern.h"
#include "onnx_extensions/patterns/canonicalization/pad_pattern.h"
#include "onnx_extensions/patterns/canonicalization/stft_pattern.h"
#include "onnx_extensions/patterns/collections/concat_pattern.h"
#include "onnx_extensions/patterns/collections/gather_pattern.h"
#include "onnx_extensions/patterns/collections/layer_pattern.h"
#include "onnx_extensions/patterns/collections/partition_group_pattern.h"
#include "onnx_extensions/patterns/collections/sequence_pattern.h"
#include "onnx_extensions/patterns/collections/shape_pattern.h"
#include "onnx_extensions/patterns/collections/slice_pattern.h"
#include "onnx_extensions/patterns/collections/split_pattern.h"
#include "onnx_extensions/patterns/dispatch_table.h"
#include "onnx_extensions/patterns/expand/expand_pattern.h"
#include "onnx_extensions/patterns/expand/where_pattern.h"
#include "onnx_extensions/patterns/function_pattern.h"
#include "onnx_extensions/patterns/layout/layout_pattern.h"
#include "onnx_extensions/patterns/matmul/matmul_pattern.h"
#include "onnx_extensions/patterns/normalization/activation_pattern.h"
#include "onnx_extensions/patterns/normalization/normalization_pattern.h"
#include "onnx_extensions/patterns/reshape/reshape_pattern.h"
#include "onnx_extensions/patterns/traditionalml/label_encoder_pattern.h"
#include "onnx_extensions/patterns/traditionalml/tree_ensemble_pattern.h"
#include "onnx_extensions/patterns/transpose/transpose_pattern.h"
#include "onnx_extensions/patterns/unsqueeze/unsqueeze_pattern.h"
#include "onnx_op/operator_sets.h"

#include <memory>
#include <optional>
#include <string>

#include <nanobind/stl/function.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

namespace nb = nanobind;
using namespace ONNX_LIGHT_NAMESPACE;

namespace {

template <typename T>
void BindPattern(nb::module_ &m, const char *name, const char *doc, int default_priority = 0) {
  nb::class_<T, core::builder::PatternOptimization>(m, name, doc)
      .def(nb::init<int>(), nb::arg("priority") = default_priority);
}

std::shared_ptr<core::builder::PatternOptimization> CreatePattern(const std::string &name,
                                                                  std::optional<int> priority) {
  std::unique_ptr<core::builder::PatternOptimization> pattern =
      onnx_patterns::CreatePattern(name, priority);
  return std::shared_ptr<core::builder::PatternOptimization>(std::move(pattern));
}

using ModelOptimizationOptions = core::builder::ModelOptimizationOptions;
using PatternList = std::vector<std::shared_ptr<core::builder::PatternOptimization>>;

std::optional<PatternList> ParseModelPatterns(nb::handle value) {
  if (value.is_none())
    return std::nullopt;
  if (nb::isinstance<nb::str>(value))
    throw nb::type_error(
        "patterns must be a sequence of names or pattern instances, not a string.");
  PatternList patterns;
  for (nb::handle item : nb::borrow<nb::iterable>(value)) {
    if (nb::isinstance<nb::str>(item))
      patterns.push_back(CreatePattern(nb::cast<std::string>(item), std::nullopt));
    else
      patterns.push_back(nb::cast<std::shared_ptr<core::builder::PatternOptimization>>(item));
  }
  return patterns;
}

core::builder::GraphGraph::OptimizationCallback ParseModelCallback(nb::object callback) {
  if (callback.is_none())
    return {};
  if (!PyCallable_Check(callback.ptr()))
    throw nb::type_error("callback must be callable or None.");
  return [callback = std::move(callback)](const core::builder::GraphGraph &graph,
                                          const core::builder::MatchResult &match) {
    nb::object decision =
        callback(nb::cast(&graph, nb::rv_policy::reference), nb::cast(match, nb::rv_policy::copy));
    return decision.is_none() || nb::cast<bool>(decision);
  };
}

core::builder::ModelDiagnostic::Severity ParseDiagnosticSeverity(const std::string &name) {
  if (name == "info")
    return core::builder::ModelDiagnostic::Severity::kInfo;
  if (name == "warning")
    return core::builder::ModelDiagnostic::Severity::kWarning;
  if (name == "error")
    return core::builder::ModelDiagnostic::Severity::kError;
  throw nb::value_error("severity must be 'info', 'warning' or 'error'");
}

} // namespace

NB_MODULE(_onnxpypatterns, m) {
  nb::module_::import_("onnx_light.onnx_py._onnxpyprotoop");
  nb::module_::import_("onnx_light.onnx_py._onnxpycore");
  onnx_patterns::RegisterPatterns();

  m.doc() = "Concrete ONNX graph-rewriting patterns.";

  nb::class_<ModelOptimizationOptions>(m, "ModelOptimizationOptions",
                                       "Configures native model graph optimization.")
      .def(
          "__init__",
          [](ModelOptimizationOptions *self, nb::object patterns, int max_iter,
             const core::builder::ConstantFoldingOptions &folding_options, bool remove_unused,
             nb::object callback, bool parallel, bool canonicalize, bool move_shape_and_size_nodes,
             std::vector<std::string> keep_names, core::symbolic::Device device) {
            ModelOptimizationOptions options;
            options.patterns = ParseModelPatterns(patterns);
            options.max_iter = max_iter;
            options.folding_options = folding_options;
            options.remove_unused = remove_unused;
            options.callback = ParseModelCallback(std::move(callback));
            options.parallel = parallel;
            options.canonicalize = canonicalize;
            options.move_shape_and_size_nodes = move_shape_and_size_nodes;
            options.keep_names = std::move(keep_names);
            options.device = device;
            new (self) ModelOptimizationOptions(std::move(options));
          },
          nb::kw_only(), nb::arg("patterns").none() = nb::none(), nb::arg("max_iter") = -1,
          nb::arg("folding_options") = core::builder::ConstantFoldingOptions{},
          nb::arg("remove_unused") = true, nb::arg("callback").none() = nb::none(),
          nb::arg("parallel") = false, nb::arg("canonicalize") = false,
          nb::arg("move_shape_and_size_nodes") = true,
          nb::arg("keep_names") = std::vector<std::string>{},
          nb::arg("device") = core::symbolic::Device::kUndefined)
      .def_prop_rw(
          "patterns", [](const ModelOptimizationOptions &self) { return self.patterns; },
          [](ModelOptimizationOptions &self, nb::handle value) {
            self.patterns = ParseModelPatterns(value);
          },
          nb::for_setter(nb::arg("value").none()))
      .def_rw("max_iter", &ModelOptimizationOptions::max_iter)
      .def_rw("folding_options", &ModelOptimizationOptions::folding_options)
      .def_rw("remove_unused", &ModelOptimizationOptions::remove_unused)
      .def_prop_rw(
          "callback",
          [](const ModelOptimizationOptions &self) -> nb::object {
            return self.callback ? nb::cast(self.callback) : nb::none();
          },
          [](ModelOptimizationOptions &self, nb::object callback) {
            self.callback = ParseModelCallback(std::move(callback));
          },
          nb::for_setter(nb::arg("value").none()))
      .def_rw("parallel", &ModelOptimizationOptions::parallel)
      .def_rw("canonicalize", &ModelOptimizationOptions::canonicalize)
      .def_rw("move_shape_and_size_nodes", &ModelOptimizationOptions::move_shape_and_size_nodes)
      .def_rw("device", &ModelOptimizationOptions::device,
              "Selects the target device and its default registered patterns.")
      .def_rw("keep_names", &ModelOptimizationOptions::keep_names,
              "Preserves named values and their producers in the main graph.");

  m.def(
      "optimize_model",
      [](const ModelProto &model, const ModelOptimizationOptions &options) {
        return core::builder::OptimizeModel(model, options, [](const std::string &op_type) {
          return onnx_op::GetAllOnnxOpSchemasWithHistory(op_type, false);
        });
      },
      nb::arg("model"), nb::arg("options") = ModelOptimizationOptions{},
      "Returns an optimized model, sharing eligible tensor storage with the source.");

  using core::builder::ModelDiagnostic;
  using core::builder::ModelDiagnosticReport;

  nb::enum_<ModelDiagnostic::Severity>(m, "DiagnosticSeverity", "Severity of a diagnostic.")
      .value("INFO", ModelDiagnostic::Severity::kInfo)
      .value("WARNING", ModelDiagnostic::Severity::kWarning)
      .value("ERROR", ModelDiagnostic::Severity::kError);

  nb::class_<ModelDiagnostic>(m, "ModelDiagnostic", "One situation reported by a diagnostic check.")
      .def_ro("check", &ModelDiagnostic::check)
      .def_prop_ro("severity",
                   [](const ModelDiagnostic &self) {
                     return std::string(core::builder::SeverityName(self.severity));
                   })
      .def_ro("graph_path", &ModelDiagnostic::graph_path)
      .def_ro("match_identity", &ModelDiagnostic::match_identity)
      .def_ro("node", &ModelDiagnostic::node)
      .def_ro("op_type", &ModelDiagnostic::op_type)
      .def_ro("values", &ModelDiagnostic::values)
      .def_ro("message", &ModelDiagnostic::message)
      .def_ro("suggestion", &ModelDiagnostic::suggestion)
      .def_ro("gain_bytes", &ModelDiagnostic::gain_bytes)
      .def_ro("gain_copies", &ModelDiagnostic::gain_copies)
      .def_ro("matches", &ModelDiagnostic::matches);

  nb::class_<core::builder::SkippedCheck>(m, "SkippedCheck", "A check that could not be evaluated.")
      .def_ro("check", &core::builder::SkippedCheck::check)
      .def_ro("reason", &core::builder::SkippedCheck::reason);

  nb::class_<ModelDiagnosticReport>(m, "ModelDiagnosticReport",
                                    "Structured report of :func:`diagnose`.")
      .def_prop_ro("diagnostics",
                   [](const ModelDiagnosticReport &self) { return self.diagnostics; })
      .def_prop_ro("skipped", [](const ModelDiagnosticReport &self) { return self.skipped; })
      .def_prop_ro("check_time_ns",
                   [](const ModelDiagnosticReport &self) { return self.check_time_ns; })
      .def(
          "filter_min_severity",
          [](ModelDiagnosticReport &self, const std::string &severity) {
            self.FilterMinSeverity(ParseDiagnosticSeverity(severity));
          },
          nb::arg("severity"), "Keeps only diagnostics at or above ``severity``.")
      .def(
          "reaches",
          [](const ModelDiagnosticReport &self, const std::string &severity) {
            return self.Reaches(ParseDiagnosticSeverity(severity));
          },
          nb::arg("severity"), "Returns True when a diagnostic reaches ``severity``.")
      .def("to_json", &ModelDiagnosticReport::ToJson)
      .def("to_text", &ModelDiagnosticReport::ToText, nb::arg("max_items") = 50)
      .def("to_markdown", &ModelDiagnosticReport::ToMarkdown, nb::arg("max_items") = 50)
      .def("to_html", &ModelDiagnosticReport::ToHtml, nb::arg("max_items") = 50);

  m.def("registered_diagnostic_checks", &core::builder::RegisteredDiagnosticChecks,
        "Returns the names of the registered diagnostic checks.");

  m.def(
      "diagnose",
      [](const ModelProto &model, const std::string &device,
         std::optional<std::vector<std::string>> patterns,
         std::optional<std::vector<std::string>> checks,
         std::optional<std::vector<std::string>> skip_checks,
         std::optional<std::map<std::string, int64_t>> dims, const std::string &model_path) {
        core::builder::ModelDiagnosticOptions options;
        if (device == "cpu")
          options.device = core::symbolic::Device::kCPU;
        else if (device == "cuda")
          options.device = core::symbolic::Device::kGPU0;
        else
          throw nb::value_error("device must be 'cpu' or 'cuda'");
        if (patterns)
          options.patterns = *patterns;
        if (checks)
          options.checks.insert(checks->begin(), checks->end());
        if (skip_checks)
          options.skip_checks.insert(skip_checks->begin(), skip_checks->end());
        if (dims)
          options.dims = *dims;
        options.model_path = model_path;
        return core::builder::DiagnoseModel(model, options, [](const std::string &op_type) {
          return onnx_op::GetAllOnnxOpSchemasWithHistory(op_type, false);
        });
      },
      nb::arg("model"), nb::arg("device") = "cpu", nb::arg("patterns").none() = nb::none(),
      nb::arg("checks").none() = nb::none(), nb::arg("skip_checks").none() = nb::none(),
      nb::arg("dims").none() = nb::none(), nb::arg("model_path") = "",
      "Diagnoses a model without modifying it and returns a ModelDiagnosticReport.");

  nb::class_<onnx_patterns::FunctionPattern, core::builder::PatternOptimization>(
      m, "FunctionPattern",
      "Creates a fixed-arity rewrite from template and replacement ONNX functions.")
      .def(nb::init<const FunctionProto &, const FunctionProto &, int, std::string,
                    core::symbolic::Device, int, bool>(),
           nb::arg("pattern"), nb::arg("replacement"), nb::arg("priority") = 1,
           nb::arg("name") = "FunctionPattern",
           nb::arg("device") = core::symbolic::Device::kUndefined, nb::arg("anchor") = -1,
           nb::arg("as_function") = false)
      .def("match", &onnx_patterns::FunctionPattern::Match, nb::arg("graph"), nb::arg("candidate"),
           nb::keep_alive<0, 1>(), nb::keep_alive<0, 2>(), nb::keep_alive<0, 3>())
      .def("apply", &onnx_patterns::FunctionPattern::Apply, nb::arg("graph"), nb::arg("nodes"));

  nb::class_<onnx_patterns::RepeatedLayerPattern, core::builder::PatternOptimization>(
      m, "RepeatedLayerPattern",
      "Encapsulates repeated regions (opt-in). max_growth_attempts is a positive per-search "
      "budget for anchor comparisons and region extensions (default 4096). Set tag_nodes=True "
      "to annotate source nodes with family/occurrence memberships in "
      "onnx_light.repeated_layer instead of creating local functions.")
      .def(nb::init<int, std::size_t, bool>(), nb::arg("priority") = 0,
           nb::arg("max_growth_attempts") = core::graph::RepeatedLayerOptions{}.max_growth_attempts,
           nb::arg("tag_nodes") = false);
  nb::class_<onnx_patterns::PartitionGroupPattern, core::builder::PatternOptimization>(
      m, "PartitionGroupPattern",
      "Extracts low-transfer groups selected by the core partition algorithm (opt-in). Set "
      "tag_nodes=True to annotate groups and selected input producers instead of creating local "
      "functions; tags are stored in onnx_light.partition_group node metadata.")
      .def(nb::init<int, std::optional<uint64_t>, uint64_t, uint64_t, std::optional<uint64_t>,
                    bool>(),
           nb::arg("priority") = 0, nb::arg("max_boundary_bytes") = nb::none(),
           nb::arg("min_group_nodes") = 2, nb::arg("max_group_nodes") = 128,
           nb::arg("max_constant_inputs") = nb::none(), nb::arg("tag_nodes") = false);

  nb::class_<onnx_patterns::CastPattern, core::builder::PatternOptimization>(
      m, "CastPattern",
      "Replaces a type-preserving ``Cast(to=T)`` with ``Identity``.\n\n"
      "``x:T -> Cast(to=T) -> y:T`` becomes ``x:T -> Identity -> y:T``.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::CastCastPattern, core::builder::PatternOptimization>(
      m, "CastCastPattern",
      "Collapses two consecutive compatible Cast nodes.\n\n"
      "``x:A -> Cast(B) -> Cast(C) -> y:C`` becomes one safe ``Cast(C)`` "
      "or ``Identity``.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  nb::class_<onnx_patterns::CastCastBinaryPattern, core::builder::PatternOptimization>(
      m, "CastCastBinaryPattern",
      "Moves matching floating-point input Cast nodes after a binary operation.\n\n"
      "``Cast(x), Cast(y) -> Binary`` becomes ``Binary(x, y) -> Cast`` when "
      "precision and use guards allow it.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  nb::class_<onnx_patterns::CastOpCastPattern, core::builder::PatternOptimization>(
      m, "CastOpCastPattern",
      "Moves a unary or binary operation to the result Cast type.\n\n"
      "Compatible input Cast nodes and the trailing result Cast are removed or "
      "relocated while preserving shared outputs.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  nb::class_<onnx_patterns::ClipClipPattern, core::builder::PatternOptimization>(
      m, "ClipClipPattern",
      "Merges two consecutive Clip nodes with complementary bounds.\n\n"
      "``Clip(x, min) -> Clip(x1, , max)`` becomes one ``Clip(x, min, max)`` "
      "when one Clip defines the minimum and the other the maximum.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  nb::class_<onnx_patterns::ReluClipFusionPattern, core::builder::PatternOptimization>(
      m, "ReluClipFusionPattern",
      "Removes Relu before Clip when the Clip minimum is constant and non-negative.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  nb::class_<onnx_patterns::ConstantToInitializerPattern, core::builder::PatternOptimization>(
      m, "ConstantToInitializerPattern",
      "Replaces a Constant node by an initializer and an Identity node.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  nb::class_<onnx_patterns::InitializerUnsqueezeCastPattern, core::builder::PatternOptimization>(
      m, "InitializerUnsqueezeCastPattern",
      "Folds an initializer's Unsqueeze and Cast into the initializer consumed by Add.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  nb::class_<onnx_patterns::ConvBiasNullPattern, core::builder::PatternOptimization>(
      m, "ConvBiasNullPattern", "Removes a null (all-zero) bias input from a Conv node.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ConvAddFusionPattern, core::builder::PatternOptimization>(
      m, "ConvAddFusionPattern",
      "Folds a channel-wise constant Add following a Conv into the Conv bias.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ConvMulFusionPattern, core::builder::PatternOptimization>(
      m, "ConvMulFusionPattern",
      "Folds a scalar or channel-wise constant Mul following a Conv into its constants.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ConvBatchNormalizationFusionPattern,
             core::builder::PatternOptimization>(
      m, "ConvBatchNormalizationFusionPattern",
      "Folds inference BatchNormalization following a Conv into its weights and bias.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::DropoutPattern, core::builder::PatternOptimization>(
      m, "DropoutPattern",
      "Replaces an inference Dropout by an Identity node when its mask output "
      "is unused and training mode is disabled.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  nb::class_<onnx_patterns::IfIdenticalBranchesPattern, core::builder::PatternOptimization>(
      m, "IfIdenticalBranchesPattern", "Inlines an If with alpha-equivalent branches.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  nb::class_<onnx_patterns::IdentityPattern, core::builder::PatternOptimization>(
      m, "IdentityPattern", "Replaces no-op arithmetic and layout operations by an Identity node.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::NotNotPattern, core::builder::PatternOptimization>(
      m, "NotNotPattern", "Fuses two consecutive Not nodes into an Identity node.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  nb::class_<onnx_patterns::PadConvPattern, core::builder::PatternOptimization>(
      m, "PadConvPattern", "Folds a Pad node into the ``pads`` attribute of a following Conv node.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::PadPadFusionPattern, core::builder::PatternOptimization>(
      m, "PadPadFusionPattern",
      "Merges adjacent constant-mode Pad nodes with equal values by summing their pads.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  nb::class_<onnx_patterns::PadPoolPattern, core::builder::PatternOptimization>(
      m, "PadPoolPattern", "Folds zero-valued spatial Pad into safe AveragePool or UINT8 MaxPool.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::SplitConcatPattern, core::builder::PatternOptimization>(
      m, "SplitConcatPattern",
      "Replaces a Split immediately followed by a Concat that restores the "
      "original tensor with an Identity node.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::GathersSplitPattern, core::builder::PatternOptimization>(
      m, "GathersSplitPattern",
      "Replaces sibling Gather nodes selecting contiguous single indices of a "
      "shared input by a single Split node.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::SlicesSplitPattern, core::builder::PatternOptimization>(
      m, "SlicesSplitPattern",
      "Replaces sibling Slice nodes cutting a shared input into contiguous "
      "chunks along one axis by a single Split node.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ConcatEmptyPattern, core::builder::PatternOptimization>(
      m, "ConcatEmptyPattern",
      "Drops empty inputs from a Concat node, reducing it to an Identity when a "
      "single input remains.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  BindPattern<onnx_patterns::ConcatSliceEliminationPattern>(
      m, "ConcatSliceEliminationPattern",
      "Eliminates a Concat followed by exact slices recovering all inputs.");
  nb::class_<onnx_patterns::ConcatGatherPattern, core::builder::PatternOptimization>(
      m, "ConcatGatherPattern",
      "Rewrites a Gather reading a single Concat input into a Gather on that "
      "input directly.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ConcatTwiceUnaryPattern, core::builder::PatternOptimization>(
      m, "ConcatTwiceUnaryPattern",
      "Pushes a shape-preserving unary op ahead of a ``Concat(x, x)`` so the "
      "unary op runs once on ``x``.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::GatherConcatPattern, core::builder::PatternOptimization>(
      m, "GatherConcatPattern",
      "Merges a Concat of single-index Gather nodes on a shared input into one "
      "Gather node.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::GatherGatherPattern, core::builder::PatternOptimization>(
      m, "GatherGatherPattern",
      "Collapses two consecutive scalar Gather nodes into a single Gather node.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  BindPattern<onnx_patterns::GatherSliceToSplitPattern>(
      m, "GatherSliceToSplitPattern",
      "Fuses compatible sibling Gather and Slice ranges into one Split.");
  nb::class_<onnx_patterns::GatherToSlicePattern, core::builder::PatternOptimization>(
      m, "GatherToSlicePattern",
      "Rewrites a Gather selecting a constant scalar, singleton, or "
      "arithmetic-progression index into a Slice (plus Squeeze for a scalar "
      "index).")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  BindPattern<onnx_patterns::GatherUpstreamPropagationPattern>(
      m, "GatherUpstreamPropagationPattern",
      "Moves a scalar or vector constant-index Gather upstream across one "
      "compatible producer (pointwise ops, Transpose, Reshape, MatMul batch "
      "dims, Softmax, LayerNormalization) so it runs on smaller tensors.");
  nb::class_<onnx_patterns::GatherShapePattern, core::builder::PatternOptimization>(
      m, "GatherShapePattern",
      "Rewrites a Gather of a scalar index over a Shape node into a narrowed "
      "Shape node.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::PreShapeNodeEliminationPattern, core::builder::PatternOptimization>(
      m, "PreShapeNodeEliminationPattern",
      "Removes a Cast whose output only feeds Shape nodes, redirecting each "
      "Shape node directly to the Cast's input.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::SliceSlicePattern, core::builder::PatternOptimization>(
      m, "SliceSlicePattern", "Merges two consecutive Slice nodes on distinct axes into one Slice.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::SliceEliminationPattern, core::builder::PatternOptimization>(
      m, "SliceEliminationPattern", "Replaces an identity full-range Slice with Identity.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  BindPattern<onnx_patterns::SliceConcatToSpaceToDepthPattern>(
      m, "SliceConcatToSpaceToDepthPattern",
      "Fuses canonical rank-4 phase slices and channel Concat into SpaceToDepth.");
  nb::class_<onnx_patterns::SequenceConstructAtPattern, core::builder::PatternOptimization>(
      m, "SequenceConstructAtPattern",
      "Replaces a SequenceAt reading a constant index of a SequenceConstruct by "
      "the corresponding input tensor.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::SplitToSequenceSequenceAtPattern, core::builder::PatternOptimization>(
      m, "SplitToSequenceSequenceAtPattern",
      "Replaces a SequenceAt reading a constant index of a SplitToSequence by a "
      "single Split output.")
      .def(nb::init<int>(), nb::arg("priority") = 0);

  nb::class_<onnx_patterns::NotWherePattern, core::builder::PatternOptimization>(
      m, "NotWherePattern", "Rewrites ``Where(Not(c), x, y)`` into ``Where(c, y, x)``.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::UnsqueezeEqualPattern, core::builder::PatternOptimization>(
      m, "UnsqueezeEqualPattern",
      "Rewrites ``Equal(Unsqueeze(x), Unsqueeze(y))`` into ``Equal(x, y)`` "
      "when both Unsqueeze nodes use matching constant axes.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::WhereAddPattern, core::builder::PatternOptimization>(
      m, "WhereAddPattern", "Factors a common additive term from Where branches built with Add.")
      .def(nb::init<int>(), nb::arg("priority") = 0);

  nb::class_<onnx_patterns::ExpandPattern, core::builder::PatternOptimization>(
      m, "ExpandPattern",
      "Replaces ``Expand(x, shape)`` with ``Identity(x)`` when the target shape "
      "equals the input shape.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ExpandBroadcastPattern, core::builder::PatternOptimization>(
      m, "ExpandBroadcastPattern",
      "Drops an ``Expand`` feeding an element-wise binary operator that already "
      "broadcasts the pre-expanded input.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ShapeBasedConcatExpandPattern, core::builder::PatternOptimization>(
      m, "ShapeBasedConcatExpandPattern",
      "Simplifies a dynamic ``Concat`` target when ``Expand`` changes one dimension.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ShapeBasedExpandBroadcastPattern, core::builder::PatternOptimization>(
      m, "ShapeBasedExpandBroadcastPattern",
      "Removes dynamic ``Expand`` nodes before a broadcasting binary operator.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ShapeBasedExpandBroadcastMatMulPattern,
             core::builder::PatternOptimization>(
      m, "ShapeBasedExpandBroadcastMatMulPattern",
      "Removes dynamic ``Expand`` nodes from the batch dimensions of ``MatMul``.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ShapeBasedStaticExpandPattern, core::builder::PatternOptimization>(
      m, "ShapeBasedStaticExpandPattern",
      "Replaces a dynamic ``Expand`` target with an equivalent constant target.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ShapeBasedExpandSwapPattern, core::builder::PatternOptimization>(
      m, "ShapeBasedExpandSwapPattern",
      "Moves input ``Expand`` nodes after a broadcasting binary operator.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ShapeBasedExpandCastWhereSwapPattern,
             core::builder::PatternOptimization>(
      m, "ShapeBasedExpandCastWhereSwapPattern",
      "Moves an ``Expand`` after a compatible ``Cast`` and ``Where`` chain.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ExpandSwapPattern, core::builder::PatternOptimization>(
      m, "ExpandSwapPattern",
      "Moves an ``Expand`` past a following unary-like operator so the operator "
      "runs on the smaller tensor.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::SwapExpandUnsqueezePattern, core::builder::PatternOptimization>(
      m, "SwapExpandUnsqueezePattern",
      "Swaps ``Expand`` and a following ``Unsqueeze`` so the ``Unsqueeze`` runs "
      "on the smaller, pre-expansion tensor.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ExpandUnsqueezeExpandPattern, core::builder::PatternOptimization>(
      m, "ExpandUnsqueezeExpandPattern",
      "Fuses ``Expand``, ``Unsqueeze`` and ``Expand`` into a single ``Unsqueeze`` "
      "followed by one ``Expand``.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  BindPattern<onnx_patterns::ConcatReshapePattern>(
      m, "ConcatReshapePattern", "Simplifies concatenations that construct reshape shapes.");
  BindPattern<onnx_patterns::ReshapePattern>(m, "ReshapePattern",
                                             "Removes or simplifies redundant reshape operations.");
  BindPattern<onnx_patterns::ReduceReshapePattern>(
      m, "ReduceReshapePattern", "Simplifies reshape operations around reductions.");
  BindPattern<onnx_patterns::Reshape2Of3Pattern>(
      m, "Reshape2Of3Pattern", "Simplifies two compatible reshapes among three branches.");
  BindPattern<onnx_patterns::ReshapeReshapeBinaryPattern>(
      m, "ReshapeReshapeBinaryPattern", "Moves compatible reshapes across binary operations.");
  BindPattern<onnx_patterns::ReshapeReshapePattern>(m, "ReshapeReshapePattern",
                                                    "Collapses consecutive compatible reshapes.");
  BindPattern<onnx_patterns::ReshapeSqueezePattern>(m, "ReshapeSqueezePattern",
                                                    "Simplifies a reshape followed by squeeze.");
  BindPattern<onnx_patterns::ShapeBasedEditDistanceReshapePattern>(
      m, "ShapeBasedEditDistanceReshapePattern",
      "Rewrites reshapes according to the distance between known shapes.");
  BindPattern<onnx_patterns::ShapeBasedReshapeIsSqueezePattern>(
      m, "ShapeBasedReshapeIsSqueezePattern", "Replaces eligible reshapes with squeeze.");
  BindPattern<onnx_patterns::ShapedBasedReshapePattern>(
      m, "ShapedBasedReshapePattern",
      "Simplifies reshapes using inferred input and output shapes.");
  BindPattern<onnx_patterns::StaticConcatReshapePattern>(
      m, "StaticConcatReshapePattern", "Folds static concatenated reshape shapes.");
  BindPattern<onnx_patterns::UnsqueezeOrSqueezeReshapePattern>(
      m, "UnsqueezeOrSqueezeReshapePattern",
      "Simplifies reshape operations adjacent to squeeze or unsqueeze.");
  BindPattern<onnx_patterns::UnsqueezeReshapePattern>(
      m, "UnsqueezeReshapePattern", "Simplifies an unsqueeze followed by reshape.");
  BindPattern<onnx_patterns::MulUnsqueezeUnsqueezePattern>(
      m, "MulUnsqueezeUnsqueezePattern", "Simplifies multiplication of unsqueezed inputs.");
  BindPattern<onnx_patterns::SqueezeAddPattern>(
      m, "SqueezeAddPattern", "Moves compatible squeeze operations across addition.");
  BindPattern<onnx_patterns::SqueezeBinaryUnsqueezePattern>(
      m, "SqueezeBinaryUnsqueezePattern",
      "Simplifies squeeze, binary operation, and unsqueeze sequences.");
  BindPattern<onnx_patterns::SwapUnsqueezeTransposePattern>(
      m, "SwapUnsqueezeTransposePattern", "Swaps compatible unsqueeze and transpose operations.");
  BindPattern<onnx_patterns::TransposeEqualReshapePattern>(
      m, "TransposeEqualReshapePattern", "Replaces shape-equivalent transposes with reshapes.");
  BindPattern<onnx_patterns::TransposeReshapeTransposePattern>(
      m, "TransposeReshapeTransposePattern",
      "Simplifies transpose, reshape, and transpose sequences.");
  BindPattern<onnx_patterns::DivMulPattern>(
      m, "DivMulPattern", "Fuses multiplication by a reciprocal into one division.");
  BindPattern<onnx_patterns::STFTFusionPattern>(
      m, "STFTFusionPattern",
      "Fuses a canonical convolution-based DFT subgraph into one standard ONNX STFT.");
  BindPattern<onnx_patterns::MulMulMulScalarPattern>(
      m, "MulMulMulScalarPattern", "Combines scalar factors in multiplication chains.");
  BindPattern<onnx_patterns::SwitchOrderBinaryPattern>(
      m, "SwitchOrderBinaryPattern", "Reorders compatible consecutive binary operations.");
  BindPattern<onnx_patterns::SwapRangeAddScalarPattern>(
      m, "SwapRangeAddScalarPattern", "Moves scalar addition into compatible range operations.");
  BindPattern<onnx_patterns::ReduceArgTopKPattern>(
      m, "ReduceArgTopKPattern", "Simplifies compatible reduction, arg, and TopK operations.");
  BindPattern<onnx_patterns::ReduceSumNormalizePattern>(
      m, "ReduceSumNormalizePattern", "Simplifies reduce-sum normalization subgraphs.");
  BindPattern<onnx_patterns::Sub1MulPattern>(
      m, "Sub1MulPattern", "Simplifies multiplication involving one minus a value.");
  BindPattern<onnx_patterns::SwapUnaryPattern>(m, "SwapUnaryPattern",
                                               "Swaps compatible unary operations.");
  BindPattern<onnx_patterns::SameChildrenPattern>(m, "SameChildrenPattern",
                                                  "Eliminates equivalent child computations.");
  BindPattern<onnx_patterns::SameChildrenFromInputPattern>(
      m, "SameChildrenFromInputPattern", "Eliminates equivalent computations from one input.");
  BindPattern<onnx_patterns::ShapeBasedIdentityPattern>(
      m, "ShapeBasedIdentityPattern", "Eliminates shape-proven identity operations.");
  BindPattern<onnx_patterns::ShapeBasedSameChildrenPattern>(
      m, "ShapeBasedSameChildrenPattern", "Eliminates shape-equivalent child computations.");
  BindPattern<onnx_patterns::ShapeBasedShapeShapeAddPattern>(
      m, "ShapeBasedShapeShapeAddPattern",
      "Exposes the upstream placeholder for additions of two Shape outputs.");
  BindPattern<onnx_patterns::GroupedMatMulPattern>(
      m, "GroupedMatMulPattern",
      "Fuses gathered weights, unrolled MatMuls, or a per-token Loop into GroupedMatMul.", 2);
  BindPattern<onnx_patterns::GemmTransposePattern>(m, "GemmTransposePattern",
                                                   "Folds input transposes into a Gemm operation.");
  BindPattern<onnx_patterns::GemmOutputTransposePattern>(
      m, "GemmOutputTransposePattern", "Folds an output transpose into an unbiased Gemm.");
  BindPattern<onnx_patterns::GemmSumFusionPattern>(
      m, "GemmSumFusionPattern", "Fuses a two-input Sum into an unbiased Gemm bias input.", 2);
  nb::class_<onnx_patterns::MatMulAddPattern, core::builder::PatternOptimization>(
      m, "MatMulAddPattern", "Replaces a compatible MatMul and Add with Gemm.")
      .def(nb::init<int, bool>(), nb::arg("priority") = 2, nb::arg("allow_reshape") = false);
  BindPattern<onnx_patterns::MatMulBatchNormalizationFusionPattern>(
      m, "MatMulBatchNormalizationFusionPattern",
      "Folds constant inference BatchNormalization parameters into a rank-two MatMul.", 2);
  BindPattern<onnx_patterns::MatMulReshape2Of3Pattern>(
      m, "MatMulReshape2Of3Pattern", "Simplifies compatible reshapes around MatMul.");
  BindPattern<onnx_patterns::MatMulScaleFusionPattern>(
      m, "MatMulScaleFusionPattern",
      "Absorbs one safe scalar Mul or Div adjacent to a rank-two MatMul.", 2);
  BindPattern<onnx_patterns::MulMulMatMulPattern>(
      m, "MulMulMatMulPattern", "Moves compatible scalar multiplications across MatMul.");
  BindPattern<onnx_patterns::ReshapeMatMulReshapePattern>(
      m, "ReshapeMatMulReshapePattern", "Simplifies reshape, MatMul, and reshape sequences.");
  BindPattern<onnx_patterns::ShapeBasedMatMulToMulPattern>(
      m, "ShapeBasedMatMulToMulPattern", "Replaces shape-proven scalar MatMul with Mul.");
  BindPattern<onnx_patterns::SwitchReshapeActivationPattern>(
      m, "SwitchReshapeActivationPattern", "Moves compatible activations before Reshape.");
  nb::class_<onnx_patterns::TransposeMatMulPattern, core::builder::PatternOptimization>(
      m, "TransposeMatMulPattern", "Folds compatible transposes into MatMul.")
      .def(nb::init<int, bool>(), nb::arg("priority") = 0, nb::arg("allow_reshape") = false);
  BindPattern<onnx_patterns::TransposeReshapeMatMulPattern>(
      m, "TransposeReshapeMatMulPattern", "Simplifies transpose and reshape inputs to MatMul.");
  BindPattern<onnx_patterns::BatchNormalizationPattern>(
      m, "BatchNormalizationPattern", "Fuses an inference batch-normalization subgraph.");
  BindPattern<onnx_patterns::BatchNormalizationTrainingPattern>(
      m, "BatchNormalizationTrainingPattern", "Fuses a training batch-normalization subgraph.");
  BindPattern<onnx_patterns::CastLayerNormalizationCastPattern>(
      m, "CastLayerNormalizationCastPattern",
      "Removes redundant casts surrounding LayerNormalization.");
  BindPattern<onnx_patterns::LayerNormalizationPattern>(m, "LayerNormalizationPattern",
                                                        "Fuses a layer-normalization subgraph.");
  BindPattern<onnx_patterns::LayerNormalizationScalePattern>(
      m, "LayerNormalizationScalePattern", "Fuses layer normalization with its scale.");
  BindPattern<onnx_patterns::RMSNormalizationPattern>(m, "RMSNormalizationPattern",
                                                      "Fuses an RMS-normalization subgraph.");
  BindPattern<onnx_patterns::RMSNormalizationMulPattern>(
      m, "RMSNormalizationMulPattern", "Fuses RMS normalization with a following scale.");
  BindPattern<onnx_patterns::GeluPattern>(m, "GeluPattern", "Fuses a GELU activation subgraph.");
  BindPattern<onnx_patterns::LeakyReluPattern>(m, "LeakyReluPattern",
                                               "Fuses a LeakyRelu activation subgraph.");
  BindPattern<onnx_patterns::MaxReluPattern>(m, "MaxReluPattern",
                                             "Replaces a compatible maximum with Relu.");
  BindPattern<onnx_patterns::SoftmaxCrossEntropyLossCastPattern>(
      m, "SoftmaxCrossEntropyLossCastPattern",
      "Moves a compatible label cast into SoftmaxCrossEntropyLoss.");
  BindPattern<onnx_patterns::RotaryEmbeddingPattern>(m, "RotaryEmbeddingPattern",
                                                     "Fuses a complete rotary-embedding subgraph.");
  BindPattern<onnx_patterns::RotaryConcatPartPattern>(
      m, "RotaryConcatPartPattern", "Simplifies padded rotary concatenation subgraphs.");
  BindPattern<onnx_patterns::FunctionCausalMaskPattern>(
      m, "FunctionCausalMaskPattern", "Replaces a causal-mask subgraph with a local function.");
  BindPattern<onnx_patterns::FunctionCausalMaskMulAddPattern>(
      m, "FunctionCausalMaskMulAddPattern",
      "Fuses scaling and offset operations into a causal-mask function.");
  BindPattern<onnx_patterns::FunctionCosSinCachePattern>(
      m, "FunctionCosSinCachePattern",
      "Replaces cosine and sine cache construction with a local function.");
  BindPattern<onnx_patterns::FunctionHalfRotaryEmbeddingPattern>(
      m, "FunctionHalfRotaryEmbeddingPattern",
      "Replaces half-rotary embedding construction with a local function.");
  BindPattern<onnx_patterns::FunctionAttentionPattern>(
      m, "FunctionAttentionPattern", "Replaces a scaled dot-product attention subgraph.");
  BindPattern<onnx_patterns::LinearAttentionPattern>(
      m, "LinearAttentionPattern", "Fuses a single-token linear-attention recurrence.");
  BindPattern<onnx_patterns::FunctionAttentionGQAPattern>(
      m, "FunctionAttentionGQAPattern",
      "Replaces grouped-query attention expressed with local functions.");
  BindPattern<onnx_patterns::AttentionGQAPattern>(m, "AttentionGQAPattern",
                                                  "Fuses grouped-query attention cache handling.");
  BindPattern<onnx_patterns::SwapExpandReshapePattern>(
      m, "SwapExpandReshapePattern",
      "Swaps a supported ``Expand`` and constant-shape ``Reshape`` pair.");
  BindPattern<onnx_patterns::LabelEncoderFusionPattern>(
      m, "LabelEncoderFusionPattern", "Composes consecutive ai.onnx.ml LabelEncoder mappings.");
  nb::class_<onnx_patterns::TreeEnsemblePattern, core::builder::PatternOptimization>(
      m, "TreeEnsemblePattern",
      "Replaces a classic tree ensemble with the unified ``TreeEnsemble`` operator.")
      .def(nb::init<int>(), nb::arg("priority") = 1);
  nb::class_<onnx_patterns::TransposeTransposePattern, core::builder::PatternOptimization>(
      m, "TransposeTransposePattern",
      "Merges two consecutive ``Transpose`` nodes into a single ``Transpose`` "
      "or an ``Identity`` when the permutations cancel out.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::TransposeGatherPattern, core::builder::PatternOptimization>(
      m, "TransposeGatherPattern",
      "Removes or reorders a ``Transpose`` feeding a ``Gather`` with a scalar "
      "index.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::UnsqueezeUnsqueezePattern, core::builder::PatternOptimization>(
      m, "UnsqueezeUnsqueezePattern",
      "Merges two consecutive ``Unsqueeze`` nodes into a single ``Unsqueeze``.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::SqueezeUnsqueezePattern, core::builder::PatternOptimization>(
      m, "SqueezeUnsqueezePattern",
      "Simplifies a ``Squeeze``/``Unsqueeze`` pair into an ``Identity`` or a "
      "single ``Squeeze``.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::ShapeTransposePattern, core::builder::PatternOptimization>(
      m, "ShapeTransposePattern",
      "Rewrites ``Shape(Transpose(X, perm))`` into ``Gather(Shape(X), perm)``.")
      .def(nb::init<int>(), nb::arg("priority") = 0);
  nb::class_<onnx_patterns::UnsqueezeShapePattern, core::builder::PatternOptimization>(
      m, "UnsqueezeShapePattern",
      "Rewrites ``Shape(Unsqueeze(X, axes))`` into a ``Concat`` of ranged "
      "``Shape`` slices interleaved with constant ``[1]`` tensors.")
      .def(nb::init<int>(), nb::arg("priority") = 0);

  m.def(
      "registered_pattern_names",
      [](bool include_opt_in) {
        onnx_patterns::RegisterPatterns();
        return core::builder::RegisteredPatternNames(include_opt_in);
      },
      nb::arg("include_opt_in") = false,
      "Returns registered standard ONNX pattern names, excluding opt-in patterns unless requested. "
      "Listing patterns does not enable them.");
  m.def(
      "registered_pattern_sets",
      []() {
        onnx_patterns::RegisterPatterns();
        return core::builder::RegisteredPatternSets();
      },
      "Returns the names in every registered pattern set.");
  m.def(
      "registered_pattern_set_names",
      []() {
        onnx_patterns::RegisterPatterns();
        return core::builder::RegisteredPatternSetNames();
      },
      "Returns registered pattern set names without their members.");
  m.def(
      "register_pattern_set",
      [](const std::string &name, const std::vector<std::string> &pattern_names) {
        onnx_patterns::RegisterPatterns();
        core::builder::RegisterPatternSet(name, pattern_names);
      },
      nb::arg("name"), nb::arg("pattern_names"), "Registers a named set of pattern names.");
  m.def(
      "extend_pattern_set",
      [](const std::string &name, const std::vector<std::string> &pattern_names) {
        onnx_patterns::RegisterPatterns();
        core::builder::ExtendPatternSet(name, pattern_names);
      },
      nb::arg("name"), nb::arg("pattern_names"), "Adds names to an existing pattern set.");
  m.def(
      "unregister_pattern_set",
      [](const std::string &name) {
        onnx_patterns::RegisterPatterns();
        return core::builder::UnregisterPatternSet(name);
      },
      nb::arg("name"), "Removes a custom pattern set.");
  m.def("create_pattern", &CreatePattern, nb::arg("name"), nb::arg("priority") = nb::none(),
        "Creates a standard ONNX pattern by its registered name.");
}
