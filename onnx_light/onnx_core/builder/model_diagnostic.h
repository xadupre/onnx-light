// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "onnx_core/builder/graph_builder.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_proto/onnx.h"

/**
 * @file model_diagnostic.h
 * @brief Read-only model diagnostic (:cpp:func:`DiagnoseModel`).
 *
 * The diagnostic inspects a model without modifying it and reports situations
 * that deserve a check: view operators forced to copy, duplicated information,
 * patterns that could apply, dead code. Every check is an independent function
 * registered in a table (see :cpp:func:`RegisteredDiagnosticChecks`) so checks
 * can be filtered and new ones added. Checks that cannot be evaluated are never
 * silently ignored: they are listed in :cpp:member:`ModelDiagnosticReport::skipped`
 * together with the reason.
 */

namespace ONNX_LIGHT_NAMESPACE::core::builder {

/// One situation reported by a diagnostic check.
struct ModelDiagnostic {
  /// Severity of a diagnostic, ordered from the least to the most severe.
  enum class Severity { kInfo, kWarning, kError };

  /// Stable check name, for example ``view.forced_copy``.
  std::string check;
  Severity severity = Severity::kInfo;
  /// Root graph, function or nested subgraph the diagnostic belongs to.
  std::vector<std::string> graph_path;
  /// Position-independent scope and subject key used when comparing reports.
  std::string match_identity;
  /// Node name (or ``op_type#index`` for an unnamed node), empty when none.
  std::string node;
  /// Operator type of the node, empty when none.
  std::string op_type;
  std::vector<std::string> values;
  std::string message;
  /// Suggested action, for example ``apply pattern X``.
  std::string suggestion;
  /// Estimated gain in bytes (0 when unknown).
  int64_t gain_bytes = 0;
  /// Estimated number of buffer copies avoided.
  int64_t gain_copies = 0;
  /// Number of matches, for pattern diagnostics.
  int64_t matches = 0;
};

/// Returns ``info``, ``warning`` or ``error``.
const char *SeverityName(ModelDiagnostic::Severity severity);

/// Selects what :cpp:func:`DiagnoseModel` evaluates.
struct ModelDiagnosticOptions {
  /// Target device used to select the registered patterns.
  symbolic::Device device = symbolic::Device::kCPU;
  /// Patterns to evaluate. Empty selects the patterns registered for the device.
  std::vector<std::string> patterns;
  /// Checks to run; each entry is a check name or a glob with ``*`` (``view.*``).
  /// Empty runs every check.
  std::set<std::string> checks;
  /// Checks to exclude, with the same syntax as ``checks``.
  std::set<std::string> skip_checks;
  /// Values of the symbolic dimensions, recorded in the report.
  std::map<std::string, int64_t> dims;
  /// Path of the model, recorded in the report.
  std::string model_path;
};

/// Records a check that could not be evaluated.
struct SkippedCheck {
  std::string check;
  std::string reason;
};

/// Counts describing the analysed model.
struct ModelSummary {
  std::string path;
  std::map<std::string, int64_t> opsets;
  int64_t nodes = 0;
  int64_t initializers = 0;
  int64_t functions = 0;
  int64_t subgraphs = 0;
  int64_t initializer_bytes = 0;
};

/// Action derived from the diagnostics, ranked by estimated gain.
struct DiagnosticAction {
  std::string check;
  std::string suggestion;
  int64_t count = 0;
  int64_t matches = 0;
  int64_t gain_bytes = 0;
  int64_t gain_copies = 0;
};

/// Version of the JSON schema produced by :cpp:func:`ModelDiagnosticReport::ToJson`.
inline constexpr int kModelDiagnosticSchemaVersion = 1;

/// Structured report serialized by every output format.
struct ModelDiagnosticReport {
  ModelSummary model;
  ModelDiagnosticOptions options;
  std::vector<ModelDiagnostic> diagnostics;
  std::vector<SkippedCheck> skipped;
  /// Analysis time in nanoseconds per executed check.
  std::map<std::string, int64_t> check_time_ns;

  /// Number of diagnostics per severity name.
  std::map<std::string, int64_t> CountBySeverity() const;
  /// Number of diagnostics per check name.
  std::map<std::string, int64_t> CountByCheck() const;
  /// Returns ``true`` when a diagnostic reaches ``severity``.
  bool Reaches(ModelDiagnostic::Severity severity) const;
  /// Actions sorted by decreasing estimated gain.
  std::vector<DiagnosticAction> Actions() const;
  /// Keeps only diagnostics at or above ``severity``.
  void FilterMinSeverity(ModelDiagnostic::Severity severity);

  /// Text for a terminal; ``max_items`` caps the items per check (0 = unlimited).
  std::string ToText(std::size_t max_items = 50) const;
  /// Reference format, versioned by ``schema_version``.
  std::string ToJson() const;
  /// Markdown for an issue or a pull request.
  std::string ToMarkdown(std::size_t max_items = 50) const;
  /// Self-contained HTML page.
  std::string ToHtml(std::size_t max_items = 50) const;
};

/// Returns the names of the registered checks, in execution order.
std::vector<std::string> RegisteredDiagnosticChecks();

/// Diagnoses ``model`` without modifying it.
ONNX_LIGHT_CORE_API ModelDiagnosticReport
DiagnoseModel(const ModelProto &model, const ModelDiagnosticOptions &options = {},
              GraphBuilder::SchemaLookupFn schema_lookup = {});

} // namespace ONNX_LIGHT_NAMESPACE::core::builder
