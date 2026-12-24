// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "test_graph_builder_helpers.h"

#include "onnx_core/builder/model_diagnostic.h"
#include "onnx_helper.h"

#include <gtest/gtest.h>
#include <string>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {

using core::builder::DiagnoseModel;
using core::builder::GraphBuilder;
using core::builder::ModelDiagnostic;
using core::builder::ModelDiagnosticOptions;
using core::builder::ModelDiagnosticReport;
using graph_builder_test::MakeShape;
using graph_builder_test::SchemaLookup;

namespace {

int Count(const ModelDiagnosticReport &report, const std::string &check) {
  int n = 0;
  for (const auto &d : report.diagnostics)
    if (d.check == check)
      ++n;
  return n;
}

ModelDiagnosticReport Diagnose(const ModelProto &model, std::set<std::string> checks = {}) {
  ModelDiagnosticOptions options;
  options.checks = std::move(checks);
  return DiagnoseModel(model, options, SchemaLookup());
}

ModelProto DuplicatedModel() {
  GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 2}));
  builder.MakeInitializer(MakeInitializer<float>("w1", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}));
  builder.MakeInitializer(MakeInitializer<float>("w2", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}));
  const auto a = builder.MakeNode("Add", {"x", "w1"});
  const auto b = builder.MakeNode("Add", {"x", "w1"});
  builder.MakeOutput(a[0]);
  builder.MakeOutput(b[0]);
  return builder.ToModel();
}

ModelProto CleanModel() {
  GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 2}));
  builder.MakeInitializer(MakeInitializer<float>("w1", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f}));
  const auto a = builder.MakeNode("Add", {"x", "w1"});
  builder.MakeOutput(a[0]);
  return builder.ToModel();
}

} // namespace

TEST(ModelDiagnostic, DuplicatesAreReported) {
  const ModelProto model = DuplicatedModel();
  const std::string before = model.SerializeAsString();
  const ModelDiagnosticReport report = Diagnose(model);
  EXPECT_EQ(Count(report, "duplicate.initializer"), 1);
  EXPECT_GE(Count(report, "duplicate.node"), 1);
  EXPECT_EQ(model.SerializeAsString(), before);
  for (const auto &d : report.diagnostics)
    if (d.check == "duplicate.initializer") {
      EXPECT_EQ(d.gain_bytes, 16);
    }
}

TEST(ModelDiagnostic, CleanModelHasNoDuplicates) {
  const ModelDiagnosticReport report = Diagnose(CleanModel(), {"duplicate.*"});
  EXPECT_EQ(report.diagnostics.size(), 0u);
  EXPECT_FALSE(report.Reaches(ModelDiagnostic::Severity::kWarning));
}

TEST(ModelDiagnostic, ExternalWeightsSkipConstantComparison) {
  auto model = CleanModel();
  auto &tensor = model.mutable_graph()->ref_initializer()[0];
  tensor.Clear();
  tensor.set_name("w1");
  tensor.set_data_type(TensorProto::FLOAT);
  tensor.add_dims(2);
  tensor.add_dims(2);
  tensor.set_data_location(TensorProto::EXTERNAL);
  const auto report = Diagnose(model, {"duplicate.constant"});
  ASSERT_EQ(report.skipped.size(), 1u);
  EXPECT_EQ(report.skipped[0].check, "duplicate.constant");
  EXPECT_NE(report.skipped[0].reason.find("external data not loaded"), std::string::npos);
}

TEST(ModelDiagnostic, ViewOutputForcesCopy) {
  GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 3}));
  const auto a = builder.MakeNode("Abs", {"x"});
  const auto r = builder.MakeNode("Identity", {a[0]});
  builder.MakeOutput(r[0]);
  const ModelDiagnosticReport report = Diagnose(builder.ToModel(), {"view.*"});
  for (const auto &d : report.diagnostics)
    EXPECT_EQ(d.check.rfind("view.", 0), 0u);
}

TEST(ModelDiagnostic, DeadNodeAndFiltering) {
  GraphBuilder builder("g", SchemaLookup(), {{"", 28}});
  builder.MakeInput("x", core::symbolic::TensorType::kFloat, MakeShape({2, 2}));
  const auto a = builder.MakeNode("Abs", {"x"});
  builder.MakeNode("Neg", {"x"});
  builder.MakeOutput(a[0]);
  const ModelProto model = builder.ToModel();
  EXPECT_GE(Count(Diagnose(model), "dead.node"), 1);
  ModelDiagnosticOptions options;
  options.skip_checks = {"dead.*"};
  EXPECT_EQ(Count(DiagnoseModel(model, options, SchemaLookup()), "dead.node"), 0);
}

TEST(ModelDiagnostic, ViewAndChartStorageIsNotDead) {
  ModelProto model = CleanModel();
  auto &graph = *model.mutable_graph();
  for (const char *name : {"view_data", "index_data", "chart_data", "dead"})
    graph.ref_initializer().push_back(MakeInitializer<float>(name, {1, 2}, {1.0f, 2.0f}));
  auto &view = *graph.add_extended_initializer()->mutable_view();
  view.set_name("table");
  view.add_blocks()->set_initializer("view_data");
  view.mutable_column_index()->add_blocks()->set_initializer("index_data");
  auto &plot = *graph.add_extended_initializer()->mutable_chart();
  plot.set_name("plot");
  plot.mutable_view()->add_blocks()->set_initializer("chart_data");
  graph.ref_node().push_back(MakeNode("FrameShape", {"table"}, {"frame_shape"}, "frame.onnx"));
  graph.add_output()->set_name("frame_shape");

  const ModelDiagnosticReport report = Diagnose(model, {"dead.initializer"});
  ASSERT_EQ(report.diagnostics.size(), 1u);
  EXPECT_EQ(report.diagnostics[0].values, std::vector<std::string>{"dead"});
}

TEST(ModelDiagnostic, ReportFormats) {
  ModelDiagnosticReport report = Diagnose(DuplicatedModel());
  const std::string json = report.ToJson();
  EXPECT_NE(json.find("\"schema_version\": 1"), std::string::npos);
  EXPECT_NE(json.find("duplicate.initializer"), std::string::npos);
  EXPECT_NE(report.ToText(50).find("Summary"), std::string::npos);
  EXPECT_NE(report.ToMarkdown(50).find("duplicate.initializer"), std::string::npos);
  EXPECT_NE(report.ToHtml(50).find("<html"), std::string::npos);
  EXPECT_FALSE(report.skipped.empty());
  report.FilterMinSeverity(ModelDiagnostic::Severity::kError);
  EXPECT_TRUE(report.diagnostics.empty());
}

} // namespace Test
