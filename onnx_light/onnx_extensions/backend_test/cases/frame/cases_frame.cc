// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/backend_test/cases/frame/cases_frame.h"

#include <string>
#include <vector>

#include "onnx_core/backend_test/expect.h"
#include "onnx_proto/onnx_helper.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test {
using namespace core::backend_test;
using namespace core::runtime;

namespace {

TensorProto Matrix(int32_t dtype, int64_t columns, int64_t rows) {
  TensorProto tensor;
  tensor.set_data_type(dtype);
  tensor.add_dims(columns);
  tensor.add_dims(rows);
  return tensor;
}

ViewBlockProto &AddBlock(ViewProto &view, const std::vector<std::string> &names, int32_t dtype) {
  ViewBlockProto &block = *view.add_blocks();
  for (const auto &name : names)
    block.add_column_names(name);
  block.mutable_type()->mutable_tensor_type()->set_elem_type(dtype);
  return block;
}

/// Returns a view of 3 rows and 4 columns in 3 blocks: FLOAT (a, b), INT64 (c) with a validity
/// mask and a dictionary-encoded STRING column (d).
ViewProto MakeView(const std::string &name) {
  ViewProto view;
  view.set_name(name);
  view.set_num_rows(3);
  TensorProto floats = Matrix(TensorProto::FLOAT, 2, 3);
  for (const float value : {1.f, 2.f, 3.f, 4.f, 5.f, 6.f})
    floats.add_float_data(value);
  *AddBlock(view, {"a", "b"}, TensorProto::FLOAT).mutable_tensor() = std::move(floats);
  ViewBlockProto &ints = AddBlock(view, {"c"}, TensorProto::INT64);
  TensorProto values = Matrix(TensorProto::INT64, 1, 3);
  for (const int64_t value : {7, 8, 9})
    values.add_int64_data(value);
  *ints.mutable_tensor() = std::move(values);
  TensorProto validity = Matrix(TensorProto::BOOL, 1, 3);
  for (const int32_t value : {1, 0, 1})
    validity.add_int32_data(value);
  *ints.mutable_validity() = std::move(validity);
  ViewBlockProto &strings = AddBlock(view, {"d"}, TensorProto::STRING);
  TensorProto codes = Matrix(TensorProto::INT32, 1, 3);
  for (const int32_t value : {0, -1, 1})
    codes.add_int32_data(value);
  *strings.mutable_tensor() = std::move(codes);
  TensorProto dictionary;
  dictionary.set_data_type(TensorProto::STRING);
  dictionary.add_dims(2);
  dictionary.add_string_data("x");
  dictionary.add_string_data("y");
  *strings.mutable_dictionary() = std::move(dictionary);
  return view;
}

void AddInitializer(GraphProto &graph, const std::string &name, std::vector<int64_t> values,
                    bool scalar = false) {
  TensorProto &tensor = *graph.add_initializer();
  tensor.set_name(name);
  tensor.set_data_type(TensorProto::INT64);
  if (!scalar)
    tensor.add_dims(static_cast<int64_t>(values.size()));
  for (const int64_t value : values)
    tensor.add_int64_data(value);
}

NodeProto &AddNode(GraphProto &graph, const std::string &op, std::vector<std::string> inputs,
                   const std::string &output) {
  NodeProto &node = *graph.add_node();
  node.set_domain("frame.onnx");
  node.set_op_type(op);
  for (const auto &input : inputs)
    node.add_input(input);
  node.add_output(output);
  return node;
}

struct FrameCase {
  std::string name;
  std::string op;
  std::vector<int64_t> expected;
  /// Adds the tested node, which reads ``V`` and writes ``W``, and its initializers.
  void (*build)(GraphProto &graph);
  /// The tested node writes a chart ``C``; the shape of ``V`` is then the output.
  const char *chart_type = nullptr;
  /// Shape inference cannot count the rows of ``W`` (a filter), they stay undeclared.
  bool dynamic_rows = false;
};

const std::vector<FrameCase> &FrameCases() {
  static const std::vector<FrameCase> cases{
      {"shape", "FrameShape", {3, 4, 3}, nullptr},
      {"concat_columns",
       "FrameConcat",
       {3, 5, 4},
       [](GraphProto &graph) {
         TensorProto &tensor = *graph.add_initializer();
         tensor.set_name("T");
         tensor.set_data_type(TensorProto::DOUBLE);
         tensor.add_dims(3);
         for (const double value : {0.5, 1.5, 2.5})
           tensor.add_double_data(value);
         AddAttribute(AddNode(graph, "FrameConcat", {"V", "T"}, "W"), "names",
                      std::vector<std::string>{"e"});
       }},
      {"concat_rows",
       "FrameConcat",
       {6, 4, 3},
       [](GraphProto &graph) {
         AddAttribute<int64_t>(AddNode(graph, "FrameConcat", {"V", "V"}, "W"), "axis", 0);
       }},
      {"slice_rows",
       "FrameSlice",
       {2, 4, 3},
       [](GraphProto &graph) {
         AddInitializer(graph, "starts", {1});
         AddInitializer(graph, "ends", {3});
         AddNode(graph, "FrameSlice", {"V", "starts", "ends"}, "W");
       }},
      {"slice_columns_reversed",
       "FrameSlice",
       {3, 3, 3},
       [](GraphProto &graph) {
         AddInitializer(graph, "starts", {-1});
         AddInitializer(graph, "ends", {-4});
         // Keeps d, c and b: three columns from three blocks.
         AddInitializer(graph, "steps", {-1});
         AddAttribute<int64_t>(AddNode(graph, "FrameSlice", {"V", "starts", "ends", "steps"}, "W"),
                               "axis", 1);
       }},
      {"gather_rows",
       "FrameGather",
       {4, 4, 3},
       [](GraphProto &graph) {
         AddInitializer(graph, "indices", {2, 0, 2, -2});
         AddNode(graph, "FrameGather", {"V", "indices"}, "W");
       }},
      {"gather_row_scalar",
       "FrameGather",
       {1, 4, 3},
       [](GraphProto &graph) {
         AddInitializer(graph, "indices", {1}, true);
         AddNode(graph, "FrameGather", {"V", "indices"}, "W");
       }},
      {"gather_columns",
       "FrameGather",
       {3, 2, 2},
       [](GraphProto &graph) {
         AddInitializer(graph, "indices", {3, 0});
         AddAttribute<int64_t>(AddNode(graph, "FrameGather", {"V", "indices"}, "W"), "axis", 1);
       }},
      {"sql_select_all",
       "FrameSQL",
       {3, 4, 3},
       [](GraphProto &graph) {
         NodeProto &node = AddNode(graph, "FrameSQL", {"V"}, "W");
         AddAttribute(node, "query", std::string("SELECT * FROM t"));
         AddAttribute(node, "table_names", std::vector<std::string>{"t"});
       }},
      {"sql_select_columns",
       "FrameSQL",
       {3, 2, 2},
       [](GraphProto &graph) {
         NodeProto &node = AddNode(graph, "FrameSQL", {"V"}, "W");
         AddAttribute(node, "query", std::string("select d, \"a\" from t;"));
         AddAttribute(node, "table_names", std::vector<std::string>{"t"});
       }},
      {"sql_where_order_limit",
       "FrameSQL",
       {1, 2, 2},
       [](GraphProto &graph) {
         NodeProto &node = AddNode(graph, "FrameSQL", {"V"}, "W");
         AddAttribute(node, "query",
                      std::string("SELECT d, a FROM t WHERE c IS NOT NULL AND d <> 'x' "
                                  "ORDER BY a DESC LIMIT 1"));
         AddAttribute(node, "table_names", std::vector<std::string>{"t"});
       },
       nullptr,
       true},
      {"sql_order_offset",
       "FrameSQL",
       {2, 4, 3},
       [](GraphProto &graph) {
         NodeProto &node = AddNode(graph, "FrameSQL", {"V"}, "W");
         AddAttribute(node, "query", std::string("SELECT * FROM t ORDER BY c DESC OFFSET 1"));
         AddAttribute(node, "table_names", std::vector<std::string>{"t"});
       }},
      {"graph_hist",
       "FrameGraph",
       {3, 4, 3},
       [](GraphProto &graph) {
         NodeProto &node = AddNode(graph, "FrameGraph", {"V"}, "C");
         AddAttribute(node, "type", std::string("hist"));
         AddAttribute(node, "metadata_keys", std::vector<std::string>{"x", "bins"});
         AddAttribute(node, "metadata_values", std::vector<std::string>{"a", "10"});
       },
       "hist"},
      {"graph_xy",
       "FrameGraph",
       {3, 4, 3},
       [](GraphProto &graph) {
         NodeProto &node = AddNode(graph, "FrameGraph", {"V"}, "C");
         AddAttribute(node, "type", std::string("xy"));
         AddAttribute(node, "metadata_keys", std::vector<std::string>{"x", "y", "title"});
         AddAttribute(node, "metadata_values", std::vector<std::string>{"a", "c", "c against a"});
       },
       "xy"},
  };
  return cases;
}

} // namespace

void CollectFrameTestCases(std::vector<TestCase> &registry, const std::string &op_type,
                           TestMode mode) {
  if (mode == TestMode::BENCHMARK)
    return;
  for (const FrameCase &frame_case : FrameCases()) {
    if (!op_type.empty() && op_type != frame_case.op)
      continue;
    const std::string name = "test_cc_frame_" + frame_case.name;
    TestCase test(name, name, TestCaseKind::NODE, TestCaseTag::FRAME_ONNX);
    test.build = [frame_case, name](bool) {
      BuiltCase result;
      ModelProto &model = result.model;
      model.set_ir_version(10);
      model.set_producer_name("backend-test");
      auto *opset = model.add_opset_import();
      opset->set_domain("frame.onnx");
      opset->set_version(1);
      GraphProto &graph = *model.mutable_graph();
      graph.set_name(name);
      *graph.add_extended_initializer()->mutable_view() = MakeView("V");
      std::string shaped = "V";
      if (frame_case.chart_type != nullptr) {
        frame_case.build(graph);
        // Declares the chart, no tensor output can compare it, see the kernel tests.
        ValueInfoProto &info = *graph.add_value_info();
        info.set_name("C");
        info.mutable_type()->mutable_chart_type()->set_type(frame_case.chart_type);
      } else if (frame_case.build != nullptr) {
        frame_case.build(graph);
        shaped = "W";
        // Declares the intermediate view so that shape inference adds no value_info name.
        ValueInfoProto &info = *graph.add_value_info();
        info.set_name("W");
        ViewTypeProto &view_type = *info.mutable_type()->mutable_view_type();
        if (frame_case.dynamic_rows)
          view_type.mutable_num_rows()->set_dim_param("W_rows");
        else
          view_type.mutable_num_rows()->set_dim_value(frame_case.expected[0]);
      }
      AddNode(graph, "FrameShape", {shaped}, "S");
      ValueInfoProto &output = *graph.add_output();
      output.set_name("S");
      auto *type = output.mutable_type()->mutable_tensor_type();
      type->set_elem_type(TensorProto::INT64);
      type->mutable_shape()->add_dim()->set_dim_value(3);
      DataSet data;
      data.outputs.push_back(Tensor::FromInt64("S", {3}, frame_case.expected));
      result.data_sets.push_back(std::move(data));
      return result;
    };
    registry.push_back(std::move(test));
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test
