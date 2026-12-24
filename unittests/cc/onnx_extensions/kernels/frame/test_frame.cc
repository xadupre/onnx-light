// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/quantization.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_extensions/kernels/kernels/frame/kernel_frame.h"
#include "onnx_proto/onnx_helper.h"
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using namespace ONNX_LIGHT_NAMESPACE::core::runtime;
namespace frame = ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::frame;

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

/// Returns a view of 3 rows: FLOAT (a, b), INT64 (c) with a validity mask and a
/// dictionary-encoded STRING column (d).
ViewProto MakeView(const std::vector<std::string> &dictionary = {"x", "y"}) {
  ViewProto view;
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
  TensorProto words;
  words.set_data_type(TensorProto::STRING);
  words.add_dims(static_cast<int64_t>(dictionary.size()));
  for (const auto &word : dictionary)
    words.add_string_data(utils::String(word));
  *strings.mutable_dictionary() = std::move(words);
  return view;
}

NodeProto Node(const std::string &op, const std::vector<std::string> &inputs) {
  NodeProto node;
  node.set_domain("frame.onnx");
  node.set_op_type(op);
  for (const auto &input : inputs)
    node.add_input(input);
  node.add_output("W");
  return node;
}

template <class Kernel> ViewProto RunKernel(RuntimeContext &rt, const NodeProto &node) {
  Kernel kernel(rt.kernel_ctx());
  kernel.set_node(node);
  kernel.Run(rt);
  const RuntimeValue &value = rt.GetValue("W");
  EXPECT_EQ(value.kind, RuntimeValue::Kind::kView);
  return value.View();
}

template <class T> std::vector<T> Values(const TensorProto &proto) {
  const Tensor tensor = TensorFromProto(proto);
  const T *data = reinterpret_cast<const T *>(tensor.bytes());
  return std::vector<T>(data, data + tensor.element_count());
}

std::vector<std::string> Strings(const TensorProto &proto) {
  const Tensor tensor = TensorFromProto(proto);
  return tensor.AsStrings();
}

std::vector<std::string> Names(const ViewBlockProto &block) {
  std::vector<std::string> names;
  for (const auto &name : block.column_names())
    names.emplace_back(name);
  return names;
}

std::vector<std::string> Order(const ViewProto &view) {
  std::vector<std::string> names;
  for (const auto &name : view.column_order())
    names.emplace_back(name);
  return names;
}

} // namespace

TEST(FrameKernels, ShapeCountsRowsColumnsBlocks) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  NodeProto node;
  node.set_domain("frame.onnx");
  node.set_op_type("FrameShape");
  node.add_input("V");
  node.add_output("S");
  frame::FrameShape kernel(rt.kernel_ctx());
  kernel.set_node(node);
  kernel.Run(rt);
  const int64_t *shape = rt.Get("S").AsInt64();
  EXPECT_EQ(std::vector<int64_t>(shape, shape + 3), (std::vector<int64_t>{3, 4, 3}));
}

TEST(FrameKernels, GatherRowsKeepsValidityAndDictionary) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  rt.Put("I", Tensor::FromInt64("I", {3}, {2, -3, 1}));
  const ViewProto out = RunKernel<frame::FrameGather>(rt, Node("FrameGather", {"V", "I"}));
  EXPECT_EQ(out.known_num_rows(), 3);
  ASSERT_EQ(out.blocks().size(), 3);
  EXPECT_EQ(Values<float>(out.blocks()[0].tensor()),
            (std::vector<float>{3.f, 1.f, 2.f, 6.f, 4.f, 5.f}));
  EXPECT_EQ(Values<int64_t>(out.blocks()[1].tensor()), (std::vector<int64_t>{9, 7, 8}));
  EXPECT_EQ(Values<uint8_t>(out.blocks()[1].validity()), (std::vector<uint8_t>{1, 1, 0}));
  EXPECT_EQ(Values<int32_t>(out.blocks()[2].tensor()), (std::vector<int32_t>{1, 0, -1}));
  EXPECT_EQ(Strings(out.blocks()[2].dictionary()), (std::vector<std::string>{"x", "y"}));
  EXPECT_FALSE(out.blocks()[0].type().tensor_type().has_shape());

  rt.Put("I", Tensor::FromInt64("I", {1}, {3}));
  EXPECT_THROW(RunKernel<frame::FrameGather>(rt, Node("FrameGather", {"V", "I"})),
               std::invalid_argument);
}

TEST(FrameKernels, GatherColumnsSplitsBlocksAndRecordsOrder) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  rt.Put("I", Tensor::FromInt64("I", {2}, {3, 1}));
  NodeProto node = Node("FrameGather", {"V", "I"});
  AddAttribute<int64_t>(node, "axis", 1);
  const ViewProto out = RunKernel<frame::FrameGather>(rt, node);
  ASSERT_EQ(out.blocks().size(), 2);
  EXPECT_EQ(Names(out.blocks()[0]), (std::vector<std::string>{"b"}));
  EXPECT_EQ(Values<float>(out.blocks()[0].tensor()), (std::vector<float>{4.f, 5.f, 6.f}));
  EXPECT_EQ(Names(out.blocks()[1]), (std::vector<std::string>{"d"}));
  EXPECT_TRUE(out.blocks()[1].has_dictionary());
  EXPECT_EQ(Order(out), (std::vector<std::string>{"d", "b"}));

  rt.Put("I", Tensor::FromInt64("I", {2}, {0, -4}));
  EXPECT_THROW(RunKernel<frame::FrameGather>(rt, node), std::invalid_argument);
}

TEST(FrameKernels, SliceColumnsBackwards) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  rt.Put("starts", Tensor::FromInt64("starts", {1}, {-1}));
  rt.Put("ends", Tensor::FromInt64("ends", {1}, {-4}));
  rt.Put("steps", Tensor::FromInt64("steps", {1}, {-1}));
  NodeProto node = Node("FrameSlice", {"V", "starts", "ends", "steps"});
  AddAttribute<int64_t>(node, "axis", 1);
  const ViewProto out = RunKernel<frame::FrameSlice>(rt, node);
  EXPECT_EQ(Order(out), (std::vector<std::string>{"d", "c", "b"}));
  ASSERT_EQ(out.blocks().size(), 3);
  EXPECT_EQ(Values<int64_t>(out.blocks()[1].tensor()), (std::vector<int64_t>{7, 8, 9}));
  EXPECT_EQ(Values<uint8_t>(out.blocks()[1].validity()), (std::vector<uint8_t>{1, 0, 1}));
}

TEST(FrameKernels, ConcatRowsMergesDictionaries) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  rt.PutValue("U", RuntimeValue(MakeView({"y", "z"})));
  NodeProto node = Node("FrameConcat", {"V", "U"});
  AddAttribute<int64_t>(node, "axis", 0);
  const ViewProto out = RunKernel<frame::FrameConcat>(rt, node);
  EXPECT_EQ(out.known_num_rows(), 6);
  EXPECT_EQ(Values<float>(out.blocks()[0].tensor()),
            (std::vector<float>{1.f, 2.f, 3.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 4.f, 5.f, 6.f}));
  EXPECT_EQ(Values<uint8_t>(out.blocks()[1].validity()), (std::vector<uint8_t>{1, 0, 1, 1, 0, 1}));
  EXPECT_EQ(Strings(out.blocks()[2].dictionary()), (std::vector<std::string>{"x", "y", "z"}));
  EXPECT_EQ(Values<int32_t>(out.blocks()[2].tensor()), (std::vector<int32_t>{0, -1, 1, 1, -1, 2}));
}

TEST(FrameKernels, ConcatRowsFillsMissingValidity) {
  RuntimeContext rt;
  ViewProto plain = MakeView();
  plain.mutable_blocks(1)->clear_validity();
  rt.PutValue("V", RuntimeValue(plain));
  rt.PutValue("U", RuntimeValue(MakeView()));
  NodeProto node = Node("FrameConcat", {"V", "U"});
  AddAttribute<int64_t>(node, "axis", 0);
  const ViewProto out = RunKernel<frame::FrameConcat>(rt, node);
  EXPECT_EQ(Values<uint8_t>(out.blocks()[1].validity()), (std::vector<uint8_t>{1, 1, 1, 1, 0, 1}));
}

TEST(FrameKernels, ConcatColumnsAppendsTensors) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  rt.Put("T", Tensor::FromInt64("T", {3}, {10, 11, 12}));
  NodeProto node = Node("FrameConcat", {"V", "T"});
  AddAttribute(node, "names", std::vector<std::string>{"e"});
  const ViewProto out = RunKernel<frame::FrameConcat>(rt, node);
  ASSERT_EQ(out.blocks().size(), 4);
  EXPECT_EQ(Names(out.blocks()[3]), (std::vector<std::string>{"e"}));
  EXPECT_EQ(Values<int64_t>(out.blocks()[3].tensor()), (std::vector<int64_t>{10, 11, 12}));

  NodeProto duplicate = Node("FrameConcat", {"V", "T"});
  AddAttribute(duplicate, "names", std::vector<std::string>{"a"});
  EXPECT_THROW(RunKernel<frame::FrameConcat>(rt, duplicate), std::invalid_argument);
  rt.Put("T", Tensor::FromInt64("T", {2}, {10, 11}));
  EXPECT_THROW(RunKernel<frame::FrameConcat>(rt, node), std::invalid_argument);
}

TEST(FrameKernels, ConcatRowsRejectsDifferentSchemas) {
  RuntimeContext rt;
  ViewProto other = MakeView();
  other.mutable_blocks(0)->clear_column_names();
  other.mutable_blocks(0)->add_column_names("z");
  other.mutable_blocks(0)->add_column_names("b");
  rt.PutValue("V", RuntimeValue(MakeView()));
  rt.PutValue("U", RuntimeValue(other));
  NodeProto node = Node("FrameConcat", {"V", "U"});
  AddAttribute<int64_t>(node, "axis", 0);
  EXPECT_THROW(RunKernel<frame::FrameConcat>(rt, node), std::invalid_argument);
}

TEST(FrameKernels, ConcatRowsMatchesColumnsAcrossBlockGroupings) {
  RuntimeContext rt;
  // U holds the FLOAT columns a and b in two blocks instead of one.
  ViewProto split = MakeView();
  ViewProto grouped = MakeView();
  split.clear_blocks();
  for (const auto &[name, offset] : {std::pair<std::string, float>{"a", 0.f}, {"b", 3.f}}) {
    TensorProto floats = Matrix(TensorProto::FLOAT, 1, 3);
    for (const float value : {1.f, 2.f, 3.f})
      floats.add_float_data(value + offset);
    *AddBlock(split, {name}, TensorProto::FLOAT).mutable_tensor() = std::move(floats);
  }
  split.add_blocks()->CopyFrom(grouped.blocks()[1]);
  split.add_blocks()->CopyFrom(grouped.blocks()[2]);
  rt.PutValue("V", RuntimeValue(MakeView()));
  rt.PutValue("U", RuntimeValue(split));
  NodeProto node = Node("FrameConcat", {"V", "U"});
  AddAttribute<int64_t>(node, "axis", 0);
  const ViewProto out = RunKernel<frame::FrameConcat>(rt, node);
  ASSERT_EQ(out.blocks().size(), 3);
  EXPECT_EQ(Names(out.blocks()[0]), (std::vector<std::string>{"a", "b"}));
  EXPECT_EQ(Values<float>(out.blocks()[0].tensor()),
            (std::vector<float>{1.f, 2.f, 3.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 4.f, 5.f, 6.f}));
  EXPECT_EQ(Values<int64_t>(out.blocks()[1].tensor()), (std::vector<int64_t>{7, 8, 9, 7, 8, 9}));
}

TEST(FrameKernels, ConcatColumnsKeepsColumnIndex) {
  const auto with_index = [](ViewProto view, const std::vector<int64_t> &labels) {
    ViewProto &index = view.ref_column_index();
    index.set_num_rows(static_cast<int64_t>(labels.size()));
    TensorProto values = Matrix(TensorProto::INT64, 1, static_cast<int64_t>(labels.size()));
    for (const int64_t label : labels)
      values.add_int64_data(label);
    *AddBlock(index, {"level"}, TensorProto::INT64).mutable_tensor() = std::move(values);
    return view;
  };
  ViewProto extra;
  extra.set_num_rows(3);
  TensorProto values = Matrix(TensorProto::FLOAT, 1, 3);
  for (const float value : {0.f, 0.f, 0.f})
    values.add_float_data(value);
  *AddBlock(extra, {"e"}, TensorProto::FLOAT).mutable_tensor() = std::move(values);
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(with_index(MakeView(), {0, 1, 2, 3})));
  rt.PutValue("U", RuntimeValue(with_index(extra, {9})));
  rt.PutValue("X", RuntimeValue(extra));

  const ViewProto single = RunKernel<frame::FrameConcat>(rt, Node("FrameConcat", {"V"}));
  ASSERT_TRUE(single.has_column_index());
  EXPECT_EQ(Values<int64_t>(single.column_index().blocks()[0].tensor()),
            (std::vector<int64_t>{0, 1, 2, 3}));
  const ViewProto both = RunKernel<frame::FrameConcat>(rt, Node("FrameConcat", {"V", "U"}));
  ASSERT_TRUE(both.has_column_index());
  EXPECT_EQ(both.column_index().known_num_rows(), 5);
  EXPECT_EQ(Values<int64_t>(both.column_index().blocks()[0].tensor()),
            (std::vector<int64_t>{0, 1, 2, 3, 9}));
  EXPECT_THROW(RunKernel<frame::FrameConcat>(rt, Node("FrameConcat", {"V", "X"})),
               std::invalid_argument);
}

TEST(FrameKernels, ConcatRowsEncodesPlainStringsIntoDictionary) {
  RuntimeContext rt;
  // U stores the STRING column d as strings instead of dictionary codes.
  ViewProto plain = MakeView();
  ViewBlockProto &strings = *plain.mutable_blocks(2);
  strings.clear_dictionary();
  TensorProto words = Matrix(TensorProto::STRING, 1, 3);
  for (const char *word : {"z", "x", "z"})
    words.add_string_data(utils::String(word));
  *strings.mutable_tensor() = std::move(words);
  rt.PutValue("V", RuntimeValue(MakeView()));
  rt.PutValue("U", RuntimeValue(plain));
  NodeProto node = Node("FrameConcat", {"V", "U"});
  AddAttribute<int64_t>(node, "axis", 0);
  const ViewProto out = RunKernel<frame::FrameConcat>(rt, node);
  EXPECT_EQ(Strings(out.blocks()[2].dictionary()), (std::vector<std::string>{"x", "y", "z"}));
  EXPECT_EQ(Values<int32_t>(out.blocks()[2].tensor()), (std::vector<int32_t>{0, -1, 1, 2, 0, 2}));

  // The same inputs in the other order give a dictionary-coded output as well. Existing
  // dictionaries are merged before plain strings are encoded, so V's entries come first.
  NodeProto reversed = Node("FrameConcat", {"U", "V"});
  AddAttribute<int64_t>(reversed, "axis", 0);
  const ViewProto back = RunKernel<frame::FrameConcat>(rt, reversed);
  EXPECT_EQ(Strings(back.blocks()[2].dictionary()), (std::vector<std::string>{"x", "y", "z"}));
  EXPECT_EQ(Values<int32_t>(back.blocks()[2].tensor()), (std::vector<int32_t>{2, 0, 2, 0, -1, 1}));
}

TEST(FrameKernels, ConcatColumnsKeepsUnnamedColumnIndexLevels) {
  ViewProto view = MakeView();
  ViewProto &index = view.ref_column_index();
  index.set_num_rows(4);
  TensorProto labels = Matrix(TensorProto::INT64, 1, 4);
  for (const int64_t label : {0, 1, 2, 3})
    labels.add_int64_data(label);
  *AddBlock(index, {""}, TensorProto::INT64).mutable_tensor() = std::move(labels);
  TensorProto names = Matrix(TensorProto::STRING, 1, 4);
  for (const char *name : {"p", "q", "r", "s"})
    names.add_string_data(utils::String(name));
  *AddBlock(index, {""}, TensorProto::STRING).mutable_tensor() = std::move(names);
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(view));
  const ViewProto out = RunKernel<frame::FrameConcat>(rt, Node("FrameConcat", {"V"}));
  ASSERT_TRUE(out.has_column_index());
  ASSERT_EQ(out.column_index().blocks().size(), 2);
  EXPECT_EQ(Values<int64_t>(out.column_index().blocks()[0].tensor()),
            (std::vector<int64_t>{0, 1, 2, 3}));
  EXPECT_EQ(Strings(out.column_index().blocks()[1].tensor()),
            (std::vector<std::string>{"p", "q", "r", "s"}));
}

namespace {

NodeProto GraphNode(const std::string &type, const std::vector<std::string> &keys,
                    const std::vector<std::string> &values) {
  NodeProto node;
  node.set_domain("frame.onnx");
  node.set_op_type("FrameGraph");
  node.add_input("V");
  node.add_output("C");
  AddAttribute(node, "type", type);
  AddAttribute(node, "metadata_keys", keys);
  AddAttribute(node, "metadata_values", values);
  return node;
}

void RunGraph(RuntimeContext &rt, const NodeProto &node) {
  frame::FrameGraph kernel(rt.kernel_ctx());
  kernel.set_node(node);
  kernel.Run(rt);
}

} // namespace

TEST(FrameKernels, GraphBuildsChartWithViewAndOptions) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  RunGraph(rt, GraphNode("xy", {"x", "y", "title"}, {"a", "c", "c against a"}));
  const RuntimeValue &value = rt.GetValue("C");
  ASSERT_EQ(value.kind, RuntimeValue::Kind::kChart);
  const ChartProto &chart = value.Chart();
  EXPECT_EQ(std::string(chart.type()), "xy");
  EXPECT_EQ(chart.view().num_rows(), 3);
  ASSERT_EQ(chart.view().blocks_size(), 3);
  ASSERT_EQ(chart.metadata_props_size(), 3);
  EXPECT_EQ(std::string(chart.metadata_props(1).key()), "y");
  EXPECT_EQ(std::string(chart.metadata_props(1).value()), "c");
  EXPECT_EQ(std::string(chart.metadata_props(2).value()), "c against a");
}

TEST(FrameKernels, GraphAcceptsUncheckedChartTypes) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  RunGraph(rt, GraphNode("bar", {}, {}));
  EXPECT_EQ(std::string(rt.GetValue("C").Chart().type()), "bar");
}

TEST(FrameKernels, GraphRejectsInvalidOptions) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  EXPECT_THROW(RunGraph(rt, GraphNode("hist", {}, {})), std::invalid_argument);
  EXPECT_THROW(RunGraph(rt, GraphNode("xy", {"x"}, {"a"})), std::invalid_argument);
  EXPECT_THROW(RunGraph(rt, GraphNode("hist", {"x"}, {"z"})), std::invalid_argument);
  EXPECT_THROW(RunGraph(rt, GraphNode("hist", {"x", "bins"}, {"a"})), std::invalid_argument);
  EXPECT_THROW(RunGraph(rt, GraphNode("hist", {"x", "x"}, {"a", "b"})), std::invalid_argument);
  EXPECT_THROW(RunGraph(rt, GraphNode("hist", {"x", "bins"}, {"a", "0"})), std::invalid_argument);
  EXPECT_THROW(RunGraph(rt, GraphNode("hist", {"x", "bins"}, {"a", "-3"})), std::invalid_argument);
  EXPECT_THROW(RunGraph(rt, GraphNode("", {}, {})), std::invalid_argument);
}

namespace {

NodeProto SqlNode(const std::string &query, const std::vector<std::string> &inputs = {"V"},
                  const std::vector<std::string> &tables = {"t"}) {
  NodeProto node = Node("FrameSQL", inputs);
  AddAttribute(node, "query", query);
  AddAttribute(node, "table_names", tables);
  return node;
}

} // namespace

TEST(FrameKernels, SqlSelectsColumnsInQueryOrder) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  ViewProto all = RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT * FROM t"));
  EXPECT_EQ(all.blocks().size(), 3);
  EXPECT_TRUE(Order(all).empty());
  ViewProto out = RunKernel<frame::FrameSQL>(rt, SqlNode("select d, \"a\" FROM t ;"));
  ASSERT_EQ(out.blocks().size(), 2);
  EXPECT_EQ(Names(out.blocks()[0]), (std::vector<std::string>{"a"}));
  EXPECT_EQ(Names(out.blocks()[1]), (std::vector<std::string>{"d"}));
  EXPECT_EQ(Order(out), (std::vector<std::string>{"d", "a"}));
  EXPECT_EQ(Values<float>(out.blocks()[0].tensor()), (std::vector<float>{1.f, 2.f, 3.f}));
  EXPECT_EQ(Strings(out.blocks()[1].dictionary()), (std::vector<std::string>{"x", "y"}));

  rt.PutValue("U", RuntimeValue(MakeView()));
  out = RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT c FROM u", {"V", "U"}, {"t", "u"}));
  EXPECT_EQ(Names(out.blocks()[0]), (std::vector<std::string>{"c"}));
}

TEST(FrameKernels, SqlSelectAllKeepsReorderedColumnOrder) {
  RuntimeContext rt;
  ViewProto view = MakeView();
  for (const char *name : {"b", "a", "c", "d"})
    view.add_column_order(name);
  rt.PutValue("V", RuntimeValue(std::move(view)));
  ViewProto all = RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT * FROM t"));
  ASSERT_EQ(all.blocks().size(), 3);
  EXPECT_EQ(Names(all.blocks()[0]), (std::vector<std::string>{"a", "b"}));
  EXPECT_EQ(Order(all), (std::vector<std::string>{"b", "a", "c", "d"}));
}

namespace {

/// Returns the values of column a (1, 2, 3 on rows 0, 1, 2) selected by a FrameSQL query.
std::vector<float> SqlRowsOf(RuntimeContext &rt, const std::string &clauses) {
  const ViewProto out = RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT a FROM t " + clauses));
  EXPECT_EQ(out.num_rows(), static_cast<int64_t>(out.blocks()[0].tensor().dims()[1]));
  return Values<float>(out.blocks()[0].tensor());
}

} // namespace

TEST(FrameKernels, SqlFiltersWithThreeValuedLogic) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  using Floats = std::vector<float>;
  // c = [7, null, 9], d = ["x", null, "y"].
  EXPECT_EQ(SqlRowsOf(rt, "WHERE c > 7"), Floats{3.f});
  EXPECT_EQ(SqlRowsOf(rt, "WHERE NOT c > 7"), Floats{1.f});
  EXPECT_EQ(SqlRowsOf(rt, "WHERE c IS NULL"), Floats{2.f});
  EXPECT_EQ(SqlRowsOf(rt, "where c is not null"), (Floats{1.f, 3.f}));
  EXPECT_EQ(SqlRowsOf(rt, "WHERE d = 'x' OR c = 9"), (Floats{1.f, 3.f}));
  EXPECT_EQ(SqlRowsOf(rt, "WHERE d <> 'x'"), Floats{3.f});
  EXPECT_EQ(SqlRowsOf(rt, "WHERE (a < 2 OR b > 5) AND d IS NOT NULL"), (Floats{1.f, 3.f}));
  EXPECT_EQ(SqlRowsOf(rt, "WHERE c = 9 OR c > 100"), Floats{3.f});
  EXPECT_EQ(SqlRowsOf(rt, "WHERE a > 1.5 AND a != 3"), Floats{2.f});
  EXPECT_EQ(SqlRowsOf(rt, "WHERE a = 2 AND -1e30 < c"), Floats{});
  EXPECT_EQ(SqlRowsOf(rt, "WHERE b >= 5"), (Floats{2.f, 3.f}));
  EXPECT_EQ(SqlRowsOf(rt, "WHERE 1 = 1 AND TRUE = 1"), (Floats{1.f, 2.f, 3.f}));
}

TEST(FrameKernels, SqlSortsLimitsAndKeepsBlocks) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  using Floats = std::vector<float>;
  EXPECT_EQ(SqlRowsOf(rt, "ORDER BY a DESC"), (Floats{3.f, 2.f, 1.f}));
  EXPECT_EQ(SqlRowsOf(rt, "ORDER BY c"), (Floats{1.f, 3.f, 2.f}));
  EXPECT_EQ(SqlRowsOf(rt, "ORDER BY c DESC"), (Floats{2.f, 3.f, 1.f}));
  EXPECT_EQ(SqlRowsOf(rt, "ORDER BY d DESC, a ASC"), (Floats{2.f, 3.f, 1.f}));
  EXPECT_EQ(SqlRowsOf(rt, "LIMIT 2"), (Floats{1.f, 2.f}));
  EXPECT_EQ(SqlRowsOf(rt, "LIMIT 2 OFFSET 2"), Floats{3.f});
  EXPECT_EQ(SqlRowsOf(rt, "OFFSET 1"), (Floats{2.f, 3.f}));
  EXPECT_EQ(SqlRowsOf(rt, "OFFSET 5"), Floats{});
  EXPECT_EQ(SqlRowsOf(rt, "LIMIT 0"), Floats{});
  EXPECT_EQ(SqlRowsOf(rt, "WHERE a > 1 ORDER BY b DESC LIMIT 1;"), Floats{3.f});

  ViewProto out =
      RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT d, c FROM t WHERE a >= 2 ORDER BY a DESC"));
  EXPECT_EQ(out.num_rows(), 2);
  ASSERT_EQ(out.blocks().size(), 2);
  EXPECT_EQ(Order(out), (std::vector<std::string>{"d", "c"}));
  EXPECT_EQ(Values<int64_t>(out.blocks()[0].tensor()), (std::vector<int64_t>{9, 8}));
  EXPECT_EQ(Values<bool>(out.blocks()[0].validity()), (std::vector<bool>{true, false}));
  EXPECT_EQ(Values<int32_t>(out.blocks()[1].tensor()), (std::vector<int32_t>{1, -1}));
  EXPECT_EQ(Strings(out.blocks()[1].dictionary()), (std::vector<std::string>{"x", "y"}));

  ViewProto all = RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT * FROM t ORDER BY a DESC"));
  EXPECT_EQ(all.blocks().size(), 3);
  EXPECT_EQ(Values<float>(all.blocks()[0].tensor()),
            (std::vector<float>{3.f, 2.f, 1.f, 6.f, 5.f, 4.f}));
}

TEST(FrameKernels, SqlComparesStringTensorsAndNaN) {
  RuntimeContext rt;
  ViewProto view;
  view.set_num_rows(3);
  TensorProto words = Matrix(TensorProto::STRING, 1, 3);
  for (const char *word : {"b", "a", "c"})
    words.add_string_data(word);
  *AddBlock(view, {"s"}, TensorProto::STRING).mutable_tensor() = std::move(words);
  TensorProto doubles = Matrix(TensorProto::DOUBLE, 1, 3);
  for (const double value : {2.0, std::numeric_limits<double>::quiet_NaN(), 1.0})
    doubles.add_double_data(value);
  *AddBlock(view, {"x"}, TensorProto::DOUBLE).mutable_tensor() = std::move(doubles);
  rt.PutValue("V", RuntimeValue(std::move(view)));
  ViewProto out = RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT s FROM t ORDER BY s"));
  EXPECT_EQ(Strings(out.blocks()[0].tensor()), (std::vector<std::string>{"a", "b", "c"}));
  out = RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT s FROM t WHERE x IS NULL OR s >= 'c'"));
  EXPECT_EQ(Strings(out.blocks()[0].tensor()), (std::vector<std::string>{"a", "c"}));
  out = RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT s FROM t WHERE x < 3 ORDER BY x"));
  EXPECT_EQ(Strings(out.blocks()[0].tensor()), (std::vector<std::string>{"c", "b"}));
}

TEST(FrameKernels, SqlComparesLargeUnsignedIntegersExactly) {
  RuntimeContext rt;
  ViewProto view;
  view.set_num_rows(3);
  const std::vector<uint64_t> values{9223372036854775809ULL, 9223372036854775808ULL, 1};
  TensorProto data = Matrix(TensorProto::UINT64, 1, 3);
  data.set_raw_data(values.data(), values.size() * sizeof(uint64_t));
  *AddBlock(view, {"u"}, TensorProto::UINT64).mutable_tensor() = std::move(data);
  rt.PutValue("V", RuntimeValue(std::move(view)));
  const auto rows = [&rt](const std::string &clauses) {
    const ViewProto out = RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT u FROM t " + clauses));
    return Values<uint64_t>(out.blocks()[0].tensor());
  };
  using U64 = std::vector<uint64_t>;
  EXPECT_EQ(rows("ORDER BY u"), (U64{1, 9223372036854775808ULL, 9223372036854775809ULL}));
  EXPECT_EQ(rows("WHERE u = 9223372036854775808"), U64{9223372036854775808ULL});
  EXPECT_EQ(rows("WHERE u > 9223372036854775808"), U64{9223372036854775809ULL});
  EXPECT_EQ(rows("WHERE u >= 9223372036854775807 AND u < 9.3e18"),
            (U64{9223372036854775809ULL, 9223372036854775808ULL}));
  EXPECT_EQ(rows("WHERE u < 18446744073709551615 AND u > -1"), values);
  for (const char *query : {"SELECT u FROM t WHERE u = 18446744073709551616",
                            "SELECT u FROM t WHERE u > -9223372036854775809"})
    EXPECT_THROW(RunKernel<frame::FrameSQL>(rt, SqlNode(query)), std::invalid_argument) << query;
}

TEST(FrameKernels, SqlDecodesEncodedBlocks) {
  RuntimeContext rt;
  ViewProto view;
  view.set_num_rows(3);
  TensorProto floats = Matrix(TensorProto::FLOAT, 1, 3);
  for (const float value : {1.f, 2.f, 3.f})
    floats.add_float_data(value);
  *AddBlock(view, {"a"}, TensorProto::FLOAT).mutable_tensor() = std::move(floats);
  TensorProto keys = Matrix(TensorProto::FLOAT, 1, 3);
  for (const float value : {3.f, 1.f, 2.f})
    keys.add_float_data(value);
  *AddBlock(view, {"e"}, TensorProto::FLOAT).mutable_encoded_value() =
      QuantizeTensorProto(keys, MakeQuantizationPlan(QuantizationFormat::kInt8, 3));
  rt.PutValue("V", RuntimeValue(std::move(view)));
  ViewProto out = RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT * FROM t LIMIT 2"));
  ASSERT_EQ(out.blocks().size(), 2);
  EXPECT_EQ(Values<float>(out.blocks()[1].tensor()), (std::vector<float>{3.f, 1.f}));
  out = RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT a FROM t WHERE e > 1 ORDER BY e"));
  EXPECT_EQ(Values<float>(out.blocks()[0].tensor()), (std::vector<float>{3.f, 1.f}));
}

TEST(FrameKernels, SqlKeepsClauseKeywordsAsSelectedAndTableNames) {
  RuntimeContext rt;
  ViewProto view;
  view.set_num_rows(2);
  TensorProto data = Matrix(TensorProto::INT64, 1, 2);
  for (const int64_t value : {5, 4})
    data.add_int64_data(value);
  *AddBlock(view, {"limit"}, TensorProto::INT64).mutable_tensor() = std::move(data);
  rt.PutValue("V", RuntimeValue(std::move(view)));
  ViewProto out = RunKernel<frame::FrameSQL>(
      rt, SqlNode("SELECT limit FROM order ORDER BY \"limit\" LIMIT 1", {"V"}, {"order"}));
  EXPECT_EQ(Values<int64_t>(out.blocks()[0].tensor()), std::vector<int64_t>{4});
  EXPECT_THROW(RunKernel<frame::FrameSQL>(
                   rt, SqlNode("SELECT * FROM order ORDER BY limit", {"V"}, {"order"})),
               std::invalid_argument);
}

TEST(FrameKernels, SqlRejectsUnsupportedSyntax) {
  RuntimeContext rt;
  rt.PutValue("V", RuntimeValue(MakeView()));
  std::string deep = "SELECT a FROM t WHERE ";
  for (int i = 0; i < 70; ++i)
    deep += "(";
  deep += "a > 1";
  for (int i = 0; i < 70; ++i)
    deep += ")";
  for (const std::string &query : std::vector<std::string>{"SELECT c, SUM(a) FROM t GROUP BY c",
                                                           "SELECT a AS b FROM t",
                                                           "SELECT a + b FROM t",
                                                           "SELECT *, a FROM t",
                                                           "SELECT a, a FROM t",
                                                           "SELECT a FROM t, t",
                                                           "SELECT FROM t",
                                                           "SELECT a",
                                                           "FROM t",
                                                           "SELECT \"\" FROM t",
                                                           "SELECT \"a FROM t",
                                                           "SELECT z FROM t",
                                                           "SELECT a FROM z",
                                                           "",
                                                           "SELECT a FROM t WHERE a > 'x'",
                                                           "SELECT a FROM t WHERE d = 1",
                                                           "SELECT a FROM t WHERE z > 1",
                                                           "SELECT a FROM t ORDER BY z",
                                                           "SELECT a FROM t ORDER a",
                                                           "SELECT a FROM t LIMIT -1",
                                                           "SELECT a FROM t LIMIT 1.5",
                                                           "SELECT a FROM t LIMIT x",
                                                           "SELECT a FROM t WHERE a = NULL",
                                                           "SELECT a FROM t WHERE a",
                                                           "SELECT a FROM t WHERE",
                                                           "SELECT a FROM t WHERE (a > 1",
                                                           "SELECT a FROM t WHERE a > 1)",
                                                           "SELECT a FROM t WHERE "
                                                           "a > 'x",
                                                           "SELECT a FROM t WHERE a > 1abc",
                                                           "SELECT a FROM t WHERE a > 1e",
                                                           "SELECT a FROM t WHERE a > 1e999",
                                                           "SELECT a FROM t WHERE a ! 1",
                                                           "SELECT a FROM t OFFSET 1 LIMIT 1",
                                                           "SELECT a FROM t WHERE a > 1 GROUP BY a",
                                                           "SELECT a FROM t JOIN t ON a = a",
                                                           "SELECT order FROM t",
                                                           deep})
    EXPECT_THROW(RunKernel<frame::FrameSQL>(rt, SqlNode(query)), std::invalid_argument) << query;
  EXPECT_THROW(RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT a FROM t", {"V"}, {})),
               std::invalid_argument);
  EXPECT_THROW(RunKernel<frame::FrameSQL>(rt, SqlNode("SELECT a FROM t", {"V", "V"}, {"t", "t"})),
               std::invalid_argument);
}
