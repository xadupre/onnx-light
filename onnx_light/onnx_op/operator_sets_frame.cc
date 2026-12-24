// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_op/operator_sets_frame.h"

#include <map>
#include <string>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::onnx_op::frame {

namespace {

using core::schema::AttributeType;
using onnx_proto::TensorType;

std::vector<TensorType> ViewOrTensorTypes() {
  std::vector<TensorType> types{TensorType::kView};
  for (const TensorType type : core::schema::AllTensorTypes())
    types.push_back(type);
  // Byte-addressable types missing from AllTensorTypes(); sub-byte types cannot form blocks.
  for (const TensorType type :
       {TensorType::kBfloat16, TensorType::kFloat8e4m3fn, TensorType::kFloat8e4m3fnuz,
        TensorType::kFloat8e5m2, TensorType::kFloat8e5m2fnuz, TensorType::kFloat8e8m0,
        TensorType::kTimestamp, TensorType::kDuration})
    types.push_back(type);
  return types;
}

LightOpSchema MakeFrameShape() {
  return LightOpSchema(
      "FrameShape", kDomain, 1,
      "Returns the shape of a view as a 1-D INT64 tensor of three elements: the number of rows, "
      "the number of columns and the number of blocks.",
      {{"view", "Input view.", "V"}}, {{"shape", "(num_rows, num_columns, num_blocks).", "T"}},
      {{"V", {TensorType::kView}, "A view."}, {"T", {TensorType::kInt64}, "INT64 tensor."}}, {});
}

LightOpSchema MakeFrameConcat() {
  return LightOpSchema(
      "FrameConcat", kDomain, 1,
      "Concatenates views and tensors into a view. With axis=1, every input has the same number "
      "of rows and the blocks of every input are appended: a 1-D tensor of N elements becomes a "
      "block of one column and a 2-D tensor [N, k] becomes a block of k columns. With axis=0, "
      "every input is a view with identical columns (names and types) and the rows are "
      "appended; string dictionaries are merged and the codes remapped. Encoded blocks are kept "
      "unchanged with axis=1 and are not supported with axis=0.",
      {{"inputs", "Views or 1-D/2-D tensors to concatenate.", "V"}},
      {{"output", "Concatenated view.", "O"}},
      {{"V", ViewOrTensorTypes(), "Views or tensors."}, {"O", {TensorType::kView}, "A view."}},
      {{"axis", "1 appends blocks (columns), 0 appends rows.", AttributeType::INT, false,
        int64_t{1}, std::vector<int64_t>{0, 1}},
       {"names",
        "Column names given to the tensor inputs, in input order: one per 1-D tensor and k per "
        "2-D tensor [N, k]. Required when a tensor input is present.",
        AttributeType::STRINGS, false, std::monostate{}}});
}

LightOpSchema MakeFrameSlice() {
  return LightOpSchema(
      "FrameSlice", kDomain, 1,
      "Slices a view along rows (axis=0) or columns (axis=1, logical column order) with the "
      "semantics of Slice: negative indices count from the end, bounds are clamped and steps "
      "may be negative. Validity masks and dictionaries follow the selected rows. Selected "
      "columns of a block stay in one block. Row selection is not supported on encoded blocks; "
      "column selection keeps an encoded block only when all its columns are selected.",
      {{"view", "Input view.", "V"},
       {"starts", "1-element tensor, first index.", "Tind"},
       {"ends", "1-element tensor, end index (excluded).", "Tind"},
       {"steps", "Optional 1-element tensor, step (default 1, not 0).", "Tind"}},
      {{"output", "Sliced view.", "V"}},
      {{"V", {TensorType::kView}, "A view."},
       {"Tind", {TensorType::kInt32, TensorType::kInt64}, "Integer indices."}},
      {{"axis", "0 slices rows, 1 slices columns.", AttributeType::INT, false, int64_t{0},
        std::vector<int64_t>{0, 1}}});
}

LightOpSchema MakeFrameGather() {
  return LightOpSchema(
      "FrameGather", kDomain, 1,
      "Gathers rows (axis=0) or columns (axis=1, logical column order) of a view with the "
      "semantics of Gather: indices may be negative and rows may be repeated. Columns may not "
      "be repeated since column names are unique. Validity masks and dictionaries follow the "
      "selected rows. Selected columns of a block stay in one block and the output column "
      "order follows the indices. Row selection is not supported on encoded blocks; column "
      "selection keeps an encoded block only when all its columns are selected in order.",
      {{"view", "Input view.", "V"}, {"indices", "Scalar or 1-D tensor of indices.", "Tind"}},
      {{"output", "Gathered view.", "V"}},
      {{"V", {TensorType::kView}, "A view."},
       {"Tind", {TensorType::kInt32, TensorType::kInt64}, "Integer indices."}},
      {{"axis", "0 gathers rows, 1 gathers columns.", AttributeType::INT, false, int64_t{0},
        std::vector<int64_t>{0, 1}}});
}

LightOpSchema MakeFrameGraph() {
  return LightOpSchema(
      "FrameGraph", kDomain, 1,
      "Builds a chart drawing a view. The chart holds the input view, the attribute 'type' and "
      "the options given by 'metadata_keys' and 'metadata_values', in attribute order. The set "
      "of chart types is open; 'hist' (histogram of column 'x', optional positive integer "
      "'bins') and 'xy' (column 'y' against column 'x') are checked: options 'x' and 'y' must "
      "name columns of the view.",
      {{"view", "Input view.", "V"}}, {{"chart", "Chart drawing the view.", "C"}},
      {{"V", {TensorType::kView}, "A view."}, {"C", {TensorType::kChart}, "A chart."}},
      {{"type", "Kind of chart, such as 'hist', 'xy', 'scatter' or 'bar'.", AttributeType::STRING,
        true, std::monostate{}},
       {"metadata_keys", "Names of the chart options, such as 'x', 'y', 'bins' or 'title'.",
        AttributeType::STRINGS, false, std::monostate{}},
       {"metadata_values", "Values of the chart options, one per key.", AttributeType::STRINGS,
        false, std::monostate{}}});
}

LightOpSchema MakeFrameSQL() {
  return LightOpSchema(
      "FrameSQL", kDomain, 1,
      "Queries a view with a SQL query. The supported subset is 'SELECT * | <column>, ... "
      "FROM <table> [WHERE <condition>] [ORDER BY <column> [ASC|DESC], ...] [LIMIT <n>] "
      "[OFFSET <n>]' with an optional final ';'. A condition combines comparisons (=, <>, !=, "
      "<, <=, >, >=) between columns and literals (numbers, single-quoted strings, TRUE, FALSE) "
      "and '<column> IS [NOT] NULL' with AND, OR, NOT and parentheses. Missing values (masked "
      "cells, NaN) follow SQL three-valued logic: a comparison with a missing value is unknown "
      "and the row is dropped. The sort is stable, missing values come last in ascending order "
      "and first in descending order. Integers compare exactly, integer literals outside the "
      "ranges of INT64 and UINT64 raise an error. Keywords are case-insensitive and identifiers "
      "are words or double-quoted strings; only SELECT and FROM are reserved in the selected "
      "columns and the table name, the other keywords must be quoted to name a column in WHERE "
      "or ORDER BY. Any other syntax (GROUP BY, JOIN, expressions, aliases...) raises an error. "
      "The table is one of 'table_names', the output holds the selected rows and columns in "
      "query order. With row clauses, encoded blocks are decoded and the output blocks are "
      "dense.",
      {{"views", "Views named by 'table_names'.", "V"}},
      {{"output", "Selected rows and columns.", "V"}}, {{"V", {TensorType::kView}, "A view."}},
      {{"query", "SQL query.", AttributeType::STRING, true, std::monostate{}},
       {"table_names", "Name of every input in the query, unique.", AttributeType::STRINGS, true,
        std::monostate{}}});
}

} // namespace

std::vector<LightOpSchema> GetAllOnnxOpFrameSchemasWithHistory(const std::string &op_type,
                                                               bool init_doc) {
  static const std::map<std::string, core::schema::SchemaBuilder> builders{
      {"FrameConcat", [] { return std::vector{MakeFrameConcat()}; }},
      {"FrameGather", [] { return std::vector{MakeFrameGather()}; }},
      {"FrameGraph", [] { return std::vector{MakeFrameGraph()}; }},
      {"FrameSQL", [] { return std::vector{MakeFrameSQL()}; }},
      {"FrameShape", [] { return std::vector{MakeFrameShape()}; }},
      {"FrameSlice", [] { return std::vector{MakeFrameSlice()}; }},
  };
  return CollectSchemasFromBuilders(builders, op_type, init_doc);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_op::frame
