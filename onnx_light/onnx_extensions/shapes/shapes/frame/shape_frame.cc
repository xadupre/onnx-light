// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/shapes/shapes/frame/shape_frame.h"

#include <cctype>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "onnx_core/light_op_schema/frame_rules.h"
#include "onnx_core/symbolic/sym_tensor.h"
#include "onnx_proto/onnx_helper.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::frame {
using namespace core::shapes;
using namespace core::symbolic;
using onnx_proto::TensorType;
namespace rules = core::schema::frame;

namespace {

using Dimension = TensorShapeProto::Dimension;

bool IsView(const ShapesContext &ctx, const std::string &name) {
  return ctx.HasType(name) && ctx.GetType(name).has_view_type();
}

const ViewTypeProto *InputView(const ShapesContext &ctx, const std::string &name, const char *op) {
  EXT_ENFORCE_INVALID(IsView(ctx, name), "frame.onnx:", op, ": input '", name, "' is not a view.");
  return &ctx.GetType(name).view_type();
}

std::optional<int64_t> KnownRows(const ViewTypeProto &view) {
  if (view.has_num_rows() && view.num_rows().has_dim_value())
    return view.num_rows().dim_value();
  return std::nullopt;
}

std::optional<std::vector<int64_t>> ReadInts(const ShapesContext &ctx, const NodeProto &node,
                                             int index) {
  if (node.input_size() <= index || node.input(index).empty() || !ctx.Has(node.input(index)))
    return std::nullopt;
  const SymTensor &tensor = ctx.Get(node.input(index));
  if (!tensor.HasValueAsShape())
    return std::nullopt;
  std::vector<int64_t> values;
  for (const auto &dim : tensor.ValueAsShape().Dims()) {
    if (!dim.IsInt())
      return std::nullopt;
    values.push_back(dim.AsInt());
  }
  return values;
}

/// Copies a block schema and drops its tensor shape, whose rows or columns may change.
ViewBlockProto BlockSchema(const ViewBlockProto &block) {
  ViewBlockProto schema;
  for (const auto &name : block.column_names())
    schema.add_column_names(name);
  if (block.has_type()) {
    schema.ref_type() = block.type();
    if (schema.type().has_tensor_type())
      schema.ref_type().ref_tensor_type().clear_shape();
  }
  return schema;
}

/**
 * Returns a symbol for an unknown dimension of value ``name``, distinct for every value so that
 * unrelated dimensions are not assumed equal. Alphanumeric characters are kept and any other byte
 * becomes ``_`` followed by two hexadecimal digits, so that distinct names give distinct symbols.
 */
std::string ValueSymbol(ShapesContext &ctx, const std::string &name, const char *suffix) {
  static constexpr char kHex[] = "0123456789ABCDEF";
  std::string symbol = "frame_";
  for (const char c : name) {
    const auto byte = static_cast<unsigned char>(c);
    if (std::isalnum(byte) != 0) {
      symbol.push_back(c);
    } else {
      symbol.push_back('_');
      symbol.push_back(kHex[byte >> 4]);
      symbol.push_back(kHex[byte & 0xF]);
    }
  }
  symbol += "_";
  symbol += suffix;
  return ctx.InferredDimensionName(symbol);
}

void SetRows(ViewTypeProto &view, ShapesContext &ctx, const std::string &output,
             std::optional<int64_t> rows) {
  if (rows.has_value())
    view.ref_num_rows().set_dim_value(*rows);
  else
    view.ref_num_rows().set_dim_param(ValueSymbol(ctx, output, "rows"));
}

/// Sets ``column_order`` only when the logical order differs from the block order.
void SetColumnOrder(ViewTypeProto &view, const std::vector<std::string> &order) {
  std::vector<std::string> block_order;
  for (const auto &block : view.blocks())
    for (const auto &name : block.column_names())
      block_order.emplace_back(name);
  if (block_order != order)
    for (const auto &name : order)
      view.add_column_order(name);
}

int64_t GetAxis(const NodeProto &node, int64_t default_value, const std::string &op) {
  const int64_t axis = GetAttributeOr<int64_t>(node, "axis", default_value);
  EXT_ENFORCE_INVALID(axis == 0 || axis == 1, "frame.onnx:", op, ": axis must be 0 or 1, got ",
                      axis, ".");
  return axis;
}

void InferShape(ShapesContext &ctx, const NodeProto &node) {
  EXT_ENFORCE_INVALID(node.input_size() == 1, "frame.onnx:FrameShape expects one input.");
  const ViewTypeProto &view = *InputView(ctx, node.input(0), "FrameShape");
  std::vector<SymDim> values;
  if (view.has_num_rows() && view.num_rows().has_dim_value())
    values.emplace_back(view.num_rows().dim_value());
  else if (view.has_num_rows() && view.num_rows().has_dim_param())
    values.emplace_back(std::string(view.num_rows().dim_param()));
  else
    values.emplace_back(ValueSymbol(ctx, node.input(0), "rows"));
  if (view.blocks().empty()) {
    values.emplace_back(ValueSymbol(ctx, node.input(0), "columns"));
  } else {
    int64_t columns = 0;
    for (const auto &block : view.blocks())
      columns += static_cast<int64_t>(block.column_names().size());
    values.emplace_back(columns);
  }
  // A view type describes logical columns, a runtime view may group them into other blocks.
  values.emplace_back(ValueSymbol(ctx, node.input(0), "blocks"));
  SymTensor output(nullptr, TensorType::kInt64, SymShape({SymDim(int64_t{3})}));
  output.SetValueAsShape(SymShape(values));
  ctx.Set(node.output(0), std::move(output));
}

void InferConcatColumns(ShapesContext &ctx, const NodeProto &node) {
  const std::vector<std::string> names = rules::NamesAttribute(node);
  size_t next_name = 0;
  TypeProto result;
  ViewTypeProto &output = result.ref_view_type();
  std::optional<int64_t> rows;
  std::optional<std::string> symbolic_rows;
  bool columns_known = true;
  std::vector<std::string> order;
  const auto merge_rows = [&](const Dimension *dim) {
    if (dim == nullptr)
      return;
    if (dim->has_dim_value()) {
      EXT_ENFORCE_INVALID(!rows.has_value() || *rows == dim->dim_value(),
                          "frame.onnx:FrameConcat: inputs have different numbers of rows (", *rows,
                          " and ", dim->dim_value(), ").");
      rows = dim->dim_value();
    } else if (dim->has_dim_param() && !symbolic_rows.has_value()) {
      symbolic_rows = std::string(dim->dim_param());
    }
  };
  // A symbolic tensor width is deduced from 'names' when it is the only one.
  size_t unknown_widths = 0;
  int64_t known_widths = 0;
  for (const auto &input : node.input()) {
    const std::string name = input;
    if (name.empty() || IsView(ctx, name))
      continue;
    const SymShape &shape = ctx.Get(name).Shape();
    if (shape.Rank() == 2 && !shape[1].IsInt())
      ++unknown_widths;
    else if (shape.Rank() == 2)
      known_widths += shape[1].AsInt();
    else
      ++known_widths;
  }
  for (const auto &input : node.input()) {
    const std::string name = input;
    EXT_ENFORCE_INVALID(!name.empty(), "frame.onnx:FrameConcat: empty input name.");
    if (IsView(ctx, name)) {
      const ViewTypeProto &view = ctx.GetType(name).view_type();
      merge_rows(view.has_num_rows() ? &view.num_rows() : nullptr);
      if (view.blocks().empty()) {
        columns_known = false;
        continue;
      }
      for (const auto &block : view.blocks())
        *output.add_blocks() = BlockSchema(block);
      for (auto &column : rules::LogicalColumnNames(view.blocks(), view.column_order()))
        order.push_back(std::move(column));
      continue;
    }
    const SymTensor &tensor = ctx.Get(name);
    const SymShape &shape = tensor.Shape();
    EXT_ENFORCE_INVALID(shape.Rank() == 1 || shape.Rank() == 2,
                        "frame.onnx:FrameConcat: tensor input '", name, "' must be 1-D or 2-D.");
    Dimension dim;
    if (shape[0].IsInt())
      dim.set_dim_value(shape[0].AsInt());
    merge_rows(&dim);
    int64_t width = 1;
    if (shape.Rank() == 2 && shape[1].IsInt()) {
      width = shape[1].AsInt();
    } else if (shape.Rank() == 2) {
      if (unknown_widths > 1) {
        // The columns of the tensors cannot be matched with 'names', the runtime checks them.
        columns_known = false;
        continue;
      }
      width = static_cast<int64_t>(names.size()) - known_widths;
    }
    EXT_ENFORCE_INVALID(width >= 1 && next_name + static_cast<size_t>(width) <= names.size(),
                        "frame.onnx:FrameConcat: attribute 'names' does not name every column of "
                        "the tensor inputs.");
    auto *block = output.add_blocks();
    for (int64_t c = 0; c < width; ++c) {
      block->add_column_names(names[next_name]);
      order.push_back(names[next_name++]);
    }
    block->ref_type() = rules::TensorBlockType(TensorTypeToDataType(tensor.Dtype()));
  }
  EXT_ENFORCE_INVALID(unknown_widths > 1 || next_name == names.size(),
                      "frame.onnx:FrameConcat: attribute 'names' has more names than columns.");
  if (rows.has_value())
    output.ref_num_rows().set_dim_value(*rows);
  else if (symbolic_rows.has_value())
    output.ref_num_rows().set_dim_param(*symbolic_rows);
  else
    SetRows(output, ctx, node.output(0), std::nullopt);
  if (!columns_known) {
    output.clear_blocks();
  } else {
    rules::CheckUniqueColumnNames(output.blocks(), "FrameConcat");
    SetColumnOrder(output, order);
  }
  ctx.SetType(node.output(0), result);
}

/// Returns the logical columns of a view: their names and the schema of their block.
std::vector<std::pair<std::string, TypeProto>> LogicalColumnTypes(const ViewTypeProto &view) {
  std::vector<std::pair<std::string, TypeProto>> columns;
  for (const auto &ref : rules::LogicalColumns(view.blocks(), view.column_order()))
    columns.emplace_back(std::string(view.blocks()[ref.block].column_names()[ref.column]),
                         BlockSchema(view.blocks()[ref.block]).type());
  return columns;
}

void InferConcatRows(ShapesContext &ctx, const NodeProto &node) {
  const ViewTypeProto *reference = nullptr;
  std::vector<std::pair<std::string, TypeProto>> columns;
  std::optional<int64_t> rows = 0;
  for (const auto &input : node.input()) {
    const ViewTypeProto &view = *InputView(ctx, input, "FrameConcat");
    const auto known = KnownRows(view);
    if (rows.has_value() && known.has_value()) {
      EXT_ENFORCE_INVALID(*rows <= std::numeric_limits<int64_t>::max() - *known,
                          "frame.onnx:FrameConcat: the number of rows overflows.");
      rows = *rows + *known;
    } else {
      rows = std::nullopt;
    }
    if (view.blocks().empty())
      continue;
    if (reference == nullptr) {
      reference = &view;
      columns = LogicalColumnTypes(view);
      continue;
    }
    // Columns match by name and type, whatever their grouping into blocks.
    const auto other = LogicalColumnTypes(view);
    bool same = other.size() == columns.size();
    for (size_t c = 0; same && c < columns.size(); ++c)
      same = other[c].first == columns[c].first && other[c].second.Equals(columns[c].second);
    EXT_ENFORCE_INVALID(same, "frame.onnx:FrameConcat: with axis=0, every view must have the same "
                              "columns (names and types) in the same order.");
  }
  TypeProto result;
  ViewTypeProto &output = result.ref_view_type();
  SetRows(output, ctx, node.output(0), rows);
  if (reference != nullptr) {
    for (const auto &block : reference->blocks())
      *output.add_blocks() = BlockSchema(block);
    for (const auto &name : reference->column_order())
      output.add_column_order(name);
  }
  ctx.SetType(node.output(0), result);
}

void InferConcat(ShapesContext &ctx, const NodeProto &node) {
  EXT_ENFORCE_INVALID(node.input_size() >= 1, "frame.onnx:FrameConcat expects inputs.");
  if (GetAxis(node, 1, "FrameConcat") == 1)
    InferConcatColumns(ctx, node);
  else
    InferConcatRows(ctx, node);
}

/// Builds the output of a column selection; ``positions`` is empty when it is unknown.
TypeProto SelectColumnsType(const ViewTypeProto &view,
                            const std::optional<std::vector<int64_t>> &positions) {
  TypeProto result;
  ViewTypeProto &output = result.ref_view_type();
  if (view.has_num_rows())
    output.ref_num_rows() = view.num_rows();
  if (view.blocks().empty() || !positions.has_value())
    return result;
  const auto selection = rules::SelectColumns(view.blocks(), view.column_order(), *positions);
  for (size_t b = 0; b < selection.per_block.size(); ++b) {
    if (selection.per_block[b].empty())
      continue;
    const ViewBlockProto &block = view.blocks()[b];
    ViewBlockProto schema = BlockSchema(block);
    schema.clear_column_names();
    for (const size_t c : selection.per_block[b])
      schema.add_column_names(block.column_names()[c]);
    *output.add_blocks() = std::move(schema);
  }
  if (selection.reordered)
    for (const auto &name : selection.order)
      output.add_column_order(name);
  return result;
}

TypeProto SelectRowsType(ShapesContext &ctx, const ViewTypeProto &view,
                         const std::string &output_name, std::optional<int64_t> rows) {
  TypeProto result;
  ViewTypeProto &output = result.ref_view_type();
  SetRows(output, ctx, output_name, rows);
  for (const auto &block : view.blocks())
    *output.add_blocks() = BlockSchema(block);
  for (const auto &name : view.column_order())
    output.add_column_order(name);
  return result;
}

int64_t ColumnCount(const ViewTypeProto &view) {
  int64_t count = 0;
  for (const auto &block : view.blocks())
    count += static_cast<int64_t>(block.column_names().size());
  return count;
}

void InferSlice(ShapesContext &ctx, const NodeProto &node) {
  EXT_ENFORCE_INVALID(node.input_size() >= 3 && node.input_size() <= 4,
                      "frame.onnx:FrameSlice expects 3 or 4 inputs.");
  const ViewTypeProto &view = *InputView(ctx, node.input(0), "FrameSlice");
  const int64_t axis = GetAxis(node, 0, "FrameSlice");
  const std::optional<std::vector<int64_t>> starts = ReadInts(ctx, node, 1);
  const std::optional<std::vector<int64_t>> ends = ReadInts(ctx, node, 2);
  std::optional<std::vector<int64_t>> steps = std::vector<int64_t>{1};
  using Values = const std::optional<std::vector<int64_t>> *;
  if (node.input_size() == 4 && !node.input(3).empty())
    steps = ReadInts(ctx, node, 3);
  for (Values values : {Values(&starts), Values(&ends), Values(&steps)}) {
    EXT_ENFORCE_INVALID(!values->has_value() || (*values)->size() == 1,
                        "frame.onnx:FrameSlice: starts, ends and steps hold one element.");
  }
  const bool known = starts.has_value() && ends.has_value() && steps.has_value();
  std::optional<int64_t> dim;
  if (axis == 0)
    dim = KnownRows(view);
  else if (!view.blocks().empty())
    dim = ColumnCount(view);
  TypeProto result;
  if (axis == 0) {
    // Only the number of rows matters: compute it without materializing the indices.
    std::optional<int64_t> rows;
    if (known && dim.has_value())
      rows = rules::SliceLength(*dim, (*starts)[0], (*ends)[0], steps->front());
    result = SelectRowsType(ctx, view, node.output(0), rows);
  } else {
    std::optional<std::vector<int64_t>> positions;
    if (known && dim.has_value())
      positions = rules::SliceIndices(*dim, (*starts)[0], (*ends)[0], steps->front());
    result = SelectColumnsType(view, positions);
  }
  ctx.SetType(node.output(0), result);
}

void InferGather(ShapesContext &ctx, const NodeProto &node) {
  EXT_ENFORCE_INVALID(node.input_size() == 2, "frame.onnx:FrameGather expects 2 inputs.");
  const ViewTypeProto &view = *InputView(ctx, node.input(0), "FrameGather");
  const int64_t axis = GetAxis(node, 0, "FrameGather");
  const SymTensor &indices = ctx.Get(node.input(1));
  EXT_ENFORCE_INVALID(indices.Shape().Rank() <= 1,
                      "frame.onnx:FrameGather: indices must be a scalar or a 1-D tensor.");
  auto values = ReadInts(ctx, node, 1);
  if (axis == 0) {
    const auto rows = KnownRows(view);
    if (values.has_value() && rows.has_value())
      for (const int64_t index : *values)
        rules::NormalizeIndex(index, *rows);
    std::optional<int64_t> count;
    if (indices.Shape().Rank() == 0)
      count = 1;
    else if (indices.Shape()[0].IsInt())
      count = indices.Shape()[0].AsInt();
    TypeProto result = SelectRowsType(ctx, view, node.output(0), count);
    if (!count.has_value() && !indices.Shape()[0].IsInt() && indices.Shape()[0].IsExpr())
      result.ref_view_type().ref_num_rows().set_dim_param(indices.Shape()[0].AsExpr());
    ctx.SetType(node.output(0), result);
    return;
  }
  if (values.has_value() && !view.blocks().empty()) {
    const int64_t columns = ColumnCount(view);
    for (int64_t &index : *values)
      index = rules::NormalizeIndex(index, columns);
  }
  ctx.SetType(node.output(0),
              SelectColumnsType(view, view.blocks().empty() ? std::nullopt : values));
}

void InferGraph(ShapesContext &ctx, const NodeProto &node) {
  EXT_ENFORCE_INVALID(node.input_size() == 1, "frame.onnx:FrameGraph expects one input.");
  const ViewTypeProto &view = *InputView(ctx, node.input(0), "FrameGraph");
  const rules::ChartOptions options = rules::ReadChartOptions(node);
  if (!view.blocks().empty())
    rules::CheckChartColumns(options, view.blocks(), view.column_order());
  TypeProto result;
  auto &chart = result.ref_chart_type();
  chart.set_type(options.type);
  chart.ref_view() = view;
  ctx.SetType(node.output(0), result);
}

void InferSQL(ShapesContext &ctx, const NodeProto &node) {
  EXT_ENFORCE_INVALID(node.input_size() >= 1, "frame.onnx:FrameSQL expects at least one input.");
  const rules::SqlSelect select = rules::ReadSqlSelect(node);
  for (int i = 0; i < node.input_size(); ++i)
    InputView(ctx, node.input(i), "FrameSQL");
  const ViewTypeProto &view = *InputView(ctx, node.input(select.input), "FrameSQL");
  std::optional<std::vector<int64_t>> positions;
  if (!view.blocks().empty())
    positions = rules::SqlColumnPositions(select, view.blocks(), view.column_order());
  TypeProto result = SelectColumnsType(view, positions);
  if (select.where >= 0 || select.limit >= 0 || select.offset > 0) {
    // ORDER BY alone keeps the rows, WHERE keeps an unknown number of them, but no more than
    // the input: an OFFSET reaching the known input rows leaves none.
    std::optional<int64_t> rows;
    const auto known = KnownRows(view);
    if (select.limit == 0)
      rows = 0;
    else if (known.has_value() && (select.where < 0 || select.offset >= *known))
      rows = rules::SqlLimitRows(select, *known);
    result.ref_view_type().ref_num_rows() = Dimension();
    SetRows(result.ref_view_type(), ctx, node.output(0), rows);
  }
  ctx.SetType(node.output(0), result);
}

} // namespace

void ComputeShapeFrame(ShapesContext &ctx, const NodeProto &node) {
  const std::string op = node.op_type();
  EXT_ENFORCE_INVALID(node.output_size() == 1, "frame.onnx:", op, " has one output.");
  if (op == "FrameShape")
    InferShape(ctx, node);
  else if (op == "FrameConcat")
    InferConcat(ctx, node);
  else if (op == "FrameSlice")
    InferSlice(ctx, node);
  else if (op == "FrameGather")
    InferGather(ctx, node);
  else if (op == "FrameGraph")
    InferGraph(ctx, node);
  else if (op == "FrameSQL")
    InferSQL(ctx, node);
  else
    EXT_THROW("frame.onnx: unknown operator '", op, "'.");
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_shapes::shapes::frame
