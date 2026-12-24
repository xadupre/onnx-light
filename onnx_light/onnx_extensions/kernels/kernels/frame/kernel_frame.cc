// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_extensions/kernels/kernels/frame/kernel_frame.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "onnx_core/light_op_schema/frame_rules.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/quantization.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_value.h"
#include "onnx_extensions/kernels/kernel_run_helpers.h"

namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::frame {
using namespace core::runtime;
namespace rules = core::schema::frame;

namespace {

bool IsSubByte(int32_t dtype) {
  return dtype == TensorProto::INT4 || dtype == TensorProto::UINT4 || dtype == TensorProto::INT2 ||
         dtype == TensorProto::UINT2 || dtype == TensorProto::FLOAT4E2M1;
}

std::vector<int64_t> Iota(int64_t n) {
  std::vector<int64_t> values(static_cast<size_t>(n));
  std::iota(values.begin(), values.end(), int64_t{0});
  return values;
}

/// A decoded [columns, rows] matrix, stored column by column.
struct Matrix {
  Tensor tensor;
  int32_t dtype = TensorProto::UNDEFINED;
  int64_t columns = 0;
  int64_t rows = 0;
  size_t width = 0;
  bool strings = false;

  const uint8_t *Bytes(int64_t column, int64_t row) const {
    return tensor.bytes() + static_cast<size_t>(column * rows + row) * width;
  }
  const std::string &String(int64_t column, int64_t row) const {
    return tensor.AsStrings()[static_cast<size_t>(column * rows + row)];
  }
};

Matrix MatrixFromTensor(Tensor tensor, int64_t columns, int64_t rows, const char *op) {
  EXT_ENFORCE_INVALID(!IsSubByte(tensor.data_type), "frame.onnx:", op,
                      ": sub-byte element types are not supported.");
  EXT_ENFORCE_INVALID(
      tensor.shape.size() == 2 && tensor.shape[0] == columns && tensor.shape[1] == rows,
      "frame.onnx:", op, ": a block tensor does not have the shape [", columns, ", ", rows, "].");
  Matrix matrix;
  matrix.dtype = tensor.data_type;
  matrix.tensor = std::move(tensor);
  matrix.columns = columns;
  matrix.rows = rows;
  matrix.strings = matrix.dtype == TensorProto::STRING;
  matrix.width = matrix.strings ? 0 : ElementSize(matrix.dtype);
  return matrix;
}

Matrix ReadMatrix(const TensorProto &proto, int64_t columns, int64_t rows, const char *op) {
  EXT_ENFORCE_INVALID(!IsSubByte(proto.data_type()), "frame.onnx:", op,
                      ": sub-byte element types are not supported.");
  return MatrixFromTensor(TensorFromProto(proto), columns, rows, op);
}

/// Returns the matrix of the elements (columns[c], rows[r]).
TensorProto SelectMatrix(const Matrix &matrix, int32_t dtype, const std::vector<int64_t> &columns,
                         const std::vector<int64_t> &rows) {
  TensorProto out;
  out.set_data_type(dtype);
  out.add_dims(static_cast<int64_t>(columns.size()));
  out.add_dims(static_cast<int64_t>(rows.size()));
  if (matrix.strings) {
    for (const int64_t c : columns)
      for (const int64_t r : rows)
        out.add_string_data(utils::String(matrix.String(c, r)));
    return out;
  }
  std::string bytes(columns.size() * rows.size() * matrix.width, '\0');
  char *dst = bytes.data();
  const bool all_rows =
      static_cast<int64_t>(rows.size()) == matrix.rows && rows == Iota(matrix.rows);
  for (const int64_t c : columns) {
    if (all_rows) {
      if (!rows.empty())
        std::memcpy(dst, matrix.Bytes(c, 0), rows.size() * matrix.width);
      dst += rows.size() * matrix.width;
      continue;
    }
    for (const int64_t r : rows) {
      std::memcpy(dst, matrix.Bytes(c, r), matrix.width);
      dst += matrix.width;
    }
  }
  out.set_raw_data(bytes.data(), bytes.size());
  return out;
}

int64_t ColumnCount(const ViewProto &view) {
  int64_t count = 0;
  for (const auto &block : view.blocks())
    count += static_cast<int64_t>(block.column_names().size());
  return count;
}

int64_t RowCount(const ViewProto &view, const char *op) {
  if (view.known_num_rows() >= 0)
    return view.known_num_rows();
  for (const auto &block : view.blocks()) {
    if (block.has_tensor() && block.tensor().dims().size() == 2)
      return block.tensor().dims()[1];
    if (block.has_encoded_value() && block.encoded_value().has_logical_type() &&
        block.encoded_value().logical_type().has_tensor_type()) {
      const auto &shape = block.encoded_value().logical_type().tensor_type().shape();
      if (shape.dim().size() == 2 && shape.dim()[1].has_dim_value())
        return shape.dim()[1].dim_value();
    }
  }
  EXT_THROW_INVALID("frame.onnx:", op, ": the number of rows of a view is unknown.");
}

/// Copies the names, the type without its shape and the documentation of a block.
void CopyBlockSchema(const ViewBlockProto &block, ViewBlockProto &out) {
  for (const auto &name : block.column_names())
    out.add_column_names(name);
  if (block.has_type()) {
    out.ref_type() = block.type();
    if (out.type().has_tensor_type())
      out.ref_type().ref_tensor_type().clear_shape();
  }
  if (!block.doc_string().empty())
    out.set_doc_string(block.doc_string());
}

void CopyMetadata(const ViewProto &view, ViewProto &out) {
  for (const auto &entry : view.metadata_props())
    out.add_metadata_props()->CopyFrom(entry);
}

const TensorProto &DenseData(const ViewBlockProto &block, const char *op, const char *what) {
  EXT_ENFORCE_INVALID(block.has_tensor(), "frame.onnx:", op, ": ", what,
                      " needs dense blocks, a block is encoded or has no data.");
  return block.tensor();
}

/**
 * Decodes the blocks of a view on demand, each one once: the values of a dense or an encoded
 * block, its validity mask and its dictionary. The references it returns stay valid as long as
 * the object lives.
 */
class ViewBlocks {
public:
  ViewBlocks(const ViewProto &view, int64_t rows, const char *op)
      : view_(view), rows_(rows), op_(op), values_(view.blocks().size()),
        validity_(view.blocks().size()), dictionaries_(view.blocks().size()) {}

  const Matrix &Values(size_t b) {
    if (!values_[b].has_value()) {
      const ViewBlockProto &block = view_.blocks()[b];
      if (block.has_tensor()) {
        values_[b] = ReadMatrix(block.tensor(), Columns(b), rows_, op_);
      } else {
        EXT_ENFORCE_INVALID(block.has_encoded_value(), "frame.onnx:", op_,
                            ": a block has no data.");
        values_[b] =
            MatrixFromTensor(DequantizeTensor(block.encoded_value()), Columns(b), rows_, op_);
      }
    }
    return *values_[b];
  }

  const Matrix &Validity(size_t b) {
    if (!validity_[b].has_value())
      validity_[b] = ReadMatrix(view_.blocks()[b].validity(), Columns(b), rows_, op_);
    return *validity_[b];
  }

  const Tensor &Dictionary(size_t b) {
    if (!dictionaries_[b].has_value())
      dictionaries_[b] = TensorFromProto(view_.blocks()[b].dictionary());
    return *dictionaries_[b];
  }

private:
  int64_t Columns(size_t b) const {
    return static_cast<int64_t>(view_.blocks()[b].column_names().size());
  }

  const ViewProto &view_;
  int64_t rows_;
  const char *op_;
  std::vector<std::optional<Matrix>> values_;
  std::vector<std::optional<Matrix>> validity_;
  std::vector<std::optional<Tensor>> dictionaries_;
};

/// Rows gathered by SelectColumns(), read from the blocks of the view.
struct RowSelection {
  const std::vector<int64_t> &rows;
  ViewBlocks &blocks;
};

ViewProto SelectRows(const ViewProto &view, const std::vector<int64_t> &rows, const char *op) {
  const int64_t num_rows = RowCount(view, op);
  ViewProto out;
  out.set_num_rows(static_cast<int64_t>(rows.size()));
  for (const auto &block : view.blocks()) {
    const int64_t columns = static_cast<int64_t>(block.column_names().size());
    const TensorProto &data = DenseData(block, op, "a row selection");
    ViewBlockProto &result = *out.add_blocks();
    CopyBlockSchema(block, result);
    const auto all_columns = Iota(columns);
    result.ref_tensor() =
        SelectMatrix(ReadMatrix(data, columns, num_rows, op), data.data_type(), all_columns, rows);
    if (block.has_validity())
      result.ref_validity() = SelectMatrix(ReadMatrix(block.validity(), columns, num_rows, op),
                                           block.validity().data_type(), all_columns, rows);
    if (block.has_dictionary())
      result.ref_dictionary().CopyFrom(block.dictionary());
  }
  for (const auto &name : view.column_order())
    out.add_column_order(name);
  CopyMetadata(view, out);
  for (const auto &name : view.index_columns())
    out.add_index_columns(name);
  if (view.has_column_index())
    out.ref_column_index().CopyFrom(view.column_index());
  return out;
}

/**
 * Selects the columns at logical ``positions``. With ``row_selection``, it also gathers its
 * rows in one copy, encoded blocks are then decoded.
 */
ViewProto SelectColumns(const ViewProto &view, const std::vector<int64_t> &positions,
                        const char *op, const RowSelection *row_selection = nullptr) {
  const auto selection = rules::SelectColumns(view.blocks(), view.column_order(), positions);
  ViewProto out;
  const bool has_blocks = !view.blocks().empty();
  const int64_t num_rows = has_blocks ? RowCount(view, op) : view.known_num_rows();
  if (row_selection != nullptr)
    out.set_num_rows(static_cast<int64_t>(row_selection->rows.size()));
  else if (num_rows >= 0)
    out.set_num_rows(num_rows);
  for (size_t b = 0; b < selection.per_block.size(); ++b) {
    const auto &selected = selection.per_block[b];
    if (selected.empty())
      continue;
    const ViewBlockProto &block = view.blocks()[b];
    const int64_t columns = static_cast<int64_t>(block.column_names().size());
    ViewBlockProto &result = *out.add_blocks();
    CopyBlockSchema(block, result);
    result.clear_column_names();
    std::vector<int64_t> indices;
    for (const size_t c : selected) {
      result.add_column_names(block.column_names()[c]);
      indices.push_back(static_cast<int64_t>(c));
    }
    const bool whole = indices == Iota(columns);
    if (row_selection != nullptr) {
      const Matrix &values = row_selection->blocks.Values(b);
      result.ref_tensor() = SelectMatrix(values, values.dtype, indices, row_selection->rows);
      if (block.has_validity()) {
        const Matrix &mask = row_selection->blocks.Validity(b);
        result.ref_validity() = SelectMatrix(mask, mask.dtype, indices, row_selection->rows);
      }
    } else if (block.has_tensor()) {
      const auto all_rows = Iota(num_rows);
      result.ref_tensor() = SelectMatrix(ReadMatrix(block.tensor(), columns, num_rows, op),
                                         block.tensor().data_type(), indices, all_rows);
      if (block.has_validity())
        result.ref_validity() = SelectMatrix(ReadMatrix(block.validity(), columns, num_rows, op),
                                             block.validity().data_type(), indices, all_rows);
    } else {
      EXT_ENFORCE_INVALID(block.has_encoded_value() && whole, "frame.onnx:", op,
                          ": an encoded block is only kept when all its columns are selected "
                          "in order.");
      result.ref_encoded_value().CopyFrom(block.encoded_value());
      if (block.has_validity())
        result.ref_validity().CopyFrom(block.validity());
    }
    if (block.has_dictionary())
      result.ref_dictionary().CopyFrom(block.dictionary());
  }
  if (selection.reordered)
    for (const auto &name : selection.order)
      out.add_column_order(name);
  CopyMetadata(view, out);
  std::unordered_set<std::string> chosen(selection.order.begin(), selection.order.end());
  std::unordered_set<std::string> index_columns;
  for (const auto &name : view.index_columns()) {
    index_columns.emplace(name);
    if (chosen.count(std::string(name)) != 0)
      out.add_index_columns(name);
  }
  if (view.has_column_index()) {
    std::unordered_map<std::string, int64_t> data_rows;
    for (const auto &name : rules::LogicalColumnNames(view.blocks(), view.column_order()))
      if (index_columns.count(name) == 0)
        data_rows.emplace(name, static_cast<int64_t>(data_rows.size()));
    std::vector<int64_t> rows;
    for (const auto &name : selection.order)
      if (index_columns.count(name) == 0)
        rows.push_back(data_rows.at(name));
    out.ref_column_index() = SelectRows(view.column_index(), rows, op);
  }
  return out;
}

const ViewProto *FindView(const NodeProto &node, int index, const RuntimeContext &rt) {
  const auto *value = rt.Find<RuntimeValue>(InputValueSlot(node, index, rt));
  return value != nullptr && value->kind == RuntimeValue::Kind::kView ? &value->View() : nullptr;
}

const ViewProto &InputView(const NodeProto &node, int index, const RuntimeContext &rt,
                           const char *op) {
  const ViewProto *view = FindView(node, index, rt);
  EXT_ENFORCE_INVALID(view != nullptr, "frame.onnx:", op, ": input ", index, " is not a view.");
  return *view;
}

int64_t GetAxis(const NodeProto &node, int64_t default_value, const char *op) {
  const int64_t axis = GetAttributeOr<int64_t>(node, "axis", default_value);
  EXT_ENFORCE_INVALID(axis == 0 || axis == 1, "frame.onnx:", op, ": axis must be 0 or 1, got ",
                      axis, ".");
  return axis;
}

std::vector<int64_t> ReadIndices(const Tensor &tensor, const char *op) {
  EXT_ENFORCE_INVALID(tensor.shape.size() <= 1, "frame.onnx:", op,
                      ": indices must be a scalar or a 1-D tensor.");
  const int64_t count = tensor.element_count();
  std::vector<int64_t> values(static_cast<size_t>(count));
  if (tensor.data_type == TensorProto::INT64) {
    for (int64_t i = 0; i < count; ++i)
      values[static_cast<size_t>(i)] = tensor.AsInt64()[i];
  } else {
    EXT_ENFORCE_INVALID(tensor.data_type == TensorProto::INT32, "frame.onnx:", op,
                        ": indices must be INT32 or INT64.");
    for (int64_t i = 0; i < count; ++i)
      values[static_cast<size_t>(i)] = tensor.AsInt32()[i];
  }
  return values;
}

int64_t ReadOneIndex(const Tensor &tensor, const char *op) {
  const auto values = ReadIndices(tensor, op);
  EXT_ENFORCE_INVALID(values.size() == 1, "frame.onnx:", op,
                      ": starts, ends and steps hold one element.");
  return values[0];
}

/// Converts a 1-D tensor [N] or a 2-D tensor [N, k] into a block matrix [k, N].
TensorProto TensorToBlock(const Tensor &tensor, int64_t &rows, int64_t &columns) {
  EXT_ENFORCE_INVALID(tensor.shape.size() == 1 || tensor.shape.size() == 2,
                      "frame.onnx:FrameConcat: a tensor input must be 1-D or 2-D.");
  EXT_ENFORCE_INVALID(!IsSubByte(tensor.data_type),
                      "frame.onnx:FrameConcat: sub-byte element types are not supported.");
  rows = tensor.shape[0];
  columns = tensor.shape.size() == 2 ? tensor.shape[1] : 1;
  TensorProto out;
  out.set_data_type(tensor.data_type);
  out.add_dims(columns);
  out.add_dims(rows);
  if (tensor.data_type == TensorProto::STRING) {
    const auto &strings = tensor.AsStrings();
    for (int64_t c = 0; c < columns; ++c)
      for (int64_t r = 0; r < rows; ++r)
        out.add_string_data(utils::String(strings[static_cast<size_t>(r * columns + c)]));
    return out;
  }
  const size_t width = ElementSize(tensor.data_type);
  std::string bytes(static_cast<size_t>(rows * columns) * width, '\0');
  for (int64_t c = 0; c < columns; ++c)
    for (int64_t r = 0; r < rows; ++r)
      std::memcpy(bytes.data() + static_cast<size_t>(c * rows + r) * width,
                  tensor.bytes() + static_cast<size_t>(r * columns + c) * width, width);
  out.set_raw_data(bytes.data(), bytes.size());
  return out;
}

/**
 * Checks that two blocks hold columns of the same logical type. A STRING column may be stored as
 * strings or as dictionary codes, both representations are compatible.
 */
bool SameColumnSchema(const ViewBlockProto &left, const ViewBlockProto &right) {
  TypeProto a = left.type();
  TypeProto b = right.type();
  if (a.has_tensor_type())
    a.ref_tensor_type().clear_shape();
  if (b.has_tensor_type())
    b.ref_tensor_type().clear_shape();
  return left.has_type() == right.has_type() && a.Equals(b);
}

/**
 * Concatenates the rows of one output block over every input. ``refs[i][c]`` locates output
 * column ``c`` in input ``i``, so the columns of an input may be grouped into other blocks.
 * Dictionaries are merged and codes remapped. When one input stores the columns with a dictionary,
 * the strings of the inputs which do not are encoded into the merged dictionary.
 */
void ConcatBlockRows(const std::vector<const ViewProto *> &views, const std::vector<int64_t> &rows,
                     const std::vector<std::vector<rules::ColumnRef>> &refs, int64_t total,
                     ViewBlockProto &result) {
  const int64_t columns = static_cast<int64_t>(refs[0].size());
  std::vector<std::unordered_map<size_t, Matrix>> data(views.size());
  std::vector<std::unordered_map<size_t, Matrix>> masks(views.size());
  std::vector<std::unordered_map<size_t, std::vector<int32_t>>> remap(views.size());
  bool dictionary = false;
  for (size_t i = 0; i < views.size(); ++i)
    for (const auto &ref : refs[i])
      dictionary = dictionary || views[i]->blocks()[ref.block].has_dictionary();
  const ViewBlockProto &first = views[0]->blocks()[refs[0][0].block];
  const int32_t dtype = dictionary ? static_cast<int32_t>(TensorProto::INT32)
                                   : DenseData(first, "FrameConcat", "axis=0").data_type();
  bool has_validity = false;
  int32_t validity_type = TensorProto::BOOL;
  std::vector<std::string> merged;
  std::unordered_map<std::string, int32_t> codes;
  for (size_t i = 0; i < views.size(); ++i) {
    for (const auto &ref : refs[i]) {
      if (data[i].count(ref.block) != 0)
        continue;
      const ViewBlockProto &block = views[i]->blocks()[ref.block];
      const int64_t width = static_cast<int64_t>(block.column_names().size());
      const TensorProto &tensor = DenseData(block, "FrameConcat", "axis=0");
      const int32_t expected = block.has_dictionary() ? static_cast<int32_t>(TensorProto::INT32)
                               : dictionary           ? static_cast<int32_t>(TensorProto::STRING)
                                                      : dtype;
      EXT_ENFORCE_INVALID(tensor.data_type() == expected,
                          "frame.onnx:FrameConcat: blocks have different element types, or "
                          "dictionary codes are not INT32.");
      data[i].emplace(ref.block, ReadMatrix(tensor, width, rows[i], "FrameConcat"));
      if (block.has_validity()) {
        EXT_ENFORCE_INVALID(block.validity().data_type() == TensorProto::BOOL ||
                                block.validity().data_type() == TensorProto::UINT8,
                            "frame.onnx:FrameConcat: a validity mask is neither BOOL nor UINT8.");
        has_validity = true;
        if (block.validity().data_type() == TensorProto::UINT8)
          validity_type = TensorProto::UINT8;
        masks[i].emplace(ref.block, ReadMatrix(block.validity(), width, rows[i], "FrameConcat"));
      }
      if (block.has_dictionary()) {
        auto &table = remap[i][ref.block];
        // Keeps the tensor alive: a range-for does not extend the lifetime of its owner.
        const Tensor words = TensorFromProto(block.dictionary());
        for (const auto &value : words.AsStrings()) {
          const auto inserted = codes.emplace(value, static_cast<int32_t>(merged.size()));
          if (inserted.second)
            merged.push_back(value);
          table.push_back(inserted.first->second);
        }
      }
    }
  }
  TensorProto &out = result.ref_tensor();
  out.set_data_type(dtype);
  out.add_dims(columns);
  out.add_dims(total);
  if (dictionary) {
    std::vector<int32_t> values;
    values.reserve(static_cast<size_t>(columns * total));
    for (int64_t c = 0; c < columns; ++c)
      for (size_t i = 0; i < views.size(); ++i) {
        const auto &ref = refs[i][static_cast<size_t>(c)];
        const Matrix &matrix = data[i].at(ref.block);
        const auto table_it = remap[i].find(ref.block);
        if (table_it == remap[i].end()) {
          for (int64_t r = 0; r < rows[i]; ++r) {
            const std::string &value = matrix.String(static_cast<int64_t>(ref.column), r);
            const auto inserted = codes.emplace(value, static_cast<int32_t>(merged.size()));
            if (inserted.second)
              merged.push_back(value);
            values.push_back(inserted.first->second);
          }
          continue;
        }
        const auto &table = table_it->second;
        for (int64_t r = 0; r < rows[i]; ++r) {
          int32_t code = 0;
          std::memcpy(&code, matrix.Bytes(static_cast<int64_t>(ref.column), r), sizeof(code));
          EXT_ENFORCE_INVALID(code >= -1 && code < static_cast<int32_t>(table.size()),
                              "frame.onnx:FrameConcat: a code is outside its dictionary.");
          values.push_back(code < 0 ? -1 : table[static_cast<size_t>(code)]);
        }
      }
    out.set_raw_data(values.data(), values.size() * sizeof(int32_t));
    TensorProto &merged_dictionary = result.ref_dictionary();
    merged_dictionary.set_data_type(TensorProto::STRING);
    merged_dictionary.add_dims(static_cast<int64_t>(merged.size()));
    for (const auto &value : merged)
      merged_dictionary.add_string_data(utils::String(value));
  } else if (dtype == TensorProto::STRING) {
    for (int64_t c = 0; c < columns; ++c)
      for (size_t i = 0; i < views.size(); ++i) {
        const auto &ref = refs[i][static_cast<size_t>(c)];
        const Matrix &matrix = data[i].at(ref.block);
        for (int64_t r = 0; r < rows[i]; ++r)
          out.add_string_data(utils::String(matrix.String(static_cast<int64_t>(ref.column), r)));
      }
  } else {
    const size_t width = data[0].begin()->second.width;
    std::string bytes;
    bytes.reserve(static_cast<size_t>(columns * total) * width);
    for (int64_t c = 0; c < columns; ++c)
      for (size_t i = 0; i < views.size(); ++i) {
        const auto &ref = refs[i][static_cast<size_t>(c)];
        if (rows[i] > 0)
          bytes.append(reinterpret_cast<const char *>(
                           data[i].at(ref.block).Bytes(static_cast<int64_t>(ref.column), 0)),
                       static_cast<size_t>(rows[i]) * width);
      }
    out.set_raw_data(bytes.data(), bytes.size());
  }
  if (!has_validity)
    return;
  std::string bytes;
  bytes.reserve(static_cast<size_t>(columns * total));
  for (int64_t c = 0; c < columns; ++c)
    for (size_t i = 0; i < views.size(); ++i) {
      const auto &ref = refs[i][static_cast<size_t>(c)];
      const auto mask = masks[i].find(ref.block);
      for (int64_t r = 0; r < rows[i]; ++r)
        bytes.push_back(mask == masks[i].end() ||
                                *mask->second.Bytes(static_cast<int64_t>(ref.column), r) != 0
                            ? 1
                            : 0);
    }
  TensorProto &validity = result.ref_validity();
  validity.set_data_type(validity_type);
  validity.add_dims(columns);
  validity.add_dims(total);
  validity.set_raw_data(bytes.data(), bytes.size());
}

/**
 * Concatenates the rows of views with the same logical columns (names, types and dictionary
 * layout). The output keeps the block grouping of the first view, the others may group their
 * columns differently.
 */
ViewProto ConcatViewRows(const std::vector<const ViewProto *> &views) {
  std::vector<int64_t> rows;
  int64_t total = 0;
  for (const auto *view : views) {
    rows.push_back(RowCount(*view, "FrameConcat"));
    EXT_ENFORCE_INVALID(total <= std::numeric_limits<int64_t>::max() - rows.back(),
                        "frame.onnx:FrameConcat: the number of rows overflows.");
    total += rows.back();
  }
  const ViewProto &first = *views[0];
  const auto order = rules::LogicalColumnNames(first.blocks(), first.column_order());
  // position[b][c] is the logical position of column c of block b in the first view. Columns
  // are aligned by position, names may repeat, for example the unnamed levels of a column index.
  std::vector<std::vector<size_t>> position(static_cast<size_t>(first.blocks().size()));
  for (size_t b = 0; b < position.size(); ++b)
    position[b].resize(static_cast<size_t>(first.blocks()[b].column_names().size()));
  const auto first_columns = rules::LogicalColumns(first.blocks(), first.column_order());
  for (size_t p = 0; p < first_columns.size(); ++p)
    position[first_columns[p].block][first_columns[p].column] = p;
  // refs[b][i][c] locates column c of output block b in input i.
  std::vector<std::vector<std::vector<rules::ColumnRef>>> refs(
      position.size(), std::vector<std::vector<rules::ColumnRef>>(views.size()));
  for (size_t i = 0; i < views.size(); ++i) {
    const ViewProto &view = *views[i];
    EXT_ENFORCE_INVALID(rules::LogicalColumnNames(view.blocks(), view.column_order()) == order,
                        "frame.onnx:FrameConcat: with axis=0, every view must have the same "
                        "columns in the same order.");
    const auto columns = rules::LogicalColumns(view.blocks(), view.column_order());
    for (size_t b = 0; b < refs.size(); ++b) {
      const ViewBlockProto &block = first.blocks()[b];
      for (size_t c = 0; c < position[b].size(); ++c) {
        const rules::ColumnRef ref = columns[position[b][c]];
        EXT_ENFORCE_INVALID(SameColumnSchema(block, view.blocks()[ref.block]),
                            "frame.onnx:FrameConcat: with axis=0, column '", order[position[b][c]],
                            "' has different types.");
        refs[b][i].push_back(ref);
      }
    }
  }
  ViewProto out;
  out.set_num_rows(total);
  for (size_t b = 0; b < refs.size(); ++b) {
    ViewBlockProto &result = *out.add_blocks();
    CopyBlockSchema(first.blocks()[b], result);
    if (!refs[b][0].empty())
      ConcatBlockRows(views, rows, refs[b], total, result);
  }
  for (const auto &name : first.column_order())
    out.add_column_order(name);
  CopyMetadata(first, out);
  for (const auto &name : first.index_columns())
    out.add_index_columns(name);
  if (first.has_column_index())
    out.ref_column_index().CopyFrom(first.column_index());
  return out;
}

ViewProto ConcatRows(const NodeProto &node, const RuntimeContext &rt) {
  std::vector<const ViewProto *> views;
  for (int i = 0; i < node.input_size(); ++i)
    views.push_back(&InputView(node, i, rt, "FrameConcat"));
  return ConcatViewRows(views);
}

/// Returns the number of logical columns of a view which are not index columns.
int64_t DataColumnCount(const ViewProto &view) {
  std::unordered_set<std::string> index;
  for (const auto &name : view.index_columns())
    index.emplace(name);
  int64_t count = 0;
  for (const auto &block : view.blocks())
    for (const auto &name : block.column_names())
      count += index.count(std::string(name)) == 0 ? 1 : 0;
  return count;
}

ViewProto ConcatColumns(const NodeProto &node, const RuntimeContext &rt) {
  const std::vector<std::string> names = rules::NamesAttribute(node);
  size_t next_name = 0;
  ViewProto out;
  int64_t rows = -1;
  bool metadata = false;
  std::vector<std::string> order;
  std::unordered_set<std::string> index_columns;
  // Inputs contributing data columns, nullptr for a tensor, and their column count.
  std::vector<std::pair<const ViewProto *, int64_t>> data_inputs;
  bool column_index = false;
  const auto merge_rows = [&](int64_t value) {
    EXT_ENFORCE_INVALID(rows < 0 || rows == value,
                        "frame.onnx:FrameConcat: inputs have different numbers of rows (", rows,
                        " and ", value, ").");
    rows = value;
  };
  for (int i = 0; i < node.input_size(); ++i) {
    if (const ViewProto *view = FindView(node, i, rt)) {
      if (!view->blocks().empty() || view->known_num_rows() >= 0)
        merge_rows(RowCount(*view, "FrameConcat"));
      for (const auto &block : view->blocks())
        out.add_blocks()->CopyFrom(block);
      for (auto &name : rules::LogicalColumnNames(view->blocks(), view->column_order()))
        order.push_back(std::move(name));
      for (const auto &name : view->index_columns())
        if (index_columns.insert(std::string(name)).second)
          out.add_index_columns(name);
      if (const int64_t count = DataColumnCount(*view); count > 0) {
        data_inputs.emplace_back(view, count);
        column_index = column_index || view->has_column_index();
      }
      if (!metadata) {
        CopyMetadata(*view, out);
        metadata = true;
      }
      continue;
    }
    const Tensor &tensor = GetInput(node, i, rt);
    int64_t tensor_rows = 0, columns = 0;
    TensorProto data = TensorToBlock(tensor, tensor_rows, columns);
    merge_rows(tensor_rows);
    data_inputs.emplace_back(nullptr, columns);
    EXT_ENFORCE_INVALID(columns >= 1 && next_name + static_cast<size_t>(columns) <= names.size(),
                        "frame.onnx:FrameConcat: attribute 'names' does not name every column of "
                        "the tensor inputs.");
    ViewBlockProto &block = *out.add_blocks();
    for (int64_t c = 0; c < columns; ++c) {
      block.add_column_names(names[next_name]);
      order.push_back(names[next_name++]);
    }
    block.ref_type() = rules::TensorBlockType(tensor.data_type);
    block.ref_tensor() = std::move(data);
  }
  EXT_ENFORCE_INVALID(next_name == names.size(),
                      "frame.onnx:FrameConcat: attribute 'names' has more names than columns.");
  rules::CheckUniqueColumnNames(out.blocks(), "FrameConcat");
  if (rows >= 0)
    out.set_num_rows(rows);
  std::vector<std::string> block_order;
  for (const auto &block : out.blocks())
    for (const auto &name : block.column_names())
      block_order.emplace_back(name);
  if (block_order != order)
    for (const auto &name : order)
      out.add_column_order(name);
  if (column_index) {
    // The column index has one row per data column in display order: stack the column index
    // of every input contributing data columns.
    std::vector<const ViewProto *> levels;
    for (const auto &[view, count] : data_inputs) {
      EXT_ENFORCE_INVALID(view != nullptr && view->has_column_index(),
                          "frame.onnx:FrameConcat: cannot append columns without a column index "
                          "to a view with a column index.");
      levels.push_back(&view->column_index());
    }
    const auto names = rules::LogicalColumnNames(levels[0]->blocks(), levels[0]->column_order());
    for (const auto *level : levels)
      EXT_ENFORCE_INVALID(rules::LogicalColumnNames(level->blocks(), level->column_order()) ==
                              names,
                          "frame.onnx:FrameConcat: inputs have column indices with different "
                          "levels.");
    out.ref_column_index() = ConcatViewRows(levels);
  }
  return out;
}

/// Value of a cell in a FrameSQL condition or sort key; NaN and masked cells are null.
struct SqlCell {
  /// kUnsigned holds an integer greater than the maximum of ``int64_t``.
  enum class Kind : uint8_t { kNull, kInteger, kUnsigned, kFloat, kString };
  Kind kind = Kind::kNull;
  int64_t integer = 0;
  uint64_t unsigned_integer = 0;
  double number = 0;
  /// Points into the strings decoded by ViewBlocks or into the query.
  const std::string *text = nullptr;
};

template <typename T> T LoadValue(const uint8_t *bytes) {
  T value;
  std::memcpy(&value, bytes, sizeof(T));
  return value;
}

SqlCell NumberCell(const uint8_t *bytes, int32_t dtype) {
  SqlCell cell;
  const auto integer = [&cell](int64_t value) {
    cell.kind = SqlCell::Kind::kInteger;
    cell.integer = value;
  };
  const auto floating = [&cell](double value) {
    if (std::isnan(value))
      return;
    cell.kind = SqlCell::Kind::kFloat;
    cell.number = value;
  };
  switch (dtype) {
  case TensorProto::FLOAT:
    floating(LoadValue<float>(bytes));
    break;
  case TensorProto::DOUBLE:
    floating(LoadValue<double>(bytes));
    break;
  case TensorProto::FLOAT16:
    floating(Float16BitsToFloat(LoadValue<uint16_t>(bytes)));
    break;
  case TensorProto::BFLOAT16:
    floating(Bfloat16BitsToFloat(LoadValue<uint16_t>(bytes)));
    break;
  case TensorProto::INT8:
    integer(LoadValue<int8_t>(bytes));
    break;
  case TensorProto::INT16:
    integer(LoadValue<int16_t>(bytes));
    break;
  case TensorProto::INT32:
    integer(LoadValue<int32_t>(bytes));
    break;
  case TensorProto::INT64:
  case TensorProto::TIMESTAMP:
  case TensorProto::DURATION:
    integer(LoadValue<int64_t>(bytes));
    break;
  case TensorProto::UINT8:
    integer(LoadValue<uint8_t>(bytes));
    break;
  case TensorProto::UINT16:
    integer(LoadValue<uint16_t>(bytes));
    break;
  case TensorProto::UINT32:
    integer(LoadValue<uint32_t>(bytes));
    break;
  case TensorProto::UINT64: {
    const uint64_t value = LoadValue<uint64_t>(bytes);
    if (value <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
      integer(static_cast<int64_t>(value));
    } else {
      cell.kind = SqlCell::Kind::kUnsigned;
      cell.unsigned_integer = value;
    }
    break;
  }
  case TensorProto::BOOL:
    integer(LoadValue<uint8_t>(bytes) != 0 ? 1 : 0);
    break;
  default:
    EXT_THROW_INVALID("frame.onnx:FrameSQL: element type ", dtype, " cannot be compared.");
  }
  return cell;
}

/// Decodes the cells of column ``ref``, strings point into the blocks decoded by ``blocks``.
std::vector<SqlCell> DecodeSqlColumn(const ViewProto &view, ViewBlocks &blocks,
                                     const rules::ColumnRef &ref, int64_t rows) {
  const ViewBlockProto &block = view.blocks()[ref.block];
  const int64_t c = static_cast<int64_t>(ref.column);
  const Matrix &matrix = blocks.Values(ref.block);
  const rules::SqlValueKind kind = block.has_dictionary() || matrix.strings
                                       ? rules::SqlValueKind::kString
                                       : rules::SqlElementKind(matrix.dtype);
  const rules::SqlValueKind declared = rules::SqlBlockKind(block);
  EXT_ENFORCE_INVALID(
      (kind == rules::SqlValueKind::kNumber || kind == rules::SqlValueKind::kString) &&
          (declared == rules::SqlValueKind::kUnknown || declared == kind),
      "frame.onnx:FrameSQL: column '", std::string(block.column_names()[ref.column]),
      "' holds neither numbers nor strings, or its data does not match its type.");
  std::vector<SqlCell> cells(static_cast<size_t>(rows));
  if (block.has_dictionary()) {
    EXT_ENFORCE_INVALID(matrix.dtype == TensorProto::INT32,
                        "frame.onnx:FrameSQL: dictionary codes must be INT32.");
    const auto &words = blocks.Dictionary(ref.block).AsStrings();
    for (int64_t r = 0; r < rows; ++r) {
      const int32_t code = LoadValue<int32_t>(matrix.Bytes(c, r));
      EXT_ENFORCE_INVALID(code >= -1 && code < static_cast<int64_t>(words.size()),
                          "frame.onnx:FrameSQL: a code is outside its dictionary.");
      if (code >= 0) {
        cells[static_cast<size_t>(r)].kind = SqlCell::Kind::kString;
        cells[static_cast<size_t>(r)].text = &words[static_cast<size_t>(code)];
      }
    }
  } else if (matrix.strings) {
    for (int64_t r = 0; r < rows; ++r) {
      cells[static_cast<size_t>(r)].kind = SqlCell::Kind::kString;
      cells[static_cast<size_t>(r)].text = &matrix.String(c, r);
    }
  } else {
    for (int64_t r = 0; r < rows; ++r)
      cells[static_cast<size_t>(r)] = NumberCell(matrix.Bytes(c, r), matrix.dtype);
  }
  if (!block.has_validity())
    return cells;
  const int32_t mask_type = block.validity().data_type();
  EXT_ENFORCE_INVALID(mask_type == TensorProto::BOOL || mask_type == TensorProto::UINT8,
                      "frame.onnx:FrameSQL: a validity mask is neither BOOL nor UINT8.");
  const Matrix &mask = blocks.Validity(ref.block);
  for (int64_t r = 0; r < rows; ++r)
    if (*mask.Bytes(c, r) == 0)
      cells[static_cast<size_t>(r)] = SqlCell();
  return cells;
}

/// Compares an integer with a finite double without losing precision.
int CompareIntegerFloat(int64_t integer, double number) {
  // 2^63 is exactly representable, every finite double outside [-2^63, 2^63) is out of range.
  constexpr double kLimit = 9223372036854775808.0;
  if (number >= kLimit)
    return -1;
  if (number < -kLimit)
    return 1;
  const double truncated = std::trunc(number);
  const int64_t whole = static_cast<int64_t>(truncated);
  if (integer != whole)
    return integer < whole ? -1 : 1;
  return truncated < number ? -1 : (truncated > number ? 1 : 0);
}

/// Compares an integer greater than the maximum of ``int64_t`` with a finite double.
int CompareUnsignedFloat(uint64_t integer, double number) {
  // 2^63 and 2^64 are exactly representable, ``integer`` is in [2^63, 2^64).
  constexpr double kLow = 9223372036854775808.0;
  constexpr double kHigh = 18446744073709551616.0;
  if (number >= kHigh)
    return -1;
  if (number < kLow)
    return 1;
  const double truncated = std::trunc(number);
  const uint64_t whole = static_cast<uint64_t>(truncated);
  if (integer != whole)
    return integer < whole ? -1 : 1;
  return truncated < number ? -1 : (truncated > number ? 1 : 0);
}

/// Compares two non-null cells, numbers with numbers and strings with strings.
int CompareCells(const SqlCell &a, const SqlCell &b) {
  using Kind = SqlCell::Kind;
  const bool a_string = a.kind == Kind::kString;
  EXT_ENFORCE_INVALID(a_string == (b.kind == Kind::kString),
                      "frame.onnx:FrameSQL: cannot compare a number with a string.");
  if (a_string) {
    const int compared = a.text->compare(*b.text);
    return compared < 0 ? -1 : (compared > 0 ? 1 : 0);
  }
  const auto compare = [](auto x, auto y) { return x < y ? -1 : (x > y ? 1 : 0); };
  if (a.kind == Kind::kFloat && b.kind == Kind::kFloat)
    return compare(a.number, b.number);
  if (b.kind == Kind::kFloat)
    return a.kind == Kind::kInteger ? CompareIntegerFloat(a.integer, b.number)
                                    : CompareUnsignedFloat(a.unsigned_integer, b.number);
  if (a.kind == Kind::kFloat)
    return b.kind == Kind::kInteger ? -CompareIntegerFloat(b.integer, a.number)
                                    : -CompareUnsignedFloat(b.unsigned_integer, a.number);
  // Both are integers, every kUnsigned value is greater than every kInteger value.
  if (a.kind == Kind::kUnsigned && b.kind == Kind::kUnsigned)
    return compare(a.unsigned_integer, b.unsigned_integer);
  if (a.kind == Kind::kUnsigned || b.kind == Kind::kUnsigned)
    return a.kind == Kind::kUnsigned ? 1 : -1;
  return compare(a.integer, b.integer);
}

/// Cells of a comparison operand: the cells of a column or one literal.
struct SqlOperandCells {
  const std::vector<SqlCell> *column = nullptr;
  SqlCell literal;

  const SqlCell &At(int64_t row) const {
    return column != nullptr ? (*column)[static_cast<size_t>(row)] : literal;
  }
};

SqlOperandCells OperandCells(const rules::SqlOperand &operand,
                             const std::unordered_map<std::string, std::vector<SqlCell>> &columns) {
  SqlOperandCells cells;
  switch (operand.kind) {
  case rules::SqlOperand::Kind::kColumn:
    cells.column = &columns.at(operand.text);
    break;
  case rules::SqlOperand::Kind::kInteger:
    cells.literal.kind = SqlCell::Kind::kInteger;
    cells.literal.integer = operand.integer;
    break;
  case rules::SqlOperand::Kind::kUnsigned:
    cells.literal.kind = SqlCell::Kind::kUnsigned;
    cells.literal.unsigned_integer = operand.unsigned_integer;
    break;
  case rules::SqlOperand::Kind::kFloat:
    cells.literal.kind = SqlCell::Kind::kFloat;
    cells.literal.number = operand.number;
    break;
  case rules::SqlOperand::Kind::kString:
    cells.literal.kind = SqlCell::Kind::kString;
    cells.literal.text = &operand.text;
    break;
  }
  return cells;
}

bool Compares(rules::SqlCompare op, int compared) {
  switch (op) {
  case rules::SqlCompare::kEqual:
    return compared == 0;
  case rules::SqlCompare::kNotEqual:
    return compared != 0;
  case rules::SqlCompare::kLess:
    return compared < 0;
  case rules::SqlCompare::kLessEqual:
    return compared <= 0;
  case rules::SqlCompare::kGreater:
    return compared > 0;
  case rules::SqlCompare::kGreaterEqual:
    return compared >= 0;
  }
  return false;
}

/// Truth values of SQL three-valued logic.
constexpr uint8_t kFalse = 0, kTrue = 1, kUnknown = 2;

/**
 * Evaluates the WHERE condition on every row. The parser appends a node after its children, so
 * nodes are evaluated in order without recursion; a comparison with a null is unknown and only
 * rows where the condition is true are kept.
 */
std::vector<uint8_t>
EvaluateWhere(const rules::SqlSelect &select, int64_t rows,
              const std::unordered_map<std::string, std::vector<SqlCell>> &columns) {
  using Kind = rules::SqlCondition::Kind;
  std::vector<std::vector<uint8_t>> truth(select.conditions.size());
  for (size_t n = 0; n < select.conditions.size(); ++n) {
    const rules::SqlCondition &node = select.conditions[n];
    std::vector<uint8_t> &result = truth[n];
    result.resize(static_cast<size_t>(rows));
    if (node.kind == Kind::kCompare || node.kind == Kind::kIsNull ||
        node.kind == Kind::kIsNotNull) {
      const SqlOperandCells left = OperandCells(node.left, columns);
      const SqlOperandCells right =
          node.kind == Kind::kCompare ? OperandCells(node.right, columns) : SqlOperandCells();
      for (int64_t r = 0; r < rows; ++r) {
        const bool left_null = left.At(r).kind == SqlCell::Kind::kNull;
        uint8_t value = kUnknown;
        if (node.kind == Kind::kIsNull)
          value = left_null ? kTrue : kFalse;
        else if (node.kind == Kind::kIsNotNull)
          value = left_null ? kFalse : kTrue;
        else if (!left_null && right.At(r).kind != SqlCell::Kind::kNull)
          value = Compares(node.op, CompareCells(left.At(r), right.At(r))) ? kTrue : kFalse;
        result[static_cast<size_t>(r)] = value;
      }
      continue;
    }
    std::vector<uint8_t> first = std::move(truth[static_cast<size_t>(node.first)]);
    if (node.kind == Kind::kNot) {
      for (int64_t r = 0; r < rows; ++r) {
        const uint8_t a = first[static_cast<size_t>(r)];
        result[static_cast<size_t>(r)] = a == kUnknown ? kUnknown : (a == kTrue ? kFalse : kTrue);
      }
      continue;
    }
    const std::vector<uint8_t> second = std::move(truth[static_cast<size_t>(node.second)]);
    const uint8_t dominant = node.kind == Kind::kAnd ? kFalse : kTrue;
    for (int64_t r = 0; r < rows; ++r) {
      const uint8_t a = first[static_cast<size_t>(r)];
      const uint8_t b = second[static_cast<size_t>(r)];
      result[static_cast<size_t>(r)] = a == dominant || b == dominant
                                           ? dominant
                                           : (a == kUnknown || b == kUnknown ? kUnknown : a);
    }
  }
  return std::move(truth[static_cast<size_t>(select.where)]);
}

/**
 * Returns the rows of a view selected by the WHERE, ORDER BY, LIMIT and OFFSET clauses of a
 * FrameSQL query, in output order. The sort is stable, null values sort after every value in
 * ascending order and before them in descending order.
 */
std::vector<int64_t> SqlRows(const rules::SqlSelect &select, const ViewProto &view,
                             int64_t num_rows, ViewBlocks &blocks) {
  std::vector<int64_t> rows;
  if (select.where < 0 && select.order_by.empty()) {
    const int64_t count = rules::SqlLimitRows(select, num_rows);
    rows.reserve(static_cast<size_t>(count));
    for (int64_t r = 0; r < count; ++r)
      rows.push_back(select.offset + r);
    return rows;
  }
  std::unordered_map<std::string, rules::ColumnRef> refs;
  for (const auto &ref : rules::LogicalColumns(view.blocks(), view.column_order()))
    refs.emplace(std::string(view.blocks()[ref.block].column_names()[ref.column]), ref);
  std::unordered_map<std::string, std::vector<SqlCell>> columns;
  const auto decode = [&](const std::string &name) {
    if (columns.count(name) == 0)
      columns.emplace(name, DecodeSqlColumn(view, blocks, refs.at(name), num_rows));
  };
  using Kind = rules::SqlCondition::Kind;
  for (const auto &node : select.conditions) {
    // AND, OR and NOT have no operand, IS [NOT] NULL only its left one.
    if (node.kind != Kind::kCompare && node.kind != Kind::kIsNull && node.kind != Kind::kIsNotNull)
      continue;
    for (const auto *operand : {&node.left, &node.right})
      if ((node.kind == Kind::kCompare || operand == &node.left) &&
          operand->kind == rules::SqlOperand::Kind::kColumn)
        decode(operand->text);
  }
  for (const auto &key : select.order_by)
    decode(key.column);
  if (select.where >= 0) {
    const std::vector<uint8_t> keep = EvaluateWhere(select, num_rows, columns);
    for (int64_t r = 0; r < num_rows; ++r)
      if (keep[static_cast<size_t>(r)] == kTrue)
        rows.push_back(r);
  } else {
    rows = Iota(num_rows);
  }
  if (!select.order_by.empty()) {
    std::vector<std::pair<const std::vector<SqlCell> *, bool>> keys;
    for (const auto &key : select.order_by)
      keys.emplace_back(&columns.at(key.column), key.descending);
    std::stable_sort(rows.begin(), rows.end(), [&keys](int64_t a, int64_t b) {
      for (const auto &[cells, descending] : keys) {
        const SqlCell &x = (*cells)[static_cast<size_t>(a)];
        const SqlCell &y = (*cells)[static_cast<size_t>(b)];
        const bool x_null = x.kind == SqlCell::Kind::kNull;
        const bool y_null = y.kind == SqlCell::Kind::kNull;
        int compared = 0;
        if (x_null || y_null)
          compared = x_null == y_null ? 0 : (x_null ? 1 : -1);
        else
          compared = CompareCells(x, y);
        if (compared != 0)
          return descending ? compared > 0 : compared < 0;
      }
      return false;
    });
  }
  const int64_t count = rules::SqlLimitRows(select, static_cast<int64_t>(rows.size()));
  rows.erase(rows.begin(),
             rows.begin() + std::min<int64_t>(select.offset, static_cast<int64_t>(rows.size())));
  rows.resize(static_cast<size_t>(count));
  return rows;
}

} // namespace

void FrameShape::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputCount(node, 1);
  RequireOutputCount(node, 1);
  const ViewProto &view = InputView(node, 0, rt, "FrameShape");
  const std::vector<int64_t> values{RowCount(view, "FrameShape"), ColumnCount(view),
                                    static_cast<int64_t>(view.blocks().size())};
  SetOutput(node, 0, Tensor::FromInt64(node.output(0), Shape({3}), values), rt);
}

void FrameConcat::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireOutputCount(node, 1);
  EXT_ENFORCE_INVALID(node.input_size() >= 1, "frame.onnx:FrameConcat expects inputs.");
  ViewProto out =
      GetAxis(node, 1, "FrameConcat") == 1 ? ConcatColumns(node, rt) : ConcatRows(node, rt);
  rt.PutValue(OutputValueSlot(node, 0, rt), RuntimeValue(std::move(out)));
}

void FrameSlice::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputRange(node, 3, 4);
  RequireOutputCount(node, 1);
  const ViewProto &view = InputView(node, 0, rt, "FrameSlice");
  const int64_t axis = GetAxis(node, 0, "FrameSlice");
  const int64_t start = ReadOneIndex(GetInput(node, 1, rt), "FrameSlice");
  const int64_t end = ReadOneIndex(GetInput(node, 2, rt), "FrameSlice");
  const Tensor *steps = GetOptionalInput(node, 3, rt);
  const int64_t step = steps == nullptr ? 1 : ReadOneIndex(*steps, "FrameSlice");
  ViewProto out;
  if (axis == 0)
    out = SelectRows(view, rules::SliceIndices(RowCount(view, "FrameSlice"), start, end, step),
                     "FrameSlice");
  else
    out =
        SelectColumns(view, rules::SliceIndices(ColumnCount(view), start, end, step), "FrameSlice");
  rt.PutValue(OutputValueSlot(node, 0, rt), RuntimeValue(std::move(out)));
}

void FrameGather::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputCount(node, 2);
  RequireOutputCount(node, 1);
  const ViewProto &view = InputView(node, 0, rt, "FrameGather");
  const int64_t axis = GetAxis(node, 0, "FrameGather");
  std::vector<int64_t> indices = ReadIndices(GetInput(node, 1, rt), "FrameGather");
  const int64_t dim = axis == 0 ? RowCount(view, "FrameGather") : ColumnCount(view);
  for (int64_t &index : indices)
    index = rules::NormalizeIndex(index, dim);
  ViewProto out = axis == 0 ? SelectRows(view, indices, "FrameGather")
                            : SelectColumns(view, indices, "FrameGather");
  rt.PutValue(OutputValueSlot(node, 0, rt), RuntimeValue(std::move(out)));
}

void FrameGraph::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  RequireInputCount(node, 1);
  RequireOutputCount(node, 1);
  const ViewProto &view = InputView(node, 0, rt, "FrameGraph");
  const rules::ChartOptions options = rules::ReadChartOptions(node);
  rules::CheckChartColumns(options, view.blocks(), view.column_order());
  ChartProto chart;
  chart.ref_view().CopyFrom(view);
  chart.set_type(options.type);
  for (const auto &[key, value] : options.metadata) {
    auto *entry = chart.add_metadata_props();
    entry->set_key(key);
    entry->set_value(value);
  }
  rt.PutValue(OutputValueSlot(node, 0, rt), RuntimeValue(std::move(chart)));
}

void FrameSQL::Run(RuntimeContext &rt) {
  const NodeProto &node = *node_;
  EXT_ENFORCE_INVALID(node.input_size() >= 1, "frame.onnx:FrameSQL expects at least one input.");
  RequireOutputCount(node, 1);
  const rules::SqlSelect select = rules::ReadSqlSelect(node);
  for (int i = 0; i < node.input_size(); ++i)
    InputView(node, i, rt, "FrameSQL");
  const ViewProto &view = InputView(node, select.input, rt, "FrameSQL");
  const auto positions = rules::SqlColumnPositions(select, view.blocks(), view.column_order());
  if (select.HasRowClauses()) {
    // Row clauses may use columns which are not selected: they read the input view, then one
    // gather copies the selected cells of the selected rows. Each block is decoded once.
    const int64_t num_rows = RowCount(view, "FrameSQL");
    ViewBlocks blocks(view, num_rows, "FrameSQL");
    const std::vector<int64_t> rows = SqlRows(select, view, num_rows, blocks);
    const RowSelection row_selection{rows, blocks};
    rt.PutValue(OutputValueSlot(node, 0, rt),
                RuntimeValue(SelectColumns(view, positions, "FrameSQL", &row_selection)));
    return;
  }
  if (select.all) {
    ViewProto out;
    out.CopyFrom(view);
    rt.PutValue(OutputValueSlot(node, 0, rt), RuntimeValue(std::move(out)));
    return;
  }
  rt.PutValue(OutputValueSlot(node, 0, rt),
              RuntimeValue(SelectColumns(view, positions, "FrameSQL")));
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::frame
