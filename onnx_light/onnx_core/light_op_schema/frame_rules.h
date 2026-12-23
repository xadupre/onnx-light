// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "onnx_light_helpers.h"
#include "onnx_proto/onnx.h"

/**
 * Rules shared by the schemas, shape inference and kernels of the ``frame.onnx`` domain.
 * They only read column names and the column order of ViewBlockProto lists, so they apply to
 * views (ViewProto) as well as to view types (ViewTypeProto).
 */
namespace ONNX_LIGHT_NAMESPACE::core::schema::frame {

/// Position of a column: index of its block and index within the block.
struct ColumnRef {
  size_t block = 0;
  size_t column = 0;
};

/**
 * Returns the columns in logical order: the concatenation of the block columns, or
 * ``column_order`` when it is not empty.
 */
template <typename Blocks, typename Order>
std::vector<ColumnRef> LogicalColumns(const Blocks &blocks, const Order &order) {
  std::vector<ColumnRef> columns;
  for (size_t b = 0; b < static_cast<size_t>(blocks.size()); ++b)
    for (size_t c = 0; c < static_cast<size_t>(blocks[b].column_names().size()); ++c)
      columns.push_back({b, c});
  if (order.empty())
    return columns;
  std::unordered_map<std::string, ColumnRef> by_name;
  for (const auto &ref : columns)
    by_name.emplace(std::string(blocks[ref.block].column_names()[ref.column]), ref);
  EXT_ENFORCE_INVALID(static_cast<size_t>(order.size()) == columns.size(),
                      "frame.onnx: column_order must list every column once.");
  std::vector<ColumnRef> ordered;
  ordered.reserve(columns.size());
  for (const auto &name : order) {
    const auto found = by_name.find(std::string(name));
    EXT_ENFORCE_INVALID(found != by_name.end(), "frame.onnx: column_order names unknown column '",
                        std::string(name), "'.");
    ordered.push_back(found->second);
  }
  return ordered;
}

/// Returns the logical names of the columns.
template <typename Blocks, typename Order>
std::vector<std::string> LogicalColumnNames(const Blocks &blocks, const Order &order) {
  std::vector<std::string> names;
  for (const auto &ref : LogicalColumns(blocks, order))
    names.emplace_back(blocks[ref.block].column_names()[ref.column]);
  return names;
}

/**
 * Returns the indices selected by Slice semantics along a dimension of size ``dim``: negative
 * starts and ends count from the end and are clamped, ``step`` may be negative but not zero.
 */
inline std::vector<int64_t> SliceIndices(int64_t dim, int64_t start, int64_t end, int64_t step) {
  EXT_ENFORCE_INVALID(step != 0, "frame.onnx: FrameSlice step cannot be 0.");
  EXT_ENFORCE_INVALID(dim >= 0, "frame.onnx: negative dimension.");
  if (dim == 0)
    return {};
  if (start < 0)
    start += dim;
  if (end < 0)
    end += dim;
  std::vector<int64_t> indices;
  if (step > 0) {
    start = std::clamp<int64_t>(start, 0, dim);
    end = std::clamp<int64_t>(end, 0, dim);
    for (int64_t i = start; i < end; i += step) {
      indices.push_back(i);
      if (i > std::numeric_limits<int64_t>::max() - step)
        break;
    }
  } else {
    start = std::clamp<int64_t>(start, 0, dim - 1);
    end = std::clamp<int64_t>(end, -1, dim - 1);
    for (int64_t i = start; i > end; i += step) {
      indices.push_back(i);
      if (i < std::numeric_limits<int64_t>::min() - step)
        break;
    }
  }
  return indices;
}

/**
 * Returns the number of indices SliceIndices() selects, computed without materializing them.
 */
inline int64_t SliceLength(int64_t dim, int64_t start, int64_t end, int64_t step) {
  EXT_ENFORCE_INVALID(step != 0, "frame.onnx: FrameSlice step cannot be 0.");
  EXT_ENFORCE_INVALID(dim >= 0, "frame.onnx: negative dimension.");
  if (dim == 0)
    return 0;
  if (start < 0)
    start += dim;
  if (end < 0)
    end += dim;
  if (step > 0) {
    start = std::clamp<int64_t>(start, 0, dim);
    end = std::clamp<int64_t>(end, 0, dim);
    return start >= end ? 0 : (end - start - 1) / step + 1;
  }
  start = std::clamp<int64_t>(start, 0, dim - 1);
  end = std::clamp<int64_t>(end, -1, dim - 1);
  if (start <= end)
    return 0;
  // 0 - step does not overflow in unsigned arithmetic, even for INT64_MIN.
  const uint64_t stride = uint64_t{0} - static_cast<uint64_t>(step);
  return static_cast<int64_t>(static_cast<uint64_t>(start - end - 1) / stride + 1);
}

/// Normalizes a Gather index against a dimension of size ``dim`` and rejects out-of-range values.
inline int64_t NormalizeIndex(int64_t index, int64_t dim) {
  EXT_ENFORCE_INVALID(index >= -dim && index < dim, "frame.onnx: index ", index,
                      " is out of range [", -dim, ", ", dim, ").");
  return index < 0 ? index + dim : index;
}

/**
 * Describes a column selection: for every input block, the selected column positions within
 * the block in selection order (empty when the block is dropped), and the selected names in
 * selection order.
 */
struct ColumnSelection {
  std::vector<std::vector<size_t>> per_block;
  std::vector<std::string> order;
  /// True when ``order`` differs from the concatenation of the selected block columns.
  bool reordered = false;
};

/**
 * Selects the columns at logical ``positions`` (already normalized). Selected columns of a block
 * stay in one block; a column cannot be selected twice.
 */
template <typename Blocks, typename Order>
ColumnSelection SelectColumns(const Blocks &blocks, const Order &order,
                              const std::vector<int64_t> &positions) {
  const auto columns = LogicalColumns(blocks, order);
  ColumnSelection selection;
  selection.per_block.resize(static_cast<size_t>(blocks.size()));
  std::unordered_set<int64_t> seen;
  for (const int64_t position : positions) {
    EXT_ENFORCE_INVALID(position >= 0 && position < static_cast<int64_t>(columns.size()),
                        "frame.onnx: column index ", position, " is out of range.");
    EXT_ENFORCE_INVALID(seen.insert(position).second, "frame.onnx: column ", position,
                        " is selected twice, column names must stay unique.");
    const auto &ref = columns[static_cast<size_t>(position)];
    selection.per_block[ref.block].push_back(ref.column);
    selection.order.emplace_back(blocks[ref.block].column_names()[ref.column]);
  }
  std::vector<std::string> block_order;
  for (size_t b = 0; b < selection.per_block.size(); ++b)
    for (const size_t c : selection.per_block[b])
      block_order.emplace_back(blocks[b].column_names()[c]);
  selection.reordered = block_order != selection.order;
  return selection;
}

/// Returns the type of a block holding a 1-D or 2-D tensor of element type ``elem_type``.
inline TypeProto TensorBlockType(int32_t elem_type) {
  TypeProto type;
  type.ref_tensor_type().set_elem_type(elem_type);
  return type;
}

/// Returns the strings of attribute ``names`` of FrameConcat, empty when it is missing.
inline std::vector<std::string> NamesAttribute(const NodeProto &node) {
  std::vector<std::string> names;
  for (const auto &attribute : node.attribute()) {
    if (attribute.name() != "names")
      continue;
    EXT_ENFORCE_INVALID(attribute.type() == AttributeProto::STRINGS,
                        "frame.onnx:FrameConcat: attribute 'names' must be STRINGS.");
    for (const auto &name : attribute.strings())
      names.emplace_back(name);
  }
  return names;
}

/// Checks that column names are unique across blocks.
template <typename Blocks> void CheckUniqueColumnNames(const Blocks &blocks, const char *op) {
  std::unordered_set<std::string> names;
  for (const auto &block : blocks)
    for (const auto &name : block.column_names())
      EXT_ENFORCE_INVALID(names.insert(std::string(name)).second, "frame.onnx:", op,
                          ": duplicated column name '", std::string(name), "'.");
}

} // namespace ONNX_LIGHT_NAMESPACE::core::schema::frame
