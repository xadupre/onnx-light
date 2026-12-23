// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <charconv>
#include <cstdint>
#include <limits>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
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

/// Attributes of FrameGraph: the kind of chart and its options in attribute order.
struct ChartOptions {
  std::string type;
  std::vector<std::pair<std::string, std::string>> metadata;
};

/**
 * Reads and validates the attributes of FrameGraph: ``type`` is required and not empty,
 * ``metadata_keys`` and ``metadata_values`` have the same length and the keys are unique and not
 * empty. Charts of type ``hist`` need the option ``x`` and charts of type ``xy`` need ``x`` and
 * ``y``. Option ``bins``, when present, is a positive integer.
 */
inline ChartOptions ReadChartOptions(const NodeProto &node) {
  ChartOptions options;
  bool has_type = false;
  std::vector<std::string> keys, values;
  for (const auto &attribute : node.attribute()) {
    if (attribute.name() == "type") {
      EXT_ENFORCE_INVALID(attribute.type() == AttributeProto::STRING,
                          "frame.onnx:FrameGraph: attribute 'type' must be a STRING.");
      options.type = std::string(attribute.s());
      has_type = true;
    } else if (attribute.name() == "metadata_keys" || attribute.name() == "metadata_values") {
      EXT_ENFORCE_INVALID(attribute.type() == AttributeProto::STRINGS,
                          "frame.onnx:FrameGraph: ", "attribute '", attribute.name(),
                          "' must be STRINGS.");
      auto &target = attribute.name() == "metadata_keys" ? keys : values;
      for (const auto &item : attribute.strings())
        target.emplace_back(item);
    }
  }
  EXT_ENFORCE_INVALID(has_type && !options.type.empty(),
                      "frame.onnx:FrameGraph: attribute 'type' is required and cannot be empty.");
  EXT_ENFORCE_INVALID(keys.size() == values.size(), "frame.onnx:FrameGraph: ", keys.size(),
                      " metadata_keys but ", values.size(), " metadata_values.");
  std::unordered_map<std::string, std::string> by_key;
  for (size_t i = 0; i < keys.size(); ++i) {
    EXT_ENFORCE_INVALID(!keys[i].empty(), "frame.onnx:FrameGraph: empty metadata key.");
    EXT_ENFORCE_INVALID(by_key.emplace(keys[i], values[i]).second,
                        "frame.onnx:FrameGraph: duplicated metadata key '", keys[i], "'.");
    options.metadata.emplace_back(keys[i], values[i]);
  }
  const auto require = [&](const char *key) {
    EXT_ENFORCE_INVALID(by_key.count(key) != 0, "frame.onnx:FrameGraph: a chart of type '",
                        options.type, "' needs the metadata key '", key, "'.");
  };
  if (options.type == "hist" || options.type == "xy")
    require("x");
  if (options.type == "xy")
    require("y");
  if (const auto bins = by_key.find("bins"); bins != by_key.end()) {
    const std::string &text = bins->second;
    int64_t value = 0;
    const char *first = text.data();
    const char *last = first + text.size();
    const std::from_chars_result parsed = std::from_chars(first, last, value);
    EXT_ENFORCE_INVALID(parsed.ec == std::errc() && parsed.ptr == last && value > 0,
                        "frame.onnx:FrameGraph: metadata 'bins' must be a positive integer, got '",
                        text, "'.");
  }
  return options;
}

/// Checks that the options ``x`` and ``y`` of a chart name columns of its view.
template <typename Blocks, typename Order>
void CheckChartColumns(const ChartOptions &options, const Blocks &blocks, const Order &order) {
  const auto names = LogicalColumnNames(blocks, order);
  const std::unordered_set<std::string> known(names.begin(), names.end());
  for (const auto &[key, value] : options.metadata)
    if (key == "x" || key == "y")
      EXT_ENFORCE_INVALID(known.count(value) != 0, "frame.onnx:FrameGraph: metadata '", key,
                          "' names unknown column '", value, "'.");
}

/// Query of FrameSQL: ``SELECT * FROM table`` or ``SELECT c1, c2 FROM table``.
struct SqlSelect {
  /// Index of the input named by the FROM clause.
  int input = 0;
  /// True for ``SELECT *``.
  bool all = false;
  /// Selected columns, in query order, when ``all`` is false.
  std::vector<std::string> columns;
};

namespace detail {

inline bool IsSqlSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

inline bool IsSqlWordStart(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

inline bool IsSqlWordChar(char c) { return IsSqlWordStart(c) || (c >= '0' && c <= '9'); }

/// One token of a FrameSQL query: a word, a quoted identifier or a symbol.
struct SqlToken {
  std::string text;
  bool quoted = false;
  size_t position = 0;
};

[[noreturn]] inline void SqlUnsupported(const std::string &query, size_t position,
                                        const std::string &found) {
  EXT_THROW_INVALID("frame.onnx:FrameSQL only supports 'SELECT * FROM <table>' or 'SELECT "
                    "<column>, ... FROM <table>', unexpected ",
                    found, " at position ", position, " in query '", query, "'.");
}

inline std::vector<SqlToken> TokenizeSql(const std::string &query) {
  std::vector<SqlToken> tokens;
  size_t i = 0;
  while (i < query.size()) {
    const char c = query[i];
    if (IsSqlSpace(c)) {
      ++i;
    } else if (IsSqlWordStart(c)) {
      const size_t start = i;
      while (i < query.size() && IsSqlWordChar(query[i]))
        ++i;
      tokens.push_back({query.substr(start, i - start), false, start});
    } else if (c == '"') {
      const size_t start = i++;
      std::string text;
      for (;;) {
        if (i >= query.size())
          SqlUnsupported(query, start, "an unterminated quoted identifier");
        if (query[i] == '"') {
          if (i + 1 < query.size() && query[i + 1] == '"') {
            text += '"';
            i += 2;
            continue;
          }
          ++i;
          break;
        }
        text += query[i++];
      }
      if (text.empty())
        SqlUnsupported(query, start, "an empty quoted identifier");
      tokens.push_back({std::move(text), true, start});
    } else if (c == '*' || c == ',' || c == ';') {
      tokens.push_back({std::string(1, c), false, i++});
    } else {
      SqlUnsupported(query, i, std::string("'") + c + "'");
    }
  }
  return tokens;
}

inline bool IsSqlKeyword(const SqlToken &token, const char *keyword) {
  if (token.quoted || token.text.size() != std::char_traits<char>::length(keyword))
    return false;
  for (size_t i = 0; i < token.text.size(); ++i) {
    char c = token.text[i];
    if (c >= 'a' && c <= 'z')
      c = static_cast<char>(c - 'a' + 'A');
    if (c != keyword[i])
      return false;
  }
  return true;
}

/// Tells whether a token is a column or table name: a quoted identifier or a non-keyword word.
inline bool IsSqlIdentifier(const SqlToken &token) {
  if (token.quoted)
    return true;
  return !token.text.empty() && IsSqlWordStart(token.text[0]) && !IsSqlKeyword(token, "SELECT") &&
         !IsSqlKeyword(token, "FROM");
}

} // namespace detail

/**
 * Parses the query of FrameSQL and resolves its table among ``table_names``. Only
 * ``SELECT * FROM <table>`` and ``SELECT <column>, ... FROM <table>`` are supported, with an
 * optional final ``;``. Keywords are case-insensitive, identifiers are words or double-quoted
 * strings (``""`` escapes a quote). Any other syntax throws std::invalid_argument.
 */
inline SqlSelect ParseSqlSelect(const std::string &query,
                                const std::vector<std::string> &table_names) {
  const auto tokens = detail::TokenizeSql(query);
  size_t i = 0;
  const auto at = [&](size_t k) -> const detail::SqlToken * {
    return k < tokens.size() ? &tokens[k] : nullptr;
  };
  const auto fail = [&](size_t k) {
    if (k >= tokens.size())
      detail::SqlUnsupported(query, query.size(), "the end of the query");
    detail::SqlUnsupported(query, tokens[k].position, "'" + tokens[k].text + "'");
  };
  if (at(i) == nullptr || !detail::IsSqlKeyword(*at(i), "SELECT"))
    fail(i);
  ++i;
  SqlSelect select;
  if (at(i) != nullptr && !at(i)->quoted && at(i)->text == "*") {
    select.all = true;
    ++i;
  } else {
    std::unordered_set<std::string> seen;
    for (;;) {
      if (at(i) == nullptr || !detail::IsSqlIdentifier(*at(i)))
        fail(i);
      EXT_ENFORCE_INVALID(seen.insert(at(i)->text).second, "frame.onnx:FrameSQL: column '",
                          at(i)->text, "' is selected twice in query '", query, "'.");
      select.columns.push_back(at(i)->text);
      ++i;
      if (at(i) == nullptr || at(i)->quoted || at(i)->text != ",")
        break;
      ++i;
    }
  }
  if (at(i) == nullptr || !detail::IsSqlKeyword(*at(i), "FROM"))
    fail(i);
  ++i;
  if (at(i) == nullptr || !detail::IsSqlIdentifier(*at(i)))
    fail(i);
  const std::string &table = at(i)->text;
  ++i;
  if (at(i) != nullptr && !at(i)->quoted && at(i)->text == ";")
    ++i;
  if (at(i) != nullptr)
    fail(i);
  const auto found = std::find(table_names.begin(), table_names.end(), table);
  EXT_ENFORCE_INVALID(found != table_names.end(), "frame.onnx:FrameSQL: unknown table '", table,
                      "' in query '", query, "'.");
  select.input = static_cast<int>(found - table_names.begin());
  return select;
}

/**
 * Reads and validates the attributes of FrameSQL: ``query`` is required, ``table_names`` names
 * every input with unique names, then parses the query, see ParseSqlSelect().
 */
inline SqlSelect ReadSqlSelect(const NodeProto &node) {
  std::string query;
  bool has_query = false;
  std::vector<std::string> table_names;
  for (const auto &attribute : node.attribute()) {
    if (attribute.name() == "query") {
      EXT_ENFORCE_INVALID(attribute.type() == AttributeProto::STRING,
                          "frame.onnx:FrameSQL: attribute 'query' must be a STRING.");
      query = std::string(attribute.s());
      has_query = true;
    } else if (attribute.name() == "table_names") {
      EXT_ENFORCE_INVALID(attribute.type() == AttributeProto::STRINGS,
                          "frame.onnx:FrameSQL: attribute 'table_names' must be STRINGS.");
      for (const auto &name : attribute.strings())
        table_names.emplace_back(name);
    }
  }
  EXT_ENFORCE_INVALID(has_query, "frame.onnx:FrameSQL: attribute 'query' is required.");
  EXT_ENFORCE_INVALID(table_names.size() == static_cast<size_t>(node.input_size()),
                      "frame.onnx:FrameSQL: ", table_names.size(), " table_names for ",
                      node.input_size(), " inputs.");
  std::unordered_set<std::string> unique;
  for (const auto &name : table_names)
    EXT_ENFORCE_INVALID(!name.empty() && unique.insert(name).second,
                        "frame.onnx:FrameSQL: table names must be unique and not empty, got '",
                        name, "'.");
  return ParseSqlSelect(query, table_names);
}

/// Returns the logical positions of the columns selected by a FrameSQL query.
template <typename Blocks, typename Order>
std::vector<int64_t> SqlColumnPositions(const SqlSelect &select, const Blocks &blocks,
                                        const Order &order) {
  const auto names = LogicalColumnNames(blocks, order);
  std::vector<int64_t> positions;
  if (select.all) {
    for (size_t i = 0; i < names.size(); ++i)
      positions.push_back(static_cast<int64_t>(i));
    return positions;
  }
  std::unordered_map<std::string, int64_t> index;
  for (size_t i = 0; i < names.size(); ++i)
    index.emplace(names[i], static_cast<int64_t>(i));
  for (const auto &column : select.columns) {
    const auto found = index.find(column);
    EXT_ENFORCE_INVALID(found != index.end(), "frame.onnx:FrameSQL: unknown column '", column,
                        "'.");
    positions.push_back(found->second);
  }
  return positions;
}

} // namespace ONNX_LIGHT_NAMESPACE::core::schema::frame
