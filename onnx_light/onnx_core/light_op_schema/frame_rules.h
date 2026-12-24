// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <locale>
#include <sstream>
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

/// Comparison operator of a FrameSQL condition.
enum class SqlCompare { kEqual, kNotEqual, kLess, kLessEqual, kGreater, kGreaterEqual };

/// Operand of a FrameSQL comparison: a column or a literal.
struct SqlOperand {
  enum class Kind { kColumn, kInteger, kUnsigned, kFloat, kString };
  Kind kind = Kind::kColumn;
  /// Column name or string literal.
  std::string text;
  /// Value of an integer literal, ``TRUE`` is 1 and ``FALSE`` is 0.
  int64_t integer = 0;
  /// Value of an integer literal greater than the maximum of ``int64_t`` (kind kUnsigned).
  uint64_t unsigned_integer = 0;
  /// Value of a floating-point literal.
  double number = 0;
};

/// Node of a FrameSQL ``WHERE`` condition.
struct SqlCondition {
  enum class Kind { kCompare, kIsNull, kIsNotNull, kAnd, kOr, kNot };
  Kind kind = Kind::kCompare;
  /// Operator of a comparison.
  SqlCompare op = SqlCompare::kEqual;
  /// Operands of a comparison, ``left`` is the operand of ``IS [NOT] NULL``.
  SqlOperand left, right;
  /// Indices of the sub-conditions of ``AND``, ``OR`` (both) and ``NOT`` (``first``).
  int first = -1, second = -1;
};

/// Sort key of a FrameSQL ``ORDER BY`` clause.
struct SqlOrderKey {
  std::string column;
  bool descending = false;
};

/**
 * Query of FrameSQL: ``SELECT * | <column>, ... FROM <table> [WHERE <condition>]
 * [ORDER BY <column> [ASC|DESC], ...] [LIMIT <n>] [OFFSET <n>]``.
 */
struct SqlSelect {
  /// Index of the input named by the FROM clause.
  int input = 0;
  /// True for ``SELECT *``.
  bool all = false;
  /// Selected columns, in query order, when ``all`` is false.
  std::vector<std::string> columns;
  /// Nodes of the WHERE condition, ``where`` is the index of its root or -1 without WHERE.
  std::vector<SqlCondition> conditions;
  int where = -1;
  /// Sort keys of the ORDER BY clause, in priority order.
  std::vector<SqlOrderKey> order_by;
  /// Maximum number of rows, -1 without LIMIT.
  int64_t limit = -1;
  /// Number of rows skipped after sorting.
  int64_t offset = 0;

  /// Tells whether the query filters, sorts or truncates the rows.
  bool HasRowClauses() const { return where >= 0 || !order_by.empty() || limit >= 0 || offset > 0; }
};

/// Kind of the values of a column in a FrameSQL condition or sort key.
enum class SqlValueKind { kUnknown, kNumber, kString, kUnsupported };

/**
 * Returns the kind of the values of a column of element type ``elem_type``: numbers (floats,
 * integers, booleans, timestamps and durations), strings, or unsupported.
 */
inline SqlValueKind SqlElementKind(int32_t elem_type) {
  switch (elem_type) {
  case TensorProto::FLOAT:
  case TensorProto::DOUBLE:
  case TensorProto::FLOAT16:
  case TensorProto::BFLOAT16:
  case TensorProto::INT8:
  case TensorProto::INT16:
  case TensorProto::INT32:
  case TensorProto::INT64:
  case TensorProto::UINT8:
  case TensorProto::UINT16:
  case TensorProto::UINT32:
  case TensorProto::UINT64:
  case TensorProto::BOOL:
  case TensorProto::TIMESTAMP:
  case TensorProto::DURATION:
    return SqlValueKind::kNumber;
  case TensorProto::STRING:
    return SqlValueKind::kString;
  case TensorProto::UNDEFINED:
    return SqlValueKind::kUnknown;
  default:
    return SqlValueKind::kUnsupported;
  }
}

/// Returns the kind of the values of a block, kUnknown when the block has no type.
template <typename Block> SqlValueKind SqlBlockKind(const Block &block) {
  if (!block.has_type())
    return SqlValueKind::kUnknown;
  if (!block.type().has_tensor_type())
    return SqlValueKind::kUnsupported;
  return SqlElementKind(block.type().tensor_type().elem_type());
}

namespace detail {

/// Maximum nesting of parentheses and NOT in a FrameSQL condition.
constexpr int kSqlMaxDepth = 64;

inline bool IsSqlSpace(char c) { return c == ' ' || c == '\t' || c == '\n' || c == '\r'; }

inline bool IsSqlWordStart(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

inline bool IsSqlDigit(char c) { return c >= '0' && c <= '9'; }

inline bool IsSqlWordChar(char c) { return IsSqlWordStart(c) || IsSqlDigit(c); }

/// One token of a FrameSQL query.
struct SqlToken {
  enum class Kind { kWord, kQuoted, kString, kNumber, kSymbol };
  Kind kind = Kind::kWord;
  std::string text;
  size_t position = 0;
};

[[noreturn]] inline void SqlUnsupported(const std::string &query, size_t position,
                                        const std::string &found) {
  EXT_THROW_INVALID("frame.onnx:FrameSQL only supports 'SELECT * | <column>, ... FROM <table> "
                    "[WHERE <condition>] [ORDER BY <column> [ASC|DESC], ...] [LIMIT <n>] "
                    "[OFFSET <n>]', unexpected ",
                    found, " at position ", position, " in query '", query, "'.");
}

/// Reads a quoted token starting at ``i``, ``quote`` doubled inside escapes itself.
inline std::string ReadSqlQuoted(const std::string &query, size_t &i, char quote,
                                 const char *what) {
  const size_t start = i++;
  std::string text;
  for (;;) {
    if (i >= query.size())
      SqlUnsupported(query, start, std::string("an unterminated ") + what);
    if (query[i] == quote) {
      if (i + 1 < query.size() && query[i + 1] == quote) {
        text += quote;
        i += 2;
        continue;
      }
      ++i;
      return text;
    }
    text += query[i++];
  }
}

inline std::vector<SqlToken> TokenizeSql(const std::string &query) {
  using Kind = SqlToken::Kind;
  std::vector<SqlToken> tokens;
  size_t i = 0;
  while (i < query.size()) {
    const char c = query[i];
    const char next = i + 1 < query.size() ? query[i + 1] : '\0';
    const size_t start = i;
    if (IsSqlSpace(c)) {
      ++i;
    } else if (IsSqlWordStart(c)) {
      while (i < query.size() && IsSqlWordChar(query[i]))
        ++i;
      tokens.push_back({Kind::kWord, query.substr(start, i - start), start});
    } else if (IsSqlDigit(c) || (c == '.' && IsSqlDigit(next))) {
      while (i < query.size() && IsSqlDigit(query[i]))
        ++i;
      if (i < query.size() && query[i] == '.')
        for (++i; i < query.size() && IsSqlDigit(query[i]);)
          ++i;
      if (i < query.size() && (query[i] == 'e' || query[i] == 'E')) {
        ++i;
        if (i < query.size() && (query[i] == '+' || query[i] == '-'))
          ++i;
        if (i >= query.size() || !IsSqlDigit(query[i]))
          SqlUnsupported(query, start, "a malformed number");
        while (i < query.size() && IsSqlDigit(query[i]))
          ++i;
      }
      if (i < query.size() && (IsSqlWordChar(query[i]) || query[i] == '.'))
        SqlUnsupported(query, start, "a malformed number");
      tokens.push_back({Kind::kNumber, query.substr(start, i - start), start});
    } else if (c == '"') {
      std::string text = ReadSqlQuoted(query, i, '"', "quoted identifier");
      if (text.empty())
        SqlUnsupported(query, start, "an empty quoted identifier");
      tokens.push_back({Kind::kQuoted, std::move(text), start});
    } else if (c == '\'') {
      tokens.push_back({Kind::kString, ReadSqlQuoted(query, i, '\'', "string literal"), start});
    } else if ((c == '<' && (next == '=' || next == '>')) || (c == '>' && next == '=') ||
               (c == '!' && next == '=')) {
      tokens.push_back({Kind::kSymbol, query.substr(start, 2), start});
      i += 2;
    } else if (c == '*' || c == ',' || c == ';' || c == '(' || c == ')' || c == '=' || c == '<' ||
               c == '>' || c == '-') {
      tokens.push_back({Kind::kSymbol, std::string(1, c), i++});
    } else {
      SqlUnsupported(query, i, std::string("'") + c + "'");
    }
  }
  return tokens;
}

inline bool IsSqlKeyword(const SqlToken &token, const char *keyword) {
  if (token.kind != SqlToken::Kind::kWord ||
      token.text.size() != std::char_traits<char>::length(keyword))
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

/// Tells whether a token is a reserved keyword of the supported subset.
inline bool IsSqlReserved(const SqlToken &token) {
  for (const char *keyword : {"SELECT", "FROM", "WHERE", "ORDER", "BY", "ASC", "DESC", "LIMIT",
                              "OFFSET", "AND", "OR", "NOT", "IS", "NULL", "TRUE", "FALSE"})
    if (IsSqlKeyword(token, keyword))
      return true;
  return false;
}

/// Tells whether a token is a column or table name: a quoted identifier or a non-reserved word.
inline bool IsSqlIdentifier(const SqlToken &token) {
  return token.kind == SqlToken::Kind::kQuoted ||
         (token.kind == SqlToken::Kind::kWord && !IsSqlReserved(token));
}

/**
 * Tells whether a token is a name in the SELECT list or after FROM, where only ``SELECT`` and
 * ``FROM`` are reserved: the keywords of the row clauses remain valid names there.
 */
inline bool IsSqlName(const SqlToken &token) {
  return token.kind == SqlToken::Kind::kQuoted ||
         (token.kind == SqlToken::Kind::kWord && !IsSqlKeyword(token, "SELECT") &&
          !IsSqlKeyword(token, "FROM"));
}

inline bool IsSqlSymbol(const SqlToken *token, const char *symbol) {
  return token != nullptr && token->kind == SqlToken::Kind::kSymbol && token->text == symbol;
}

/// Parses a FrameSQL query, see ParseSqlSelect().
class SqlParser {
public:
  explicit SqlParser(const std::string &query) : query_(query), tokens_(TokenizeSql(query)) {}

  SqlSelect Parse(std::string &table) {
    SqlSelect select;
    Expect("SELECT");
    if (IsSqlSymbol(At(), "*")) {
      select.all = true;
      ++i_;
    } else {
      std::unordered_set<std::string> seen;
      for (;;) {
        const std::string column = Name();
        EXT_ENFORCE_INVALID(seen.insert(column).second, "frame.onnx:FrameSQL: column '", column,
                            "' is selected twice in query '", query_, "'.");
        select.columns.push_back(column);
        if (!IsSqlSymbol(At(), ","))
          break;
        ++i_;
      }
    }
    Expect("FROM");
    table = Name();
    if (Accept("WHERE"))
      select.where = Condition(select.conditions, 0);
    if (Accept("ORDER")) {
      Expect("BY");
      for (;;) {
        SqlOrderKey key;
        key.column = Identifier();
        if (Accept("DESC"))
          key.descending = true;
        else
          Accept("ASC");
        select.order_by.push_back(std::move(key));
        if (!IsSqlSymbol(At(), ","))
          break;
        ++i_;
      }
    }
    if (Accept("LIMIT"))
      select.limit = Count();
    if (Accept("OFFSET"))
      select.offset = Count();
    if (IsSqlSymbol(At(), ";"))
      ++i_;
    if (At() != nullptr)
      Fail();
    return select;
  }

private:
  const SqlToken *At() const { return i_ < tokens_.size() ? &tokens_[i_] : nullptr; }

  [[noreturn]] void Fail() const {
    if (i_ >= tokens_.size())
      SqlUnsupported(query_, query_.size(), "the end of the query");
    SqlUnsupported(query_, tokens_[i_].position, "'" + tokens_[i_].text + "'");
  }

  bool Accept(const char *keyword) {
    if (At() == nullptr || !IsSqlKeyword(*At(), keyword))
      return false;
    ++i_;
    return true;
  }

  void Expect(const char *keyword) {
    if (!Accept(keyword))
      Fail();
  }

  std::string Identifier() {
    if (At() == nullptr || !IsSqlIdentifier(*At()))
      Fail();
    return tokens_[i_++].text;
  }

  std::string Name() {
    if (At() == nullptr || !IsSqlName(*At()))
      Fail();
    return tokens_[i_++].text;
  }

  /// Parses the non-negative integer of LIMIT or OFFSET.
  int64_t Count() {
    if (At() == nullptr || At()->kind != SqlToken::Kind::kNumber)
      Fail();
    const std::string &text = At()->text;
    int64_t value = 0;
    const std::from_chars_result parsed =
        std::from_chars(text.data(), text.data() + text.size(), value);
    EXT_ENFORCE_INVALID(parsed.ec == std::errc() && parsed.ptr == text.data() + text.size(),
                        "frame.onnx:FrameSQL: LIMIT and OFFSET expect a non-negative integer, "
                        "got '",
                        text, "' in query '", query_, "'.");
    ++i_;
    return value;
  }

  /// Parses a number token, preceded by ``-`` when ``negative`` is true.
  SqlOperand Number(bool negative) {
    if (At() == nullptr || At()->kind != SqlToken::Kind::kNumber)
      Fail();
    const std::string text = (negative ? "-" : "") + At()->text;
    SqlOperand operand;
    int64_t integer = 0;
    const char *last = text.data() + text.size();
    const std::from_chars_result parsed = std::from_chars(text.data(), last, integer);
    const bool integral = std::all_of(At()->text.begin(), At()->text.end(), IsSqlDigit);
    if (parsed.ec == std::errc() && parsed.ptr == last) {
      operand.kind = SqlOperand::Kind::kInteger;
      operand.integer = integer;
    } else if (integral) {
      // An integer outside int64_t: kept exactly up to the maximum of uint64_t, never rounded.
      uint64_t value = 0;
      const char *digits = At()->text.data();
      const char *end = digits + At()->text.size();
      const std::from_chars_result large = std::from_chars(digits, end, value);
      EXT_ENFORCE_INVALID(!negative && large.ec == std::errc() && large.ptr == end,
                          "frame.onnx:FrameSQL: integer '", text,
                          "' is outside the range of INT64 and UINT64 in query '", query_, "'.");
      operand.kind = SqlOperand::Kind::kUnsigned;
      operand.unsigned_integer = value;
    } else {
      // A decimal or an exponent, parsed independently of the global locale.
      std::istringstream stream(text);
      stream.imbue(std::locale::classic());
      double number = 0;
      stream >> number;
      EXT_ENFORCE_INVALID(!stream.fail() && stream.eof() && std::isfinite(number),
                          "frame.onnx:FrameSQL: invalid number '", text, "' in query '", query_,
                          "'.");
      operand.kind = SqlOperand::Kind::kFloat;
      operand.number = number;
    }
    ++i_;
    return operand;
  }

  SqlOperand Operand() {
    const SqlToken *token = At();
    if (token == nullptr)
      Fail();
    if (IsSqlSymbol(token, "-")) {
      ++i_;
      return Number(true);
    }
    if (token->kind == SqlToken::Kind::kNumber)
      return Number(false);
    SqlOperand operand;
    if (token->kind == SqlToken::Kind::kString) {
      operand.kind = SqlOperand::Kind::kString;
      operand.text = token->text;
    } else if (IsSqlKeyword(*token, "TRUE") || IsSqlKeyword(*token, "FALSE")) {
      operand.kind = SqlOperand::Kind::kInteger;
      operand.integer = IsSqlKeyword(*token, "TRUE") ? 1 : 0;
    } else if (IsSqlIdentifier(*token)) {
      operand.text = token->text;
    } else {
      Fail();
    }
    ++i_;
    return operand;
  }

  static int Add(std::vector<SqlCondition> &nodes, SqlCondition node) {
    nodes.push_back(std::move(node));
    return static_cast<int>(nodes.size()) - 1;
  }

  int Condition(std::vector<SqlCondition> &nodes, int depth) {
    int left = Conjunction(nodes, depth);
    while (Accept("OR")) {
      SqlCondition node;
      node.kind = SqlCondition::Kind::kOr;
      node.first = left;
      node.second = Conjunction(nodes, depth);
      left = Add(nodes, std::move(node));
    }
    return left;
  }

  int Conjunction(std::vector<SqlCondition> &nodes, int depth) {
    int left = Negation(nodes, depth);
    while (Accept("AND")) {
      SqlCondition node;
      node.kind = SqlCondition::Kind::kAnd;
      node.first = left;
      node.second = Negation(nodes, depth);
      left = Add(nodes, std::move(node));
    }
    return left;
  }

  int Negation(std::vector<SqlCondition> &nodes, int depth) {
    EXT_ENFORCE_INVALID(depth < kSqlMaxDepth, "frame.onnx:FrameSQL: the condition nests more than ",
                        kSqlMaxDepth, " parentheses or NOT in query '", query_, "'.");
    if (Accept("NOT")) {
      SqlCondition node;
      node.kind = SqlCondition::Kind::kNot;
      node.first = Negation(nodes, depth + 1);
      return Add(nodes, std::move(node));
    }
    if (IsSqlSymbol(At(), "(")) {
      ++i_;
      const int inner = Condition(nodes, depth + 1);
      if (!IsSqlSymbol(At(), ")"))
        Fail();
      ++i_;
      return inner;
    }
    return Predicate(nodes);
  }

  int Predicate(std::vector<SqlCondition> &nodes) {
    SqlCondition node;
    node.left = Operand();
    if (Accept("IS")) {
      node.kind = Accept("NOT") ? SqlCondition::Kind::kIsNotNull : SqlCondition::Kind::kIsNull;
      Expect("NULL");
      return Add(nodes, std::move(node));
    }
    static const std::pair<const char *, SqlCompare> operators[] = {
        {"=", SqlCompare::kEqual},         {"<>", SqlCompare::kNotEqual},
        {"!=", SqlCompare::kNotEqual},     {"<", SqlCompare::kLess},
        {"<=", SqlCompare::kLessEqual},    {">", SqlCompare::kGreater},
        {">=", SqlCompare::kGreaterEqual},
    };
    for (const auto &[symbol, op] : operators) {
      if (IsSqlSymbol(At(), symbol)) {
        ++i_;
        node.kind = SqlCondition::Kind::kCompare;
        node.op = op;
        node.right = Operand();
        return Add(nodes, std::move(node));
      }
    }
    Fail();
  }

  const std::string &query_;
  std::vector<SqlToken> tokens_;
  size_t i_ = 0;
};

} // namespace detail

/**
 * Parses the query of FrameSQL and resolves its table among ``table_names``. The supported
 * subset is ``SELECT * | <column>, ... FROM <table> [WHERE <condition>] [ORDER BY <column>
 * [ASC|DESC], ...] [LIMIT <n>] [OFFSET <n>]`` with an optional final ``;``. A condition combines
 * comparisons (``=``, ``<>``, ``!=``, ``<``, ``<=``, ``>``, ``>=``) between columns and literals
 * (numbers, single-quoted strings, ``TRUE``, ``FALSE``) and ``<column> IS [NOT] NULL`` with
 * ``AND``, ``OR``, ``NOT`` and parentheses. Keywords are case-insensitive, identifiers are words
 * or double-quoted strings (``""`` escapes a quote). Any other syntax throws
 * std::invalid_argument.
 */
inline SqlSelect ParseSqlSelect(const std::string &query,
                                const std::vector<std::string> &table_names) {
  std::string table;
  SqlSelect select = detail::SqlParser(query).Parse(table);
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

/**
 * Checks the columns used by the WHERE and ORDER BY clauses of a FrameSQL query: they exist,
 * sort keys hold numbers or strings, and comparisons compare numbers with numbers and strings
 * with strings. Blocks without a type are not checked.
 */
template <typename Blocks, typename Order>
void CheckSqlRowClauses(const SqlSelect &select, const Blocks &blocks, const Order &order) {
  std::unordered_map<std::string, SqlValueKind> kinds;
  for (const auto &ref : LogicalColumns(blocks, order))
    kinds.emplace(std::string(blocks[ref.block].column_names()[ref.column]),
                  SqlBlockKind(blocks[ref.block]));
  const auto column_kind = [&](const std::string &column, const char *clause) {
    const auto found = kinds.find(column);
    EXT_ENFORCE_INVALID(found != kinds.end(), "frame.onnx:FrameSQL: unknown column '", column,
                        "' in ", clause, ".");
    EXT_ENFORCE_INVALID(found->second != SqlValueKind::kUnsupported,
                        "frame.onnx:FrameSQL: column '", column, "' in ", clause,
                        " holds neither numbers nor strings.");
    return found->second;
  };
  const auto operand_kind = [&](const SqlOperand &operand) {
    switch (operand.kind) {
    case SqlOperand::Kind::kColumn:
      return column_kind(operand.text, "WHERE");
    case SqlOperand::Kind::kString:
      return SqlValueKind::kString;
    default:
      return SqlValueKind::kNumber;
    }
  };
  for (const auto &condition : select.conditions) {
    if (condition.kind == SqlCondition::Kind::kIsNull ||
        condition.kind == SqlCondition::Kind::kIsNotNull) {
      operand_kind(condition.left);
    } else if (condition.kind == SqlCondition::Kind::kCompare) {
      const SqlValueKind left = operand_kind(condition.left);
      const SqlValueKind right = operand_kind(condition.right);
      EXT_ENFORCE_INVALID(left == SqlValueKind::kUnknown || right == SqlValueKind::kUnknown ||
                              left == right,
                          "frame.onnx:FrameSQL: WHERE compares a number with a string.");
    }
  }
  for (const auto &key : select.order_by)
    column_kind(key.column, "ORDER BY");
}

/**
 * Returns the logical positions of the columns selected by a FrameSQL query and checks the
 * columns of its row clauses, see CheckSqlRowClauses().
 */
template <typename Blocks, typename Order>
std::vector<int64_t> SqlColumnPositions(const SqlSelect &select, const Blocks &blocks,
                                        const Order &order) {
  CheckSqlRowClauses(select, blocks, order);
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

/**
 * Returns the number of rows kept by ``LIMIT`` and ``OFFSET`` out of ``rows`` rows.
 */
inline int64_t SqlLimitRows(const SqlSelect &select, int64_t rows) {
  const int64_t remaining = rows > select.offset ? rows - select.offset : 0;
  return select.limit >= 0 ? std::min(select.limit, remaining) : remaining;
}

} // namespace ONNX_LIGHT_NAMESPACE::core::schema::frame
