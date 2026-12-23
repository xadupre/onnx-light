#include "onnx_verify.h"
#include "onnx_helper.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <limits>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE {

namespace {

/** Returns @p s converted to a plain std::string, treating an unset optional as empty. */
inline std::string ToStdString(const utils::OptionalString &s) { return std::string(s.sv()); }
/** Returns @p s converted to a plain std::string. */
inline std::string ToStdString(const utils::String &s) { return std::string(s.sv()); }

/**
 * Raises ``std::invalid_argument`` with the shared onnx-light prefix.
 *
 * Structured-type and encoded-value checks use this out-of-line helper and
 * build their messages with plain string concatenation rather than the
 * stringstream-based EXT_ENFORCE_INVALID: dozens of validation branches would
 * otherwise inline one stringstream per call site and dominate the compiled
 * size of ``lib_onnx_proto``, which PR02 keeps within an explicit budget.
 */
[[noreturn]] void Invalid(const std::string &message) {
  throw std::invalid_argument("[onnx-light] " + message);
}

/** Returns "<kind> '<name>' " used as a message prefix. */
std::string Named(const char *kind, const utils::OptionalString &name) {
  return std::string(kind) + " '" + std::string(name.sv()) + "' ";
}

/** Raises when @p condition is false, prefixing the message with the value name. */
void Require(bool condition, const char *kind, const utils::OptionalString &name,
             const char *message) {
  if (!condition) {
    Invalid(Named(kind, name) + message);
  }
}

/** Multiplies with overflow detection. Returns false when the product does not fit. */
bool CheckedMultiply(uint64_t left, uint64_t right, uint64_t &out) {
  if (left != 0 && right > std::numeric_limits<uint64_t>::max() / left) {
    return false;
  }
  out = left * right;
  return true;
}

/** Adds with overflow detection. Returns false when the sum does not fit. */
bool CheckedAdd(uint64_t left, uint64_t right, uint64_t &out) {
  if (left > std::numeric_limits<uint64_t>::max() - right) {
    return false;
  }
  out = left + right;
  return true;
}

/** Returns ceil(bits / 8) without ever forming bits + 7, which overflows near UINT64_MAX. */
uint64_t CeilBytes(uint64_t bits) { return bits / 8 + (bits % 8 == 0 ? 0 : 1); }

/** Returns true when @p key_type is one of the scalar types ONNX allows as a map key. */
bool IsAllowedMapKeyType(int32_t key_type) {
  switch (static_cast<TensorProto::DataType>(key_type)) {
  case TensorProto::INT8:
  case TensorProto::INT16:
  case TensorProto::INT32:
  case TensorProto::INT64:
  case TensorProto::UINT8:
  case TensorProto::UINT16:
  case TensorProto::UINT32:
  case TensorProto::UINT64:
  case TensorProto::STRING:
    return true;
  default:
    return false;
  }
}

/** Stores a failure cause when the caller asked for one. Always returns false. */
bool Fail(std::string *reason, const char *message) {
  if (reason != nullptr) {
    *reason = message;
  }
  return false;
}

/** Returns true when @p data_type is a floating-point type usable for affine scales. */
bool IsFloatingType(TensorProto::DataType data_type) {
  return data_type == TensorProto::FLOAT || data_type == TensorProto::FLOAT16 ||
         data_type == TensorProto::DOUBLE || data_type == TensorProto::BFLOAT16;
}

/**
 * Returns the number of elements described by a tensor type, requiring a
 * present shape with concrete non-negative dimensions.
 */
bool ConcreteElementCount(const TypeProto::Tensor &tensor, uint64_t &count, std::string *reason) {
  if (!tensor.has_shape()) {
    return Fail(reason, "a tensor leaf needs concrete dimensions");
  }
  count = 1;
  for (const auto &dim : tensor.ref_shape().ref_dim()) {
    if (!dim.has_dim_value() || dim.ref_dim_value() < 0) {
      return Fail(reason, "a tensor leaf needs concrete dimensions");
    }
    if (!CheckedMultiply(count, static_cast<uint64_t>(dim.ref_dim_value()), count)) {
      return Fail(reason, "the element count of a tensor leaf overflows uint64");
    }
  }
  return true;
}

/** Returns the total width in bits of one bit-packing group. */
bool GroupBits(const StructTypeProto::BitPacking &packing, uint64_t &bits, std::string *reason) {
  bits = 0;
  for (const auto &component : packing.ref_component()) {
    if (!CheckedAdd(bits, static_cast<uint64_t>(component.ref_bit_width()), bits)) {
      return Fail(reason, "the width of a bit-packing group overflows uint64");
    }
  }
  return true;
}

/** Role a StructTypeProto plays where it appears, which selects the applicable rules. */
enum class StructRole {
  /** Entry of ModelProto.struct_types. */
  kDeclaration,
  /** Nested inside a TypeProto, where an unset kind is an unconstrained category. */
  kNested,
  /** Layout of an EncodedValueProto, where an unset kind is invalid. */
  kEncodedLayout,
};

/** Memoized outcome of measuring or validating one catalogue identity. */
struct TypeMemo {
  uint64_t type_id = 0;
  /** 0: not measured yet, 1: fixed size known, 2: no fixed inline layout. */
  uint8_t size_state = 0;
  uint64_t bits = 0;
  /** True once the declaration passed structural validation in this walk. */
  bool validated = false;
};

/**
 * Recursion context shared by the size and validation walkers.
 *
 * A catalogue is a directed acyclic graph, so a naive walk revisits shared
 * subtypes once per incoming edge and costs exponential time on a diamond
 * chain. Results are therefore memoized per identity (tri-state, so a
 * "not fixed size" answer is cached too), and the expansion depth is capped so
 * a long reference chain cannot exhaust the stack.
 */
struct Walk {
  const StructTypeCatalogue *catalogue = nullptr;
  /** Rejects string tensor leaves and constants in persistent values. */
  bool persistent = false;
  /** Identities currently being expanded, used to reject reference cycles. */
  std::vector<uint64_t> active;
  /** Per-identity memo; catalogues are small, so a linear scan beats a hash map. */
  std::vector<TypeMemo> memo;
  /** When false, an unresolvable reference suspends the walk instead of failing. */
  bool require_resolution = true;
  /** Current number of nested type_ref expansions. */
  uint32_t depth = 0;

  /** Returns true when @p identity is already being expanded. */
  bool expanding(uint64_t identity) const {
    return std::find(active.begin(), active.end(), identity) != active.end();
  }

  /** Returns the memo entry for @p identity, creating it on first use. */
  TypeMemo &entry(uint64_t identity) {
    for (auto &item : memo) {
      if (item.type_id == identity) {
        return item;
      }
    }
    memo.push_back(TypeMemo{identity, 0, 0, false});
    return memo.back();
  }
};

/** Scoped depth counter rejecting reference chains deeper than kMaxStructTypeDepth. */
class DepthGuard {
public:
  explicit DepthGuard(Walk &walk) : walk_(walk) { ++walk_.depth; }
  ~DepthGuard() { --walk_.depth; }
  DepthGuard(const DepthGuard &) = delete;
  DepthGuard &operator=(const DepthGuard &) = delete;

  /** Returns true when the current depth is still within the limit. */
  bool valid() const { return walk_.depth <= kMaxStructTypeDepth; }

private:
  Walk &walk_;
};

bool BitSizeOfStruct(Walk &walk, const StructTypeProto &type, uint64_t &bits, std::string *reason);

/** Computes the fixed size in bits of a TypeProto leaf. */
bool BitSizeOfType(Walk &walk, const TypeProto &type, uint64_t &bits, std::string *reason) {
  DepthGuard guard(walk);
  if (!guard.valid()) {
    return Fail(reason, "the type is nested too deeply");
  }
  switch (type.value_case()) {
  case TypeProto::kTensorType: {
    const TypeProto::Tensor &tensor = type.ref_tensor_type();
    if (!tensor.has_elem_type()) {
      return Fail(reason, "a tensor leaf needs an element type");
    }
    const uint32_t width = FixedBitWidth(tensor.elem_type());
    if (width == 0) {
      return Fail(reason, "a tensor leaf needs an element type with a fixed inline width");
    }
    uint64_t count = 0;
    if (!ConcreteElementCount(tensor, count, reason)) {
      return false;
    }
    if (!CheckedMultiply(count, static_cast<uint64_t>(width), bits)) {
      return Fail(reason, "the size of a tensor leaf overflows uint64");
    }
    return true;
  }
  case TypeProto::kStructType:
    return BitSizeOfStruct(walk, type.ref_struct_type(), bits, reason);
  case TypeProto::kSequenceType:
    return Fail(reason, "a sequence field has no fixed inline size");
  case TypeProto::kMapType:
    return Fail(reason, "a map field has no fixed inline size");
  case TypeProto::kOptionalType:
    return Fail(reason, "an optional field has no fixed inline size");
  case TypeProto::kSparseTensorType:
    return Fail(reason, "a sparse tensor field has no fixed inline size");
  case TypeProto::kOpaqueType:
    return Fail(reason, "an opaque field has no fixed inline size");
  case TypeProto::kViewType:
    return Fail(reason, "a view field has no fixed inline size");
  case TypeProto::kChartType:
    return Fail(reason, "a chart field has no fixed inline size");
  default:
    return Fail(reason, "an unset type has no fixed inline size");
  }
}

/** Computes the fixed size in bits of a StructTypeProto. */
bool BitSizeOfStruct(Walk &walk, const StructTypeProto &type, uint64_t &bits, std::string *reason) {
  switch (type.kind_case()) {
  case StructTypeProto::kTypeRef: {
    const uint64_t identity = type.ref_type_ref();
    const StructTypeProto *declaration = walk.catalogue->Find(identity);
    if (declaration == nullptr) {
      return Fail(reason, "a type_ref points at an identity the model does not declare");
    }
    if (walk.expanding(identity)) {
      return Fail(reason, "a type_ref takes part in a reference cycle");
    }
    TypeMemo &memo = walk.entry(identity);
    if (memo.size_state == 1) {
      bits = memo.bits;
      return true;
    }
    if (memo.size_state == 2) {
      return Fail(reason, "a referenced type has no fixed inline layout");
    }
    DepthGuard guard(walk);
    if (!guard.valid()) {
      return Fail(reason, "the type_ref chain is nested too deeply");
    }
    walk.active.push_back(identity);
    const bool ok = BitSizeOfStruct(walk, *declaration, bits, reason);
    walk.active.pop_back();
    TypeMemo &stored = walk.entry(identity);
    stored.size_state = ok ? uint8_t(1) : uint8_t(2);
    stored.bits = ok ? bits : 0;
    return ok;
  }
  case StructTypeProto::kArray: {
    const StructTypeProto::Array &array = type.ref_array();
    if (!array.has_element_type()) {
      return Fail(reason, "an array needs an element type");
    }
    uint64_t element_bits = 0;
    if (!BitSizeOfType(walk, array.ref_element_type(), element_bits, reason)) {
      return false;
    }
    if (!CheckedMultiply(element_bits, array.ref_dimension(), bits)) {
      return Fail(reason, "the size of an array overflows uint64");
    }
    return true;
  }
  case StructTypeProto::kBitPacking: {
    const StructTypeProto::BitPacking &packing = type.ref_bit_packing();
    uint64_t group = 0;
    if (!GroupBits(packing, group, reason)) {
      return false;
    }
    if (!CheckedMultiply(group, packing.ref_dimension(), bits)) {
      return Fail(reason, "the size of a bit packing overflows uint64");
    }
    return true;
  }
  case StructTypeProto::kStructure: {
    bits = 0;
    for (const auto &field : type.ref_structure().ref_field()) {
      if (field.content_case() == StructTypeProto::Structure::Field::kConstant) {
        continue;
      }
      if (field.content_case() != StructTypeProto::Structure::Field::kType) {
        return Fail(reason, "a structure field has no content");
      }
      uint64_t field_bits = 0;
      if (!BitSizeOfType(walk, field.ref_type(), field_bits, reason)) {
        return false;
      }
      if (!CheckedAdd(bits, field_bits, bits)) {
        return Fail(reason, "the size of a structure overflows uint64");
      }
    }
    return true;
  }
  default:
    return Fail(reason, "a StructTypeProto with no kind has no fixed inline layout");
  }
}

void ValidateStructType(Walk &walk, const StructTypeProto &type, StructRole role);

/**
 * Validates a TypeProto and, recursively, every type nested in it.
 *
 * Tensor element types are deliberately not required here: VerifyValueInfo()
 * owns that rule for graph inputs and outputs, and struct declarations add it
 * separately. What this walker owns is the map key contract and reaching every
 * nested ``struct_type``, including the ones hidden inside sequence, map and
 * optional element types, so no reference escapes catalogue resolution.
 */
void ValidateViewType(Walk &walk, const ViewTypeProto &type);

void ValidateTypeProto(Walk &walk, const TypeProto &type) {
  DepthGuard guard(walk);
  if (!guard.valid()) {
    Invalid("A TypeProto is nested too deeply.");
  }
  switch (type.value_case()) {
  case TypeProto::kTensorType:
    if (walk.persistent && type.ref_tensor_type().elem_type() == TensorProto::STRING) {
      Invalid("String tensors cannot be persistent, including fields of structured values.");
    }
    if (!type.ref_tensor_type().has_elem_type() ||
        type.ref_tensor_type().elem_type() == TensorProto::UNDEFINED) {
      Invalid("A tensor type is missing a defined 'elem_type'.");
    }
    break;
  case TypeProto::kSparseTensorType:
    if (walk.persistent) {
      Invalid("Sparse tensor types cannot be persistent.");
    }
    if (!type.ref_sparse_tensor_type().has_elem_type() ||
        type.ref_sparse_tensor_type().elem_type() == TensorProto::UNDEFINED) {
      Invalid("A sparse tensor type is missing a defined 'elem_type'.");
    }
    break;
  case TypeProto::kOpaqueType:
    if (walk.persistent) {
      Invalid("Opaque types cannot be persistent.");
    }
    break;
  case TypeProto::kSequenceType:
    if (!type.ref_sequence_type().has_elem_type()) {
      Invalid("A sequence type is missing its 'elem_type'.");
    }
    ValidateTypeProto(walk, type.ref_sequence_type().ref_elem_type());
    break;
  case TypeProto::kOptionalType:
    if (walk.persistent) {
      Invalid("Optional types cannot be persistent.");
    }
    if (!type.ref_optional_type().has_elem_type()) {
      Invalid("An optional type is missing its 'elem_type'.");
    }
    ValidateTypeProto(walk, type.ref_optional_type().ref_elem_type());
    break;
  case TypeProto::kMapType:
    if (walk.persistent) {
      Invalid("Map types cannot be persistent.");
    }
    if (!IsAllowedMapKeyType(type.ref_map_type().ref_key_type())) {
      Invalid("A map type must use an integral or STRING 'key_type', got " +
              std::to_string(type.ref_map_type().ref_key_type()) + ".");
    }
    if (!type.ref_map_type().has_value_type()) {
      Invalid("A map type is missing its 'value_type'.");
    }
    ValidateTypeProto(walk, type.ref_map_type().ref_value_type());
    break;
  case TypeProto::kStructType:
    ValidateStructType(walk, type.ref_struct_type(), StructRole::kNested);
    break;
  case TypeProto::kViewType:
    if (walk.persistent) {
      Invalid("View types cannot be persistent.");
    }
    ValidateViewType(walk, type.ref_view_type());
    break;
  case TypeProto::kChartType:
    if (walk.persistent) {
      Invalid("Chart types cannot be persistent.");
    }
    if (type.ref_chart_type().has_view()) {
      ValidateViewType(walk, type.ref_chart_type().ref_view());
    }
    break;
  default:
    Invalid("A TypeProto has no value set.");
  }
}

/**
 * Validates the schema of a view type: blocks with unique named columns, a tensor or structure
 * element type, no data, and an optional permutation of the columns.
 */
void ValidateViewType(Walk &walk, const ViewTypeProto &type) {
  if (type.has_num_rows() && type.num_rows().has_dim_value() && type.num_rows().dim_value() < 0) {
    Invalid("A view type has a negative 'num_rows'.");
  }
  std::unordered_set<std::string> names;
  for (const auto &block : type.blocks()) {
    if (block.column_names().empty()) {
      Invalid("A view type has a block without any column.");
    }
    for (const auto &column : block.column_names()) {
      if (column.empty() || !names.insert(ToStdString(column)).second) {
        Invalid("A view type has an empty or duplicated column name.");
      }
    }
    if (!block.has_type() || !(block.type().has_tensor_type() || block.type().has_struct_type())) {
      Invalid("A view type has a block whose type is neither a tensor nor a structure.");
    }
    if (block.has_data() || block.has_validity() || block.has_dictionary()) {
      Invalid("A view type has a block with data, a validity mask or a dictionary.");
    }
    ValidateTypeProto(walk, block.type());
  }
  if (!type.column_order().empty()) {
    std::unordered_set<std::string> seen;
    bool valid = type.column_order().size() == names.size();
    for (const auto &column : type.column_order()) {
      std::string name = ToStdString(column);
      valid = valid && names.count(name) != 0 && seen.insert(std::move(name)).second;
    }
    if (!valid) {
      Invalid("A view type has a 'column_order' which is not a permutation of its columns.");
    }
  }
}

/**
 * Validates a shared format constant: concrete dimensions and a payload holding
 * exactly the declared number of elements.
 *
 * ``VerifyTensor`` only checks that the payload is large enough; a format
 * constant is baked into the type identity, so a short or padded payload has to
 * be rejected outright. Element counts and packed byte counts use checked
 * arithmetic.
 */
void ValidateConstant(const StructTypeProto::Structure::Field &field) {
  const TensorProto &constant = field.ref_constant();
  const char *kind = "Structure field";
  const utils::OptionalString &name = field.name();
  VerifyTensor(constant);
  Require(!constant.has_data_location() || constant.data_location() != TensorProto::EXTERNAL, kind,
          name, "constant must store its data inline.");
  uint64_t elements = 1;
  for (const auto dim : constant.ref_dims()) {
    Require(dim >= 0, kind, name, "constant needs concrete dimensions.");
    Require(CheckedMultiply(elements, static_cast<uint64_t>(dim), elements), kind, name,
            "constant element count overflows uint64.");
  }

  const TensorProto::DataType data_type = constant.data_type();
  uint64_t stored = 0;
  uint64_t expected = elements;
  if (constant.has_raw_data()) {
    const uint32_t width = FixedBitWidth(data_type);
    Require(width != 0, kind, name, "constant cannot store this element type in 'raw_data'.");
    uint64_t bits = 0;
    Require(CheckedMultiply(elements, static_cast<uint64_t>(width), bits), kind, name,
            "constant payload size overflows uint64.");
    stored = constant.ref_raw_data().size();
    expected = CeilBytes(bits);
  } else {
    switch (data_type) {
    case TensorProto::FLOAT:
      stored = constant.ref_float_data().size();
      break;
    case TensorProto::COMPLEX64:
      stored = constant.ref_float_data().size();
      Require(CheckedMultiply(elements, 2, expected), kind, name,
              "constant element count overflows uint64.");
      break;
    case TensorProto::DOUBLE:
      stored = constant.ref_double_data().size();
      break;
    case TensorProto::COMPLEX128:
      stored = constant.ref_double_data().size();
      Require(CheckedMultiply(elements, 2, expected), kind, name,
              "constant element count overflows uint64.");
      break;
    case TensorProto::INT64:
    case TensorProto::TIMESTAMP:
    case TensorProto::DURATION:
      stored = constant.ref_int64_data().size();
      break;
    case TensorProto::UINT32:
    case TensorProto::UINT64:
      stored = constant.ref_uint64_data().size();
      break;
    case TensorProto::STRING:
      stored = constant.ref_string_data().size();
      break;
    case TensorProto::UINT4:
    case TensorProto::INT4:
    case TensorProto::FLOAT4E2M1:
      // int32_data packs eight 4-bit elements per entry.
      stored = constant.ref_int32_data().size();
      expected = elements / 8 + (elements % 8 == 0 ? 0 : 1);
      break;
    case TensorProto::UINT2:
    case TensorProto::INT2:
      // int32_data packs sixteen 2-bit elements per entry.
      stored = constant.ref_int32_data().size();
      expected = elements / 16 + (elements % 16 == 0 ? 0 : 1);
      break;
    case TensorProto::UNDEFINED:
      Invalid(Named(kind, name) + "constant has data_type UNDEFINED.");
      break;
    default:
      stored = constant.ref_int32_data().size();
      break;
    }
  }
  if (stored != expected) {
    Invalid(Named(kind, name) + "constant declares " + std::to_string(elements) +
            " elements but stores " + std::to_string(stored) + " payload entries instead of " +
            std::to_string(expected) + ".");
  }
}

/** Validates one structure declaration. */
void ValidateStructure(Walk &walk, const StructTypeProto::Structure &structure) {
  if (structure.ref_field().empty()) {
    Invalid("A StructTypeProto structure must declare at least one field.");
  }
  const auto &fields = structure.ref_field();
  for (size_t i = 0; i < fields.size(); ++i) {
    const auto &field = fields[i];
    if (field.name().empty()) {
      Invalid("A structure field is missing a non-empty 'name'.");
    }
    for (size_t j = 0; j < i; ++j) {
      if (fields[j].ref_name() == field.ref_name()) {
        Invalid(Named("Structure field", field.name()) + "is declared more than once.");
      }
    }
    if (field.has_type() && field.has_constant()) {
      Invalid(Named("Structure field", field.name()) + "sets both 'type' and 'constant'.");
    }
    switch (field.content_case()) {
    case StructTypeProto::Structure::Field::kType:
      if (field.ref_type().value_case() == TypeProto::kTensorType &&
          (!field.ref_type().ref_tensor_type().has_elem_type() ||
           field.ref_type().ref_tensor_type().elem_type() == TensorProto::UNDEFINED)) {
        Invalid(Named("Structure field", field.name()) + "needs a defined tensor 'elem_type'.");
      }
      ValidateTypeProto(walk, field.ref_type());
      break;
    case StructTypeProto::Structure::Field::kConstant:
      if (walk.persistent && field.constant().data_type() == TensorProto::STRING) {
        Invalid("String tensors cannot be persistent, including structured constant fields.");
      }
      ValidateConstant(field);
      break;
    default:
      Invalid(Named("Structure field", field.name()) + "must select either 'type' or 'constant'.");
    }
  }
}

/** Validates one bit-packing declaration. */
void ValidateBitPacking(const StructTypeProto::BitPacking &packing) {
  if (packing.ref_component().empty()) {
    Invalid("A StructTypeProto bit packing must declare at least one component.");
  }
  if (packing.ref_dimension() == 0) {
    Invalid("A StructTypeProto bit packing needs a strictly positive dimension.");
  }
  const auto &components = packing.ref_component();
  for (size_t i = 0; i < components.size(); ++i) {
    const auto &component = components[i];
    if (component.name().empty()) {
      Invalid("A bit-packing component is missing a non-empty 'name'.");
    }
    for (size_t j = 0; j < i; ++j) {
      if (components[j].ref_name() == component.ref_name()) {
        Invalid(Named("Bit-packing component", component.name()) + "is declared more than once.");
      }
    }
    if (component.ref_bit_width() == 0 || component.ref_bit_width() > 64) {
      Invalid(Named("Bit-packing component", component.name()) +
              "needs a 'bit_width' between 1 and 64.");
    }
  }
}

/** Validates a StructTypeProto for the role it plays where it appears. */
void ValidateStructType(Walk &walk, const StructTypeProto &type, StructRole role) {
  const bool is_declaration = role == StructRole::kDeclaration;
  if (type.kind_case() == StructTypeProto::kTypeRef) {
    const uint64_t identity = type.ref_type_ref();
    if (is_declaration) {
      Invalid("A catalogue entry must declare a kind, not a bare type_ref.");
    }
    if (identity == 0) {
      Invalid("A StructTypeProto type_ref must be a nonzero identity.");
    }
    if (type.has_type_id() || type.has_decoder() || type.has_encoder() || type.has_name() ||
        type.has_doc_string() || !type.ref_metadata_props().empty()) {
      Invalid("A StructTypeProto type_ref carries only the referenced ID; declaration fields, "
              "metadata and codecs must be absent.");
    }
    const StructTypeProto *declaration = walk.catalogue->Find(identity);
    if (declaration == nullptr) {
      if (walk.require_resolution) {
        Invalid("A StructTypeProto references type_id " + std::to_string(identity) +
                " which the model does not declare.");
      }
      return;
    }
    if (walk.expanding(identity)) {
      Invalid("StructTypeProto type_id " + std::to_string(identity) +
              " takes part in a reference cycle.");
    }
    if (walk.entry(identity).validated) {
      return;
    }
    DepthGuard guard(walk);
    if (!guard.valid()) {
      Invalid("StructTypeProto type_ref chain starting at type_id " + std::to_string(identity) +
              " exceeds the maximum nesting depth of " + std::to_string(kMaxStructTypeDepth) + ".");
    }
    walk.active.push_back(identity);
    ValidateStructType(walk, *declaration, StructRole::kDeclaration);
    walk.active.pop_back();
    walk.entry(identity).validated = true;
    return;
  }

  if (is_declaration) {
    if (!type.has_type_id() || type.ref_type_id() == 0) {
      Invalid("A catalogue entry needs a nonzero 'type_id'.");
    }
  } else if (type.has_type_id()) {
    Invalid("An inline StructTypeProto declaration must not carry a 'type_id'; only catalogue "
            "entries own an identity.");
  }

  switch (type.kind_case()) {
  case StructTypeProto::kArray:
    if (!type.ref_array().has_element_type()) {
      Invalid("A StructTypeProto array is missing its 'element_type'.");
    }
    if (type.ref_array().ref_dimension() == 0) {
      Invalid("A StructTypeProto array needs a strictly positive dimension.");
    }
    ValidateTypeProto(walk, type.ref_array().ref_element_type());
    break;
  case StructTypeProto::kStructure:
    ValidateStructure(walk, type.ref_structure());
    break;
  case StructTypeProto::kBitPacking:
    ValidateBitPacking(type.ref_bit_packing());
    break;
  default:
    if (role != StructRole::kNested) {
      Invalid("A StructTypeProto with no kind is an unconstrained category, permitted only "
              "inside a TypeProto, never as a declaration or a payload layout.");
    }
    if (type.has_decoder() || type.has_encoder()) {
      Invalid("An unconstrained StructTypeProto must not carry a decoder or encoder.");
    }
    break;
  }
}

/** Returns the value of an external_data entry, or null when the key is absent. */
const utils::OptionalString *FindExternalEntry(const EncodedValueProto &value, const char *key) {
  for (const auto &entry : value.ref_external_data()) {
    if (entry.ref_key() == key) {
      return &entry.ref_value();
    }
  }
  return nullptr;
}

/** Rejects empty and repeated external_data keys, which make the metadata ambiguous. */
void ValidateExternalKeys(const EncodedValueProto &value) {
  const utils::RepeatedProtoField<StringStringEntryProto> &entries = value.ref_external_data();
  for (size_t i = 0; i < entries.size(); ++i) {
    Require(entries[i].has_key() && !entries[i].key().empty(), "EncodedValueProto", value.name(),
            "has an external_data entry without a key.");
    for (size_t j = 0; j < i; ++j) {
      if (entries[j].ref_key() == entries[i].ref_key()) {
        Invalid(Named("EncodedValueProto", value.name()) + "repeats the external_data key '" +
                std::string(entries[i].key().sv()) + "'.");
      }
    }
  }
}

/** Parses a non-negative integer stored as a string in external_data. */
bool ParseExternalInteger(const utils::OptionalString *text, uint64_t &out) {
  if (text == nullptr) {
    return false;
  }
  const char *begin = text->data();
  const char *end = begin + text->size();
  if (begin == end) {
    return false;
  }
  const auto parsed = std::from_chars(begin, end, out);
  return parsed.ec == std::errc() && parsed.ptr == end;
}

/** Validates the payload location of an encoded value and returns its byte extent. */
uint64_t ValidatePayloadLocation(const EncodedValueProto &value, bool &external) {
  const char *kind = "EncodedValueProto";
  const bool has_raw = value.has_raw_data();
  const bool has_external = !value.ref_external_data().empty();
  Require(!(has_raw && has_external), kind, value.name(),
          "sets both 'raw_data' and 'external_data', which are mutually exclusive.");
  external = value.has_data_location() && value.data_location() == TensorProto::EXTERNAL;
  if (!external) {
    Require(!has_external, kind, value.name(),
            "carries 'external_data' without data_location EXTERNAL.");
    Require(value.ref_raw_data().empty() || value.ref_raw_data().data() != nullptr, kind,
            value.name(), "has a non-empty null payload.");
    return value.ref_raw_data().size();
  }
  Require(!has_raw, kind, value.name(), "is stored externally but also carries an inline payload.");
  ValidateExternalKeys(value);
  const utils::OptionalString *location = FindExternalEntry(value, "location");
  Require(location != nullptr && !location->empty(), kind, value.name(),
          "is stored externally but is missing a non-empty 'location' entry.");
  Require(IsSafeExternalDataLocation(location->sv()), kind, value.name(),
          "external 'location' must be a relative path that cannot escape the model directory.");
  uint64_t bytes = 0;
  Require(ParseExternalInteger(FindExternalEntry(value, "length"), bytes), kind, value.name(),
          "is stored externally but is missing a numeric explicit 'length' entry.");
  const utils::OptionalString *offset = FindExternalEntry(value, "offset");
  if (offset != nullptr) {
    uint64_t parsed_offset = 0;
    Require(ParseExternalInteger(offset, parsed_offset), kind, value.name(),
            "has a non-numeric external 'offset' entry.");
    uint64_t end = 0;
    Require(CheckedAdd(parsed_offset, bytes, end), kind, value.name(),
            "external 'offset' plus 'length' overflows uint64.");
    Require(end <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()), kind, value.name(),
            "external 'offset' plus 'length' exceeds the addressable file range.");
  }
  return bytes;
}

/** Returns the dimensions of a tensor type, requiring concrete non-negative values. */
std::vector<uint64_t> ConcreteDims(const TypeProto::Tensor &tensor, const char *kind,
                                   const utils::OptionalString &name, const char *what) {
  std::vector<uint64_t> dims;
  Require(tensor.has_shape(), kind, name, what);
  for (const auto &dim : tensor.ref_shape().ref_dim()) {
    Require(dim.has_dim_value() && dim.ref_dim_value() >= 0, kind, name, what);
    dims.push_back(static_cast<uint64_t>(dim.ref_dim_value()));
  }
  return dims;
}

/** Returns the dimensions of a parameter tensor, requiring non-negative values. */
std::vector<uint64_t> ParameterDims(const TensorProto &tensor, const char *kind,
                                    const utils::OptionalString &name, const char *what) {
  std::vector<uint64_t> dims;
  for (const auto dim : tensor.ref_dims()) {
    Require(dim >= 0, kind, name, what);
    dims.push_back(static_cast<uint64_t>(dim));
  }
  return dims;
}

/** Renders a dimension list for an error message. */
std::string DescribeDims(const std::vector<uint64_t> &dims) {
  std::string text = "[";
  for (size_t i = 0; i < dims.size(); ++i) {
    if (i != 0) {
      text += ", ";
    }
    text += std::to_string(dims[i]);
  }
  return text + "]";
}

/**
 * Checks the affine parameter geometry against the QuantizeLinear /
 * DequantizeLinear contract: a scalar per-tensor scale, a one-dimensional
 * per-axis scale whose length matches the quantized axis, or a blocked scale
 * with the logical rank whose axis length is ceil(dim / block_size).
 */
void ValidateAffineParameterShape(const AffineLayoutProto &affine,
                                  const std::vector<uint64_t> &logical_dims,
                                  const std::vector<uint64_t> &scale_dims, const char *kind,
                                  const utils::OptionalString &name) {
  if (!affine.has_axis()) {
    Require(scale_dims.empty(), kind, name,
            "per-tensor affine quantization needs a scalar 'scale'.");
    return;
  }

  const int64_t rank = static_cast<int64_t>(logical_dims.size());
  const int64_t declared_axis = affine.ref_axis();
  Require(rank > 0 && declared_axis >= -rank && declared_axis < rank, kind, name,
          "affine 'axis' is out of range for the logical rank.");
  const size_t axis = static_cast<size_t>(declared_axis < 0 ? declared_axis + rank : declared_axis);

  if (!affine.has_block_size()) {
    Require(scale_dims.size() == 1, kind, name,
            "per-axis affine quantization needs a one-dimensional 'scale'.");
    if (scale_dims[0] != logical_dims[axis]) {
      Invalid(Named(kind, name) + "per-axis affine 'scale' must hold " +
              std::to_string(logical_dims[axis]) + " values, got " + std::to_string(scale_dims[0]) +
              ".");
    }
    return;
  }

  const uint64_t block_size = affine.ref_block_size();
  Require(scale_dims.size() == logical_dims.size(), kind, name,
          "blocked affine 'scale' must have the same rank as the logical type.");
  const uint64_t blocks =
      logical_dims[axis] / block_size + (logical_dims[axis] % block_size == 0 ? 0 : 1);
  for (size_t i = 0; i < logical_dims.size(); ++i) {
    const uint64_t expected = i == axis ? blocks : logical_dims[i];
    if (scale_dims[i] != expected) {
      Invalid(Named(kind, name) + "blocked affine 'scale' shape " + DescribeDims(scale_dims) +
              " does not match the expected block geometry for logical shape " +
              DescribeDims(logical_dims) + " with block_size " + std::to_string(block_size) + ".");
    }
  }
}

/** Requires an affine parameter payload to contain exactly its declared values. */
void ValidateAffineParameterPayload(const TensorProto &tensor, const char *kind,
                                    const utils::OptionalString &name, const char *what) {
  uint64_t elements = 1;
  for (const int64_t dim : tensor.ref_dims()) {
    Require(dim >= 0 && CheckedMultiply(elements, static_cast<uint64_t>(dim), elements), kind, name,
            "affine parameter element count is invalid or overflows uint64.");
  }
  uint64_t expected = elements;
  uint64_t stored = 0;
  if (tensor.has_raw_data()) {
    uint64_t bits = 0;
    Require(CheckedMultiply(elements, FixedBitWidth(tensor.data_type()), bits), kind, name,
            "affine parameter payload size overflows uint64.");
    expected = CeilBytes(bits);
    stored = tensor.ref_raw_data().size();
  } else {
    switch (tensor.data_type()) {
    case TensorProto::FLOAT:
      stored = tensor.ref_float_data().size();
      break;
    case TensorProto::DOUBLE:
      stored = tensor.ref_double_data().size();
      break;
    case TensorProto::UINT4:
    case TensorProto::INT4:
      stored = tensor.ref_int32_data().size();
      expected = elements / 8 + (elements % 8 == 0 ? 0 : 1);
      break;
    case TensorProto::UINT2:
    case TensorProto::INT2:
      stored = tensor.ref_int32_data().size();
      expected = elements / 16 + (elements % 16 == 0 ? 0 : 1);
      break;
    default:
      stored = tensor.ref_int32_data().size();
      break;
    }
  }
  Require(stored == expected, kind, name, what);
}

/** Validates the frozen affine branch and fills the layout. */
void ValidateAffineLayout(const EncodedValueProto &value, EncodedValueLayout &layout) {
  const char *kind = "EncodedValueProto";
  const utils::OptionalString &name = value.name();
  const AffineLayoutProto &affine = value.ref_affine();
  layout.affine = &affine;
  Require(affine.has_storage_type() != affine.has_signed_storage(), kind, name,
          "affine layout needs exactly one of 'storage_type' and 'signed_storage'.");
  Require(affine.has_scale(), kind, name, "affine layout is missing its 'scale'.");
  VerifyTensor(affine.ref_scale());
  Require(IsFloatingType(affine.ref_scale().data_type()), kind, name,
          "affine 'scale' must have a floating element type.");
  ValidateAffineParameterPayload(affine.ref_scale(), kind, name,
                                 "affine 'scale' payload does not match its declared shape.");
  if (affine.has_block_size()) {
    Require(affine.has_axis(), kind, name,
            "affine 'block_size' is valid only together with an 'axis'.");
    Require(affine.ref_block_size() > 0, kind, name,
            "affine 'block_size' must be strictly positive.");
  }

  Require(value.has_logical_type(), kind, name, "affine layout requires a 'logical_type'.");
  Require(value.ref_logical_type().value_case() == TypeProto::kTensorType, kind, name,
          "affine 'logical_type' must be a tensor type.");
  const TypeProto::Tensor &logical = value.ref_logical_type().ref_tensor_type();
  Require(logical.has_elem_type() && logical.elem_type() != TensorProto::UNDEFINED, kind, name,
          "affine 'logical_type' is missing its element type.");
  const std::vector<uint64_t> logical_dims =
      ConcreteDims(logical, kind, name, "affine 'logical_type' needs concrete dimensions.");
  uint64_t elements = 1;
  for (const uint64_t dim : logical_dims) {
    Require(CheckedMultiply(elements, dim, elements), kind, name,
            "affine logical element count overflows uint64.");
  }
  TensorProto::DataType storage = TensorProto::UNDEFINED;
  if (affine.has_storage_type()) {
    storage = affine.storage_type();
    Require(IsAffineStorageType(storage), kind, name,
            "affine 'storage_type' must be INT8, UINT8, INT4, UINT4, INT2 or UINT2.");
  } else {
    Require(affine.signed_storage() == 0 || affine.signed_storage() == 1, kind, name,
            "affine 'signed_storage' must be 0 or 1.");
    const bool matches_two_bits = layout.payload_bytes == elements / 4 + (elements % 4 != 0);
    const bool matches_four_bits = layout.payload_bytes == elements / 2 + elements % 2;
    const bool matches_eight_bits = layout.payload_bytes == elements;
    Require(static_cast<int>(matches_two_bits) + static_cast<int>(matches_four_bits) +
                    static_cast<int>(matches_eight_bits) ==
                1,
            kind, name,
            "affine payload size does not identify exactly one supported inferred code width.");
    if (matches_two_bits)
      storage = affine.signed_storage() ? TensorProto::INT2 : TensorProto::UINT2;
    else if (matches_four_bits)
      storage = affine.signed_storage() ? TensorProto::INT4 : TensorProto::UINT4;
    else
      storage = affine.signed_storage() ? TensorProto::INT8 : TensorProto::UINT8;
  }
  layout.storage_type = storage;

  const std::vector<uint64_t> scale_dims = ParameterDims(
      affine.ref_scale(), kind, name, "affine 'scale' needs non-negative dimensions.");
  ValidateAffineParameterShape(affine, logical_dims, scale_dims, kind, name);
  if (affine.has_zero_point()) {
    VerifyTensor(affine.ref_zero_point());
    Require(affine.ref_zero_point().data_type() == storage, kind, name,
            "affine 'zero_point' must use 'storage_type'.");
    ValidateAffineParameterPayload(
        affine.ref_zero_point(), kind, name,
        "affine 'zero_point' payload does not match its declared shape.");
    const std::vector<uint64_t> zero_point_dims = ParameterDims(
        affine.ref_zero_point(), kind, name, "affine 'zero_point' needs non-negative dimensions.");
    if (zero_point_dims != scale_dims) {
      Invalid(Named(kind, name) + "affine 'zero_point' shape " + DescribeDims(zero_point_dims) +
              " must match the 'scale' shape " + DescribeDims(scale_dims) + ".");
    }
  }

  const uint32_t width = FixedBitWidth(storage);
  uint64_t bits = 0;
  Require(CheckedMultiply(elements, static_cast<uint64_t>(width), bits), kind, name,
          "affine code payload size overflows uint64.");
  // CeilBytes never forms bits + 7, which wraps for a payload near UINT64_MAX.
  const uint64_t expected = CeilBytes(bits);
  if (layout.payload_bytes != expected) {
    Invalid(Named(kind, name) + "affine payload must hold exactly " + std::to_string(expected) +
            " code bytes, got " + std::to_string(layout.payload_bytes) + ".");
  }
  const uint32_t codes_per_byte = 8 / width;
  if (!layout.external && width < 8 && elements % codes_per_byte != 0 && expected > 0) {
    const uint32_t used_bits = static_cast<uint32_t>(elements % codes_per_byte) * width;
    const uint8_t unused_mask = static_cast<uint8_t>(0xFFU << used_bits);
    Require((value.ref_raw_data()[expected - 1] & unused_mask) == 0, kind, name,
            "leaves non-zero unused high bits in its packed payload.");
  }
  layout.element_bits = width;
  layout.record_count = elements;
}

} // namespace

void StructTypeCatalogue::Build(const ModelProto &model) { Build(model.ref_struct_types()); }

void StructTypeCatalogue::Build(const utils::RepeatedProtoField<StructTypeProto> &declarations) {
  // Validate through a probe catalogue so a rejected model never leaves this
  // catalogue bound to declarations that failed validation.
  declarations_ = nullptr;
  StructTypeCatalogue probe;
  probe.declarations_ = &declarations;
  for (size_t i = 0; i < declarations.size(); ++i) {
    const StructTypeProto &declaration = declarations[i];
    if (!declaration.has_type_id() || declaration.ref_type_id() == 0) {
      Invalid(Named("ModelProto.struct_types entry", declaration.name()) +
              "needs a nonzero 'type_id'.");
    }
    for (size_t j = 0; j < i; ++j) {
      if (declarations[j].has_type_id() &&
          declarations[j].ref_type_id() == declaration.ref_type_id()) {
        Invalid("ModelProto declares type_id " + std::to_string(declaration.ref_type_id()) +
                " more than once.");
      }
    }
  }
  Walk walk;
  walk.catalogue = &probe;
  for (size_t i = 0; i < declarations.size(); ++i) {
    walk.active.assign(1, declarations[i].ref_type_id());
    ValidateStructType(walk, declarations[i], StructRole::kDeclaration);
    walk.entry(declarations[i].ref_type_id()).validated = true;
  }
  declarations_ = &declarations;
}

bool StructTypeCatalogue::FixedBitSize(const StructTypeProto &type, uint64_t &bits,
                                       std::string *reason) const {
  Walk walk;
  walk.catalogue = this;
  bits = 0;
  return BitSizeOfStruct(walk, type, bits, reason);
}

void StructTypeCatalogue::ValidateType(const TypeProto &type) const {
  Walk walk;
  walk.catalogue = this;
  ValidateTypeProto(walk, type);
}

EncodedValueLayout
StructTypeCatalogue::ValidateEncodedValue(const EncodedValueProto &value,
                                          bool require_resolved_reference) const {
  const char *kind = "EncodedValueProto";
  EncodedValueLayout layout;
  Require(value.has_layout(), kind, value.name(),
          "must select either an affine or a structured layout.");
  if (value.has_parameter_ref())
    Require(!value.parameter_ref().empty() && value.has_struct_type() && value.has_logical_type(),
            kind, value.name(),
            "parameter_ref requires a nonempty name and structured logical value.");
  layout.payload_bytes = ValidatePayloadLocation(value, layout.external);
  // Only an inline payload lets the bytes themselves be checked; an external
  // payload is validated as metadata alone (see EncodedValueLayout).
  layout.content_verified = !layout.external;

  if (value.layout_case() == EncodedValueProto::kAffine) {
    ValidateAffineLayout(value, layout);
    return layout;
  }

  const StructTypeProto &declared = value.ref_struct_type();
  Walk walk;
  walk.catalogue = this;
  walk.require_resolution = require_resolved_reference;
  ValidateStructType(walk, declared, StructRole::kEncodedLayout);
  if (!require_resolved_reference && declared.kind_case() == StructTypeProto::kTypeRef &&
      Find(declared.ref_type_ref()) == nullptr) {
    layout.unresolved_reference = true;
    return layout;
  }
  const StructTypeProto &root = Resolve(declared);
  layout.root = &root;
  if (value.has_logical_type()) {
    ValidateType(value.ref_logical_type());
  }

  std::string reason;
  uint64_t element_bytes = 0;
  if (!IsByteEncodable(root, element_bytes, &reason)) {
    Invalid(Named(kind, value.name()) + "cannot use a flat encoded layout: " + reason + ".");
  }
  layout.element_bits = element_bytes * 8;
  if (layout.payload_bytes % element_bytes != 0) {
    Invalid(Named(kind, value.name()) + "payload of " + std::to_string(layout.payload_bytes) +
            " bytes is not a whole number of " + std::to_string(element_bytes) + "-byte records.");
  }
  layout.record_count = layout.payload_bytes / element_bytes;
  return layout;
}

void StructTypeCatalogue::ValidatePagedCache(const PagedCacheProto &value,
                                             bool require_resolved_reference,
                                             const TypeProto *declared_type) const {
  const TypeProto::Tensor *declared_key = nullptr, *declared_value = nullptr;
  if (declared_type) {
    ValidatePersistentType(*this, *declared_type);
    EXT_ENFORCE_INVALID(declared_type->has_struct_type(),
                        "PagedCacheProto: expected a structure type.");
    const auto &root_type = Resolve(declared_type->struct_type());
    EXT_ENFORCE_INVALID(root_type.has_structure() ||
                            root_type.kind_case() == StructTypeProto::KIND_NOT_SET,
                        "PagedCacheProto: expected an unset or named-structure declaration.");
    const auto structure = [&](const TypeProto &type,
                               size_t count) -> const StructTypeProto::Structure & {
      EXT_ENFORCE_INVALID(type.has_struct_type(), "PagedCacheProto: expected a structure type.");
      const auto &resolved = Resolve(type.struct_type());
      EXT_ENFORCE_INVALID(resolved.has_structure() && resolved.structure().field().size() == count,
                          "PagedCacheProto: invalid cache declaration.");
      return resolved.structure();
    };
    if (root_type.has_structure()) {
      EXT_ENFORCE_INVALID(root_type.structure().field().size() == 1,
                          "PagedCacheProto: invalid cache declaration.");
      const auto &blocks = root_type.structure().field(0);
      EXT_ENFORCE_INVALID(blocks.name() == "blocks" && blocks.type().has_sequence_type() &&
                              blocks.type().sequence_type().has_elem_type(),
                          "PagedCacheProto: declaration requires a blocks sequence.");
      const auto &page = structure(blocks.type().sequence_type().elem_type(), 4);
      const char *names[] = {"start", "length", "key", "value"};
      for (size_t i = 0; i < page.field().size(); ++i) {
        const auto &field = page.field(i);
        EXT_ENFORCE_INVALID(field.name() == names[i] && field.type().has_tensor_type(),
                            "PagedCacheProto: invalid page field declaration.");
        const auto &tensor = field.type().tensor_type();
        const bool scalar = i < 2;
        EXT_ENFORCE_INVALID(tensor.elem_type() ==
                                    (scalar ? TensorProto::INT64 : TensorProto::FLOAT) &&
                                tensor.has_shape() && tensor.shape().dim_size() == (scalar ? 0 : 4),
                            "PagedCacheProto: invalid page field type or rank.");
        if (!scalar)
          for (int axis : {0, 1})
            EXT_ENFORCE_INVALID(!tensor.shape().dim(axis).has_dim_value() ||
                                    tensor.shape().dim(axis).dim_value() > 0,
                                "PagedCacheProto: batch and head dimensions must be positive.");
        if (field.name() == "key")
          declared_key = &tensor;
        if (field.name() == "value")
          declared_value = &tensor;
      }
      EXT_ENFORCE_INVALID(declared_key && declared_value,
                          "PagedCacheProto: missing key/value declarations.");
    }
  }
  std::unordered_map<std::string, int64_t> symbols;
  const auto shape = [&](const TensorProto *dense, const EncodedValueProto *encoded,
                         const TypeProto::Tensor *declared) {
    std::vector<int64_t> dims;
    if (dense) {
      EXT_ENFORCE_INVALID(
          (dense->data_type() == TensorProto::FLOAT || dense->data_type() == TensorProto::FLOAT16 ||
           dense->data_type() == TensorProto::BFLOAT16) &&
              dense->dims_size() == 4 && dense->external_data().empty() &&
              (!dense->has_data_location() || dense->data_location() == TensorProto::DEFAULT),
          "PagedCacheProto: requires inline FLOAT, FLOAT16 or BFLOAT16 rank-4 tensors.");
      for (const auto dim : dense->dims())
        dims.push_back(dim);
    } else {
      const auto layout = ValidateEncodedValue(*encoded, require_resolved_reference);
      EXT_ENFORCE_INVALID(!layout.external && encoded->has_logical_type() &&
                              encoded->logical_type().has_tensor_type(),
                          "PagedCacheProto: requires inline encoded tensors with logical types.");
      const auto &logical = encoded->logical_type().tensor_type();
      EXT_ENFORCE_INVALID(logical.elem_type() == TensorProto::FLOAT &&
                              logical.shape().dim_size() == 4,
                          "PagedCacheProto: encoded tensors must have FLOAT rank-4 logical types.");
      for (const auto &dim : logical.shape().dim()) {
        EXT_ENFORCE_INVALID(dim.has_dim_value() && !dim.has_dim_param(),
                            "PagedCacheProto: logical dimensions must be concrete.");
        dims.push_back(dim.dim_value());
      }
    }
    size_t count = 1;
    for (int64_t dim : dims) {
      EXT_ENFORCE_INVALID(dim > 0 && static_cast<uint64_t>(dim) <=
                                         std::numeric_limits<size_t>::max() / count,
                          "PagedCacheProto: invalid [batch,heads,capacity,width] dimensions.");
      count *= static_cast<size_t>(dim);
    }
    if (declared && declared->has_shape())
      for (size_t i = 0; i < dims.size(); ++i) {
        const auto &dim = declared->shape().dim(i);
        EXT_ENFORCE_INVALID(!dim.has_dim_value() || dim.dim_value() == dims[i],
                            "PagedCacheProto: initializer shape differs from declaration.");
        if (dim.has_dim_param() && !dim.dim_param().empty()) {
          const auto [it, inserted] = symbols.emplace(dim.dim_param(), dims[i]);
          EXT_ENFORCE_INVALID(inserted || it->second == dims[i],
                              "PagedCacheProto: inconsistent symbolic dimensions.");
        }
      }
    if (dense) {
      VerifyTensor(*dense);
      const size_t item_size =
          dense->data_type() == TensorProto::FLOAT ? sizeof(float) : sizeof(uint16_t);
      EXT_ENFORCE_INVALID(count <= std::numeric_limits<size_t>::max() / item_size,
                          "PagedCacheProto: dense payload extent overflow.");
      const auto bytes = count * item_size;
      EXT_ENFORCE_INVALID(dense->has_raw_data() ? dense->raw_data().size() == bytes
                          : dense->data_type() == TensorProto::FLOAT
                              ? dense->float_data().size() == count
                              : dense->int32_data().size() == count,
                          "PagedCacheProto: dense payload extent mismatch.");
    }
    return dims;
  };
  int64_t next = 0, batch = 0, heads = 0, key_width = 0, value_width = 0;
  for (const auto &block : value.blocks()) {
    EXT_ENFORCE_INVALID(block.has_start() && block.has_length() && block.start() == next &&
                            block.length() > 0 && block.length() <= INT64_MAX - next,
                        "PagedCacheProto: invalid or noncontiguous token range.");
    EXT_ENFORCE_INVALID(block.has_key() != block.has_encoded_key() &&
                            block.has_value() != block.has_encoded_value(),
                        "PagedCacheProto: each page needs exactly one key and value payload.");
    const auto key = shape(block.has_key() ? &block.key() : nullptr,
                           block.has_encoded_key() ? &block.encoded_key() : nullptr, declared_key);
    const auto val =
        shape(block.has_value() ? &block.value() : nullptr,
              block.has_encoded_value() ? &block.encoded_value() : nullptr, declared_value);
    EXT_ENFORCE_INVALID(key[0] == val[0] && key[1] == val[1] && key[2] == val[2] &&
                            block.length() <= key[2] &&
                            (next == 0 || (key[0] == batch && key[1] == heads &&
                                           key[3] == key_width && val[3] == value_width)),
                        "PagedCacheProto: inconsistent page shapes.");
    batch = key[0];
    heads = key[1];
    key_width = key[3];
    value_width = val[3];
    next += block.length();
  }
}

namespace {

/** Validates the views of one graph, or a standalone view when no graph is given. */
class ViewValidator {
public:
  ViewValidator(const StructTypeCatalogue &catalogue, bool require_resolved_reference,
                const GraphProto *graph)
      : catalogue_(catalogue), require_resolved_reference_(require_resolved_reference),
        graph_(graph) {}

  /** Validates @p view. A nested view holds the levels of the column labels of another one. */
  void Validate(const ViewProto &view, bool nested) {
    name_ = &view.name();
    rows_ = view.known_num_rows();
    Check(rows_ >= -1, "has an invalid 'num_rows'.");
    Check(!nested || (!view.has_column_index() && view.index_columns().empty()),
          "is a column index and cannot have an index itself.");
    // Levels may be unnamed, any other column needs a unique name.
    std::unordered_set<std::string> names;
    size_t columns = 0;
    for (const auto &block : view.blocks()) {
      Check(!block.column_names().empty(), "has a block without any column.");
      for (const auto &column : block.column_names()) {
        if (column.empty()) {
          Check(nested, "has a column without a name.");
        } else {
          Check(names.insert(ToStdString(column)).second, "has duplicated column names.");
        }
      }
      columns += block.column_names().size();
      ValidateBlock(block);
    }
    if (!view.column_order().empty()) {
      Check(!nested || names.size() == columns, "orders columns without a name.");
      Check(view.column_order().size() == columns && AreDistinctColumns(view.column_order(), names),
            "has a 'column_order' which is not a permutation of its columns.");
    }
    Check(AreDistinctColumns(view.index_columns(), names),
          "has unknown or duplicated 'index_columns'.");
    if (view.has_column_index()) {
      const size_t data_columns = columns - view.index_columns().size();
      ViewValidator levels(catalogue_, require_resolved_reference_, graph_);
      levels.Validate(view.column_index(), true);
      Check(levels.rows_ >= 0 && static_cast<uint64_t>(levels.rows_) == data_columns,
            "needs one row in 'column_index' for every data column.");
    }
  }

private:
  void Check(bool condition, const char *message) const {
    Require(condition, "ViewProto", *name_, message);
  }

  static bool AreDistinctColumns(const utils::RepeatedField<utils::String> &selection,
                                 const std::unordered_set<std::string> &names) {
    std::unordered_set<std::string> seen;
    for (const auto &column : selection) {
      std::string name = ToStdString(column);
      if (names.count(name) == 0 || !seen.insert(std::move(name)).second)
        return false;
    }
    return true;
  }

  /** Checks a [columns, rows] shape. The first known number of rows applies to every block. */
  void CheckShape(const std::vector<uint64_t> &dims, uint64_t columns) {
    Check(dims.size() == 2 && dims[0] == columns &&
              dims[1] <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
          "has data whose shape is not [number of columns, number of rows].");
    CheckRows(dims[1]);
  }

  void CheckRows(uint64_t rows) {
    if (rows_ < 0)
      rows_ = static_cast<int64_t>(rows);
    Check(rows == static_cast<uint64_t>(rows_), "has blocks with different numbers of rows.");
  }

  /** Checks the external metadata of a tensor embedded in a view, without opening any file. */
  void CheckExternalMetadata(const TensorProto &tensor, uint64_t bytes) const {
    Check(tensor.data_type() != TensorProto::STRING, "stores a STRING tensor externally.");
    const utils::OptionalString *location = nullptr, *offset = nullptr, *length = nullptr;
    std::unordered_set<std::string> keys;
    for (const auto &entry : tensor.ref_external_data()) {
      const std::string key = ToStdString(entry.key());
      Check(!key.empty() && keys.insert(key).second,
            "has a tensor with an empty or repeated external_data key.");
      if (key == "location")
        location = &entry.ref_value();
      else if (key == "offset")
        offset = &entry.ref_value();
      else if (key == "length")
        length = &entry.ref_value();
    }
    // Backslashes and drive letters are path syntax on some platforms only.
    std::string path = location == nullptr ? std::string() : std::string(location->sv());
    std::replace(path.begin(), path.end(), '\\', '/');
    Check(IsSafeExternalDataLocation(path) && !(path.size() >= 2 && path[1] == ':'),
          "has a tensor whose external 'location' is not a relative path inside the model "
          "directory.");
    uint64_t start = 0, extent = bytes, end = 0;
    Check(offset == nullptr || ParseExternalInteger(offset, start),
          "has a tensor whose external 'offset' is not a non-negative integer.");
    Check(length == nullptr || ParseExternalInteger(length, extent),
          "has a tensor whose external 'length' is not a non-negative integer.");
    Check(extent >= bytes, "has a tensor whose external 'length' is too small for its shape.");
    Check(CheckedAdd(start, extent, end) &&
              end <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
          "has a tensor whose external data exceeds the addressable file range.");
  }

  /**
   * Checks a dense tensor, including the exact extent of an inline payload. The external metadata
   * is only checked for a tensor the view owns, an initializer follows the rules of its graph.
   */
  std::vector<uint64_t> CheckTensor(const TensorProto &tensor, bool owned) const {
    const auto dims =
        ParameterDims(tensor, "ViewProto", *name_, "has a tensor with a negative dimension.");
    Check(!tensor.has_segment(), "has a segmented tensor.");
    uint64_t count = 1;
    for (const auto dim : dims)
      Check(CheckedMultiply(count, dim, count), "has a tensor whose size overflows.");
    uint64_t bits = 0;
    const uint32_t width = FixedBitWidth(tensor.data_type());
    Check(CheckedMultiply(count, std::max<uint32_t>(width, 8), bits) &&
              bits <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
          "has a tensor whose size overflows.");
    VerifyTensor(tensor);
    const uint64_t bytes = CeilBytes(count * width);
    if (tensor.has_data_location() && tensor.data_location() == TensorProto::EXTERNAL) {
      if (owned)
        CheckExternalMetadata(tensor, bytes);
      return dims;
    }
    uint64_t expected = count, actual = 0;
    if (!tensor.raw_data().empty()) {
      expected = bytes;
      actual = tensor.raw_data().size();
    } else {
      switch (tensor.data_type()) {
      case TensorProto::COMPLEX64:
        expected = 2 * count;
        [[fallthrough]];
      case TensorProto::FLOAT:
        actual = tensor.float_data().size();
        break;
      case TensorProto::COMPLEX128:
        expected = 2 * count;
        [[fallthrough]];
      case TensorProto::DOUBLE:
        actual = tensor.double_data().size();
        break;
      case TensorProto::INT64:
      case TensorProto::TIMESTAMP:
      case TensorProto::DURATION:
        actual = tensor.int64_data().size();
        break;
      case TensorProto::UINT32:
      case TensorProto::UINT64:
        actual = tensor.uint64_data().size();
        break;
      case TensorProto::STRING:
        actual = tensor.string_data().size();
        break;
      default:
        // Every int32_data entry holds one element, or one byte of 2-bit or 4-bit elements.
        if (width < 6)
          expected = bytes;
        actual = tensor.int32_data().size();
        break;
      }
    }
    Check(actual == expected, "has a tensor whose payload does not match its shape.");
    return dims;
  }

  bool IsUnresolved(const StructTypeProto &type) const {
    return !require_resolved_reference_ && type.kind_case() == StructTypeProto::kTypeRef &&
           catalogue_.Find(type.type_ref()) == nullptr;
  }

  bool SameStructType(const StructTypeProto &left, const StructTypeProto &right) const {
    return left.Equals(right) || IsUnresolved(left) || IsUnresolved(right) ||
           catalogue_.Resolve(left).Equals(catalogue_.Resolve(right));
  }

  void ValidateBlock(const ViewBlockProto &block) {
    const uint64_t columns = block.column_names().size();
    Check(block.has_type() && (block.type().has_tensor_type() || block.type().has_struct_type()),
          "has a block whose type is neither a tensor nor a structure.");
    const TypeProto &type = block.type();
    auto element = TensorProto::UNDEFINED;
    if (type.has_tensor_type()) {
      const auto &tensor_type = type.tensor_type();
      Check(tensor_type.has_elem_type() && TensorProto::DataType_IsValid(tensor_type.elem_type()) &&
                tensor_type.elem_type() != TensorProto::UNDEFINED,
            "has a block without any element type.");
      element = static_cast<TensorProto::DataType>(tensor_type.elem_type());
      if (tensor_type.has_shape())
        CheckDeclaredShape(tensor_type.shape(), columns);
    }
    if (!type.has_struct_type() || !IsUnresolved(type.struct_type()))
      catalogue_.ValidateType(type);

    int64_t categories = -1;
    if (block.has_dictionary()) {
      Check(element == TensorProto::STRING, "has a dictionary for a block which is not STRING.");
      const auto dims = CheckTensor(block.dictionary(), true);
      Check(block.dictionary().data_type() == TensorProto::STRING && dims.size() == 1,
            "has a dictionary which is not a 1-D STRING tensor.");
      categories = static_cast<int64_t>(dims[0]);
      element = TensorProto::INT32;
    }
    ValidateData(block, columns, element, categories);
    if (block.has_validity()) {
      const auto &validity = block.validity();
      Check(validity.data_type() == TensorProto::BOOL || validity.data_type() == TensorProto::UINT8,
            "has a validity mask which is neither BOOL nor UINT8.");
      CheckShape(CheckTensor(validity, true), columns);
    }
  }

  /** Checks the concrete dimensions of the optional shape of a block type. */
  void CheckDeclaredShape(const TensorShapeProto &shape, uint64_t columns) {
    Check(shape.dim_size() == 2, "has a block type whose rank is not 2.");
    if (shape.dim(0).has_dim_value())
      Check(shape.dim(0).dim_value() >= 0 &&
                static_cast<uint64_t>(shape.dim(0).dim_value()) == columns,
            "has a block type whose shape does not match its columns.");
    if (shape.dim(1).has_dim_value()) {
      Check(shape.dim(1).dim_value() >= 0, "has a block type with a negative dimension.");
      CheckRows(static_cast<uint64_t>(shape.dim(1).dim_value()));
    }
  }

  void ValidateData(const ViewBlockProto &block, uint64_t columns, TensorProto::DataType element,
                    int64_t categories) {
    const TensorProto *tensor = block.has_tensor() ? &block.tensor() : nullptr;
    const EncodedValueProto *encoded = block.has_encoded_value() ? &block.encoded_value() : nullptr;
    if (block.has_initializer()) {
      Check(!block.initializer().empty(), "refers to an initializer without a name.");
      if (graph_ == nullptr)
        return;
      for (const auto &initializer : graph_->initializer())
        if (initializer.name() == block.initializer())
          tensor = &initializer;
      for (const auto &initializer : graph_->extended_initializer())
        if (initializer.has_encoded_value() &&
            initializer.encoded_value().name() == block.initializer())
          encoded = &initializer.encoded_value();
      if (tensor == nullptr && encoded == nullptr)
        Invalid(Named("ViewProto", *name_) + "refers to '" + ToStdString(block.initializer()) +
                "' which is neither a dense nor an encoded initializer of the graph.");
    }
    if (tensor != nullptr) {
      Check(tensor->data_type() == element && element != TensorProto::UNDEFINED,
            "has data whose type is not the type of the block.");
      CheckShape(CheckTensor(*tensor, block.has_tensor()), columns);
      if (categories >= 0)
        CheckCodes(*tensor, categories);
    } else if (encoded != nullptr) {
      // The range of encoded codes cannot be checked without decoding them.
      Check(categories < 0, "has a dictionary for encoded data, its codes must be dense.");
      ValidateEncoded(*encoded, block.type(), columns, element);
    }
  }

  void ValidateEncoded(const EncodedValueProto &value, const TypeProto &type, uint64_t columns,
                       TensorProto::DataType element) {
    const auto layout = catalogue_.ValidateEncodedValue(value, require_resolved_reference_);
    if (element != TensorProto::UNDEFINED) {
      Check(value.has_logical_type() && value.logical_type().has_tensor_type() &&
                value.logical_type().tensor_type().elem_type() == element,
            "has encoded data whose logical type is not the type of the block.");
      CheckShape(ConcreteDims(value.logical_type().tensor_type(), "ViewProto", *name_,
                              "has encoded data without a concrete logical shape."),
                 columns);
      return;
    }
    Check(value.has_struct_type() && SameStructType(value.struct_type(), type.struct_type()),
          "has encoded data whose structure is not the type of the block.");
    Check(!value.has_logical_type() ||
              (value.logical_type().has_struct_type() &&
               SameStructType(value.logical_type().struct_type(), type.struct_type())),
          "has encoded data whose logical type is not the type of the block.");
    if (layout.unresolved_reference)
      return;
    Check(layout.record_count % columns == 0,
          "has encoded data whose size is not a multiple of the number of columns.");
    CheckRows(layout.record_count / columns);
  }

  /** Checks the range of the inline codes of a dictionary. */
  void CheckCodes(const TensorProto &codes, int64_t categories) const {
    const auto check = [&](int32_t code) {
      Check(code >= -1 && code < categories, "has a code outside its dictionary.");
    };
    for (const auto code : codes.int32_data())
      check(code);
    const auto &raw = codes.raw_data();
    for (size_t i = 0; i + sizeof(int32_t) <= raw.size(); i += sizeof(int32_t)) {
      uint32_t code = 0; // raw_data is little-endian on every platform.
      for (size_t byte = 0; byte < sizeof(int32_t); ++byte)
        code |= static_cast<uint32_t>(static_cast<uint8_t>(raw.data()[i + byte])) << (8 * byte);
      check(static_cast<int32_t>(code));
    }
  }

  const StructTypeCatalogue &catalogue_;
  const bool require_resolved_reference_;
  const GraphProto *graph_;
  const utils::OptionalString *name_ = nullptr;
  int64_t rows_ = -1;
};

} // namespace

void StructTypeCatalogue::ValidateView(const ViewProto &value, bool require_resolved_reference,
                                       const GraphProto *graph) const {
  ViewValidator(*this, require_resolved_reference, graph).Validate(value, false);
}

void StructTypeCatalogue::ValidateChart(const ChartProto &value, bool require_resolved_reference,
                                        const GraphProto *graph) const {
  Require(!value.type().empty(), "ChartProto", value.name(), "needs a non-empty 'type'.");
  Require(value.has_view(), "ChartProto", value.name(), "has no view.");
  ValidateView(value.view(), require_resolved_reference, graph);
}

void VerifyValueInfo(const ValueInfoProto &value_info, bool is_main_graph) {
  EXT_ENFORCE_INVALID(!value_info.name().empty(),
                      "ValueInfoProto is missing a non-empty 'name' field.");

  if (!is_main_graph) {
    // Shapes and types are optional for subgraph inputs/outputs (e.g. Loop/If/Scan bodies).
    return;
  }

  EXT_ENFORCE_INVALID(value_info.has_type(), "ValueInfoProto '", value_info.name(),
                      "' is missing its 'type' field.");
  const TypeProto &type = value_info.type();
  switch (type.value_case()) {
  case TypeProto::kTensorType: {
    const auto &tensor_type = type.tensor_type();
    EXT_ENFORCE_INVALID(tensor_type.has_elem_type(), "ValueInfoProto '", value_info.name(),
                        "' tensor_type is missing 'elem_type'.");
    EXT_ENFORCE_INVALID(tensor_type.elem_type() != TensorProto::UNDEFINED, "ValueInfoProto '",
                        value_info.name(), "' tensor_type.elem_type must not be UNDEFINED.");
    EXT_ENFORCE_INVALID(tensor_type.has_shape(), "ValueInfoProto '", value_info.name(),
                        "' tensor_type is missing 'shape'.");
    break;
  }
  case TypeProto::kSparseTensorType: {
    const auto &sparse_type = type.sparse_tensor_type();
    EXT_ENFORCE_INVALID(sparse_type.has_elem_type(), "ValueInfoProto '", value_info.name(),
                        "' sparse_tensor_type is missing 'elem_type'.");
    EXT_ENFORCE_INVALID(sparse_type.elem_type() != TensorProto::UNDEFINED, "ValueInfoProto '",
                        value_info.name(), "' sparse_tensor_type.elem_type must not be UNDEFINED.");
    EXT_ENFORCE_INVALID(sparse_type.has_shape(), "ValueInfoProto '", value_info.name(),
                        "' sparse_tensor_type is missing 'shape'.");
    break;
  }
  case TypeProto::kSequenceType:
    EXT_ENFORCE_INVALID(type.sequence_type().has_elem_type(), "ValueInfoProto '", value_info.name(),
                        "' sequence_type is missing 'elem_type'.");
    break;
  case TypeProto::kOptionalType:
    EXT_ENFORCE_INVALID(type.optional_type().has_elem_type(), "ValueInfoProto '", value_info.name(),
                        "' optional_type is missing 'elem_type'.");
    break;
  case TypeProto::kMapType:
    EXT_ENFORCE_INVALID(type.map_type().has_key_type(), "ValueInfoProto '", value_info.name(),
                        "' map_type is missing 'key_type'.");
    EXT_ENFORCE_INVALID(type.map_type().has_value_type(), "ValueInfoProto '", value_info.name(),
                        "' map_type is missing 'value_type'.");
    break;
  case TypeProto::kOpaqueType:
    // domain/name are both optional per spec; nothing further to check.
    break;
  case TypeProto::kViewType:
  case TypeProto::kChartType:
    // The schema is checked by StructTypeCatalogue::ValidateType.
    break;
  case TypeProto::kStructType: {
    // A structured value may be an unconstrained category, a reference or an
    // inline declaration; only an identity claim is rejected here because a
    // value type never owns a catalogue entry.
    const StructTypeProto &struct_type = type.struct_type();
    EXT_ENFORCE_INVALID(!struct_type.has_type_id(), "ValueInfoProto '", value_info.name(),
                        "' struct_type must not carry a 'type_id'; only ModelProto.struct_types "
                        "entries own an identity.");
    EXT_ENFORCE_INVALID(struct_type.kind_case() != StructTypeProto::kTypeRef ||
                            struct_type.ref_type_ref() != 0,
                        "ValueInfoProto '", value_info.name(),
                        "' struct_type uses type_ref 0, which is never a valid identity.");
    break;
  }
  case TypeProto::kUndefined:
  default:
    EXT_THROW_INVALID("ValueInfoProto '", value_info.name(),
                      "' has an unrecognized or unset type.");
  }
}

void VerifyTensor(const TensorProto &tensor) {
  EXT_ENFORCE_INVALID(TensorProto::DataType_IsValid(tensor.data_type()), "TensorProto '",
                      tensor.name(), "' has unrecognized data_type (",
                      static_cast<int>(tensor.data_type()), ").");
  EXT_ENFORCE_INVALID(tensor.data_type() != TensorProto::UNDEFINED, "TensorProto '", tensor.name(),
                      "' has data_type UNDEFINED.");

  const bool has_float = !tensor.float_data().empty();
  const bool has_int32 = !tensor.int32_data().empty();
  const bool has_string = !tensor.string_data().empty();
  const bool has_int64 = !tensor.int64_data().empty();
  const bool has_raw = !tensor.raw_data().empty();
  EXT_ENFORCE_INVALID(!has_raw || tensor.raw_data().data() != nullptr, "TensorProto '",
                      tensor.name(), "' has a non-empty null raw_data payload.");
  const bool has_double = !tensor.double_data().empty();
  const bool has_uint64 = !tensor.uint64_data().empty();
  const int num_value_fields = static_cast<int>(has_float) + static_cast<int>(has_int32) +
                               static_cast<int>(has_string) + static_cast<int>(has_int64) +
                               static_cast<int>(has_raw) + static_cast<int>(has_double) +
                               static_cast<int>(has_uint64);

  int64_t nelem = 1;
  const bool temporal =
      tensor.data_type() == TensorProto::TIMESTAMP || tensor.data_type() == TensorProto::DURATION;
  if (temporal) {
    for (auto d : tensor.dims()) {
      EXT_ENFORCE_INVALID(d >= 0, "TensorProto '", tensor.name(), "' has a negative dimension.");
      if (d == 0) {
        nelem = 0;
        continue;
      }
      EXT_ENFORCE_INVALID(nelem == 0 || nelem <= std::numeric_limits<int64_t>::max() / d,
                          "TensorProto '", tensor.name(), "' element count overflows int64.");
      nelem *= d;
    }
    if (tensor.has_segment()) {
      const auto &segment = tensor.segment();
      EXT_ENFORCE_INVALID(segment.has_begin() && segment.has_end(), "TensorProto '", tensor.name(),
                          "' has an incomplete segment.");
      const int64_t begin = segment.begin();
      const int64_t end = segment.end();
      EXT_ENFORCE_INVALID(begin >= 0 && end >= begin && end <= nelem, "TensorProto '",
                          tensor.name(), "' has an invalid segment [", begin, ", ", end, ") for ",
                          nelem, " elements.");
      nelem = end - begin;
    }
  }

  const bool stored_externally =
      tensor.has_data_location() && tensor.data_location() == TensorProto::EXTERNAL;
  if (stored_externally) {
    EXT_ENFORCE_INVALID(num_value_fields == 0, "TensorProto '", tensor.name(),
                        "' is stored externally but also carries inline data.");
    bool has_location = false;
    for (const auto &entry : tensor.external_data()) {
      if (entry.has_key() && entry.key() == "location" && entry.has_value() &&
          !entry.value().empty()) {
        has_location = true;
        break;
      }
    }
    EXT_ENFORCE_INVALID(has_location, "TensorProto '", tensor.name(),
                        "' is stored externally but is missing a non-empty 'location' entry.");
    return;
  }

  if (!temporal) {
    for (auto d : tensor.dims()) {
      nelem *= static_cast<int64_t>(d);
    }
  }

  if (nelem == 0) {
    EXT_ENFORCE_INVALID(num_value_fields == 0, "TensorProto '", tensor.name(),
                        "' declares zero elements but carries data.");
    return;
  }

  EXT_ENFORCE_INVALID(num_value_fields == 1, "TensorProto '", tensor.name(),
                      "' must carry exactly one data field, found ", num_value_fields, ".");

  const auto dtype = tensor.data_type();
  EXT_ENFORCE_INVALID(!((dtype == TensorProto::UINT4 || dtype == TensorProto::INT4 ||
                         dtype == TensorProto::FLOAT4E2M1) &&
                        nelem > std::numeric_limits<int64_t>::max() - (has_raw ? 1 : 7)) &&
                          !((dtype == TensorProto::UINT2 || dtype == TensorProto::INT2) &&
                            nelem > std::numeric_limits<int64_t>::max() - (has_raw ? 3 : 15)),
                      "TensorProto '", tensor.name(),
                      "' has a shape too large for packed-element rounding.");

  if (has_raw) {
    EXT_ENFORCE_INVALID(tensor.data_type() != TensorProto::STRING, "TensorProto '", tensor.name(),
                        "' stores STRING data in 'raw_data', which is not allowed.");
    if (temporal) {
      EXT_ENFORCE_INVALID(
          static_cast<uint64_t>(nelem) <= std::numeric_limits<size_t>::max() / sizeof(int64_t) &&
              tensor.raw_data().size() == static_cast<size_t>(nelem) * sizeof(int64_t),
          "TensorProto '", tensor.name(), "' has an invalid temporal payload size.");
    }
    // Sanity-check that raw_data is large enough for packed sub-byte types.
    int64_t expected_bytes = 0;
    switch (tensor.data_type()) {
    case TensorProto::UINT4:
    case TensorProto::INT4:
    case TensorProto::FLOAT4E2M1:
      expected_bytes = (nelem + 1) / 2; // 2 elements per byte, ceiling division
      break;
    case TensorProto::UINT2:
    case TensorProto::INT2:
      expected_bytes = (nelem + 3) / 4; // 4 elements per byte, ceiling division
      break;
    case TensorProto::FLOAT6E2M3:
    case TensorProto::FLOAT6E3M2:
      expected_bytes = nelem / 4 * 3 + (nelem % 4 * 6 + 7) / 8;
      if (expected_bytes > 0 && static_cast<int64_t>(tensor.raw_data().size()) >= expected_bytes) {
        const auto used_bits = static_cast<uint8_t>((nelem % 4 * 6) % 8);
        if (used_bits != 0) {
          const auto last_byte = static_cast<uint8_t>(tensor.raw_data()[expected_bytes - 1]);
          const auto unused_bits_mask = static_cast<uint8_t>(0xFFU << used_bits);
          EXT_ENFORCE_INVALID((last_byte & unused_bits_mask) == 0, "TensorProto '", tensor.name(),
                              "' has non-zero padding bits in its packed FLOAT6 raw_data.");
        }
      }
      break;
    default:
      break;
    }
    EXT_ENFORCE_INVALID(
        expected_bytes == 0 || static_cast<int64_t>(tensor.raw_data().size()) >= expected_bytes,
        "TensorProto '", tensor.name(), "' raw_data size (", tensor.raw_data().size(),
        " bytes) is too small for the declared shape and packed type (", expected_bytes,
        " bytes required).");
    return;
  }

  switch (tensor.data_type()) {
  case TensorProto::FLOAT:
  case TensorProto::COMPLEX64:
    EXT_ENFORCE_INVALID(has_float, "TensorProto '", tensor.name(),
                        "' data_type requires data to be stored in 'float_data'.");
    break;
  case TensorProto::DOUBLE:
  case TensorProto::COMPLEX128:
    EXT_ENFORCE_INVALID(has_double, "TensorProto '", tensor.name(),
                        "' data_type requires data to be stored in 'double_data'.");
    break;
  case TensorProto::INT64:
  case TensorProto::TIMESTAMP:
  case TensorProto::DURATION:
    EXT_ENFORCE_INVALID(has_int64, "TensorProto '", tensor.name(),
                        "' data_type requires data to be stored in 'int64_data'.");
    EXT_ENFORCE_INVALID(!temporal ||
                            (static_cast<uint64_t>(nelem) <= std::numeric_limits<size_t>::max() &&
                             tensor.int64_data().size() == static_cast<size_t>(nelem)),
                        "TensorProto '", tensor.name(), "' has an invalid temporal element count.");
    break;
  case TensorProto::UINT32:
  case TensorProto::UINT64:
    EXT_ENFORCE_INVALID(has_uint64, "TensorProto '", tensor.name(),
                        "' data_type requires data to be stored in 'uint64_data'.");
    break;
  case TensorProto::STRING:
    EXT_ENFORCE_INVALID(has_string, "TensorProto '", tensor.name(),
                        "' data_type requires data to be stored in 'string_data'.");
    break;
  case TensorProto::INT32:
    EXT_ENFORCE_INVALID(has_int32, "TensorProto '", tensor.name(),
                        "' data_type requires data to be stored in 'int32_data'.");
    break;
  case TensorProto::UINT8:
  case TensorProto::INT8:
  case TensorProto::UINT16:
  case TensorProto::INT16:
  case TensorProto::BOOL:
  case TensorProto::FLOAT16:
  case TensorProto::BFLOAT16:
  case TensorProto::FLOAT8E4M3FN:
  case TensorProto::FLOAT8E4M3FNUZ:
  case TensorProto::FLOAT8E5M2:
  case TensorProto::FLOAT8E5M2FNUZ:
  case TensorProto::FLOAT8E8M0:
  case TensorProto::FLOAT6E2M3:
  case TensorProto::FLOAT6E3M2:
    EXT_ENFORCE_INVALID(has_int32, "TensorProto '", tensor.name(),
                        "' data_type requires data to be stored in 'int32_data'.");
    // These types are not packed: each element occupies one int32_data entry.
    EXT_ENFORCE_INVALID(static_cast<int64_t>(tensor.int32_data().size()) >= nelem, "TensorProto '",
                        tensor.name(), "' int32_data size (", tensor.int32_data().size(),
                        ") is too small for the declared shape (", nelem,
                        " int32 values required).");
    if (tensor.data_type() == TensorProto::FLOAT6E2M3 ||
        tensor.data_type() == TensorProto::FLOAT6E3M2) {
      for (const auto value : tensor.int32_data()) {
        EXT_ENFORCE_INVALID(value >= 0 && value <= 0x3F, "TensorProto '", tensor.name(),
                            "' FLOAT6 int32_data values must use only bits 0-5.");
      }
    }
    break;
  case TensorProto::UINT4:
  case TensorProto::INT4:
  case TensorProto::FLOAT4E2M1: {
    EXT_ENFORCE_INVALID(has_int32, "TensorProto '", tensor.name(),
                        "' data_type requires data to be stored in 'int32_data'.");
    // Each int32 packs 8 4-bit elements.
    const int64_t expected_int32s = (nelem + 7) / 8;
    EXT_ENFORCE_INVALID(static_cast<int64_t>(tensor.int32_data().size()) >= expected_int32s,
                        "TensorProto '", tensor.name(), "' int32_data size (",
                        tensor.int32_data().size(),
                        ") is too small for the declared shape and packed type (", expected_int32s,
                        " int32 values required).");
    break;
  }
  case TensorProto::UINT2:
  case TensorProto::INT2: {
    EXT_ENFORCE_INVALID(has_int32, "TensorProto '", tensor.name(),
                        "' data_type requires data to be stored in 'int32_data'.");
    // Each int32 packs 16 2-bit elements.
    const int64_t expected_int32s = (nelem + 15) / 16;
    EXT_ENFORCE_INVALID(static_cast<int64_t>(tensor.int32_data().size()) >= expected_int32s,
                        "TensorProto '", tensor.name(), "' int32_data size (",
                        tensor.int32_data().size(),
                        ") is too small for the declared shape and packed type (", expected_int32s,
                        " int32 values required).");
    break;
  }
  default:
    EXT_THROW_INVALID("TensorProto '", tensor.name(), "' has an unrecognized data_type (",
                      static_cast<int>(tensor.data_type()), ").");
  }
}

void VerifySparseTensor(const SparseTensorProto &sparse_tensor) {
  const TensorProto &values = sparse_tensor.values();
  EXT_ENFORCE_INVALID(!values.name().empty(),
                      "SparseTensorProto 'values' must have a non-empty name.");
  VerifyTensor(values);

  const TensorProto &indices = sparse_tensor.indices();
  VerifyTensor(indices);
  EXT_ENFORCE_INVALID(indices.data_type() == TensorProto::INT64, "SparseTensorProto '",
                      values.name(), "' indices must use data_type INT64.");
}

void VerifyAttribute(const AttributeProto &attribute, bool in_function_body,
                     const std::unordered_set<std::string> &scope) {
  VerifyAttribute(/*struct_types=*/nullptr, attribute, in_function_body, scope);
}

void VerifyAttribute(const StructTypeCatalogue *struct_types, const AttributeProto &attribute,
                     bool in_function_body, const std::unordered_set<std::string> &scope) {
  EXT_ENFORCE_INVALID(!attribute.name().empty(),
                      "AttributeProto is missing a non-empty 'name' field.");

  if (!attribute.ref_attr_name().empty()) {
    EXT_ENFORCE_INVALID(in_function_body, "AttributeProto '", attribute.name(),
                        "' uses 'ref_attr_name' outside of a function body, which is not allowed.");
    // A reference attribute carries no data of its own; nothing further to check.
    return;
  }

  const int num_set =
      static_cast<int>(attribute.has_f()) + static_cast<int>(attribute.has_i()) +
      static_cast<int>(attribute.has_s()) + static_cast<int>(attribute.has_t()) +
      static_cast<int>(attribute.has_g()) + static_cast<int>(attribute.has_sparse_tensor()) +
      static_cast<int>(attribute.has_tp()) + static_cast<int>(!attribute.floats().empty()) +
      static_cast<int>(!attribute.ints().empty()) + static_cast<int>(!attribute.strings().empty()) +
      static_cast<int>(!attribute.tensors().empty()) +
      static_cast<int>(!attribute.sparse_tensors().empty()) +
      static_cast<int>(!attribute.graphs().empty()) +
      static_cast<int>(!attribute.type_protos().empty());
  EXT_ENFORCE_INVALID(num_set <= 1, "AttributeProto '", attribute.name(),
                      "' must set at most one value field, found ", num_set, ".");

  switch (attribute.type()) {
  case AttributeProto::FLOAT:
    EXT_ENFORCE_INVALID(attribute.has_f(), "AttributeProto '", attribute.name(),
                        "' has type FLOAT but 'f' is not set.");
    break;
  case AttributeProto::INT:
    EXT_ENFORCE_INVALID(attribute.has_i(), "AttributeProto '", attribute.name(),
                        "' has type INT but 'i' is not set.");
    break;
  case AttributeProto::STRING:
    EXT_ENFORCE_INVALID(attribute.has_s(), "AttributeProto '", attribute.name(),
                        "' has type STRING but 's' is not set.");
    break;
  case AttributeProto::TENSOR:
    EXT_ENFORCE_INVALID(attribute.has_t(), "AttributeProto '", attribute.name(),
                        "' has type TENSOR but 't' is not set.");
    VerifyTensor(attribute.t());
    break;
  case AttributeProto::GRAPH:
    EXT_ENFORCE_INVALID(attribute.has_g(), "AttributeProto '", attribute.name(),
                        "' has type GRAPH but 'g' is not set.");
    VerifyGraph(struct_types, attribute.g(), /*is_main_graph=*/false, in_function_body, &scope);
    break;
  case AttributeProto::SPARSE_TENSOR:
    EXT_ENFORCE_INVALID(attribute.has_sparse_tensor(), "AttributeProto '", attribute.name(),
                        "' has type SPARSE_TENSOR but 'sparse_tensor' is not set.");
    VerifySparseTensor(attribute.sparse_tensor());
    break;
  case AttributeProto::TYPE_PROTO:
    EXT_ENFORCE_INVALID(attribute.has_tp(), "AttributeProto '", attribute.name(),
                        "' has type TYPE_PROTO but 'tp' is not set.");
    if (struct_types != nullptr) {
      struct_types->ValidateType(attribute.tp());
    }
    break;
  case AttributeProto::FLOATS:
  case AttributeProto::INTS:
  case AttributeProto::STRINGS:
    // An empty repeated value is a valid (if unusual) attribute value.
    break;
  case AttributeProto::TYPE_PROTOS:
    if (struct_types != nullptr) {
      for (const auto &type : attribute.type_protos()) {
        struct_types->ValidateType(type);
      }
    }
    break;
  case AttributeProto::TENSORS:
    for (const auto &t : attribute.tensors()) {
      VerifyTensor(t);
    }
    break;
  case AttributeProto::SPARSE_TENSORS:
    for (const auto &t : attribute.sparse_tensors()) {
      VerifySparseTensor(t);
    }
    break;
  case AttributeProto::GRAPHS:
    for (const auto &g : attribute.graphs()) {
      VerifyGraph(struct_types, g, /*is_main_graph=*/false, in_function_body, &scope);
    }
    break;
  case AttributeProto::UNDEFINED:
  default:
    EXT_THROW_INVALID("AttributeProto '", attribute.name(), "' has an unrecognized or unset type.");
  }
}

void VerifyNode(const NodeProto &node, bool in_function_body,
                const std::unordered_set<std::string> &scope) {
  VerifyNode(/*struct_types=*/nullptr, node, in_function_body, scope);
}

void VerifyNode(const StructTypeCatalogue *struct_types, const NodeProto &node,
                bool in_function_body, const std::unordered_set<std::string> &scope) {
  EXT_ENFORCE_INVALID(!node.op_type().empty(), "NodeProto '", node.name(),
                      "' is missing a non-empty 'op_type'.");
  EXT_ENFORCE_INVALID(!(node.ref_input().empty() && node.ref_output().empty()),
                      "NodeProto (name: ", node.name(), ", op_type: ", node.op_type(),
                      ") has zero input and zero output.");

  std::unordered_set<std::string> seen_attr_names;
  for (const auto &attr : node.attribute()) {
    EXT_ENFORCE_INVALID(!attr.name().empty(), "NodeProto '", node.name(),
                        "' has an attribute without a name.");
    EXT_ENFORCE_INVALID(seen_attr_names.insert(ToStdString(attr.name())).second, "NodeProto '",
                        node.name(), "' has attribute '", attr.name(), "' more than once.");
    VerifyAttribute(struct_types, attr, in_function_body, scope);
  }
}

namespace {

template <typename T>
bool SamePersistentData(const utils::RepeatedField<T> &left, const utils::RepeatedField<T> &right) {
  return left.size() == right.size() &&
         (left.empty() || std::memcmp(left.data(), right.data(), left.size() * sizeof(T)) == 0);
}

bool SamePersistentConstant(const TensorProto &left, const TensorProto &right) {
  if (left.string_data().size() != right.string_data().size()) {
    return false;
  }
  for (size_t i = 0; i < left.string_data().size(); ++i) {
    if (left.string_data(i) != right.string_data(i)) {
      return false;
    }
  }
  return left.data_type() == right.data_type() && SamePersistentData(left.dims(), right.dims()) &&
         left.raw_data() == right.raw_data() &&
         SamePersistentData(left.float_data(), right.float_data()) &&
         SamePersistentData(left.double_data(), right.double_data()) &&
         SamePersistentData(left.int32_data(), right.int32_data()) &&
         SamePersistentData(left.int64_data(), right.int64_data()) &&
         SamePersistentData(left.uint64_data(), right.uint64_data());
}

bool CompatiblePersistentStruct(const StructTypeCatalogue &catalogue, const StructTypeProto &left,
                                const StructTypeProto &right, uint32_t depth);

bool CompatiblePersistentType(const StructTypeCatalogue &catalogue, const TypeProto &left,
                              const TypeProto &right, uint32_t depth) {
  if (depth > kMaxStructTypeDepth || left.value_case() != right.value_case()) {
    return false;
  }
  if (left.has_tensor_type()) {
    const auto &a = left.tensor_type();
    const auto &b = right.tensor_type();
    if (a.elem_type() != b.elem_type()) {
      return false;
    }
    for (const auto *tensor : {&a, &b}) {
      for (const auto &dim : tensor->shape().dim()) {
        if (dim.has_dim_value() && dim.dim_value() < 0) {
          return false;
        }
      }
    }
    if (!a.has_shape() || !b.has_shape()) {
      return true;
    }
    if (a.shape().dim_size() != b.shape().dim_size()) {
      return false;
    }
    for (size_t i = 0; i < a.shape().dim().size(); ++i) {
      if (a.shape().dim(i).has_dim_value() && b.shape().dim(i).has_dim_value() &&
          a.shape().dim(i).dim_value() != b.shape().dim(i).dim_value()) {
        return false;
      }
    }
    return true;
  }
  if (left.has_sequence_type()) {
    return CompatiblePersistentType(catalogue, left.sequence_type().elem_type(),
                                    right.sequence_type().elem_type(), depth + 1);
  }
  if (!left.has_struct_type()) {
    return false;
  }
  return CompatiblePersistentStruct(catalogue, left.struct_type(), right.struct_type(), depth + 1);
}

bool CompatiblePersistentStruct(const StructTypeCatalogue &catalogue, const StructTypeProto &left,
                                const StructTypeProto &right, uint32_t depth) {
  if (depth > kMaxStructTypeDepth) {
    return false;
  }
  const auto &a = catalogue.Resolve(left);
  const auto &b = catalogue.Resolve(right);
  // Catalogue identities describe formats, not just coincidentally equal byte sizes.
  if (a.has_type_id() || b.has_type_id()) {
    if (!a.has_type_id() || !b.has_type_id() || a.type_id() != b.type_id()) {
      return false;
    }
    if (&a == &b) {
      return true;
    }
  }
  if (a.has_decoder() || a.has_encoder() || b.has_decoder() || b.has_encoder()) {
    // Codec-bearing formats require a stable catalogue identity.
    return false;
  }
  if (a.kind_case() != b.kind_case()) {
    return false;
  }
  if (a.kind_case() == StructTypeProto::KIND_NOT_SET) {
    return true;
  }
  if (a.has_array()) {
    return a.array().dimension() == b.array().dimension() &&
           CompatiblePersistentType(catalogue, a.array().element_type(), b.array().element_type(),
                                    depth + 1);
  }
  if (a.has_bit_packing()) {
    const auto &ap = a.bit_packing();
    const auto &bp = b.bit_packing();
    if (ap.dimension() != bp.dimension() || ap.component_size() != bp.component_size()) {
      return false;
    }
    for (size_t i = 0; i < ap.component().size(); ++i) {
      if (ap.component(i).name() != bp.component(i).name() ||
          ap.component(i).bit_width() != bp.component(i).bit_width()) {
        return false;
      }
    }
    return true;
  }
  if (!a.has_structure() || a.structure().field_size() != b.structure().field_size()) {
    return false;
  }
  for (size_t i = 0; i < a.structure().field().size(); ++i) {
    const auto &af = a.structure().field(i);
    const auto &bf = b.structure().field(i);
    if (af.name() != bf.name() || af.content_case() != bf.content_case()) {
      return false;
    }
    if (af.has_type() && !CompatiblePersistentType(catalogue, af.type(), bf.type(), depth + 1)) {
      return false;
    }
    if (af.has_constant() && !SamePersistentConstant(af.constant(), bf.constant())) {
      return false;
    }
  }
  return true;
}

const TypeProto &PersistentIOType(const utils::RepeatedProtoField<ValueInfoProto> &values,
                                  const utils::OptionalString &name) {
  if (!name.empty()) {
    for (const auto &value : values) {
      if (value.name() == name && value.has_type()) {
        return value.type();
      }
    }
  }
  Invalid("Persistent binding requires an exact existing typed graph input/output name; "
          "partial field paths are unsupported.");
}

/** Counts references to bound root inputs, excluding names defined in nested graph scopes. */
void CountPersistentInputUses(const GraphProto &graph,
                              std::unordered_map<std::string, size_t> &uses,
                              std::unordered_set<std::string> &shadowed, bool is_root = false) {
  std::vector<std::string> shadowed_here;
  if (!is_root) {
    const auto shadow = [&](const auto &name) {
      const auto key = ToStdString(name);
      if (uses.count(key) != 0 && shadowed.insert(key).second) {
        shadowed_here.push_back(key);
      }
    };
    for (const auto &input : graph.input()) {
      shadow(input.name());
    }
    for (const auto &initializer : graph.initializer()) {
      shadow(initializer.name());
    }
    for (const auto &initializer : graph.sparse_initializer()) {
      shadow(initializer.values().name());
    }
    for (const auto &initializer : graph.extended_initializer()) {
      shadow(initializer.name());
    }
    for (const auto &node : graph.node()) {
      for (const auto &output : node.output()) {
        shadow(output);
      }
    }
  }

  const auto count_use = [&](const auto &name) {
    const auto key = ToStdString(name);
    const auto found = uses.find(key);
    if (found != uses.end() && shadowed.count(key) == 0) {
      ++found->second;
    }
  };
  for (const auto &node : graph.node()) {
    for (const auto &input : node.input()) {
      count_use(input);
    }
    for (const auto &attribute : node.attribute()) {
      if (attribute.has_g()) {
        CountPersistentInputUses(attribute.g(), uses, shadowed);
      }
      for (const auto &nested : attribute.graphs()) {
        CountPersistentInputUses(nested, uses, shadowed);
      }
    }
  }
  for (const auto &output : graph.output()) {
    count_use(output.name());
  }
  for (const auto &name : shadowed_here) {
    shadowed.erase(name);
  }
}

} // namespace

void ValidatePersistentType(const StructTypeCatalogue &catalogue, const TypeProto &type) {
  Walk walk;
  walk.catalogue = &catalogue;
  walk.persistent = true;
  ValidateTypeProto(walk, type);
}

void ValidatePersistentStructType(const StructTypeCatalogue &catalogue,
                                  const StructTypeProto &type) {
  Walk walk;
  walk.catalogue = &catalogue;
  walk.persistent = true;
  ValidateStructType(walk, type,
                     type.has_type_id() ? StructRole::kDeclaration : StructRole::kNested);
}

bool CompatiblePersistentTypes(const StructTypeCatalogue &catalogue, const TypeProto &left,
                               const TypeProto &right) {
  catalogue.ValidateType(left);
  catalogue.ValidateType(right);
  return CompatiblePersistentType(catalogue, left, right, 0);
}

bool CompatiblePersistentStructTypes(const StructTypeCatalogue &catalogue,
                                     const StructTypeProto &left, const StructTypeProto &right) {
  Walk walk;
  walk.catalogue = &catalogue;
  ValidateStructType(walk, left,
                     left.has_type_id() ? StructRole::kDeclaration : StructRole::kNested);
  ValidateStructType(walk, right,
                     right.has_type_id() ? StructRole::kDeclaration : StructRole::kNested);
  return CompatiblePersistentStruct(catalogue, left, right, 0);
}

void VerifyPersistentBindings(const StructTypeCatalogue *struct_types, const GraphProto &graph,
                              bool is_main_graph) {
  if (graph.persistent_bindings().empty()) {
    return;
  }
  if (!is_main_graph) {
    Invalid("Persistent bindings are supported only on the model root graph, not subgraphs.");
  }
  const StructTypeCatalogue empty_catalogue;
  const auto &catalogue = struct_types == nullptr ? empty_catalogue : *struct_types;
  const auto &bindings = graph.persistent_bindings();
  for (size_t i = 0; i < bindings.size(); ++i) {
    const auto &binding = bindings[i];
    const auto &input = PersistentIOType(graph.input(), binding.input_name());
    const auto &output = PersistentIOType(graph.output(), binding.output_name());
    ValidatePersistentType(catalogue, input);
    ValidatePersistentType(catalogue, output);
    if (!CompatiblePersistentTypes(catalogue, input, output)) {
      Invalid("Persistent binding requires compatible tensor/struct/sequence types and declared "
              "dimensions.");
    }
    for (size_t j = 0; j < i; ++j) {
      if (bindings[j].input_name() == binding.input_name())
        Invalid("Persistent bindings have duplicate input names.");
      if (bindings[j].output_name() == binding.output_name())
        Invalid("Persistent bindings have duplicate output names.");
    }
  }
  VerifyPersistentInputUses(graph);
}

void VerifyPersistentInputUses(const GraphProto &graph) {
  const auto &bindings = graph.persistent_bindings();
  if (bindings.empty()) {
    return;
  }
  std::unordered_map<std::string, size_t> uses;
  uses.reserve(bindings.size());
  for (const auto &binding : bindings) {
    uses.emplace(ToStdString(binding.input_name()), 0);
  }
  std::unordered_set<std::string> shadowed;
  CountPersistentInputUses(graph, uses, shadowed, /*is_root=*/true);
  for (const auto &binding : bindings) {
    const auto name = ToStdString(binding.input_name());
    const auto count = uses.at(name);
    if (count == 0) {
      Invalid("Persistent input '" + name + "' must be used at least once; found 0 value-uses.");
    }
  }
}

void VerifyGraph(const GraphProto &graph, bool is_main_graph, bool in_function_body,
                 const std::unordered_set<std::string> *outer_scope) {
  VerifyGraph(/*struct_types=*/nullptr, graph, is_main_graph, in_function_body, outer_scope);
}

void VerifyGraph(const StructTypeCatalogue *struct_types, const GraphProto &graph,
                 bool is_main_graph, bool in_function_body,
                 const std::unordered_set<std::string> *outer_scope) {
  VerifyPersistentBindings(struct_types, graph, is_main_graph && !in_function_body);
  const StructTypeCatalogue empty_catalogue;
  const StructTypeCatalogue &catalogue = struct_types == nullptr ? empty_catalogue : *struct_types;
  std::unordered_set<std::string> defined;
  if (outer_scope != nullptr) {
    defined = *outer_scope;
  }
  std::unordered_set<std::string> locally_defined;

  const auto verify_value_type = [struct_types](const ValueInfoProto &value_info) {
    if (struct_types != nullptr && value_info.has_type()) {
      struct_types->ValidateType(value_info.type());
    }
  };
  const auto register_initializer = [&](const auto &initializer_name) {
    const std::string name = ToStdString(initializer_name);
    EXT_ENFORCE_INVALID(outer_scope == nullptr || outer_scope->count(name) == 0, "Graph '",
                        graph.name(), "' initializer '", name,
                        "' shadows a value from an outer graph scope.");
    defined.insert(name);
    locally_defined.insert(name);
  };

  for (const auto &value_info : graph.input()) {
    VerifyValueInfo(value_info, is_main_graph);
    verify_value_type(value_info);
    EXT_ENFORCE_INVALID(defined.insert(ToStdString(value_info.name())).second, "Graph '",
                        graph.name(), "' has input '", value_info.name(),
                        "' defined more than once (SSA violation).");
    locally_defined.insert(ToStdString(value_info.name()));
  }

  std::unordered_set<std::string> initializer_names;
  for (const auto &init : graph.initializer()) {
    EXT_ENFORCE_INVALID(!init.name().empty(), "Graph '", graph.name(),
                        "' has an initializer without a name.");
    EXT_ENFORCE_INVALID(initializer_names.insert(ToStdString(init.name())).second, "Graph '",
                        graph.name(), "' initializer '", init.name(), "' is not unique.");
    register_initializer(init.name());
    VerifyTensor(init);
  }
  for (const auto &sparse_init : graph.sparse_initializer()) {
    const auto &name = sparse_init.values().name();
    EXT_ENFORCE_INVALID(!name.empty(), "Graph '", graph.name(),
                        "' has a sparse initializer without a name.");
    EXT_ENFORCE_INVALID(initializer_names.insert(ToStdString(name)).second, "Graph '", graph.name(),
                        "' sparse initializer '", name,
                        "' is not unique across initializers and sparse_initializers.");
    register_initializer(name);
    VerifySparseTensor(sparse_init);
  }
  for (const auto &initializer : graph.extended_initializer()) {
    EXT_ENFORCE_INVALID(initializer.has_value(), "Graph '", graph.name(),
                        "' has an extended initializer without a payload.");
    EXT_ENFORCE_INVALID(!initializer.name().empty() &&
                            initializer_names.insert(ToStdString(initializer.name())).second,
                        "Graph '", graph.name(),
                        "' has an empty or duplicate extended initializer name.");
    register_initializer(initializer.name());
    if (initializer.has_encoded_value()) {
      catalogue.ValidateEncodedValue(initializer.encoded_value(), struct_types != nullptr);
      continue;
    }
    if (initializer.has_view() || initializer.has_chart()) {
      EXT_ENFORCE_INVALID(
          std::none_of(graph.input().begin(), graph.input().end(),
                       [&](const auto &input) { return input.name() == initializer.name(); }),
          "Graph '", graph.name(), "' uses view or chart '", initializer.name(),
          "' as the default value of an input.");
      if (initializer.has_view())
        catalogue.ValidateView(initializer.view(), struct_types != nullptr, &graph);
      else
        catalogue.ValidateChart(initializer.chart(), struct_types != nullptr, &graph);
      continue;
    }
    const auto &cache = initializer.paged_cache();
    const auto input = std::find_if(graph.input().begin(), graph.input().end(),
                                    [&](const auto &vi) { return vi.name() == cache.name(); });
    catalogue.ValidatePagedCache(cache, struct_types != nullptr,
                                 struct_types && input != graph.input().end() && input->has_type()
                                     ? &input->type()
                                     : nullptr);
  }

  for (const auto &node : graph.node()) {
    for (const auto &input : node.input()) {
      if (input.empty()) {
        continue; // Explicit optional input left unset.
      }
      EXT_ENFORCE_INVALID(defined.count(ToStdString(input)) > 0, "Graph '", graph.name(),
                          "': node '", node.name(), "' (op_type '", node.op_type(), "') consumes '",
                          input, "' before it is produced; nodes must be topologically sorted.");
    }

    VerifyNode(struct_types, node, in_function_body, defined);

    for (const auto &output : node.output()) {
      if (output.empty()) {
        continue; // Explicit optional output left unset.
      }
      EXT_ENFORCE_INVALID(defined.insert(ToStdString(output)).second, "Graph '", graph.name(),
                          "' output '", output, "' is produced more than once (SSA violation).");
      locally_defined.insert(ToStdString(output));
    }
  }

  for (const auto &value_info : graph.value_info()) {
    verify_value_type(value_info);
  }

  for (const auto &value_info : graph.output()) {
    VerifyValueInfo(value_info, is_main_graph);
    verify_value_type(value_info);
    EXT_ENFORCE_INVALID(locally_defined.count(ToStdString(value_info.name())) > 0, "Graph '",
                        graph.name(), "' output '", value_info.name(),
                        "' is not produced by any node, input, or initializer in this graph.");
  }
}

void VerifyFunction(const FunctionProto &function) {
  VerifyFunction(/*struct_types=*/nullptr, function);
}

void VerifyFunction(const StructTypeCatalogue *struct_types, const FunctionProto &function) {
  EXT_ENFORCE_INVALID(!function.name().empty(),
                      "FunctionProto is missing a non-empty 'name' field.");

  std::unordered_set<std::string> opsets, declared_attributes;
  for (const auto &opset : function.opset_import()) {
    EXT_ENFORCE_INVALID(opset.version() > 0, "FunctionProto '", function.name(),
                        "' has a non-positive opset version.");
    EXT_ENFORCE_INVALID(opsets.insert(NormaliseDomain(opset.domain())).second, "FunctionProto '",
                        function.name(), "' has a duplicate opset import for domain '",
                        opset.domain(), "'.");
  }
  for (const auto &attribute : function.attribute())
    declared_attributes.insert(ToStdString(attribute));
  for (const auto &attribute : function.attribute_proto())
    declared_attributes.insert(ToStdString(attribute.name()));
  // Keeps verification-only map instantiations out of the shared library's public symbols.
  struct ReferenceType {
    AttributeProto::AttributeType type;
  };
  std::unordered_map<std::string, ReferenceType> reference_types;
  const auto verify_imports_and_references = [&](const auto &self, const NodeProto &node) -> void {
    EXT_ENFORCE_INVALID(opsets.count(NormaliseDomain(node.domain())) > 0, "FunctionProto '",
                        function.name(), "': operator '", node.op_type(), "' uses domain '",
                        node.domain(), "' without an opset import.");
    for (const auto &attribute : node.attribute()) {
      if (!attribute.ref_attr_name().empty()) {
        const std::string reference = ToStdString(attribute.ref_attr_name());
        EXT_ENFORCE_INVALID(declared_attributes.count(reference) > 0, "FunctionProto '",
                            function.name(), "': attribute reference '", reference,
                            "' is not declared.");
        const auto [it, inserted] =
            reference_types.emplace(reference, ReferenceType{attribute.type()});
        EXT_ENFORCE_INVALID(inserted || it->second.type == attribute.type(), "FunctionProto '",
                            function.name(), "': attribute reference '", reference,
                            "' has inconsistent types.");
      }
      if (attribute.has_g())
        for (const auto &nested : attribute.g().node())
          self(self, nested);
      for (const auto &graph : attribute.graphs())
        for (const auto &nested : graph.node())
          self(self, nested);
    }
  };

  std::unordered_set<std::string> defined;
  for (const auto &input : function.input()) {
    EXT_ENFORCE_INVALID(!input.empty(), "FunctionProto '", function.name(),
                        "' has an empty input name.");
    EXT_ENFORCE_INVALID(defined.insert(ToStdString(input)).second, "FunctionProto '",
                        function.name(), "' input '", input, "' is declared more than once.");
  }

  for (const auto &node : function.node()) {
    for (const auto &input : node.input()) {
      if (input.empty()) {
        continue;
      }
      EXT_ENFORCE_INVALID(defined.count(ToStdString(input)) > 0, "FunctionProto '", function.name(),
                          "': node '", node.name(), "' consumes '", input,
                          "' before it is produced; nodes must be topologically sorted.");
    }

    VerifyNode(struct_types, node, /*in_function_body=*/true, defined);
    verify_imports_and_references(verify_imports_and_references, node);

    for (const auto &output : node.output()) {
      if (output.empty()) {
        continue;
      }
      EXT_ENFORCE_INVALID(defined.insert(ToStdString(output)).second, "FunctionProto '",
                          function.name(), "' output '", output, "' is produced more than once.");
    }
  }

  for (const auto &output : function.output()) {
    EXT_ENFORCE_INVALID(defined.count(ToStdString(output)) > 0, "FunctionProto '", function.name(),
                        "' output '", output,
                        "' is not produced by any node or declared as an input.");
  }

  if (struct_types != nullptr) {
    for (const auto &value_info : function.value_info()) {
      if (value_info.has_type()) {
        struct_types->ValidateType(value_info.type());
      }
    }
  }
}

void VerifyModel(const ModelProto &model) {
  EXT_ENFORCE_INVALID(model.has_graph(), "ModelProto is missing its 'graph' field.");
  EXT_ENFORCE_INVALID(!model.ref_opset_import().empty(),
                      "ModelProto must import at least one operator set.");

  std::unordered_set<std::string> opset_domains;
  for (const auto &opset : model.opset_import()) {
    EXT_ENFORCE_INVALID(opset_domains.insert(ToStdString(opset.domain())).second, "ModelProto",
                        " imports domain '", opset.domain(), "' more than once.");
  }

  StructTypeCatalogue struct_types;
  struct_types.Build(model);

  VerifyGraph(&struct_types, model.graph(), /*is_main_graph=*/true,
              /*in_function_body=*/false, /*outer_scope=*/nullptr);

  std::unordered_set<std::string> function_ids;
  for (const auto &function : model.functions()) {
    VerifyFunction(&struct_types, function);
    const std::string id = onnx_light_helpers::MakeString(function.domain(), "::", function.name(),
                                                          "::", function.overload());
    EXT_ENFORCE_INVALID(function_ids.insert(id).second, "ModelProto declares function '", id,
                        "' more than once.");
  }
}

void VerifyPipeline(const PipelineProto &pipeline) {
  EXT_ENFORCE_INVALID(pipeline.has_prefill(),
                      "PipelineProto is missing its required 'prefill' model.");

  VerifyModel(pipeline.prefill());
  if (pipeline.has_embedding())
    VerifyModel(pipeline.embedding());
  if (pipeline.has_encoder())
    VerifyModel(pipeline.encoder());
  if (pipeline.has_decode())
    VerifyModel(pipeline.decode());

  if (pipeline.has_encoder()) {
    const StructTypeCatalogue no_structs;
    const auto verify_connections = [&](const ModelProto &model, const char *stage) {
      std::unordered_map<std::string_view, const TypeProto *> inputs;
      for (const auto &input : model.graph().input())
        inputs.emplace(input.name().sv(), &input.type());
      for (const auto &output : pipeline.encoder().graph().output()) {
        const auto input = inputs.find(output.name().sv());
        if (input == inputs.end())
          continue;
        const TypeProto &type = output.type();
        EXT_ENFORCE_INVALID(
            type.has_tensor_type() && type.tensor_type().elem_type() != TensorProto::STRING &&
                CompatiblePersistentType(no_structs, type, *input->second, 0),
            "PipelineProto: incompatible encoder output '", output.name(), "' for ", stage,
            " input: expected matching tensor element type, rank, and fixed dimensions.");
      }
    };
    verify_connections(pipeline.prefill(), "prefill");
    if (pipeline.has_decode())
      verify_connections(pipeline.decode(), "decode");
  }

  EXT_ENFORCE_INVALID(!pipeline.has_max_new_tokens() || pipeline.ref_max_new_tokens() >= 0,
                      "PipelineProto max_new_tokens must be nonnegative.");
  EXT_ENFORCE_INVALID(!pipeline.has_temperature() || (std::isfinite(pipeline.ref_temperature()) &&
                                                      pipeline.ref_temperature() >= 0),
                      "PipelineProto temperature must be finite and nonnegative.");
  EXT_ENFORCE_INVALID(!pipeline.has_seed() || pipeline.ref_seed() >= 0,
                      "PipelineProto seed must be nonnegative.");
  for (int64_t id : pipeline.eos_token_ids())
    EXT_ENFORCE_INVALID(id >= 0, "PipelineProto eos_token_ids must be nonnegative; got ", id, ".");
  EXT_ENFORCE_INVALID(!pipeline.has_pad_token_id() || pipeline.ref_pad_token_id() >= 0,
                      "PipelineProto pad_token_id must be nonnegative.");
  EXT_ENFORCE_INVALID(!pipeline.has_top_k() || pipeline.ref_top_k() >= 0,
                      "PipelineProto top_k must be nonnegative.");
  EXT_ENFORCE_INVALID(!pipeline.has_top_p() ||
                          (std::isfinite(pipeline.ref_top_p()) && pipeline.ref_top_p() > 0 &&
                           pipeline.ref_top_p() <= 1),
                      "PipelineProto top_p must be finite and in the interval (0, 1].");

  std::unordered_set<std::string> metadata_keys;
  for (const StringStringEntryProto &entry : pipeline.metadata_props()) {
    const std::string key = ToStdString(entry.key());
    EXT_ENFORCE_INVALID(!key.empty(), "PipelineProto metadata keys must not be empty.");
    EXT_ENFORCE_INVALID(metadata_keys.insert(key).second, "PipelineProto metadata key '", key,
                        "' is declared more than once.");
  }
}

} // namespace ONNX_LIGHT_NAMESPACE
