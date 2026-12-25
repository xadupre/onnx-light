#pragma once

#include "binary_stream.h"
#include "serialize_options.h"
#include "simple_span.h"
#include "simple_string.h"
#include "visibility.h"
#include <functional>
#include <map>
#include <sstream>
#include <type_traits>
#include <utility>

namespace onnx_light::proto_default_detail {

/// Returns a const reference to a default-constructed instance of T.
/// Uses a template to defer instantiation until the type is complete.
template <typename T> inline const T &default_proto_instance() {
  static const T instance{};
  return instance;
}

} // namespace onnx_light::proto_default_detail

namespace onnx_light::proto_oneof_detail {

/// Resets the backing fields without variadic macro dispatch (MSVC's legacy preprocessor).
template <typename... Fields> inline void reset_fields(Fields &...fields) { (fields.reset(), ...); }

} // namespace onnx_light::proto_oneof_detail

namespace onnx_light::proto_serialization_detail {

enum class ProtoId : uint16_t {
  StringStringEntryProto = 1,
  IntIntListEntryProto,
  TensorAnnotation,
  DeviceConfigurationProto,
  SimpleShardedDimProto,
  ShardedDimProto,
  ShardingSpecProto,
  NodeDeviceConfigurationProto,
  OperatorSetIdProto,
  TensorShapeProto,
  Dimension,
  TensorProto,
  Segment,
  SparseTensorProto,
  TypeProto,
  Tensor,
  SparseTensor,
  Sequence,
  Optional,
  Map,
  Opaque,
  AffineLayoutProto,
  StructTypeProto,
  Structure,
  Field,
  BitPacking,
  Component,
  Array,
  EncodedValueProto,
  PagedCacheBlockProto,
  PagedCacheProto,
  ValueInfoProto,
  AttributeProto,
  NodeProto,
  PersistentBindingProto,
  GraphProto,
  FunctionProto,
  ModelProto,
  PipelineProto,
  SequenceProto,
  MapProto,
  OptionalProto,
  LocalRewritingProto,
  RewritingProto,
  ExtendedInitializerProto,
  MoveNodeProto,
  ViewBlockProto,
  ViewProto,
  ChartProto,
  ViewTypeProto,
  ChartTypeProto,
};

} // namespace onnx_light::proto_serialization_detail

#define FIELD_VARINT 0
#define FIELD_FIXED64 1
#define FIELD_FIXED_SIZE 2
#define FIELD_FIXED32 5 // deprecated value but used in old files

#if defined(_MSC_VER)
#define ONNX_LIGHT_NOINLINE __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
#define ONNX_LIGHT_NOINLINE __attribute__((noinline))
#else
#define ONNX_LIGHT_NOINLINE
#endif

/** Serialization/parsing core declaration macro for generated proto classes. */
#define SERIALIZATION_METHOD()                                                                     \
  using ProtoAdapterBase::ParseFromStream;                                                         \
  using ProtoAdapterBase::SerializeSize;                                                           \
  using ProtoAdapterBase::SerializeToString;                                                       \
  using ProtoAdapterBase::SerializeToStream;                                                       \
  SerializeSizeResult SerializeSize(utils::BinaryWriteStream &stream, SerializeOptions &opts)      \
      const;                                                                                       \
  bool ParseFromStream(utils::BinaryStream &stream, ParseOptions &options);                        \
  void SerializeToStream(utils::BinaryWriteStream &stream, SerializeOptions &options) const;       \
  void PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const;

/** Macro for beginning a generated proto class with a default constructor. */
#define BEGIN_PROTO(cls, doc)                                                                      \
  class ONNX_LIGHT_PROTO_API cls : public ProtoMessageAdapter<cls> {                               \
  public:                                                                                          \
    using ProtoAdapterBase = ProtoMessageAdapter<cls>;                                             \
    static inline constexpr uint16_t proto_id =                                                    \
        static_cast<uint16_t>(onnx_light::proto_serialization_detail::ProtoId::cls);               \
    static inline constexpr const char *DOC = doc;                                                 \
    explicit inline cls() {}                                                                       \
    /** Resets this message to default state (protobuf compat). */                                 \
    inline void Clear() {                                                                          \
      this->~cls();                                                                                \
      new (this) cls();                                                                            \
    }                                                                                              \
    void CopyFrom(const cls &proto);                                                               \
    /** Compares all fields, including presence and floating-point bits, without serialization. */ \
    /** Sets difference to the first mismatched field path and reason, or clears it on equality.   \
     */                                                                                            \
    bool Equals(const cls &other, std::string *difference = nullptr) const;

/** Macro for beginning a generated proto class without adding a default constructor. */
#define BEGIN_PROTO_NOINIT(cls, doc)                                                               \
  class ONNX_LIGHT_PROTO_API cls : public ProtoMessageAdapter<cls> {                               \
  public:                                                                                          \
    using ProtoAdapterBase = ProtoMessageAdapter<cls>;                                             \
    static inline constexpr uint16_t proto_id =                                                    \
        static_cast<uint16_t>(onnx_light::proto_serialization_detail::ProtoId::cls);               \
    static inline constexpr const char *DOC = doc;                                                 \
    void CopyFrom(const cls &proto);                                                               \
    /** Compares all fields, including presence and floating-point bits, without serialization. */ \
    /** Sets difference to the first mismatched field path and reason, or clears it on equality.   \
     */                                                                                            \
    bool Equals(const cls &other, std::string *difference = nullptr) const;

/** Macro for ending a generated proto class and injecting the serialization/parsing API. */
#define END_PROTO()                                                                                \
  SERIALIZATION_METHOD()                                                                           \
  }                                                                                                \
  ;

#if defined(FIELD)
#pragma error("macro FIELD is already defined.")
#endif

#define FIELD(type, name, order, doc)                                                              \
public:                                                                                            \
  inline type &ref_##name() { return name##_; }                                                    \
  inline const type &ref_##name() const { return name##_; }                                        \
  /** Compatibility accessor - equivalent to ref_##name(). */                                      \
  inline type &name() { return name##_; }                                                          \
  /** Compatibility accessor - equivalent to ref_##name() const. */                                \
  inline const type &name() const { return name##_; }                                              \
  inline const type *ptr_##name() const { return &name##_; }                                       \
  inline bool has_##name() const { return _has_field_(name##_); }                                  \
  inline void set_##name(const type &v) { name##_ = v; }                                           \
  /** Compatibility accessor returning a mutable pointer to the field. */                          \
  inline type *mutable_##name() { return &name##_; }                                               \
  inline int order_##name() const { return order; }                                                \
  static inline constexpr const char *_name_##name = #name;                                        \
  static inline constexpr const char *DOC_##name = doc;                                            \
  type name##_;                                                                                    \
  using name##_t = type;

/** Like FIELD but for ByteSpan (protobuf ``bytes``) fields.                                       \
 *  Bytes are exposed as a ``utils::ByteSpan`` (breaking change).  The old protobuf-style          \
 *  ``name()``/``mutable_##name()`` accessors returned ``const std::string&``/``std::string*``,    \
 *  which is unsafe here: a ByteSpan may hold borrowed (zero-copy) or aligned-owned bytes that     \
 *  are not backed by a std::string, so exposing them as a std::string would require a hidden copy \
 *  and could not preserve alignment or borrowed semantics.  ``name()``/``mutable_##name()`` are   \
 *  kept but now return ``utils::ByteSpan``, equivalent to ref_##name(); use the ByteSpan API      \
 *  (data()/size()/assign()/...) to read or mutate bytes. */
#define FIELD_BYTES(name, order, doc)                                                              \
public:                                                                                            \
  inline utils::ByteSpan &ref_##name() { return name##_; }                                         \
  inline const utils::ByteSpan &ref_##name() const { return name##_; }                             \
  /** Compatibility accessor - equivalent to ref_##name(); returns a ByteSpan. */                  \
  inline utils::ByteSpan &name() { return name##_; }                                               \
  /** Compatibility accessor - equivalent to ref_##name() const; returns a ByteSpan. */            \
  inline const utils::ByteSpan &name() const { return name##_; }                                   \
  inline const utils::ByteSpan *ptr_##name() const { return &name##_; }                            \
  inline bool has_##name() const { return name##_.data() != nullptr; }                             \
  inline void set_##name(const utils::ByteSpan &v) { name##_ = v; }                                \
  /** Compatibility accessor returning a mutable pointer to the ByteSpan field. */                 \
  inline utils::ByteSpan *mutable_##name() {                                                       \
    name##_.set_empty();                                                                           \
    return &name##_;                                                                               \
  }                                                                                                \
  inline int order_##name() const { return order; }                                                \
  static inline constexpr const char *_name_##name = #name;                                        \
  static inline constexpr const char *DOC_##name = doc;                                            \
  utils::ByteSpan name##_;                                                                         \
  using name##_t = utils::ByteSpan;

#define FIELD_DEFAULT(type, name, order, default_value, doc)                                       \
public:                                                                                            \
  inline type &ref_##name() { return name##_; }                                                    \
  inline const type &ref_##name() const { return name##_; }                                        \
  /** Compatibility accessor - equivalent to ref_##name(). */                                      \
  inline type &name() { return name##_; }                                                          \
  /** Compatibility accessor - equivalent to ref_##name() const. */                                \
  inline const type &name() const { return name##_; }                                              \
  inline const type *ptr_##name() const { return &name##_; }                                       \
  inline bool has_##name() const { return _has_field_(name##_); }                                  \
  inline void set_##name(const type &v) { name##_ = v; }                                           \
  inline int order_##name() const { return order; }                                                \
  static inline constexpr const char *_name_##name = #name;                                        \
  static inline constexpr const char *DOC_##name = doc;                                            \
  type name##_ = default_value;                                                                    \
  using name##_t = type;

#define FIELD_STR(name, order, doc)                                                                \
public:                                                                                            \
  inline utils::OptionalString &ref_##name() { return name##_; }                                   \
  inline const utils::OptionalString &ref_##name() const { return name##_; }                       \
  /** Compatibility accessor - equivalent to ref_##name(). */                                      \
  inline utils::OptionalString &name() { return name##_; }                                         \
  /** Compatibility accessor - equivalent to ref_##name() const. */                                \
  inline const utils::OptionalString &name() const { return name##_; }                             \
  /** Returns the stored string, or a shared empty string when unset (never throws). */            \
  inline const std::string &str_##name() const { return name##_.value(); }                         \
  inline const utils::OptionalString *ptr_##name() const { return &name##_; }                      \
  inline bool has_##name() const { return _has_field_(name##_); }                                  \
  inline void set_##name(const utils::OptionalString &v) { name##_ = v; }                          \
  /** Returns a mutable std::string pointer (protobuf compat). */                                  \
  inline std::string *mutable_##name() { return name##_.mutable_ptr(); }                           \
  inline int order_##name() const { return order; }                                                \
  static inline constexpr const char *_name_##name = #name;                                        \
  static inline constexpr const char *DOC_##name = doc;                                            \
  utils::OptionalString name##_;                                                                   \
  using name##_t = utils::OptionalString;                                                          \
  inline void clear_##name() { name##_.reset(); }                                                  \
  inline void set_##name(const char *v) { name##_ = v; }                                           \
  inline void set_##name(const char *data, size_t len) { name##_ = std::string(data, len); }       \
  inline void set_##name(const std::string &v) { name##_ = v; }                                    \
  inline void set_##name(const utils::RefString &v) { name##_ = v; }

#define FIELD_REPEATED_BASE(type, repeated_type, name, order, doc)                                 \
public:                                                                                            \
  inline repeated_type &ref_##name() { return name##_; }                                           \
  inline const repeated_type &ref_##name() const { return name##_; }                               \
  /** Compatibility accessor - equivalent to ref_##name(). */                                      \
  inline repeated_type &name() { return name##_; }                                                 \
  inline repeated_type *mutable_##name() { return &name##_; }                                      \
  inline type *mutable_##name(size_t i) { return &name##_[i]; }                                    \
  inline const type &name(size_t i) const { return name##_[i]; }                                   \
  inline const repeated_type &name() const { return name##_; }                                     \
  inline const repeated_type *ptr_##name() const { return &name##_; }                              \
  inline type *add_##name() { return &name##_.add(); }                                             \
  inline type *add_##name(const type &v) {                                                         \
    name##_.push_back(v);                                                                          \
    return &name##_.back();                                                                        \
  }                                                                                                \
  inline void add_##name(const std::vector<type> &v) { name##_.extend(v); }                        \
  inline void extend_##name(const std::vector<type> &v) { name##_.extend(v); }                     \
  inline bool has_##name() const { return _has_field_(name##_) && !name##_.empty(); }              \
  inline int order_##name() const { return order; }                                                \
  inline void clr_##name() { name##_.clear(); }                                                    \
  inline void clear_##name() { name##_.clear(); }                                                  \
  inline int name##_size() const { return static_cast<int>(name##_.size()); }                      \
  static inline constexpr const char *DOC_##name = doc;                                            \
  static inline constexpr const char *_name_##name = #name;                                        \
  inline bool packed_##name() const { return false; }                                              \
  repeated_type name##_;                                                                           \
  using name##_t = type;

#define FIELD_REPEATED(type, name, order, doc)                                                     \
  FIELD_REPEATED_BASE(type, utils::RepeatedField<type>, name, order, doc)

#define FIELD_REPEATED_STR(type, name, order, doc)                                                 \
  FIELD_REPEATED_BASE(type, utils::RepeatedStringField, name, order, doc)                          \
  inline void add_##name(const char *v) { name##_.push_back(utils::String(v)); }                   \
  inline void add_##name(const std::string &v) { name##_.push_back(utils::String(v)); }            \
  inline void add_##name(const utils::RefString &v) { name##_.push_back(utils::String(v)); }       \
  inline void add_##name(const utils::OptionalString &v) {                                         \
    name##_.push_back(utils::String(v.value()));                                                   \
  }

#define FIELD_REPEATED_PROTO(type, name, order, doc)                                               \
public:                                                                                            \
  inline utils::RepeatedProtoField<type> &ref_##name() { return name##_; }                         \
  inline const utils::RepeatedProtoField<type> &ref_##name() const { return name##_; }             \
  /** Compatibility accessor - equivalent to ref_##name(). */                                      \
  inline utils::RepeatedProtoField<type> &name() { return name##_; }                               \
  inline const type &name(size_t i) const { return name##_[i]; }                                   \
  inline utils::RepeatedProtoField<type> *mutable_##name() { return &name##_; }                    \
  inline type *mutable_##name(size_t i) { return &name##_[i]; }                                    \
  inline const utils::RepeatedProtoField<type> &name() const { return name##_; }                   \
  inline const utils::RepeatedProtoField<type> *ptr_##name() const { return &name##_; }            \
  inline type *add_##name() { return &name##_.add(); }                                             \
  inline type *add_##name(type &&v) {                                                              \
    name##_.push_back(std::move(v));                                                               \
    return &name##_.back();                                                                        \
  }                                                                                                \
  inline type *add_##name(const type &v) {                                                         \
    name##_.push_back(v);                                                                          \
    return &name##_.back();                                                                        \
  }                                                                                                \
  inline bool has_##name() const { return _has_field_(name##_) && !name##_.empty(); }              \
  inline int order_##name() const { return order; }                                                \
  inline void clr_##name() { name##_.clear(); }                                                    \
  inline void clear_##name() { name##_.clear(); }                                                  \
  inline int name##_size() const { return static_cast<int>(name##_.size()); }                      \
  static inline constexpr const char *DOC_##name = doc;                                            \
  static inline constexpr const char *_name_##name = #name;                                        \
  inline bool packed_##name() const { return false; }                                              \
  utils::RepeatedProtoField<type> name##_;                                                         \
  using name##_t = type;

#define FIELD_MAP_PROTO(type, name, order, doc)                                                    \
public:                                                                                            \
  using name##_t = std::map<std::string, type>;                                                    \
  inline name##_t &ref_##name() { return name##_; }                                                \
  inline const name##_t &ref_##name() const { return name##_; }                                    \
  inline name##_t &name() { return name##_; }                                                      \
  inline const name##_t &name() const { return name##_; }                                          \
  inline name##_t *mutable_##name() { return &name##_; }                                           \
  inline const name##_t *ptr_##name() const { return &name##_; }                                   \
  inline bool has_##name() const { return !name##_.empty(); }                                      \
  inline int order_##name() const { return order; }                                                \
  inline void clr_##name() { name##_.clear(); }                                                    \
  inline void clear_##name() { name##_.clear(); }                                                  \
  inline int name##_size() const { return static_cast<int>(name##_.size()); }                      \
  inline type &add_##name(const std::string &key, const type &value) {                             \
    EXT_ENFORCE(!key.empty(), #name " keys must not be empty.");                                   \
    auto inserted = name##_.try_emplace(key, value);                                               \
    EXT_ENFORCE(inserted.second, "Duplicate " #name " key: ", key);                                \
    return inserted.first->second;                                                                 \
  }                                                                                                \
  static inline constexpr const char *DOC_##name = doc;                                            \
  static inline constexpr const char *_name_##name = #name;                                        \
  name##_t name##_;

#define FIELD_REPEATED_PACKED(type, name, order, doc)                                              \
public:                                                                                            \
  inline utils::RepeatedField<type> &ref_##name() { return name##_; }                              \
  inline const utils::RepeatedField<type> &ref_##name() const { return name##_; }                  \
  /** Compatibility accessor - equivalent to ref_##name(). */                                      \
  inline utils::RepeatedField<type> &name() { return name##_; }                                    \
  /** Compatibility accessor - equivalent to ref_##name() const. */                                \
  inline const utils::RepeatedField<type> &name() const { return name##_; }                        \
  inline const utils::RepeatedField<type> *ptr_##name() const { return &name##_; }                 \
  inline type *add_##name() { return &name##_.add(); }                                             \
  inline type *add_##name(const type &v) {                                                         \
    name##_.push_back(v);                                                                          \
    return &name##_.back();                                                                        \
  }                                                                                                \
  inline void add_##name(const std::vector<type> &v) { name##_.extend(v); }                        \
  inline bool has_##name() const { return _has_field_(name##_) && !name##_.empty(); }              \
  inline int order_##name() const { return order; }                                                \
  inline void clr_##name() { name##_.clear(); }                                                    \
  inline void clear_##name() { name##_.clear(); }                                                  \
  inline int name##_size() const { return static_cast<int>(name##_.size()); }                      \
  inline const type &name(size_t i) const { return name##_[i]; }                                   \
  inline type *mutable_##name(size_t i) { return &name##_[i]; }                                    \
  /** Returns a mutable pointer to the repeated field (protobuf compat). */                        \
  inline utils::RepeatedField<type> *mutable_##name() { return &name##_; }                         \
  static inline constexpr const char *DOC_##name = doc;                                            \
  static inline constexpr const char *_name_##name = #name;                                        \
  inline bool packed_##name() const { return true; }                                               \
  utils::RepeatedField<type> name##_;                                                              \
  using name##_t = type;

#define _FIELD_OPTIONAL(type, name, order, doc)                                                    \
public:                                                                                            \
  inline type &ref_##name() {                                                                      \
    if (!has_##name()) {                                                                           \
      add_##name();                                                                                \
    }                                                                                              \
    return *name##_;                                                                               \
  }                                                                                                \
  inline const type &ref_##name() const {                                                          \
    if (!name##_.has_value()) {                                                                    \
      return ::onnx_light::proto_default_detail::default_proto_instance<type>();                   \
    }                                                                                              \
    return *name##_;                                                                               \
  }                                                                                                \
  /** Compatibility accessor - returns a const reference like protobuf, so read access on a        \
   *  non-const message never auto-creates the sub-message; use mutable_##name() to create it. */  \
  inline const type &name() const { return ref_##name(); }                                         \
  inline type *mutable_##name() { return &ref_##name(); }                                          \
  inline const type *ptr_##name() const {                                                          \
    return has_##name() ? &(*name##_) : static_cast<type *>(nullptr);                              \
  }                                                                                                \
  inline utils::OptionalField<type> &name##_optional() { return name##_; }                         \
  inline const utils::OptionalField<type> &name##_optional() const {                               \
    EXT_ENFORCE(name##_.has_value(), "Optional field '", #name, "' has no value in " #type ".");   \
    return name##_;                                                                                \
  }                                                                                                \
  inline type *add_##name() {                                                                      \
    name##_.set_empty_value();                                                                     \
    return &(*name##_);                                                                            \
  }                                                                                                \
  inline void set_##name(const type &v) { name##_ = v; }                                           \
  inline void set_##name(type &&v) { name##_ = std::move(v); }                                     \
  inline void reset_##name() { name##_.reset(); }                                                  \
  inline void clear_##name() { name##_.reset(); }                                                  \
  inline bool has_##name() const { return name##_.has_value(); }                                   \
  inline int order_##name() const { return order; }                                                \
  static inline constexpr const char *DOC_##name = doc;                                            \
  static inline constexpr const char *_name_##name = #name;                                        \
  utils::OptionalField<type> name##_;                                                              \
  using name##_t = type;

#define FIELD_OPTIONAL(type, name, order, doc)                                                     \
  _FIELD_OPTIONAL(type, name, order, doc)                                                          \
  inline bool has_oneof_##name() const { return has_##name(); }

/** Declares a protobuf ``oneof`` discriminator and reset operation from its backing fields. */
#define ONEOF(name, ...)                                                                           \
public:                                                                                            \
  ONNX_LIGHT_NOINLINE inline void clear_##name() {                                                 \
    ::onnx_light::proto_oneof_detail::reset_fields(__VA_ARGS__);                                   \
    oneof_case_##name##_ = -1;                                                                     \
  }                                                                                                \
  inline int oneof_case_##name() const { return oneof_case_##name##_; }                            \
                                                                                                   \
private:                                                                                           \
  friend void utils::detail::CopyProtoWithSharedTensorStorage(void *, const void *, uint16_t);     \
  inline void set_oneof_case_##name(int value) { oneof_case_##name##_ = value; }                   \
  int oneof_case_##name##_ = -1;                                                                   \
                                                                                                   \
public:

/** Declares one alternative governed by the discriminator declared with ``ONEOF``. */
#define FIELD_OPTIONAL_ONEOF(type, name, order, oneof, doc)                                        \
public:                                                                                            \
  inline void enter_oneof_##name() {                                                               \
    if (oneof_case_##oneof() != order) {                                                           \
      clear_##oneof();                                                                             \
      set_oneof_case_##oneof(order);                                                               \
    }                                                                                              \
  }                                                                                                \
  inline type &ref_##name() {                                                                      \
    if (!has_##name()) {                                                                           \
      add_##name();                                                                                \
    }                                                                                              \
    return *name##_;                                                                               \
  }                                                                                                \
  inline const type &ref_##name() const {                                                          \
    if (!has_##name()) {                                                                           \
      return ::onnx_light::proto_default_detail::default_proto_instance<type>();                   \
    }                                                                                              \
    return *name##_;                                                                               \
  }                                                                                                \
  inline const type &name() const { return ref_##name(); }                                         \
  inline type *mutable_##name() { return &ref_##name(); }                                          \
  inline const type *ptr_##name() const {                                                          \
    return has_##name() ? &(*name##_) : static_cast<type *>(nullptr);                              \
  }                                                                                                \
  inline utils::OptionalField<type> &name##_optional() { return name##_; }                         \
  inline const utils::OptionalField<type> &name##_optional() const {                               \
    EXT_ENFORCE(has_##name(), "Oneof field '", #name, "' is not active.");                         \
    return name##_;                                                                                \
  }                                                                                                \
  inline type *add_##name() {                                                                      \
    enter_oneof_##name();                                                                          \
    name##_.set_empty_value();                                                                     \
    return &(*name##_);                                                                            \
  }                                                                                                \
  /** Takes the value before entering the alternative, which destroys its siblings: the value      \
   *  may be stored in one of them. */                                                             \
  inline void set_##name(const type &v) {                                                          \
    utils::OptionalField<type> snapshot;                                                           \
    snapshot = v;                                                                                  \
    enter_oneof_##name();                                                                          \
    name##_ = std::move(snapshot);                                                                 \
  }                                                                                                \
  inline void set_##name(type &&v) {                                                               \
    utils::OptionalField<type> snapshot;                                                           \
    snapshot = std::move(v);                                                                       \
    enter_oneof_##name();                                                                          \
    name##_ = std::move(snapshot);                                                                 \
  }                                                                                                \
  inline void reset_##name() {                                                                     \
    if (oneof_case_##oneof() == order) {                                                           \
      clear_##oneof();                                                                             \
    } else {                                                                                       \
      name##_.reset();                                                                             \
    }                                                                                              \
  }                                                                                                \
  inline void clear_##name() { reset_##name(); }                                                   \
  inline bool has_##name() const { return name##_.has_value(); }                                   \
  inline int order_##name() const { return order; }                                                \
  static inline constexpr const char *DOC_##name = doc;                                            \
  static inline constexpr const char *_name_##name = #name;                                        \
  utils::OptionalField<type> name##_;                                                              \
  using name##_t = type;                                                                           \
  inline bool has_oneof_##name() const { return has_##oneof(); }

/** Declares one string alternative governed by the discriminator declared with ``ONEOF``.
 *  Setting an absent value clears the alternative instead of leaving an active empty case. */
#define FIELD_STR_ONEOF(name, order, oneof, doc)                                                   \
public:                                                                                            \
  inline void enter_oneof_##name() {                                                               \
    if (oneof_case_##oneof() != order) {                                                           \
      clear_##oneof();                                                                             \
      set_oneof_case_##oneof(order);                                                               \
    }                                                                                              \
  }                                                                                                \
  inline const utils::OptionalString &ref_##name() const { return name##_; }                       \
  inline const utils::OptionalString &name() const { return name##_; }                             \
  inline const std::string &str_##name() const { return name##_.value(); }                         \
  inline const utils::OptionalString *ptr_##name() const { return &name##_; }                      \
  inline bool has_##name() const { return name##_.has_value(); }                                   \
  inline bool has_oneof_##name() const { return has_##oneof(); }                                   \
  /** Takes the value by copy because entering the alternative destroys its siblings. */           \
  inline void set_##name(utils::OptionalString v) {                                                \
    if (!v.has_value()) {                                                                          \
      clear_##name();                                                                              \
      return;                                                                                      \
    }                                                                                              \
    enter_oneof_##name();                                                                          \
    name##_ = std::move(v);                                                                        \
  }                                                                                                \
  inline void set_##name(const char *data, size_t len) { set_##name(std::string(data, len)); }     \
  inline std::string *mutable_##name() {                                                           \
    enter_oneof_##name();                                                                          \
    return name##_.mutable_ptr();                                                                  \
  }                                                                                                \
  inline void reset_##name() {                                                                     \
    if (oneof_case_##oneof() == order) {                                                           \
      clear_##oneof();                                                                             \
    }                                                                                              \
  }                                                                                                \
  inline void clear_##name() { reset_##name(); }                                                   \
  inline int order_##name() const { return order; }                                                \
  static inline constexpr const char *DOC_##name = doc;                                            \
  static inline constexpr const char *_name_##name = #name;                                        \
  utils::OptionalString name##_;                                                                   \
  using name##_t = utils::OptionalString;

#define FIELD_OPTIONAL_ENUM(type, name, order, doc)                                                \
public:                                                                                            \
  inline type &ref_##name() {                                                                      \
    if (!has_##name()) {                                                                           \
      add_##name();                                                                                \
    }                                                                                              \
    return *name##_;                                                                               \
  }                                                                                                \
  inline const type &ref_##name() const {                                                          \
    EXT_ENFORCE(name##_.has_value(), "Optional enum field '", #name,                               \
                "' has no value in " #type ".");                                                   \
    return *name##_;                                                                               \
  }                                                                                                \
  /** Compatibility accessor - equivalent to ref_##name(). */                                      \
  inline type &name() { return ref_##name(); }                                                     \
  /** Compatibility accessor - returns default enum value when unset (protobuf compat). */         \
  inline type name() const { return has_##name() ? *name##_ : type(0); }                           \
  inline const type *ptr_##name() const {                                                          \
    return has_##name() ? &(*name##_) : static_cast<type *>(nullptr);                              \
  }                                                                                                \
  inline utils::OptionalEnumField<type> &name##_optional() { return name##_; }                     \
  inline const utils::OptionalEnumField<type> &name##_optional() const {                           \
    EXT_ENFORCE(name##_.has_value(), "Optional field '", #name, "' has no value in " #type ".");   \
    return name##_;                                                                                \
  }                                                                                                \
  inline type *add_##name() {                                                                      \
    name##_.set_empty_value();                                                                     \
    return &(*name##_);                                                                            \
  }                                                                                                \
  inline void set_##name(const type &v) { name##_ = v; }                                           \
  inline void reset_##name() { name##_.reset(); }                                                  \
  inline void clear_##name() { name##_.reset(); }                                                  \
  inline bool has_##name() const { return name##_.has_value(); }                                   \
  inline int order_##name() const { return order; }                                                \
  static inline constexpr const char *DOC_##name = doc;                                            \
  static inline constexpr const char *_name_##name = #name;                                        \
  utils::OptionalEnumField<type> name##_;                                                          \
  using name##_t = type;

namespace ONNX_LIGHT_NAMESPACE {

namespace utils::detail {
/** Rejects standalone exports containing deferred tensor sources, including nested fields. */
ONNX_LIGHT_PROTO_API void ValidateDeferredSubmessageExport(const void *source, uint16_t proto_id);
} // namespace utils::detail

using utils::offset_t;

/** Returns true if the field holds a non-default value (always true for scalar types other
 *  than String and raw-bytes vectors, which have their own specializations).
 */
template <typename T> inline bool _has_field_(const T &) { return true; }
/** Returns true if the string field is non-empty. */
template <> inline bool _has_field_(const utils::String &field) { return !field.empty(); }
/** Returns true if the optional string field is present (proto2 optional-string presence). */
template <> inline bool _has_field_(const utils::OptionalString &field) {
  return field.has_value();
}
/** Returns true if the raw-bytes field is non-empty. */
template <> inline bool _has_field_(const std::vector<uint8_t> &field) { return !field.empty(); }
/** Returns true if the ByteSpan field is non-empty (owned or borrowed). */
template <> inline bool _has_field_(const utils::ByteSpan &field) { return !field.empty(); }

/** Copies all fields from src into dest. Generated for every proto class. */
template <typename T> void CopyProtoFrom(T &dest, const T &src);

/** Base class for generated ONNX proto messages. */
class ONNX_LIGHT_PROTO_API Message {
public:
  /** Constructs an empty message base object. */
  explicit inline Message() {}
  /** Throws an exception as a placeholder; generated classes provide their own operator==. */
  inline bool operator==(const Message &) const {
    EXT_THROW("operator == not implemented for a Message");
  }
};

/**
 * Supplies protobuf-compatible convenience methods without emitting one exported copy per
 * generated message. The wire-format core declared by SERIALIZATION_METHOD and the small CopyFrom
 * entry point remain type-specific and out of line.
 */
template <typename Derived> class ProtoMessageAdapter : public Message {
public:
  /** Copies message structure independently while explicitly sharing eligible payloads. */
  Derived SharedCopy() const;
  SerializeSizeResult SerializeSize() const;
  size_t ByteSizeLong() const;
  bool ParseFromString(const std::string &raw);
  bool ParseFromString(const std::string &raw, ParseOptions &opts);
  bool ParseFromArray(const void *data, int size);
  bool ParseFromZeroCopyStream(utils::BinaryStream *stream);
  bool ParseFromZeroCopyStream(utils::BinaryStream *stream, ParseOptions &opts);
  bool ParseFromIstream(std::istream *input);
  bool ParseFromFileDescriptor(int fd);
  std::string SerializeAsString() const;
  bool SerializeToArray(void *data, int size) const;
  bool SerializeToOstream(std::ostream *output) const;
  bool SerializeToOStream(std::ostream *output) const;
  bool SerializeToZeroCopyStream(utils::BinaryWriteStream *output) const;
  /** Serializes the message into *out*, replacing its content. The existing capacity of *out* is
   *  reused and, when the standard library supports ``resize_and_overwrite`` (or an equivalent
   *  extension), new bytes are not zero-filled, so reusing the same string across calls avoids
   *  page faults on large models. *out* is cleared when the size limit is exceeded or when
   *  writing the serialized bytes fails; earlier validation errors leave it unchanged. */
  bool SerializeToString(std::string &out) const;
  bool SerializeToString(std::string *out) const;
  bool SerializeToString(std::string &out, SerializeOptions &opts) const;
  bool SerializeToFileDescriptor(int fd) const;
  bool SerializeToFileDescriptor(int fd, SerializeOptions &opts) const;
  bool SaveToFileDescriptor(int fd) const;
  bool SaveToFileDescriptor(int fd, SerializeOptions &opts) const;
  bool ParseFromStream(utils::BinaryStream &stream);
  void SerializeToStream(utils::BinaryWriteStream &stream) const;

private:
  Derived &derived() { return static_cast<Derived &>(*this); }
  const Derived &derived() const { return static_cast<const Derived &>(*this); }
};

/** ADL-visible swap for generated proto messages so that unqualified
 *  ``swap(a, b)`` calls in consuming code (e.g. onnxruntime) resolve, mirroring
 *  the friend ``swap`` that protobuf generates for every message class. */
template <typename T, typename = std::enable_if_t<std::is_base_of<Message, T>::value>>
inline void swap(T &a, T &b) noexcept {
  T tmp(std::move(a));
  a = std::move(b);
  b = std::move(tmp);
}

} // namespace ONNX_LIGHT_NAMESPACE
