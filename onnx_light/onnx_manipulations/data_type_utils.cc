// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "data_type_utils.h"

#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace ONNX_LIGHT_NAMESPACE::Utils {
namespace {

// ASCII whitespace only; trimming must not depend on the locale.
std::string_view StripWhitespace(std::string_view str) {
  constexpr std::string_view whitespace = " \t\n\v\f\r";
  const auto first = str.find_first_not_of(whitespace);
  if (first == std::string_view::npos)
    return {};
  return str.substr(first, str.find_last_not_of(whitespace) - first + 1);
}

std::string_view StripParens(std::string_view str) {
  str = StripWhitespace(str);
  if (!str.empty() && str.front() == '(')
    str.remove_prefix(1);
  str = StripWhitespace(str);
  if (!str.empty() && str.back() == ')')
    str.remove_suffix(1);
  return StripWhitespace(str);
}

// Singleton wrapper around allowed data types.
// This implements construct on first use which is needed to ensure
// static objects are initialized before use.
class TypesWrapper final {
public:
  static TypesWrapper &GetTypesWrapper();

  std::unordered_set<std::string> &GetAllowedDataTypes();
  std::unordered_map<std::string, int32_t> &TypeStrToTensorDataType();
  std::unordered_map<int32_t, std::string> &TensorDataTypeToTypeStr();

  ~TypesWrapper() = default;
  TypesWrapper(const TypesWrapper &) = delete;
  void operator=(const TypesWrapper &) = delete;

private:
  TypesWrapper();

  std::unordered_map<std::string, int32_t> type_str_to_tensor_data_type_;
  std::unordered_map<int32_t, std::string> tensor_data_type_to_type_str_;
  std::unordered_set<std::string> allowed_data_types_;
};

} // namespace

std::unordered_map<std::string, TypeProto> &DataTypeUtils::GetTypeStrToProtoMap() {
  static std::unordered_map<std::string, TypeProto> map;
  return map;
}

std::mutex &DataTypeUtils::GetTypeStrLock() {
  static std::mutex lock;
  return lock;
}

DataType DataTypeUtils::ToType(const TypeProto &type_proto) {
  auto typeStr = ToString(type_proto);
  std::lock_guard<std::mutex> lock(GetTypeStrLock());
  auto it = GetTypeStrToProtoMap().find(typeStr);
  if (it == GetTypeStrToProtoMap().end()) {
    TypeProto type;
    FromString(typeStr, type);
    it = GetTypeStrToProtoMap().try_emplace(typeStr, std::move(type)).first;
  }
  return &(it->first);
}

DataType DataTypeUtils::ToType(const std::string &type_str) {
  TypeProto type;
  FromString(type_str, type);
  return ToType(type);
}

const TypeProto &DataTypeUtils::ToTypeProto(const DataType &data_type) {
  std::lock_guard<std::mutex> lock(GetTypeStrLock());
  auto it = GetTypeStrToProtoMap().find(*data_type);
  if (GetTypeStrToProtoMap().end() == it) {
    ONNX_THROW_EX(std::invalid_argument("Invalid data type " + *data_type));
  }
  return it->second;
}

std::string DataTypeUtils::ToString(const TypeProto &type_proto, const std::string &left,
                                    const std::string &right) {
  if (type_proto.has_tensor_type()) {
    const auto &ttype = type_proto.ref_tensor_type();
    return left + "tensor(" + ToDataTypeString(static_cast<int32_t>(ttype.ref_elem_type())) + ")" +
           right;
  }
  if (type_proto.has_sequence_type()) {
    return ToString(type_proto.ref_sequence_type().ref_elem_type(), left + "seq(", ")" + right);
  }
  if (type_proto.has_optional_type()) {
    return ToString(type_proto.ref_optional_type().ref_elem_type(), left + "optional(",
                    ")" + right);
  }
  if (type_proto.has_map_type()) {
    const auto &mtype = type_proto.ref_map_type();
    std::string map_str = "map(" + ToDataTypeString(mtype.ref_key_type()) + ",";
    return ToString(mtype.ref_value_type(), left + map_str, ")" + right);
  }
  if (type_proto.has_sparse_tensor_type()) {
    const auto &stype = type_proto.ref_sparse_tensor_type();
    return left + "sparse_tensor(" + ToDataTypeString(static_cast<int32_t>(stype.ref_elem_type())) +
           ")" + right;
  }
  if (type_proto.has_opaque_type()) {
    const auto &otype = type_proto.ref_opaque_type();
    std::string result = left + "opaque(";
    if (otype.has_domain() && !otype.str_domain().empty()) {
      result += otype.str_domain() + ",";
    }
    if (otype.has_name() && !otype.str_name().empty()) {
      result += otype.str_name();
    }
    result += ")" + right;
    return result;
  }
  if (type_proto.has_struct_type()) {
    return left + "struct" + right;
  }
  if (type_proto.has_view_type()) {
    return left + "view" + right;
  }
  if (type_proto.has_chart_type()) {
    return left + "chart" + right;
  }
  ONNX_THROW_EX(std::invalid_argument("Unsupported type proto: no type set"));
}

std::string DataTypeUtils::ToDataTypeString(int32_t tensor_data_type) {
  TypesWrapper &t = TypesWrapper::GetTypesWrapper();
  auto iter = t.TensorDataTypeToTypeStr().find(tensor_data_type);
  if (t.TensorDataTypeToTypeStr().end() == iter) {
    ONNX_THROW_EX(std::invalid_argument("Invalid tensor data type " +
                                        std::to_string(tensor_data_type) + "."));
  }
  return iter->second;
}

void DataTypeUtils::FromString(std::string_view type_str, TypeProto &type_proto) {
  auto s = StripWhitespace(type_str);
  type_proto = TypeProto{};
  if (s.substr(0, 3) == "seq") {
    s = StripParens(s.substr(3));
    TypeProto elem;
    FromString(s, elem);
    type_proto.ref_sequence_type().ref_elem_type() = std::move(elem);
    return;
  }
  if (s.substr(0, 8) == "optional") {
    s = StripParens(s.substr(8));
    TypeProto elem;
    FromString(s, elem);
    type_proto.ref_optional_type().ref_elem_type() = std::move(elem);
    return;
  }
  if (s.substr(0, 3) == "map") {
    s = StripParens(s.substr(3));
    const auto key_size = s.find(',');
    if (key_size == std::string_view::npos) {
      ONNX_THROW_EX(std::invalid_argument("Invalid map data type: missing key/value separator."));
    }
    const auto key = StripWhitespace(s.substr(0, key_size));
    s.remove_prefix(key_size + 1);
    int32_t key_type = FromDataTypeString(std::string(key));
    type_proto.ref_map_type().set_key_type(key_type);
    TypeProto val_type;
    FromString(s, val_type);
    type_proto.ref_map_type().ref_value_type() = std::move(val_type);
    return;
  }
  if (s == "struct") {
    type_proto.ref_struct_type();
    return;
  }
  if (s == "view") {
    type_proto.ref_view_type();
    return;
  }
  if (s == "chart") {
    type_proto.ref_chart_type();
    return;
  }
  if (s.substr(0, 6) == "opaque") {
    auto &otype = type_proto.ref_opaque_type();
    s = StripParens(s.substr(6));
    if (!s.empty()) {
      size_t cm = s.find(',');
      if (cm != std::string_view::npos) {
        if (cm > 0) {
          otype.set_domain(std::string(s.substr(0, cm)));
        }
        s.remove_prefix(cm + 1); // skip comma
      }
      if (!s.empty()) {
        otype.set_name(std::string(s));
      }
    }
    return;
  }
  if (s.substr(0, 13) == "sparse_tensor") {
    s = StripParens(s.substr(13));
    int32_t e = FromDataTypeString(std::string(s));
    type_proto.ref_sparse_tensor_type().set_elem_type(static_cast<TensorProto::DataType>(e));
  } else if (s.substr(0, 6) == "tensor") {
    s = StripParens(s.substr(6));
    int32_t e = FromDataTypeString(std::string(s));
    type_proto.ref_tensor_type().set_elem_type(e);
  } else {
    // Scalar
    int32_t e = FromDataTypeString(std::string(s));
    type_proto.ref_tensor_type().set_elem_type(e);
  }
}

bool DataTypeUtils::IsValidDataTypeString(const std::string &type_str) {
  TypesWrapper &t = TypesWrapper::GetTypesWrapper();
  const auto &allowedSet = t.GetAllowedDataTypes();
  return (allowedSet.find(type_str) != allowedSet.end());
}

int32_t DataTypeUtils::FromDataTypeString(const std::string &type_str) {
  if (!IsValidDataTypeString(type_str)) {
    ONNX_THROW_EX(std::invalid_argument(
        "DataTypeUtils::FromDataTypeString - Received invalid data type string '" + type_str +
        "'."));
  }
  TypesWrapper &t = TypesWrapper::GetTypesWrapper();
  return t.TypeStrToTensorDataType()[type_str];
}

namespace {

TypesWrapper &TypesWrapper::GetTypesWrapper() {
  static TypesWrapper types;
  return types;
}

std::unordered_set<std::string> &TypesWrapper::GetAllowedDataTypes() { return allowed_data_types_; }

std::unordered_map<std::string, int32_t> &TypesWrapper::TypeStrToTensorDataType() {
  return type_str_to_tensor_data_type_;
}

std::unordered_map<int32_t, std::string> &TypesWrapper::TensorDataTypeToTypeStr() {
  return tensor_data_type_to_type_str_;
}

TypesWrapper::TypesWrapper() {
  // DataType strings. These should match the DataTypes defined in onnx.proto.
  type_str_to_tensor_data_type_["float"] = static_cast<int32_t>(TensorProto::DataType::FLOAT);
  type_str_to_tensor_data_type_["float16"] = static_cast<int32_t>(TensorProto::DataType::FLOAT16);
  type_str_to_tensor_data_type_["bfloat16"] = static_cast<int32_t>(TensorProto::DataType::BFLOAT16);
  type_str_to_tensor_data_type_["double"] = static_cast<int32_t>(TensorProto::DataType::DOUBLE);
  type_str_to_tensor_data_type_["int8"] = static_cast<int32_t>(TensorProto::DataType::INT8);
  type_str_to_tensor_data_type_["int16"] = static_cast<int32_t>(TensorProto::DataType::INT16);
  type_str_to_tensor_data_type_["int32"] = static_cast<int32_t>(TensorProto::DataType::INT32);
  type_str_to_tensor_data_type_["int64"] = static_cast<int32_t>(TensorProto::DataType::INT64);
  type_str_to_tensor_data_type_["timestamp"] =
      static_cast<int32_t>(TensorProto::DataType::TIMESTAMP);
  type_str_to_tensor_data_type_["duration"] = static_cast<int32_t>(TensorProto::DataType::DURATION);
  type_str_to_tensor_data_type_["uint8"] = static_cast<int32_t>(TensorProto::DataType::UINT8);
  type_str_to_tensor_data_type_["uint16"] = static_cast<int32_t>(TensorProto::DataType::UINT16);
  type_str_to_tensor_data_type_["uint32"] = static_cast<int32_t>(TensorProto::DataType::UINT32);
  type_str_to_tensor_data_type_["uint64"] = static_cast<int32_t>(TensorProto::DataType::UINT64);
  type_str_to_tensor_data_type_["complex64"] =
      static_cast<int32_t>(TensorProto::DataType::COMPLEX64);
  type_str_to_tensor_data_type_["complex128"] =
      static_cast<int32_t>(TensorProto::DataType::COMPLEX128);
  type_str_to_tensor_data_type_["string"] = static_cast<int32_t>(TensorProto::DataType::STRING);
  type_str_to_tensor_data_type_["bool"] = static_cast<int32_t>(TensorProto::DataType::BOOL);
  type_str_to_tensor_data_type_["float8e4m3fn"] =
      static_cast<int32_t>(TensorProto::DataType::FLOAT8E4M3FN);
  type_str_to_tensor_data_type_["float8e4m3fnuz"] =
      static_cast<int32_t>(TensorProto::DataType::FLOAT8E4M3FNUZ);
  type_str_to_tensor_data_type_["float8e5m2"] =
      static_cast<int32_t>(TensorProto::DataType::FLOAT8E5M2);
  type_str_to_tensor_data_type_["float8e5m2fnuz"] =
      static_cast<int32_t>(TensorProto::DataType::FLOAT8E5M2FNUZ);
  type_str_to_tensor_data_type_["float8e8m0"] =
      static_cast<int32_t>(TensorProto::DataType::FLOAT8E8M0);
  type_str_to_tensor_data_type_["uint4"] = static_cast<int32_t>(TensorProto::DataType::UINT4);
  type_str_to_tensor_data_type_["int4"] = static_cast<int32_t>(TensorProto::DataType::INT4);
  type_str_to_tensor_data_type_["uint2"] = static_cast<int32_t>(TensorProto::DataType::UINT2);
  type_str_to_tensor_data_type_["int2"] = static_cast<int32_t>(TensorProto::DataType::INT2);
  type_str_to_tensor_data_type_["float4e2m1"] =
      static_cast<int32_t>(TensorProto::DataType::FLOAT4E2M1);
  type_str_to_tensor_data_type_["float6e2m3"] =
      static_cast<int32_t>(TensorProto::DataType::FLOAT6E2M3);
  type_str_to_tensor_data_type_["float6e3m2"] =
      static_cast<int32_t>(TensorProto::DataType::FLOAT6E3M2);

  for (auto &[type_str, data_type] : type_str_to_tensor_data_type_) {
    tensor_data_type_to_type_str_[data_type] = type_str;
    allowed_data_types_.insert(type_str);
  }
}

} // namespace

} // namespace ONNX_LIGHT_NAMESPACE::Utils
