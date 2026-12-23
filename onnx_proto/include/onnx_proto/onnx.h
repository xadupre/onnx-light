#pragma once

/**
 * @file onnx.h
 * @brief ONNX proto message classes — the lightweight, protobuf-free ONNX schema.
 *
 * Every class in this file is generated from the macros defined in stream_class.h
 * (BEGIN_PROTO / END_PROTO / FIELD* / SERIALIZATION_METHOD).  Each class inherits
 * from ONNX_LIGHT_NAMESPACE::Message and provides parse/serialize methods as well as typed field
 * accessors following the pattern described in the API documentation.
 */

#include "fields.h"
#include "onnx_light_helpers.h"
#include "stream_class.h"

namespace ONNX_LIGHT_NAMESPACE {

struct DeferredWeightSource;

/** Indicates whether an operator is experimental or stable in the ONNX spec. */
enum OperatorStatus : int { EXPERIMENTAL = 0, STABLE = 1 };

// StringStringEntryProto

// message StringStringEntryProto {
//   optional string key = 1;
//   optional string value = 2;
// }
BEGIN_PROTO(StringStringEntryProto, "Defines a key value pair, both defines a string.")
FIELD_STR(key, 1, "the key")
FIELD_STR(value, 2, "the value")
END_PROTO()

// message IntIntListEntryProto {
//   optional int64 key = 1;
//   repeated int64 value = 2;
// }
BEGIN_PROTO(IntIntListEntryProto,
            "Defines a key value pair, key is an integer, value is a list of integers.")
FIELD_DEFAULT(int64_t, key, 1, 0, "the key")
FIELD_REPEATED(int64_t, value, 2, "the value is a list of integers")
END_PROTO()

// message TensorAnnotation {
//   optional string tensor_name = 1;
//   repeated StringStringEntryProto quant_parameter_tensor_names = 2;
// }
BEGIN_PROTO(TensorAnnotation, "Defines a tensor annotation, useful for quantized tensors.")
FIELD_STR(tensor_name, 1, "tensor name")
FIELD_REPEATED_PROTO(
    StringStringEntryProto, quant_parameter_tensor_names, 2,
    "<key, value> pairs to annotate tensor specified by <tensor_name> above. The "
    "keys used in the mapping below must be pre-defined in ONNX spec. For example, "
    "for 8-bit linear quantization case, 'SCALE_TENSOR', 'ZERO_POINT_TENSOR' will "
    "be pre-defined as quantization parameter keys.")
END_PROTO()

// DeviceConfigurationProto

// message DeviceConfigurationProto {
//     optional string name = 1;
//     optional int32 num_devices = 2;
//     repeated string device = 3;
// }
BEGIN_PROTO(DeviceConfigurationProto, "Describes a multi-device configuration for a model.")
FIELD_STR(name, 1,
          "This field MUST be present for this version of the IR. Name of the configuration.")
FIELD_DEFAULT(int32_t, num_devices, 2, 0,
              "This field MUST be present for this version of the IR. Number of devices inside "
              "this configuration.")
FIELD_REPEATED(utils::String, device, 3,
               "Optional names of the devices. MUST be length of num_devices if provided.")
END_PROTO()

// SimpleShardedDimProto

// message SimpleShardedDimProto {
//     oneof dim {
//         int64 dim_value = 1;
//         string dim_param = 2;
//     }
//     optional int64 num_shards = 3;
// }
BEGIN_PROTO(SimpleShardedDimProto,
            "Indicates that N blocks are divided into M shards. N is allowed to be symbolic "
            "where M is required to be a constant.")
FIELD_OPTIONAL(int64_t, dim_value, 1, "Dimension value to be sharded if it is a fixed value.")
FIELD_STR(dim_param, 2, "Dimension name to be sharded if it is a dynamic value.")
FIELD_DEFAULT(int64_t, num_shards, 3, 0,
              "This field MUST be present for this version of the IR. Number of shards to "
              "split dim into.")
END_PROTO()

// message ShardedDimProto {
//   optional int64 axis = 1;
//   repeated SimpleShardedDimProto simple_sharding = 2;
// }
BEGIN_PROTO_NOINIT(ShardedDimProto,
                   "Describes the sharding spec for a single axis of a sharded tensor.")
inline ShardedDimProto() : axis_(0) {}
FIELD(int64_t, axis, 1,
      "This field MUST be present for this version of the IR. The axis this sharding "
      "corresponds to. Must be in the range of [-r, r - 1], where r is the rank of the tensor. "
      "Negative axis values means counting from the back.")
FIELD_REPEATED_PROTO(
    SimpleShardedDimProto, simple_sharding, 2,
    "Describes how the tensor on the provided axis is sharded. The common-case is described by "
    "a single instance of SimpleShardedDimProto. Multiple instances can be used to handle "
    "cases where a sharded tensor is reshaped, fusing multiple axes into one.")
END_PROTO()

// ShardingSpecProto

// message ShardingSpecProto {
//   optional string tensor_name = 1;
//   repeated int64 device = 2;
//   repeated IntIntListEntryProto index_to_device_group_map = 3;
//   repeated ShardedDimProto sharded_dim = 4;
// }
BEGIN_PROTO(ShardingSpecProto,
            "Describes the sharding spec for a specific, input or output tensor of a node.")
FIELD_STR(
    tensor_name, 1,
    "This field MUST be present for this version of the IR. Identifies the input or output of "
    "the node that is being sharded. Required to match a name specified in the node's input or "
    "output list of ValueInfoProtos. It is called `logical tensor` in subsequent descriptions.")
FIELD_REPEATED(int64_t, device, 2,
               "The following is the list of devices across which the logical tensor is "
               "sharded or replicated.")
FIELD_REPEATED_PROTO(
    IntIntListEntryProto, index_to_device_group_map, 3,
    "Each element v in above field devices may represent either a device or a set of devices "
    "(when we want the same shard/tensor to be replicated across a subset of devices), as "
    "indicated by the following optional map. If the map contains an entry for v, then v "
    "represents a device group, and the map indicates the set of devices in that group.")
FIELD_REPEATED_PROTO(ShardedDimProto, sharded_dim, 4,
                     "The following is the sharded-shape of the tensor, consisting of the "
                     "sharding-spec for each axis of the tensor.")
END_PROTO()

// NodeDeviceConfigurationProto

// message NodeDeviceConfigurationProto {
//     optional string configuration_id = 1;
//     repeated ShardingSpecProto sharding_spec = 2;
//     optional int32 pipeline_stage = 3;
// }
BEGIN_PROTO(NodeDeviceConfigurationProto,
            "Defines a multi-device configuration proto for NodeProto.")
FIELD_STR(configuration_id, 1,
          "This field MUST be present for this version of the IR., ID of the configuration. "
          "MUST match the name of a DeviceConfigurationProto.")
FIELD_REPEATED_PROTO(ShardingSpecProto, sharding_spec, 2, "Sharding spec for the node.")
FIELD_OPTIONAL(int32_t, pipeline_stage, 3, "Pipeline stage of this node.")
END_PROTO()

// message OperatorSetIdProto {
//   optional string domain = 1;
//   optional int64 version = 2;
// }
BEGIN_PROTO(OperatorSetIdProto,
            "Defines a unique pair domain, opset version for a set of operators.")
FIELD_STR(domain, 1,
          "The domain of the operator set being identified. The empty string ("
          ") or absence of this field implies the operator set that is defined as part of the "
          "ONNX specification. This field MUST be present in this version of the IR when "
          "referring to any other operator set.")
FIELD_DEFAULT(int64_t, version, 2, 0,
              "The version of the operator set being identified. This field MUST be present in "
              "this version of the IR.")
END_PROTO()

// TensorShapeProto

// message TensorShapeProto {
//   message Dimension {
//     oneof value {
//       int64 dim_value = 1;
//       string dim_param = 2;
//     };
//     optional string denotation = 3;
//   };
//   repeated Dimension dim = 1;
// }
BEGIN_PROTO_NOINIT(TensorShapeProto,
                   "Defines a tensor shape. A dimension can be either an integer value or a "
                   "symbolic variable. A symbolic variable represents an unknown dimension.")
// message Dimension {
//   oneof value {
//     int64 dim_value = 1;
//     string dim_param = 2;
//   };
//   optional string denotation = 3;
// }
BEGIN_PROTO(Dimension, "Defines a dimension, it can be fixed (an integer dim_value) or dynamic "
                       "(a string dim_param). Only one of them can be set.")
FIELD_OPTIONAL(int64_t, dim_value, 1, "Dimension value if it is a fixed value.")
FIELD_STR(dim_param, 2, "Dimension name if it is a dynamic value.")
FIELD_STR(denotation, 3,
          "Standard denotation can optionally be used to denote tensor dimensions with standard "
          "semantic descriptions to ensure that operations are applied to the correct axis of a "
          "tensor. Refer to https://github.com/onnx/onnx/blob/main/docs/DimensionDenotation.md"
          "#axisdenotation-definition for pre-defined dimension denotations.")
enum ValueCase : int32_t {
  VALUE_NOT_SET = 0,
  kDimValue = 1,
  kDimParam = 2,
};
inline ValueCase value_case() const {
  if (has_dim_value())
    return ValueCase::kDimValue;
  if (has_dim_param())
    return ValueCase::kDimParam;
  return ValueCase::VALUE_NOT_SET;
}
END_PROTO()
inline TensorShapeProto() {}
FIELD_REPEATED_PROTO(Dimension, dim, 1, "Shape as a list of Dimension.")
inline void Clear() { clr_dim(); }
END_PROTO()

// TensorProto

// message TensorProto {
//   enum DataType {
//     UNDEFINED = 0;
//     FLOAT = 1;
//     UINT8 = 2;
//     INT8 = 3;
//     UINT16 = 4;
//     INT16 = 5;
//     INT32 = 6;
//     INT64 = 7;
//     STRING = 8;
//     BOOL = 9;
//     FLOAT16 = 10;
//     DOUBLE = 11;
//     UINT32 = 12;
//     UINT64 = 13;
//     COMPLEX64 = 14;
//     COMPLEX128 = 15;
//     BFLOAT16 = 16;
//     FLOAT8E4M3FN = 17;
//     FLOAT8E4M3FNUZ = 18;
//     FLOAT8E5M2 = 19;
//     FLOAT8E5M2FNUZ = 20;
//     UINT4 = 21;
//     INT4 = 22;
//     FLOAT4E2M1 = 23;
//     FLOAT8E8M0 = 24;
//     UINT2 = 25;
//     INT2 = 26;
//     FLOAT6E2M3 = 27;
//     FLOAT6E3M2 = 28;
//   }
//   repeated int64 dims = 1;
//   optional int32 data_type = 2;
//   message Segment {
//     optional int64 begin = 1;
//     optional int64 end = 2;
//   }
//   optional Segment segment = 3;
//   repeated float float_data = 4 [packed = true];
//   repeated int32 int32_data = 5 [packed = true];
//   repeated bytes string_data = 6;
//   repeated int64 int64_data = 7 [packed = true];
//   optional string name = 8;
//   optional string doc_string = 12;
//   optional bytes raw_data = 9;
//   repeated StringStringEntryProto external_data = 13;
//   enum DataLocation {
//     DEFAULT = 0;
//     EXTERNAL = 1;
//   }
//   optional DataLocation data_location = 14;
//   repeated double double_data = 10 [packed = true];
//   repeated uint64 uint64_data = 11 [packed = true];
//   repeated StringStringEntryProto metadata_props = 16;
// }
BEGIN_PROTO_NOINIT(TensorProto, "Defines a tensor and its content.")
enum DataType : int32_t {
  UNDEFINED = 0,
  // Basic types.
  FLOAT = 1,  // float
  UINT8 = 2,  // uint8_t
  INT8 = 3,   // int8_t
  UINT16 = 4, // uint16_t
  INT16 = 5,  // int16_t
  INT32 = 6,  // int32_t
  INT64 = 7,  // int64_t
  STRING = 8, // string
  BOOL = 9,   // bool

  // IEEE754 half-precision floating-point format (16 bits wide).
  // This format has 1 sign bit, 5 exponent bits, and 10 mantissa bits.
  FLOAT16 = 10,

  DOUBLE = 11,
  UINT32 = 12,
  UINT64 = 13,
  COMPLEX64 = 14,  // complex with float32 real and imaginary components
  COMPLEX128 = 15, // complex with float64 real and imaginary components

  // Non-IEEE floating-point format based on IEEE754 single-precision
  // floating-point number truncated to 16 bits.
  // This format has 1 sign bit, 8 exponent bits, and 7 mantissa bits.
  BFLOAT16 = 16,

  // Non-IEEE floating-point format based on papers
  // FP8 Formats for Deep Learning, https://arxiv.org/abs/2209.05433,
  // 8-bit Numerical Formats For Deep Neural Networks, https://arxiv.org/pdf/2206.02915.pdf.
  // Operators supported FP8 are Cast, CastLike, QuantizeLinear, DequantizeLinear.
  // The computation usually happens inside a block quantize / dequantize
  // fused by the runtime.
  FLOAT8E4M3FN = 17,   // float 8, mostly used for coefficients, nan, no inf
  FLOAT8E4M3FNUZ = 18, // float 8, mostly used for coefficients, nan, no inf, no negative zero
  FLOAT8E5M2 = 19,     // follows IEEE 754, supports nan, inf
  FLOAT8E5M2FNUZ = 20, // follows IEEE 754, supports nan, no inf, no negative zero
                       // no negative zero

  // 4-bit integer data types
  UINT4 = 21, // Unsigned integer in range [0, 15]
  INT4 = 22,  // Signed integer in range [-8, 7], using two's-complement representation

  // 4-bit floating point data types
  FLOAT4E2M1 = 23,

  // E8M0 type used as the scale for microscaling (MX) formats:
  // https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf
  FLOAT8E8M0 = 24,

  // 2-bit integer data type
  UINT2 = 25, // Unsigned integer in range [0, 3]
  INT2 = 26,  // Signed integer in range [-2, 1], using two's complement representation

  // 6-bit floating point data types based on OCP MX spec
  FLOAT6E2M3 = 27, // 1 sign, 2 exponent, 3 mantissa
  FLOAT6E3M2 = 28, // 1 sign, 3 exponent, 2 mantissa

  // onnx-light extension types, stored as signed 64-bit nanoseconds.
  TIMESTAMP = 1001,
  DURATION = 1002,

  // Flat protobuf-style enumerator aliases (drop-in compatibility with the
  // protobuf-generated header, which exposes names such as
  // TensorProto_DataType_FLOAT both at namespace scope and as members of the
  // enum type).  Duplicate values are permitted in a C++ enumeration.
  TensorProto_DataType_UNDEFINED = 0,
  TensorProto_DataType_FLOAT = 1,
  TensorProto_DataType_UINT8 = 2,
  TensorProto_DataType_INT8 = 3,
  TensorProto_DataType_UINT16 = 4,
  TensorProto_DataType_INT16 = 5,
  TensorProto_DataType_INT32 = 6,
  TensorProto_DataType_INT64 = 7,
  TensorProto_DataType_STRING = 8,
  TensorProto_DataType_BOOL = 9,
  TensorProto_DataType_FLOAT16 = 10,
  TensorProto_DataType_DOUBLE = 11,
  TensorProto_DataType_UINT32 = 12,
  TensorProto_DataType_UINT64 = 13,
  TensorProto_DataType_COMPLEX64 = 14,
  TensorProto_DataType_COMPLEX128 = 15,
  TensorProto_DataType_BFLOAT16 = 16,
  TensorProto_DataType_FLOAT8E4M3FN = 17,
  TensorProto_DataType_FLOAT8E4M3FNUZ = 18,
  TensorProto_DataType_FLOAT8E5M2 = 19,
  TensorProto_DataType_FLOAT8E5M2FNUZ = 20,
  TensorProto_DataType_UINT4 = 21,
  TensorProto_DataType_INT4 = 22,
  TensorProto_DataType_FLOAT4E2M1 = 23,
  TensorProto_DataType_FLOAT8E8M0 = 24,
  TensorProto_DataType_UINT2 = 25,
  TensorProto_DataType_INT2 = 26,
  TensorProto_DataType_FLOAT6E2M3 = 27,
  TensorProto_DataType_FLOAT6E3M2 = 28,
  TensorProto_DataType_TIMESTAMP = 1001,
  TensorProto_DataType_DURATION = 1002,

  // Future extensions go here.
};

// Standard ONNX values are contiguous; onnx-light extension values are sparse.
inline static constexpr bool DataType_IsValid(DataType t) {
  return (static_cast<int32_t>(t) >= static_cast<int32_t>(DataType::UNDEFINED) &&
          static_cast<int32_t>(t) <= static_cast<int32_t>(DataType::FLOAT6E3M2)) ||
         t == TIMESTAMP || t == DURATION;
}
/** Overload accepting int for protobuf compatibility. */
inline static constexpr bool DataType_IsValid(int t) {
  return DataType_IsValid(static_cast<DataType>(t));
}
inline static constexpr const char *DataType_Name(DataType t) {
  switch (t) {
  case FLOAT:
    return "FLOAT";
  case UINT8:
    return "UINT8";
  case INT8:
    return "INT8";
  case UINT16:
    return "UINT16";
  case INT16:
    return "INT16";
  case INT32:
    return "INT32";
  case INT64:
    return "INT64";
  case TIMESTAMP:
    return "TIMESTAMP";
  case DURATION:
    return "DURATION";
  case STRING:
    return "STRING";
  case BOOL:
    return "BOOL";
  case FLOAT16:
    return "FLOAT16";
  case DOUBLE:
    return "DOUBLE";
  case UINT32:
    return "UINT32";
  case UINT64:
    return "UINT64";
  case COMPLEX64:
    return "COMPLEX64";
  case COMPLEX128:
    return "COMPLEX128";
  case BFLOAT16:
    return "BFLOAT16";
  case FLOAT8E4M3FN:
    return "FLOAT8E4M3FN";
  case FLOAT8E4M3FNUZ:
    return "FLOAT8E4M3FNUZ";
  case FLOAT8E5M2:
    return "FLOAT8E5M2";
  case FLOAT8E5M2FNUZ:
    return "FLOAT8E5M2FNUZ";
  case UINT4:
    return "UINT4";
  case INT4:
    return "INT4";
  case FLOAT4E2M1:
    return "FLOAT4E2M1";
  case FLOAT8E8M0:
    return "FLOAT8E8M0";
  case UINT2:
    return "UINT2";
  case INT2:
    return "INT2";
  case FLOAT6E2M3:
    return "FLOAT6E2M3";
  case FLOAT6E3M2:
    return "FLOAT6E3M2";
  case UNDEFINED:
  default:
    return "UNDEFINED";
  }
}
/** Overload accepting int for protobuf compatibility. */
inline static constexpr const char *DataType_Name(int t) {
  return DataType_Name(static_cast<DataType>(t));
}

enum DataLocation : int32_t {
  DEFAULT = 0,
  EXTERNAL = 1,
  // Flat protobuf-style enumerator aliases (drop-in compatibility).
  TensorProto_DataLocation_DEFAULT = 0,
  TensorProto_DataLocation_EXTERNAL = 1
};

// message Segment {
//   optional int64 begin = 1;
//   optional int64 end = 2;
// }
BEGIN_PROTO(
    Segment,
    "For very large tensors, we may want to store them in chunks, in which case the following "
    "fields will specify the segment that is stored in the current TensorProto.")
FIELD_OPTIONAL(int64_t, begin, 1, "Segment start.")
FIELD_OPTIONAL(int64_t, end, 2, "Segment end.")
END_PROTO()

FIELD_REPEATED(int64_t, dims, 1, "The shape of the tensor.")
FIELD(DataType, data_type, 2,
      "The data type of the tensor. This field MUST have a valid TensorProto.DataType value")
FIELD_OPTIONAL(
    Segment, segment, 3,
    "For very large tensors, we may want to store them in chunks, in which case the "
    "following fields will specify the segment that is stored in the current TensorProto.")
FIELD_REPEATED_PACKED(
    float, float_data, 4,
    "Tensor content must be organized in row-major order. Depending on the data_type field, "
    "exactly one of the fields below with name ending in _data is used to store the elements "
    "of the tensor. For float and complex64 values Complex64 tensors are encoded as a single "
    "array of floats, with the real components appearing in odd numbered positions, and the "
    "corresponding imaginary component appearing in the subsequent even numbered position. "
    "(e.g., [1.0 + 2.0i, 3.0 + 4.0i] is encoded as [1.0, 2.0 ,3.0 ,4.0] When this field is "
    "present, the data_type field MUST be FLOAT or COMPLEX64.")
FIELD_REPEATED_PACKED(
    int32_t, int32_data, 5,
    "For int32, uint8, int8, uint16, int16, uint4, int4, bool, (b)float16, float8, float6, "
    "and float4: - (b)float16 and float8 values MUST be converted bit-wise into an unsigned "
    "integer representation before being written to the buffer. - Each pair of uint4, int4, "
    "and float4 values MUST be packed as two 4-bit elements into a single byte. The first "
    "element is stored in the 4 least significant bits (LSB), and the second element is "
    "stored in the 4 most significant bits (MSB). Consequently: - For data types with a "
    "bit-width of 8 or greater, each `int32_data` stores one element. - For 4-bit data "
    "types, each `int32_data` stores two elements. For FLOAT6E2M3 and FLOAT6E3M2, each "
    "`int32_data` stores one element's unsigned 6-bit encoding in bits 0-5; bits 6-31 MUST be "
    "zero. Producers SHOULD use packed `raw_data` when compact serialization is desired. When "
    "this field is present, the data_type "
    "field MUST be INT32, INT16, INT8, INT4, UINT16, UINT8, UINT4, BOOL, FLOAT16, BFLOAT16, "
    "FLOAT8E4M3FN, FLOAT8E4M3FNUZ, FLOAT8E5M2, FLOAT8E5M2FNUZ, FLOAT8E8M0, FLOAT4E2M1, "
    "UINT2, INT2, FLOAT6E2M3, FLOAT6E3M2")
FIELD_REPEATED_STR(utils::String, string_data, 6,
                   "For strings. Each element of string_data is a UTF-8 encoded Unicode string. No "
                   "trailing null, no leading BOM. The 'string' scalar type is not used to match "
                   "ML community conventions. When this field is "
                   "present, the data_type field MUST be STRING")
FIELD_REPEATED_PACKED(int64_t, int64_data, 7,
                      "For int64. When this field is present, the data_type field MUST be INT64")
FIELD_STR(name, 8, "Optionally, a name for the tensor.")
FIELD_BYTES(
    raw_data, 9,
    "Serializations can either use one of the fields above, or use this raw bytes field. The "
    "only exception is the string case, where one is required to store the content in the "
    "repeated bytes string_data field. When this raw_data field is used to store tensor "
    "value, elements MUST be stored in as fixed-width, little-endian order. Floating-point "
    "data types MUST be stored in IEEE 754 format. Complex64 elements must be written as two "
    "consecutive FLOAT values, real component first. Complex128 elements must be written as "
    "two consecutive DOUBLE values, real component first. Boolean type MUST be written one "
    "byte per tensor element (00000001 for true, 00000000 for false). uint4 and int4 values "
    "must be packed to 4bitx2, the first element is stored in the 4 LSB and the second "
    "element is stored in the 4 MSB. uint2 and int2 values are packed four per byte from LSB "
    "to MSB. float6e2m3 and float6e3m2 values are packed four at a time into three bytes as a "
    "contiguous LSB-first bitstream. A partial final group is zero-padded and the byte length "
    "is ceil(6 * num_elements / 8). Note: the advantage of specific field rather than the "
    "raw_data field is that in some cases (e.g. int data), protobuf does a better packing "
    "via variable length storage, and may lead to smaller binary footprint. When this field "
    "is present, the data_type field MUST NOT be STRING or UNDEFINED.")
FIELD_REPEATED_PACKED(
    double, double_data, 10,
    "For double Complex128 tensors are encoded as a single array of doubles, with the real "
    "components appearing in odd numbered positions, and the corresponding imaginary component "
    "appearing in the subsequent even numbered position. (e.g., [1.0 + 2.0i, 3.0 + 4.0i] is "
    "encoded as [1.0, 2.0 ,3.0 ,4.0] When this field is present, the data_type field MUST be "
    "DOUBLE or COMPLEX128.")
FIELD_REPEATED_PACKED(uint64_t, uint64_data, 11,
                      "For uint64 and uint32 values. When this field is present, the data_type "
                      "field MUST be UINT32 or UINT64.")
FIELD_STR(doc_string, 12, "A human-readable documentation for this tensor. Markdown is allowed.")
FIELD_REPEATED_PROTO(
    StringStringEntryProto, external_data, 13,
    "Data can be stored inside the protobuf file using type-specific fields or raw_data. "
    "Alternatively, raw bytes data can be stored in an external file, using the external_data "
    "field. external_data stores key-value pairs describing data location. Recognized keys "
    "are: "
    "- location (required) - POSIX filesystem path relative to the directory where "
    "the ONNX protobuf model was stored "
    "- offset (optional) - position of byte at which stored data begins. Integer stored as "
    "string. "
    "Offset values SHOULD be multiples 4096 (page size) to enable mmap support. "
    "- length (optional) - number of bytes containing data. Integer stored as string. "
    "- checksum (optional) - SHA1 digest of file specified in under 'location' key.")
FIELD_OPTIONAL_ENUM(
    DataLocation, data_location, 14,
    "Location of the data for this tensor. MUST be one of: - DEFAULT - data stored inside the "
    "protobuf message. Data is stored in raw_data (if set) otherwise in type-specified field. "
    "- EXTERNAL - data stored in an external location as described by external_data field. If "
    "value not set, data is stored in raw_data (if set) otherwise in type-specified field.")
FIELD_REPEATED_PROTO(StringStringEntryProto, metadata_props, 16,
                     "Named metadata values; keys should be distinct.")
inline TensorProto() { data_type_ = DataType::UNDEFINED; }
inline void Clear() {
  this->~TensorProto();
  new (this) TensorProto();
}
/** Sets raw_data from a byte buffer (protobuf bytes-field compat). */
inline void set_raw_data(const void *data, size_t size) { raw_data_.assign(data, size); }
/** Sets raw_data from a std::string (protobuf bytes-field compat). */
inline void set_raw_data(const std::string &data) { set_raw_data(data.data(), data.size()); }
inline void clear_raw_data() { raw_data_.clear(); }
inline void set_data_type(int v) { data_type_ = static_cast<DataType>(v); }
/** Returns whether raw_data is present, including an explicitly set empty value. */
inline bool is_raw_data() const { return has_raw_data(); }
/**
 * Sets the tensor raw data to a borrowed view of an external buffer and attaches
 * a custom deleter called when all references to that buffer are dropped.
 *
 * Stores ptr/sz as a borrowed view (identical to calling
 * ``ref_raw_data().assign_borrowed(ptr, sz)``), but additionally schedules
 * deleter() for invocation when the last copy of the internal owner token is
 * destroyed (i.e., when the TensorProto, and all copies of it sharing the same
 * buffer, go out of scope or are overwritten).
 *
 * The deleter receives no arguments and returns void.  Any callable — lambda,
 * function pointer, or functor — is accepted.
 *
 * @param ptr     Pointer to the first byte of tensor raw data.
 * @param sz      Number of raw data bytes.
 * @param deleter Callable invoked once when the backing storage is released.
 */
template <typename Deleter>
inline void set_raw_data_with_deleter(const uint8_t *ptr, size_t sz, Deleter &&deleter) {
  raw_data_.assign_with_deleter(ptr, sz, std::forward<Deleter>(deleter));
}
/**
 * Attaches a custom deleter to this tensor's ``raw_data`` without changing the stored bytes.
 *
 * Unlike ``set_raw_data_with_deleter``, the current ``raw_data`` pointer/size and storage mode
 * (owned or borrowed) are left untouched; only a cleanup callback is registered.  deleter() is
 * invoked once when the last copy of the internal owner token is destroyed (i.e., when the
 * TensorProto, and all copies of it sharing the same buffer, go out of scope or the buffer is
 * overwritten/cleared).  Any previously attached deleter/owner token is replaced.
 *
 * The deleter receives no arguments and returns void.  Any callable — lambda, function pointer,
 * or functor — is accepted.
 *
 * @param deleter Callable invoked once when the backing storage is released.
 */
template <typename Deleter> inline void attach_raw_data_deleter(Deleter &&deleter) {
  raw_data_.attach_deleter(std::forward<Deleter>(deleter));
}
/**
 * Loads the raw bytes of this tensor from the external file described by
 * its ``external_data`` field into ``raw_data``.
 *
 * Recognized ``external_data`` keys are ``location`` (required), ``offset``
 * (optional) and ``length`` (optional, also accepted as ``size``).
 * The tensor must have ``data_location == EXTERNAL``.
 *
 * The ``external_data`` and ``data_location`` fields are preserved so the
 * tensor still describes where the data originally lives.
 * When a deferred source exists, reloads that immutable source instead of
 * resolving metadata against base_dir again.
 *
 * @param base_dir Directory containing the external data file. The final
 *        path is ``base_dir / location``. When empty, ``location`` is used
 *        as-is.
 */
void LoadExternalData(const std::string &base_dir = "");
/** Retains a non-serialized, immutable backing-file range for deferred raw tensor data. */
std::shared_ptr<const DeferredWeightSource> deferred_weight_source;
/** Returns whether this tensor retains a recoverable backing source. */
bool HasDeferredWeight() const { return deferred_weight_source != nullptr; }
/** Loads this tensor's deferred bytes; returns false if already loaded. */
bool LoadDeferredWeight();
/** Releases this tensor's payload ownership; returns false if already unloaded.
 *  Existing owning views or consumers may keep their copies alive. */
bool UnloadDeferredWeight();
/** Writes the external payload after validating its metadata, offset, and padding. */
void WriteExternalData(utils::BinaryWriteStream &stream, const SerializeOptions &options) const;
/**
 * Computes a hash of the tensor content, ignoring the tensor ``name``.
 *
 * The element type and shape are always mixed in, followed by the size of
 * every payload field (raw_data, the typed data arrays, string_data and
 * external_data). External metadata keys and values are always hashed in order
 * without loading external payloads. When ``include_content`` is true the payload
 * bytes and string entries themselves are hashed as well, producing a more
 * discriminating (but costlier) value; when false only the inline payload sizes
 * are mixed in, yielding a cheap hash suitable for bucketing candidates that are
 * then compared exactly.
 *
 * @param include_content When true, hashes the payload bytes; when false,
 *        hashes only the inline payload sizes and external metadata.
 * Returns: A 64-bit hash of the selected fields.
 */
int64_t ContentHash(bool include_content) const;
END_PROTO()

// SparseTensorProto

// message SparseTensorProto {
//   optional TensorProto values = 1;
//   optional TensorProto indices = 2;
//   repeated int64 dims = 3;
// }
BEGIN_PROTO(SparseTensorProto, "A sparse tensor.")
FIELD(TensorProto, values, 1,
      "The sequence of non-default values are encoded as a tensor of shape [NNZ]. The "
      "default-value is zero for numeric tensors, and empty-TypeProto::TensorString for string "
      "tensors. values must have a non-empty name present which serves as a name for "
      "SparseTensorProto when used in sparse_initializer list.")
FIELD(TensorProto, indices, 2,
      "The indices of the non-default values, which may be stored in one of two formats. (a) "
      "Indices can be a tensor of shape [NNZ, rank] with the [i,j]-th value corresponding to "
      "the j-th index of the i-th value (in the values tensor). (b) Indices can be a tensor of "
      "shape [NNZ], in which case the i-th value must be the linearized-index of the i-th "
      "value (in the values tensor). The linearized-index can be converted into an index tuple "
      "(k_1,...,k_rank) using the shape provided below. The indices must appear in ascending "
      "order without duplication. In the first format, the ordering is lexicographic-ordering: "
      "e.g., index-value [1,4] must appear before [2,1].")
FIELD_REPEATED(int64_t, dims, 3, "The shape.")
END_PROTO()

// TypeProto

class StructTypeProto;
class ViewTypeProto;
class ChartTypeProto;

// message TypeProto {
//   message Tensor {
//     optional int32 elem_type = 1;
//     optional TensorShapeProto shape = 2;
//   }
//   message Sequence {
//     optional TypeProto elem_type = 1;
//   };
//   message Map {
//     optional int32 key_type = 1;
//     optional TypeProto value_type = 2;
//   };
//   message Optional {
//     optional TypeProto elem_type = 1;
//   };
//   message SparseTensor {
//     optional int32 elem_type = 1;
//     optional TensorShapeProto shape = 2;
//   }
//   message Opaque {
//     optional string domain = 1;
//     optional string name = 2;
//   }
//   oneof value {
//     Tensor tensor_type = 1;
//     Sequence sequence_type = 4;
//     Map map_type = 5;
//     Optional optional_type = 9;
//     SparseTensor sparse_tensor_type = 8;
//     Opaque opaque_type = 7;
//     StructTypeProto struct_type = 1000;  // onnx-light extension
//     ViewTypeProto view_type = 1001;      // onnx-light extension
//     ChartTypeProto chart_type = 1002;    // onnx-light extension
//   }
//   optional string denotation = 6;
// }
BEGIN_PROTO_NOINIT(TypeProto, "Defines a type, it can be a tensor type (element type and "
                              "shape), a sequence of the same element type, ...")

// message Tensor {
//   optional int32 elem_type = 1;
//   optional TensorShapeProto shape = 2;
// }
BEGIN_PROTO(Tensor, "Defines a tensor type (element type, shape).")
FIELD_OPTIONAL_ENUM(
    TensorProto::DataType, elem_type, 1,
    "This field MUST NOT have the value of UNDEFINED. This field MUST have a valid "
    "TensorProto.DataType value. This field MUST be present for this version of the IR.")
FIELD_OPTIONAL(TensorShapeProto, shape, 2, "The shape.")
inline void set_elem_type(int v) { elem_type_ = static_cast<TensorProto::DataType>(v); }
END_PROTO()

// message SparseTensor {
//   optional int32 elem_type = 1;
//   optional TensorShapeProto shape = 2;
// }
BEGIN_PROTO(SparseTensor, "Defines a sparse tensor type (element type, shape)")
FIELD_OPTIONAL_ENUM(
    TensorProto::DataType, elem_type, 1,
    "This field MUST NOT have the value of UNDEFINED. This field MUST have a valid "
    "TensorProto.DataType value. This field MUST be present for this version of the IR.")
FIELD_OPTIONAL(TensorShapeProto, shape, 2, "The shape.")
inline void set_elem_type(int v) { elem_type_ = static_cast<TensorProto::DataType>(v); }
END_PROTO()

// message Sequence {
//   optional TypeProto elem_type = 1;
// }
BEGIN_PROTO(Sequence, "Defines the type of each element in a sequence.")
FIELD_OPTIONAL(TypeProto, elem_type, 1,
               "The type and optional shape of each element of the sequence. This field MUST "
               "be present for this version of the IR.")
END_PROTO()

// message Optional {
//   optional TypeProto elem_type = 1;
// }
BEGIN_PROTO(Optional, "Defines the type of an optional value.")
FIELD_OPTIONAL(
    TypeProto, elem_type, 1,
    "The type and optional shape of the element wrapped. This field MUST be present for this "
    "version of the IR. Possible values correspond to OptionalProto.DataType enum")
END_PROTO()

// message Map {
//   optional int32 key_type = 1;
//   optional TypeProto value_type = 2;
// }
BEGIN_PROTO(Map, "Defines the type of the key and the type of each value in a dictionary.")
FIELD_DEFAULT(
    int32_t, key_type, 1, -1,
    "This field MUST have a valid TensorProto.DataType value. This field MUST be present for "
    "this version of the IR. This field MUST refer to an integral type ([U]INT{8|16|32|64}) "
    "or STRING optional int32 key_type = 1;")
FIELD_OPTIONAL(TypeProto, value_type, 2, "This field MUST be present for this version of the IR.")
END_PROTO()

// message Opaque {
//   optional string domain = 1;
//   optional string name = 2;
// }
BEGIN_PROTO(Opaque, "Defines an opaque, runtime-specific type identified by a domain and name.")
FIELD_STR(domain, 1, "The domain of the opaque type.")
FIELD_STR(name, 2, "The name of the opaque type.")
END_PROTO()

inline TypeProto() {}
FIELD_OPTIONAL_ONEOF(Tensor, tensor_type, 1, type, "The type of a tensor.")
FIELD_OPTIONAL_ONEOF(Sequence, sequence_type, 4, type, "The type of a sequence.")
FIELD_OPTIONAL_ONEOF(Map, map_type, 5, type, "The type of a map.")
FIELD_OPTIONAL_ONEOF(Opaque, opaque_type, 7, type, "The type of an opaque object.")
FIELD_STR(denotation, 6,
          "An optional denotation can be used to denote the whole type with a standard "
          "semantic description as to what is stored inside. Refer to "
          "https://github.com/onnx/onnx/blob/main/docs/"
          "TypeDenotation.md#type-denotation-definition for pre-defined type denotations.")
FIELD_OPTIONAL_ONEOF(SparseTensor, sparse_tensor_type, 8, type, "Type of the sparse tensor")
FIELD_OPTIONAL_ONEOF(Optional, optional_type, 9, type, "The type of an optional.")
FIELD_OPTIONAL_ONEOF(StructTypeProto, struct_type, 1000, type,
                     "The type of a structured value. Field numbers 1000-1099 are reserved for "
                     "onnx-light extensions so upstream ONNX keeps the low-numbered range. A "
                     "StructTypeProto with no kind is an unconstrained category, permitted only "
                     "here (never as a declaration or an encoded payload layout).")
FIELD_OPTIONAL_ONEOF(ViewTypeProto, view_type, 1001, type,
                     "The type of a view (a table, see ViewProto): its number of rows and the "
                     "schema of its blocks.")
FIELD_OPTIONAL_ONEOF(ChartTypeProto, chart_type, 1002, type,
                     "The type of a chart (see ChartProto): its kind and the type of its view.")
ONEOF(type, tensor_type_, sequence_type_, map_type_, opaque_type_, sparse_tensor_type_,
      optional_type_, struct_type_, view_type_, chart_type_)
inline bool has_type() const {
  return has_tensor_type() || has_sequence_type() || has_map_type() || has_sparse_tensor_type() ||
         has_optional_type() || has_opaque_type() || has_struct_type() || has_view_type() ||
         has_chart_type();
}
inline bool is_set() const { return has_type(); }
enum ValueCase : int32_t {
  kUndefined = 0,
  kTensorType = 1,
  kSparseTensorType = 2,
  kSequenceType = 3,
  kMapType = 4,
  kOptionalType = 5,
  kOpaqueType = 6,
  kStructType = 7,
  kViewType = 8,
  kChartType = 9,
};
static const ValueCase VALUE_NOT_SET = ValueCase::kUndefined;
inline ValueCase value_case() const {
  if (has_tensor_type())
    return ValueCase::kTensorType;
  if (has_sparse_tensor_type())
    return ValueCase::kSparseTensorType;
  if (has_sequence_type())
    return ValueCase::kSequenceType;
  if (has_map_type())
    return ValueCase::kMapType;
  if (has_optional_type())
    return ValueCase::kOptionalType;
  if (has_opaque_type())
    return ValueCase::kOpaqueType;
  if (has_struct_type())
    return ValueCase::kStructType;
  if (has_view_type())
    return ValueCase::kViewType;
  if (has_chart_type())
    return ValueCase::kChartType;
  return ValueCase::kUndefined;
}
END_PROTO()

// AffineLayoutProto

// message AffineLayoutProto {
//   TensorProto.DataType storage_type = 1;
//   TensorProto scale = 2;
//   optional TensorProto zero_point = 3;
//   optional int64 axis = 4;
//   optional uint64 block_size = 5;
//   optional int32 signed_storage = 6;
// }
BEGIN_PROTO(AffineLayoutProto,
            "Describes the built-in affine (linear) quantization layout of an EncodedValueProto. "
            "The branch is deliberately closed: other affine forms use a structured layout "
            "instead of extending this message.")
FIELD_OPTIONAL_ENUM(TensorProto::DataType, storage_type, 1,
                    "Element type of the stored codes. It MUST be one of INT8, UINT8, INT4, "
                    "UINT4, INT2 or UINT2 and the payload holds only row-major codes packed like "
                    "TensorProto.raw_data. Exactly one of storage_type and signed_storage MUST "
                    "be present. When storage_type is absent, signed_storage determines "
                    "signedness and the code width is inferred from the logical element count "
                    "and payload byte length; the payload MUST identify exactly one of the "
                    "supported 2-bit, 4-bit or 8-bit widths. N is the product of the concrete "
                    "dimensions in EncodedValueProto.logical_type.tensor_type.shape. B is either "
                    "EncodedValueProto.raw_data.size() for an inline payload or the numeric "
                    "'length' entry in EncodedValueProto.external_data when data_location is "
                    "EXTERNAL. Two-bit storage matches when B == ceil(N / 4) == N / 4 + "
                    "(N % 4 != 0), 4-bit storage matches when B == ceil(N / 2) == N / 2 + N % 2, "
                    "and 8-bit storage matches when B == N. Exactly one equality MUST hold; "
                    "signed_storage then selects the signed INT2, INT4 or INT8 type when equal to "
                    "1, and the corresponding unsigned type otherwise.")
FIELD_OPTIONAL(TensorProto, scale, 2,
               "Scalar or parameter tensor with a floating element type. This field MUST be "
               "present for a valid affine layout.")
FIELD_OPTIONAL(TensorProto, zero_point, 3,
               "Optional zero point with element type storage_type. It defaults to zero.")
FIELD_OPTIONAL(int64_t, axis, 4,
               "Omitting axis selects per-tensor quantization; setting it selects per-axis "
               "parameters.")
FIELD_OPTIONAL(uint64_t, block_size, 5,
               "Blocked quantization along axis. It is valid only together with axis.")
FIELD_OPTIONAL(int32_t, signed_storage, 6,
               "Signedness of stored integer codes when storage_type is absent: 0 is unsigned "
               "and 1 is signed. The code width is inferred from the logical shape and payload "
               "size and must identify exactly one supported width.")
END_PROTO()

// StructTypeProto

class FunctionProto;

// message StructTypeProto {
//   message Structure {
//     message Field {
//       string name = 1;
//       oneof content {
//         TypeProto type = 2;
//         TensorProto constant = 4;
//       }
//       string doc_string = 3;
//     }
//     repeated Field field = 1;
//   }
//   message BitPacking {
//     message Component {
//       string name = 1;
//       uint32 bit_width = 2;
//     }
//     repeated Component component = 1;
//     uint64 dimension = 2;
//   }
//   message Array {
//     TypeProto element_type = 1;
//     uint64 dimension = 2;
//   }
//   oneof kind {
//     Array array = 1;
//     Structure structure = 2;
//     BitPacking bit_packing = 3;
//     uint64 type_ref = 4;
//   }
//   optional FunctionProto decoder = 5;
//   optional FunctionProto encoder = 6;
//   string name = 7;
//   string doc_string = 8;
//   repeated StringStringEntryProto metadata_props = 9;
//   optional uint64 type_id = 10;
// }
BEGIN_PROTO_NOINIT(
    StructTypeProto,
    "Describes a struct's fields and types: a concrete declaration selects array, bit_packing "
    "or structure, and each field selects either a value type or a tensor constant. A fixed "
    "physical size is an eligibility condition for byte encoding, not a requirement on every "
    "struct.")

// message Structure {
//   message Field {
//     string name = 1;
//     oneof content {
//       TypeProto type = 2;
//       TensorProto constant = 4;
//     }
//     string doc_string = 3;
//   }
//   repeated Field field = 1;
// }
BEGIN_PROTO(Structure, "An ordered list of named fields.")

// message Field {
//   string name = 1;
//   oneof content {
//     TypeProto type = 2;
//     TensorProto constant = 4;
//   }
//   string doc_string = 3;
// }
BEGIN_PROTO(Field, "One named field holding either a value type or a shared format constant.")
FIELD_STR(name, 1, "Field name, unique within the enclosing structure.")
FIELD_OPTIONAL_ONEOF(TypeProto, type, 2, content,
                     "Type of the field value. It follows the existing TypeProto validation "
                     "rules for tensors, nested structs, sequences, maps and optional values.")
FIELD_STR(doc_string, 3, "A human-readable documentation for this field. Markdown is allowed.")
FIELD_OPTIONAL_ONEOF(TensorProto, constant, 4, content,
                     "The actual shared format constant, not a graph input. It must have "
                     "concrete dimensions and matching data, and contributes zero payload bytes.")
ONEOF(content, type_, constant_)
inline bool has_content() const { return has_type() || has_constant(); }
enum ContentCase : int32_t {
  CONTENT_NOT_SET = 0,
  kType = 2,
  kConstant = 4,
};
inline ContentCase content_case() const {
  if (has_type())
    return ContentCase::kType;
  if (has_constant())
    return ContentCase::kConstant;
  return ContentCase::CONTENT_NOT_SET;
}
END_PROTO()

FIELD_REPEATED_PROTO(Field, field, 1, "Fields in declaration order.")
END_PROTO()

// message BitPacking {
//   message Component {
//     string name = 1;
//     uint32 bit_width = 2;
//   }
//   repeated Component component = 1;
//   uint64 dimension = 2;
// }
BEGIN_PROTO(BitPacking, "A tight repetition of a group of named bit fields.")

// message Component {
//   string name = 1;
//   uint32 bit_width = 2;
// }
BEGIN_PROTO(Component, "One named bit field inside a bit-packing group.")
FIELD_STR(name, 1, "Component name, unique within the enclosing bit packing.")
FIELD_DEFAULT(uint32_t, bit_width, 2, 0, "Width of the component in bits, strictly positive.")
END_PROTO()

FIELD_REPEATED_PROTO(Component, component, 1,
                     "Components of one group, laid out from the least significant bit.")
FIELD_DEFAULT(uint64_t, dimension, 2, 0, "Number of repeated groups, an explicit concrete count.")
END_PROTO()

// message Array {
//   TypeProto element_type = 1;
//   uint64 dimension = 2;
// }
BEGIN_PROTO(Array, "A tight repetition of a single element type.")
FIELD_OPTIONAL(TypeProto, element_type, 1, "Type of one element.")
FIELD_DEFAULT(uint64_t, dimension, 2, 0, "Number of elements, an explicit concrete count.")
END_PROTO()

inline StructTypeProto() {}
FIELD_OPTIONAL_ONEOF(Array, array, 1, kind, "Array declaration.")
FIELD_OPTIONAL_ONEOF(Structure, structure, 2, kind, "Structure declaration.")
FIELD_OPTIONAL_ONEOF(BitPacking, bit_packing, 3, kind, "Bit-packing declaration.")
FIELD_OPTIONAL_ONEOF(uint64_t, type_ref, 4, kind,
                     "Reference to a declaration in ModelProto.struct_types. A type_ref carries "
                     "only the referenced ID: declaration fields, metadata, codecs and another "
                     "kind must be absent.")
ONEOF(kind, array_, structure_, bit_packing_, type_ref_)
FIELD_OPTIONAL(FunctionProto, decoder, 5,
               "Optional decoder. Only the concrete root's codec is invoked; a nested type_ref "
               "contributes layout and constants but not its own decoder or encoder.")
FIELD_OPTIONAL(FunctionProto, encoder, 6, "Optional encoder, mirroring decoder.")
FIELD_STR(name, 7, "A human-readable name for this declaration.")
FIELD_STR(doc_string, 8, "A human-readable documentation for this type. Markdown is allowed.")
FIELD_REPEATED_PROTO(StringStringEntryProto, metadata_props, 9,
                     "Named metadata values; keys should be distinct.")
FIELD_OPTIONAL(uint64_t, type_id, 10,
               "Nonzero, model-scoped stable format identity. Each ID has exactly one "
               "declaration in ModelProto.struct_types; an inline declaration has no type_id "
               "and cannot be referenced.")
inline bool has_kind() const {
  return has_array() || has_structure() || has_bit_packing() || has_type_ref();
}
enum KindCase : int32_t {
  KIND_NOT_SET = 0,
  kArray = 1,
  kStructure = 2,
  kBitPacking = 3,
  kTypeRef = 4,
};
inline KindCase kind_case() const {
  if (has_array())
    return KindCase::kArray;
  if (has_structure())
    return KindCase::kStructure;
  if (has_bit_packing())
    return KindCase::kBitPacking;
  if (has_type_ref())
    return KindCase::kTypeRef;
  return KindCase::KIND_NOT_SET;
}
inline void Clear() {
  this->~StructTypeProto();
  new (this) StructTypeProto();
}
END_PROTO()

// EncodedValueProto

// message EncodedValueProto {
//   oneof layout {
//     AffineLayoutProto affine = 1;
//     StructTypeProto struct_type = 2;
//   }
//   optional TypeProto logical_type = 3;
//   bytes raw_data = 4;
//   repeated StringStringEntryProto external_data = 5;
//   optional TensorProto.DataLocation data_location = 6;
//   string name = 7;
//   string doc_string = 8;
//   string parameter_ref = 10;
// }
BEGIN_PROTO(EncodedValueProto,
            "One value container with an optional logical tensor type and shape, a layout "
            "choice and an owned or external payload with a known byte extent. Payload byte "
            "length and the resolved element size determine the record count; no physical "
            "shape or redundant count is serialized.")
FIELD_OPTIONAL_ONEOF(AffineLayoutProto, affine, 1, layout, "Built-in affine layout.")
FIELD_OPTIONAL_ONEOF(StructTypeProto, struct_type, 2, layout,
                     "Structured layout: an exact type_ref or a concrete inline "
                     "declaration eligible for byte encoding.")
ONEOF(layout, affine_, struct_type_)
FIELD_OPTIONAL(TypeProto, logical_type, 3,
               "Decoded type and shape when the value denotes a tensor. It is required, with "
               "concrete dimensions, for the affine branch.")
FIELD_BYTES(raw_data, 4,
            "Inline payload holding a flat sequence of encoded records. It is mutually "
            "exclusive with external_data, and an empty inline payload represents zero records.")
FIELD_REPEATED_PROTO(StringStringEntryProto, external_data, 5,
                     "External payload description. data_location == EXTERNAL requires a "
                     "'location' entry and an explicit 'length'; 'offset' is optional.")
FIELD_OPTIONAL_ENUM(TensorProto::DataLocation, data_location, 6,
                    "DEFAULT reads raw_data, EXTERNAL reads the external payload.")
FIELD_STR(name, 7, "Name of the value; graph-scoped and unique across all initializers.")
FIELD_STR(doc_string, 8, "A human-readable documentation for this value. Markdown is allowed.")
FIELD_STR(parameter_ref, 10, "Model-level shared numerical quantization parameter set.")
inline bool has_layout() const { return has_affine() || has_struct_type(); }
enum LayoutCase : int32_t {
  LAYOUT_NOT_SET = 0,
  kAffine = 1,
  kStructType = 2,
};
inline LayoutCase layout_case() const {
  if (has_affine())
    return LayoutCase::kAffine;
  if (has_struct_type())
    return LayoutCase::kStructType;
  return LayoutCase::LAYOUT_NOT_SET;
}
/** Sets raw_data from a byte buffer (protobuf bytes-field compat). */
inline void set_raw_data(const void *data, size_t size) { raw_data_.assign(data, size); }
/** Sets raw_data from a std::string (protobuf bytes-field compat). */
inline void set_raw_data(const std::string &data) { set_raw_data(data.data(), data.size()); }
inline void clear_raw_data() { raw_data_.clear(); }
/** Returns whether raw_data is present, including an explicitly set empty value. */
inline bool is_raw_data() const { return has_raw_data(); }
/**
 * Sets the payload to a borrowed view of an external buffer and attaches a custom deleter
 * called when all references to that buffer are dropped. See
 * ``TensorProto::set_raw_data_with_deleter``.
 *
 * @param ptr     Pointer to the first payload byte.
 * @param sz      Number of payload bytes.
 * @param deleter Callable invoked once when the backing storage is released.
 */
template <typename Deleter>
inline void set_raw_data_with_deleter(const uint8_t *ptr, size_t sz, Deleter &&deleter) {
  raw_data_.assign_with_deleter(ptr, sz, std::forward<Deleter>(deleter));
}
/**
 * Attaches a custom deleter to this value's payload without changing the stored bytes.
 *
 * @param deleter Callable invoked once when the backing storage is released.
 */
template <typename Deleter> inline void attach_raw_data_deleter(Deleter &&deleter) {
  raw_data_.attach_deleter(std::forward<Deleter>(deleter));
}
END_PROTO()

BEGIN_PROTO(PagedCacheBlockProto, "One immutable KV page with a contiguous logical token range.")
FIELD_OPTIONAL(int64_t, start, 1, "Logical offset of the first token.")
FIELD_OPTIONAL(int64_t, length, 2, "Number of valid tokens, positive and no greater than capacity.")
FIELD_OPTIONAL_ONEOF(TensorProto, key, 3, key_payload, "Inline dense key tensor.")
FIELD_OPTIONAL_ONEOF(EncodedValueProto, encoded_key, 5, key_payload, "Inline encoded key tensor.")
ONEOF(key_payload, key_, encoded_key_)
FIELD_OPTIONAL_ONEOF(TensorProto, value, 4, value_payload, "Inline dense value tensor.")
FIELD_OPTIONAL_ONEOF(EncodedValueProto, encoded_value, 6, value_payload,
                     "Inline encoded value tensor.")
ONEOF(value_payload, value_, encoded_value_)
inline bool has_key_payload() const { return has_key() || has_encoded_key(); }
inline bool has_value_payload() const { return has_value() || has_encoded_value(); }
END_PROTO()

BEGIN_PROTO(PagedCacheProto,
            "A serializable KV cache. Pages have contiguous token ranges and independently "
            "dense or encoded FLOAT [batch,heads,capacity,width] key/value payloads. Model-local "
            "type and quantization parameter references are resolved against the containing "
            "model.")
FIELD_REPEATED_PROTO(PagedCacheBlockProto, blocks, 1, "Ordered immutable KV pages.")
FIELD_STR(name, 2, "Graph-scoped initializer name, unique across initializer categories.")
FIELD_STR(doc_string, 3, "Human-readable documentation.")
END_PROTO()

// message ViewBlockProto {
//   repeated string column_names = 1;
//   optional TypeProto type = 2;
//   oneof data {
//     string initializer = 3;
//     TensorProto tensor = 4;
//     EncodedValueProto encoded_value = 5;
//   }
//   optional string doc_string = 6;
//   optional TensorProto validity = 7;
//   optional TensorProto dictionary = 8;
// }
BEGIN_PROTO(ViewBlockProto,
            "One block of a view: columns sharing a logical type, stored in a matrix of shape "
            "[number of columns, number of rows]. A block without data only declares a schema.")
FIELD_REPEATED(utils::String, column_names, 1,
               "Column names, one per row of the matrix, unique within the view.")
FIELD_OPTIONAL(TypeProto, type, 2,
               "Logical type of the elements: tensor_type or struct_type. It is the type before "
               "any encoding, STRING when the block has a dictionary.")
FIELD_STR_ONEOF(initializer, 3, data,
                "Name of a dense or encoded initializer of the enclosing graph.")
FIELD_OPTIONAL_ONEOF(TensorProto, tensor, 4, data, "Dense data.")
FIELD_OPTIONAL_ONEOF(EncodedValueProto, encoded_value, 5, data, "Encoded data.")
ONEOF(data, initializer_, tensor_, encoded_value_)
FIELD_STR(doc_string, 6, "Human-readable documentation.")
FIELD_OPTIONAL(TensorProto, validity, 7,
               "Optional BOOL or UINT8 mask with the shape of the data, 0 marks a missing value.")
FIELD_OPTIONAL(TensorProto, dictionary, 8,
               "Optional 1-D STRING tensor. The data then holds INT32 codes, -1 is missing.")
inline bool has_data() const { return has_initializer() || has_tensor() || has_encoded_value(); }
END_PROTO()

// message ViewProto {
//   optional string name = 1;
//   optional int64 num_rows = 2;
//   repeated ViewBlockProto blocks = 3;
//   optional string doc_string = 4;
//   repeated string column_order = 5;
//   repeated StringStringEntryProto metadata_props = 6;
//   repeated string index_columns = 7;
//   optional ViewProto column_index = 8;
// }
BEGIN_PROTO(ViewProto,
            "A table whose columns are grouped by type into blocks. A view is a graph initializer "
            "or a standalone message.")
FIELD_STR(name, 1, "Graph-scoped initializer name, unique across initializer categories.")
FIELD_OPTIONAL(int64_t, num_rows, 2, "Number of rows. Unset or -1 means unknown.")
FIELD_REPEATED_PROTO(ViewBlockProto, blocks, 3, "Blocks of columns.")
FIELD_STR(doc_string, 4, "Human-readable documentation.")
FIELD_REPEATED(utils::String, column_order, 5,
               "Display order, a permutation of all column names. Empty keeps the block order.")
FIELD_REPEATED_PROTO(StringStringEntryProto, metadata_props, 6, "Named metadata values.")
FIELD_REPEATED(utils::String, index_columns, 7, "Names of the columns indexing the rows.")
FIELD_OPTIONAL(ViewProto, column_index, 8,
               "Optional levels of the column labels: one row per data column, index columns "
               "excluded, in display order, and one column per level. An unnamed level has an "
               "empty name.")
/** Returns the number of rows, or -1 when it is unknown. */
inline int64_t known_num_rows() const { return has_num_rows() ? *num_rows_ : -1; }
END_PROTO()

// message ViewTypeProto {
//   optional TensorShapeProto.Dimension num_rows = 1;
//   repeated ViewBlockProto blocks = 2;
//   repeated string column_order = 3;
// }
BEGIN_PROTO(ViewTypeProto,
            "The type of a view: its number of rows and the schema of its blocks. The blocks "
            "carry column names and types but no data. No block means the columns are unknown.")
FIELD_OPTIONAL(TensorShapeProto::Dimension, num_rows, 1,
               "Number of rows, a value, a symbolic name or unset when it is unknown.")
FIELD_REPEATED_PROTO(ViewBlockProto, blocks, 2, "Schema of the blocks, without data.")
FIELD_REPEATED(utils::String, column_order, 3,
               "Display order, a permutation of all column names. Empty keeps the block order.")
END_PROTO()

// message ChartTypeProto {
//   optional string type = 1;
//   optional ViewTypeProto view = 2;
// }
BEGIN_PROTO(ChartTypeProto, "The type of a chart: its kind and the type of the view it draws.")
FIELD_STR(type, 1, "Kind of chart, such as 'hist' or 'xy'. Empty when it is unknown.")
FIELD_OPTIONAL(ViewTypeProto, view, 2, "Type of the view drawn by the chart, unset if unknown.")
END_PROTO()

// message ChartProto {
//   optional string name = 1;
//   optional ViewProto view = 2;
//   optional string type = 3;
//   repeated StringStringEntryProto metadata_props = 4;
//   optional string doc_string = 5;
// }
BEGIN_PROTO(ChartProto, "A chart: the view it draws and the options needed to draw it.")
FIELD_STR(name, 1, "Graph-scoped initializer name, unique across initializer categories.")
FIELD_OPTIONAL(ViewProto, view, 2, "Data drawn by the chart.")
FIELD_STR(type, 3, "Kind of chart, such as 'line' or 'bar'. The set of values is open.")
FIELD_REPEATED_PROTO(StringStringEntryProto, metadata_props, 4, "Options of the chart.")
FIELD_STR(doc_string, 5, "Human-readable documentation.")
END_PROTO()

BEGIN_PROTO(ExtendedInitializerProto,
            "A graph initializer represented by exactly one onnx-light extension payload.")
inline ExtendedInitializerProto(const ExtendedInitializerProto &other) { CopyFrom(other); }
inline ExtendedInitializerProto &operator=(const ExtendedInitializerProto &other) {
  CopyFrom(other);
  return *this;
}
inline ExtendedInitializerProto(ExtendedInitializerProto &&other) noexcept = default;
inline ExtendedInitializerProto &operator=(ExtendedInitializerProto &&other) noexcept = default;
FIELD_OPTIONAL_ONEOF(EncodedValueProto, encoded_value, 1, value, "Encoded constant payload.")
FIELD_OPTIONAL_ONEOF(PagedCacheProto, paged_cache, 2, value, "Paged KV cache payload.")
FIELD_OPTIONAL_ONEOF(ViewProto, view, 3, value, "Table payload.")
FIELD_OPTIONAL_ONEOF(ChartProto, chart, 4, value, "Chart payload.")
ONEOF(value, encoded_value_, paged_cache_, view_, chart_)
inline bool has_value() const {
  return has_encoded_value() || has_paged_cache() || has_view() || has_chart();
}
inline const utils::OptionalString &name() const {
  EXT_ENFORCE_INVALID(has_value(), "Extended initializer has no payload.");
  if (has_encoded_value())
    return encoded_value().name();
  if (has_paged_cache())
    return paged_cache().name();
  return has_view() ? view().name() : chart().name();
}
END_PROTO()

// ValueInfoProto

// message ValueInfoProto {
//   optional string name = 1;
//   optional TypeProto type = 2;
//   optional string doc_string = 3;
//   repeated StringStringEntryProto metadata_props = 4;
// }
BEGIN_PROTO(
    ValueInfoProto,
    "Defines information on value, including the name, the type, and the shape of the value.")
FIELD_STR(name, 1, "This field MUST be present in this version of the IR.")
FIELD_OPTIONAL(TypeProto, type, 2,
               "This field MUST be present in this version of the IR for inputs and outputs of "
               "the top-level graph.")
FIELD_STR(doc_string, 3, "A human-readable documentation for this tensor. Markdown is allowed.")
FIELD_REPEATED_PROTO(StringStringEntryProto, metadata_props, 4,
                     "Named metadata values; keys should be distinct.")
END_PROTO()

// AttributeProto
class GraphProto;

// message AttributeProto {
//   reserved 12, 16 to 19;
//   reserved "v";
//   enum AttributeType {
//     UNDEFINED = 0;
//     FLOAT = 1;
//     INT = 2;
//     STRING = 3;
//     TENSOR = 4;
//     GRAPH = 5;
//     SPARSE_TENSOR = 11;
//     TYPE_PROTO = 13;
//     FLOATS = 6;
//     INTS = 7;
//     STRINGS = 8;
//     TENSORS = 9;
//     GRAPHS = 10;
//     SPARSE_TENSORS = 12;
//     TYPE_PROTOS = 14;
//   }
//   optional string name = 1;
//   optional string ref_attr_name = 21;
//   optional string doc_string = 13;
//   optional AttributeType type = 20;
//   optional float f = 2;
//   optional int64 i = 3;
//   optional bytes s = 4;
//   optional TensorProto t = 5;
//   optional GraphProto g = 6;
//   optional SparseTensorProto sparse_tensor = 22;
//   optional TypeProto tp = 14;
//   repeated float floats = 7;
//   repeated int64 ints = 8;
//   repeated bytes strings = 9;
//   repeated TensorProto tensors = 10;
//   repeated GraphProto graphs = 11;
//   repeated SparseTensorProto sparse_tensors = 23;
//   repeated TypeProto type_protos = 15;
// }
BEGIN_PROTO_NOINIT(
    AttributeProto,
    "A named attribute containing either singular float, integer, string, graph, and "
    "tensor values, or repeated float, integer, string, graph, and tensor values. An "
    "AttributeProto MUST contain the name field, and *only one* of the following "
    "content fields, effectively enforcing a C/C++ union equivalent.")
enum AttributeType : int32_t {
  UNDEFINED = 0,
  FLOAT = 1,
  INT = 2,
  STRING = 3,
  TENSOR = 4,
  GRAPH = 5,
  SPARSE_TENSOR = 11,
  TYPE_PROTO = 13,

  FLOATS = 6,
  INTS = 7,
  STRINGS = 8,
  TENSORS = 9,
  GRAPHS = 10,
  SPARSE_TENSORS = 12,
  TYPE_PROTOS = 14,

  // Flat protobuf-style enumerator aliases (drop-in compatibility).
  AttributeProto_AttributeType_UNDEFINED = 0,
  AttributeProto_AttributeType_FLOAT = 1,
  AttributeProto_AttributeType_INT = 2,
  AttributeProto_AttributeType_STRING = 3,
  AttributeProto_AttributeType_TENSOR = 4,
  AttributeProto_AttributeType_GRAPH = 5,
  AttributeProto_AttributeType_SPARSE_TENSOR = 11,
  AttributeProto_AttributeType_TYPE_PROTO = 13,
  AttributeProto_AttributeType_FLOATS = 6,
  AttributeProto_AttributeType_INTS = 7,
  AttributeProto_AttributeType_STRINGS = 8,
  AttributeProto_AttributeType_TENSORS = 9,
  AttributeProto_AttributeType_GRAPHS = 10,
  AttributeProto_AttributeType_SPARSE_TENSORS = 12,
  AttributeProto_AttributeType_TYPE_PROTOS = 14,
};

inline static constexpr const char *AttributeType_Name(AttributeType t) {
  switch (t) {
  case FLOAT:
    return "FLOAT";
  case INT:
    return "INT";
  case STRING:
    return "STRING";
  case TENSOR:
    return "TENSOR";
  case GRAPH:
    return "GRAPH";
  case SPARSE_TENSOR:
    return "SPARSE_TENSOR";
  case TYPE_PROTO:
    return "TYPE_PROTO";
  case FLOATS:
    return "FLOATS";
  case INTS:
    return "INTS";
  case STRINGS:
    return "STRINGS";
  case TENSORS:
    return "TENSORS";
  case GRAPHS:
    return "GRAPHS";
  case SPARSE_TENSORS:
    return "SPARSE_TENSORS";
  case TYPE_PROTOS:
    return "TYPE_PROTOS";
  case UNDEFINED:
  default:
    return "UNDEFINED";
  }
}
/** Overload accepting int for protobuf compatibility. */
inline static constexpr const char *AttributeType_Name(int t) {
  return AttributeType_Name(static_cast<AttributeType>(t));
}

inline AttributeProto() { type_ = AttributeType::UNDEFINED; }

FIELD_STR(name, 1, "Attribute name. This field MUST be present in this version of the IR.")
FIELD_STR(
    ref_attr_name, 21,
    "If ref_attr_name is not empty, ref_attr_name is the attribute name in parent function. In "
    "this case, this AttributeProto does not contain data, and it's a reference of attribute in "
    "parent scope. NOTE: This should ONLY be used in function (sub-graph). It's invalid to be "
    "used in main graph.")
FIELD_STR(doc_string, 13, "A human-readable documentation for this tensor. Markdown is allowed.")
FIELD(
    AttributeType, type, 20,
    "The type field MUST be present for this version of the IR. For 0.0.1 versions of the IR, this "
    "field was not defined, and implementations needed to use has_field heuristics to determine "
    "which value field was in use.  For IR_VERSION 0.0.2 or later, this field MUST be set and "
    "match "
    "the f|i|s|t|... field in use.  This change was made to accommodate proto3 implementations.")
FIELD_OPTIONAL(float, f, 2, "Optional float attribute.")
FIELD_OPTIONAL(int64_t, i, 3, "Optional int64 attribute.")
FIELD_STR(s, 4, "Optional string attribute.")
/** Releases ownership of the string field s (protobuf compat). Caller owns the result. */
inline std::string *release_s() {
  if (!has_s())
    return nullptr;
  auto *p = new std::string(std::move(s_.value()));
  s_.reset();
  return p;
}
FIELD_OPTIONAL(TensorProto, t, 5, "Optional tensor attribute.")
FIELD_OPTIONAL(GraphProto, g, 6, "Optional graph attribute.")
FIELD_OPTIONAL(SparseTensorProto, sparse_tensor, 22, "Optional sparse tensor attribute.")
FIELD_REPEATED(float, floats, 7, "Optional repeated float attribute.")
FIELD_REPEATED(int64_t, ints, 8, "Optional repeated int64 attribute.")
FIELD_REPEATED_STR(utils::String, strings, 9, "Optional repeated string attribute.")
FIELD_REPEATED_PROTO(TensorProto, tensors, 10, "Optional repeated tensor attribute.")
FIELD_REPEATED_PROTO(SparseTensorProto, sparse_tensors, 23, "Optional repeated tensor attribute.")
FIELD_REPEATED_PROTO(GraphProto, graphs, 11, "Optional repeated graph attribute.")
FIELD_OPTIONAL(TypeProto, tp, 14, "Type proto")
FIELD_REPEATED_PROTO(TypeProto, type_protos, 15, "Optional repeated type_proto attribute.")
inline void Clear() {
  this->~AttributeProto();
  new (this) AttributeProto();
}
END_PROTO()

// NodeProto

// message NodeProto {
//   repeated string input = 1;
//   repeated string output = 2;
//   optional string name = 3;
//   optional string op_type = 4;
//   optional string domain = 7;
//   optional string overload = 8;
//   repeated AttributeProto attribute = 5;
//   optional string doc_string = 6;
//   repeated StringStringEntryProto metadata_props = 9;
//   repeated NodeDeviceConfigurationProto device_configurations = 10;
// }
BEGIN_PROTO(NodeProto,
            "Computation graphs are made up of a DAG of nodes, which represent what is "
            "commonly called a 'layer' or 'pipeline stage' in machine learning frameworks. "
            "For example, it can be a node of type 'Conv' that takes in an image, a filter "
            "tensor and a bias tensor, and produces the convolved output.")
FIELD_REPEATED_STR(utils::String, input, 1, "inputs of the node")
FIELD_REPEATED_STR(utils::String, output, 2, "outputs of the node")
FIELD_STR(
    name, 3,
    "An optional identifier for this node in a graph. This field MAY be absent in this version "
    "of the IR.")
FIELD_STR(op_type, 4, "The symbolic identifier of the Operator to execute.")
FIELD_REPEATED_PROTO(AttributeProto, attribute, 5, "Attributes associated with this node.")
FIELD_STR(domain, 7, "The domain of the OperatorSet that specifies the operator named by op_type.")
FIELD_STR(overload, 8, "Overload identifier, used only to map this to a model-local function.")
FIELD_STR(doc_string, 6, "A human-readable documentation for this node. Markdown is allowed.")
FIELD_REPEATED_PROTO(StringStringEntryProto, metadata_props, 9,
                     "Named metadata values; keys should be distinct.")
FIELD_REPEATED_PROTO(NodeDeviceConfigurationProto, device_configurations, 10,
                     "Configuration of multi-device annotations.")
/**
 * Replaces an existing attribute with the same name in place, or appends
 * *attr* to ``attribute`` if no entry with that name exists yet, and returns
 * a reference to the stored attribute.
 */
AttributeProto &set_attribute(const AttributeProto &attr);
/**
 * Sets metadata property *key* to *value*, updating an existing entry with
 * the same key in place, and returns a reference to the stored entry.
 */
StringStringEntryProto &add_metadata(const std::string &key, const std::string &value);
/**
 * Builds a canonical signature that identifies the computation performed by
 * this node: its operator type, overload, normalised domain, resolved inputs and
 * attributes. ``resolved_inputs`` lets callers substitute the node's declared
 * inputs (for example to account for earlier-dropped duplicates), so two nodes
 * computing the same value share the same signature. Attributes are hashed
 * directly from native fields with bounded memory, and their hashes are sorted
 * so declaration order does not affect the signature. A matching signature is
 * only a candidate: callers must confirm computation equality with native fields.
 *
 * Returns the signature string.
 */
std::string Signature(const std::vector<std::string> &resolved_inputs) const;
END_PROTO()

/**
 * Declares output-to-input feedback between successful executions of a root graph.
 * Stores graph wiring only, never state payloads or ownership. Each path component
 * names one structure field verbatim; an empty path selects the whole value.
 */
BEGIN_PROTO(PersistentBindingProto, "Declares a whole-output to whole-input persistent binding.")
FIELD_STR(input_name, 1, "Names the whole destination graph input, literally.")
FIELD_STR(output_name, 2, "Names the whole source graph output, literally.")
END_PROTO()

// GraphProto

// message GraphProto {
//   repeated NodeProto node = 1;
//   optional string name = 2;
//   repeated TensorProto initializer = 5;
//   repeated SparseTensorProto sparse_initializer = 15;
//   optional string doc_string = 10;
//   repeated ValueInfoProto input = 11;
//   repeated ValueInfoProto output = 12;
//   repeated ValueInfoProto value_info = 13;
//   repeated TensorAnnotation quantization_annotation = 14;
//   repeated StringStringEntryProto metadata_props = 16;
//   reserved 3, 4, 6 to 9;
//   reserved "ir_version", "producer_version", "producer_tag", "domain";
// }
BEGIN_PROTO(
    GraphProto,
    "A graph defines the computational logic of a model and is comprised of a parameterized "
    "list of nodes that form a directed acyclic graph based on their inputs and outputs. This "
    "is the equivalent of the 'network' or 'graph' in many deep learning frameworks.")
FIELD_REPEATED_PROTO(NodeProto, node, 1, "The nodes in the graph, sorted topologically.")
FIELD_STR(name, 2, "The name of the graph.")
FIELD_REPEATED_PROTO(
    TensorProto, initializer, 5,
    "A list of named sparse tensor values, used to specify constant inputs of the graph. "
    "Each initializer (both TensorProto as well SparseTensorProto) MUST have a name. The "
    "name MUST be unique across both initializer and sparse_initializer, but the name MAY "
    "also appear in the input list.")
FIELD_REPEATED_PROTO(
    SparseTensorProto, sparse_initializer, 15,
    "A list of named tensor values, used to specify constant inputs of the graph. Each initializer "
    "(both TensorProto as well SparseTensorProto) MUST have a name. The name MUST be unique across "
    "both initializer and sparse_initializer, but the name MAY also appear in the input list.")
FIELD_STR(doc_string, 10, "A human-readable documentation for this graph. Markdown is allowed.")
FIELD_REPEATED_PROTO(ValueInfoProto, input, 11,
                     "Inputs of the graph, shapes and types are optional in a subgraph and "
                     "mandatory in the main graph.")
FIELD_REPEATED_PROTO(
    ValueInfoProto, output, 12,
    "Outputs of the graph, shapes and types are optional in a subgraph and mandatory in the "
    "main graph.")
FIELD_REPEATED_PROTO(
    ValueInfoProto, value_info, 13,
    "Information for the values in the graph. The ValueInfoProto.name's must be distinct. "
    "It is optional for a value to appear in value_info list.")
FIELD_REPEATED_PROTO(
    TensorAnnotation, quantization_annotation, 14,
    "This field carries information to indicate the mapping among a tensor and its quantization "
    "parameter tensors. For example: For tensor 'a', it may have {'SCALE_TENSOR', 'a_scale'} and "
    "{'ZERO_POINT_TENSOR', 'a_zero_point'} annotated, which means, tensor 'a_scale' and tensor "
    "'a_zero_point' are scale and zero point of tensor 'a' in the model.")
FIELD_REPEATED_PROTO(StringStringEntryProto, metadata_props, 16,
                     "Named metadata values; keys should be distinct.")
FIELD_REPEATED_PROTO(
    ExtendedInitializerProto, extended_initializer, 1000,
    "Encoded constants and paged cache defaults (onnx-light extension). Each entry has exactly "
    "one payload with a name unique across all initializers, and may also name a graph input. "
    "This replaces the former encoded_initializer and paged_cache_initializer wire format.")
FIELD_REPEATED_PROTO(
    PersistentBindingProto, persistent_bindings, 1001,
    "Declares persistent output-to-input wiring on the model root graph only. "
    "Destinations must not overlap. Standard ONNX cannot represent this extension.")
// Field 1002 was used by paged_cache_initializer before the unified extension format.
/**
 * Appends a new node built from *op_type*, *inputs*, *outputs* and the
 * optional *domain* / *name* to the graph and returns a reference to it.
 * Convenience wrapper around the :ref:`MakeNode` factory.
 */
NodeProto &add_node(const std::string &op_type, const std::vector<std::string> &inputs,
                    const std::vector<std::string> &outputs, const std::string &domain = "",
                    const std::string &name = "");
/**
 * Sets metadata property *key* to *value*, updating an existing entry with
 * the same key in place, and returns a reference to the stored entry.
 */
StringStringEntryProto &add_metadata(const std::string &key, const std::string &value);
END_PROTO()

inline constexpr const char *AttributeProto_AttributeType_Name(AttributeProto::AttributeType t) {
  return AttributeProto::AttributeType_Name(t);
}

// FunctionProto

// message FunctionProto {
//   optional string name = 1;
//   reserved 2;
//   reserved "since_version";
//   reserved 3;
//   reserved "status";
//   repeated string input = 4;
//   repeated string output = 5;
//   repeated string attribute = 6;
//   repeated AttributeProto attribute_proto = 11;
//   repeated NodeProto node = 7;
//   optional string doc_string = 8;
//   repeated OperatorSetIdProto opset_import = 9;
//   optional string domain = 10;
//   optional string overload = 13;
//   repeated ValueInfoProto value_info = 12;
//   repeated StringStringEntryProto metadata_props = 14;
// }
BEGIN_PROTO(FunctionProto,
            "A function defines a sub-operator that can be used in a graph. It is similar to a "
            "function in C/C++ or Python, and can be used to define reusable sub-graphs.")
FIELD_STR(name, 1,
          "The name of the function. This field MUST be present in this version of the IR.")
FIELD_REPEATED_STR(utils::String, input, 4, "input names of the function")
FIELD_REPEATED_STR(utils::String, output, 5, "output names of the function")
FIELD_REPEATED_STR(utils::String, attribute, 6, "attribute names of the function")
FIELD_REPEATED_PROTO(AttributeProto, attribute_proto, 11, "typed attributes")
FIELD_REPEATED_PROTO(NodeProto, node, 7, "The nodes in the graph, sorted topologically.")
FIELD_STR(doc_string, 8, "A human-readable documentation for this graph. Markdown is allowed.")
FIELD_REPEATED_PROTO(
    OperatorSetIdProto, opset_import, 9,
    "The OperatorSets this function body (graph) relies on. All nodes in the function body (graph) "
    "will bind against the operator with the same-domain/same-op_type operator with the HIGHEST "
    "version in the referenced operator sets. This means at most one version can be relied for one "
    "domain. The operator sets imported by FunctionProto should be compatible with the ones "
    "imported "
    "by ModelProto. Example, if same operator set say 'A' is imported by FunctionProto and "
    "ModelProto "
    "then versions for the operator set may be different but, the operator schema returned for "
    "op_type, domain, version combination for both the versions should be same.")
FIELD_STR(domain, 10,
          "The domain which this function belongs to. This is part of the unique-id (domain, name, "
          "overload) of FunctionProtos in a model.")
FIELD_STR(overload, 13,
          "The overload identifier of the function. This is part of the unique-id (domain, name, "
          "overload) of FunctionProtos in a model.")
FIELD_REPEATED_PROTO(
    ValueInfoProto, value_info, 12,
    "Information for the values in the graph. The ValueInfoProto.name's must be distinct. "
    "It is optional for a value to appear in value_info list.")
FIELD_REPEATED_PROTO(StringStringEntryProto, metadata_props, 14,
                     "Named metadata values; keys should be distinct.")
/**
 * Appends a new node built from *op_type*, *inputs*, *outputs* and the
 * optional *domain* / *name* to the function body and returns a reference to
 * it. Convenience wrapper around the :ref:`MakeNode` factory.
 */
NodeProto &add_node(const std::string &op_type, const std::vector<std::string> &inputs,
                    const std::vector<std::string> &outputs, const std::string &domain = "",
                    const std::string &name = "");
/**
 * Appends an opset import ``(domain, version)`` and returns a reference to
 * the newly added entry.
 */
OperatorSetIdProto &add_opset(const std::string &domain, int64_t version);
/**
 * Sets metadata property *key* to *value*, updating an existing entry with
 * the same key in place, and returns a reference to the stored entry.
 */
StringStringEntryProto &add_metadata(const std::string &key, const std::string &value);
END_PROTO()

BEGIN_PROTO(LocalRewritingProto, "Describes one sequential, materialized graph edit.")
FIELD_STR(pattern_name, 1, "Diagnostic name of the pattern.")
FIELD_REPEATED_STR(utils::String, graph_path, 2, "Subgraph path before this edit.")
FIELD_REPEATED(uint64_t, matched_nodes, 3, "Removed node positions before this edit.")
FIELD_REPEATED(uint64_t, removed_initializers, 4,
               "Removed dense initializer positions before this edit.")
FIELD_REPEATED_PROTO(NodeProto, added_nodes, 5, "Replacement nodes.")
FIELD_REPEATED(uint64_t, added_nodes_positions, 6, "Node positions after this edit.")
FIELD_REPEATED_PROTO(TensorProto, added_initializers, 7, "Materialized replacement initializers.")
FIELD_REPEATED(uint64_t, added_initializer_positions, 8, "Initializer positions after this edit.")
// Field 9 is reserved for the retired value-renaming map and must not be reused.
FIELD_REPEATED_PROTO(StringStringEntryProto, metadata_props, 10, "Descriptive metadata.")
FIELD_REPEATED_PROTO(NodeProto, initializer_calls, 11,
                     "Reserved for initializer preparation calls.")
FIELD_REPEATED(uint64_t, computed_initializer_positions, 12,
               "Reserved for prepared initializer positions.")
FIELD_REPEATED(uint64_t, removed_extended_initializers, 13,
               "Removed extended initializer positions before this edit.")
END_PROTO()

BEGIN_PROTO(MoveNodeProto, "Moves one node in the final simultaneous relocation stage.")
FIELD_OPTIONAL(uint64_t, from_position, 1, "Node position before the relocation stage.")
FIELD_OPTIONAL(uint64_t, to_position, 2, "Node position after the relocation stage.")
FIELD_REPEATED_STR(utils::String, graph_path, 3, "Subgraph path after the ordinary edits.")
FIELD_STR(function_id, 4, "Optional escaped domain:name[:overload] local-function identity.")
END_PROTO()

BEGIN_PROTO(RewritingProto, "Stores ordered edits followed by simultaneous node moves.")
FIELD_REPEATED_PROTO(LocalRewritingProto, rewrites, 1, "Edits in application order.")
FIELD_REPEATED_PROTO(OperatorSetIdProto, required_opset_imports, 2, "Required additional imports.")
FIELD_REPEATED_PROTO(StringStringEntryProto, metadata_props, 3, "Descriptive metadata.")
FIELD_REPEATED_PROTO(FunctionProto, added_functions, 4, "Shared additional functions.")
FIELD_REPEATED_STR(
    utils::String, replaced_function_ids, 5,
    "Escaped domain:name[:overload] identities explicitly replaced by added_functions.")
FIELD_OPTIONAL(uint64_t, hash_before, 6, "Structural hash before applying this complete plan.")
FIELD_OPTIONAL(uint64_t, hash_after, 7, "Structural hash after all edits and node moves.")
FIELD_REPEATED_PROTO(MoveNodeProto, moved_nodes, 8, "Simultaneous moves after all ordinary edits.")
END_PROTO()

// ModelProto

// message ModelProto {
//   optional int64 ir_version = 1;
//   repeated OperatorSetIdProto opset_import = 8;
//   optional string producer_name = 2;
//   optional string producer_version = 3;
//   optional string domain = 4;
//   optional int64 model_version = 5;
//   optional string doc_string = 6;
//   optional GraphProto graph = 7;
//   repeated StringStringEntryProto metadata_props = 14;
//   repeated TrainingInfoProto training_info = 20;
//   repeated FunctionProto functions = 25;
//   repeated DeviceConfigurationProto configuration = 26;
// }
BEGIN_PROTO(ModelProto,
            "ModelProto is a top-level file/container format for bundling a ML model and "
            "associating its computation graph with metadata. The semantics of the model "
            "are described by the associated GraphProto's.")
FIELD_OPTIONAL(
    int64_t, ir_version, 1,
    "The version of the IR this model targets. See Version enum above. This field MUST be present.")
FIELD_REPEATED_PROTO(
    OperatorSetIdProto, opset_import, 8,
    "The OperatorSets this model relies on. All ModelProtos MUST have at least one entry that "
    "specifies which version of the ONNX OperatorSet is being imported. All nodes in the "
    "ModelProto's "
    "graph will bind against the operator with the same-domain/same-op_type operator with the "
    "HIGHEST "
    "version in the referenced operator sets.")
FIELD_STR(
    producer_name, 2,
    "The name of the framework or tool used to generate this model. This field SHOULD be present "
    "to indicate which implementation/tool/framework emitted the model.")
FIELD_STR(producer_version, 3,
          "The version of the framework or tool used to generate this model. This field SHOULD be "
          "present to indicate which implementation/tool/framework emitted the model.")
FIELD_STR(
    domain, 4,
    "Domain name of the model. We use reverse domain names as name space indicators. For "
    "example: `company.name`. Together with `model_version` and GraphProto.name, this forms the "
    "unique identity of the graph.")
FIELD_OPTIONAL(int64_t, model_version, 5,
               "The version of the graph encoded. See Version enum below.")
FIELD_STR(doc_string, 6, "A human-readable documentation for this graph. Markdown is allowed.")
FIELD_OPTIONAL(GraphProto, graph, 7,
               "The parameterized graph that is evaluated to execute the model.")
FIELD_REPEATED_PROTO(StringStringEntryProto, metadata_props, 14,
                     "Named metadata values; keys should be distinct.")
// FIELD_REPEATED(TrainingInfoProto, training_info, 20, ",not yet implemented")
FIELD_REPEATED_PROTO(
    FunctionProto, functions, 25,
    "A list of function protos local to the model. The (domain, name, overload) tuple must be "
    "unique "
    "across the function protos in this list. In case of any conflicts the behavior (whether the "
    "model "
    "local functions are given higher priority, or standard operator sets are given higher "
    "priority or "
    "this is treated as error) is defined by the runtimes. The operator sets imported by "
    "FunctionProto "
    "should be compatible with the ones imported by ModelProto and other model local "
    "FunctionProtos. "
    "Example, if same operator set say 'A' is imported by a FunctionProto and ModelProto or by 2 "
    "FunctionProtos then versions for the operator set may be different but, the operator schema "
    "returned for op_type, domain, version combination for both the versions should be same for "
    "every "
    "node in the function body. One FunctionProto can reference other FunctionProto in the model, "
    "however, recursive reference is not allowed.")
FIELD_REPEATED_PROTO(
    DeviceConfigurationProto, configuration, 26,
    "Describes different target configurations for a multi-device use case. A model MAY "
    "describe multiple multi-device configurations for execution.")
FIELD_REPEATED_PROTO(
    StructTypeProto, struct_types, 1000,
    "Model-scoped catalogue of struct declarations (onnx-light extension, field numbers "
    "1000-1099 are reserved for local extensions). Every entry MUST carry a nonzero, unique "
    "type_id; duplicate IDs, unresolved references and reference cycles are invalid, and "
    "reordering the catalogue does not change identity.")
FIELD_MAP_PROTO(
    RewritingProto, rewritings, 1001,
    "Named variants applied independently to the canonical model (onnx-light extension). "
    "Keys must be nonempty and unique. Model mutations must clear or regenerate these plans.")
/** Copies model values while retaining non-serialized deferred sources. */
ModelProto(const ModelProto &other) { CopyFrom(other); }
ModelProto(ModelProto &&other) noexcept = default;
ModelProto &operator=(const ModelProto &other) {
  CopyFrom(other);
  return *this;
}
ModelProto &operator=(ModelProto &&other) noexcept = default;
/** Returns the combined structural hashes of positioned nodes in graphs and functions.
 *  Includes domain, operator type and input/output/attribute counts, not names or tensor data. */
uint64_t RewritingHash() const;
/** Returns tensor names across initializers, sparse tensors, attributes, functions and rewrites.
 *  Names may repeat, including empty names; name-based operations reject ambiguous matches. */
std::vector<std::string> WeightNames() const;
/** Returns whether any tensor retains a deferred backing source. */
bool HasDeferredWeights() const;
/** Returns whether the uniquely named tensor has a materialized payload. */
bool IsWeightLoaded(const std::string &name) const;
/** Loads one uniquely named deferred tensor without materializing other weights. */
bool LoadWeight(const std::string &name);
/** Unloads one uniquely named deferred tensor while retaining its backing source. */
bool UnloadWeight(const std::string &name);
/** Loads all deferred tensors and returns the number of changed tensors. */
size_t LoadWeights();
/** Unloads all deferred tensors and returns the number of changed tensors. */
size_t UnloadWeights();
/** Requires materialized weights and rejects output paths aliasing a retained backing source.
 *  Native stream callers must invoke this before opening or truncating a destination. */
void ValidateWeightSavePath(const std::string &path = "") const;
/** Rejects descriptors referring to retained backing files before writing any bytes. */
void ValidateWeightSaveDescriptor(int descriptor) const;
/** Safely exports a fully loaded model to a single file, preserving the in-memory sources. */
bool SerializeToFile(const std::string &path, SerializeOptions options = {}) const;
/**
 * Appends *function* to the model's ``functions`` field and returns a
 * reference to the stored copy.
 */
FunctionProto &add_function(const FunctionProto &function);
/**
 * Appends an opset import ``(domain, version)`` and returns a reference to
 * the newly added entry.
 */
OperatorSetIdProto &add_opset(const std::string &domain, int64_t version);
/**
 * Sets metadata property *key* to *value*, updating an existing entry with
 * the same key in place, and returns a reference to the stored entry.
 */
StringStringEntryProto &add_metadata(const std::string &key, const std::string &value);
/**
 * Serializes the proto into *out* and external weight payloads into *external_files*.
 * External files are split so each file size is at most *max_external_file_size*.
 * Returns ``false`` when ``SerializeOptions.max_serialized_size_bytes`` is exceeded;
 * in that case both *out* and *external_files* are cleared.
 */
bool SerializeToString(std::string &out,
                       std::unordered_map<std::string, std::string> &external_files,
                       size_t max_external_file_size,
                       const std::string &external_file_prefix = "weights") const;
/**
 * Serializes the proto into *out* and external weight payloads into *external_files*.
 * External files are split so each file size is at most *max_external_file_size*.
 * Returns ``false`` when ``SerializeOptions.max_serialized_size_bytes`` is exceeded;
 * in that case both *out* and *external_files* are cleared.
 */
bool SerializeToString(std::string &out,
                       std::unordered_map<std::string, std::string> &external_files,
                       size_t max_external_file_size, const std::string &external_file_prefix,
                       const SerializeOptions &opts) const;
END_PROTO()

// PipelineProto

// message PipelineProto {
//   optional string name = 1;
//   optional string producer_name = 2;
//   optional string producer_version = 3;
//   optional string domain = 4;
//   optional int64 pipeline_version = 5;
//   optional string doc_string = 6;
//   optional ModelProto embedding = 7;
//   optional ModelProto prefill = 8;
//   optional ModelProto decode = 9;
//   optional int64 max_new_tokens = 10;
//   optional float temperature = 11;
//   optional int64 seed = 12;
//   reserved 13;
//   optional int64 pad_token_id = 14;
//   optional int64 top_k = 15;
//   optional float top_p = 16;
//   optional string input_ids_name = 17;
//   optional string logits_name = 18;
//   optional string attention_mask_name = 19;
//   optional string position_ids_name = 20;
//   repeated StringStringEntryProto metadata_props = 21;
//   repeated int64 eos_token_ids = 22;
//   optional ModelProto encoder = 23;
// }
BEGIN_PROTO(PipelineProto,
            "Bundles LLM models whose transferred values use identical output and input names.")
FIELD_STR(name, 1, "Human-readable pipeline name.")
FIELD_STR(producer_name, 2, "Name of the framework or tool that produced the pipeline.")
FIELD_STR(producer_version, 3, "Version of the framework or tool that produced the pipeline.")
FIELD_STR(domain, 4, "Reverse-domain namespace qualifying the pipeline.")
FIELD_OPTIONAL(int64_t, pipeline_version, 5, "Version of the pipeline definition.")
FIELD_STR(doc_string, 6, "Human-readable pipeline documentation. Markdown is allowed.")
FIELD_OPTIONAL(ModelProto, embedding, 7, "Optional model mapping token IDs to embeddings.")
FIELD_OPTIONAL(ModelProto, prefill, 8,
               "Required model processing the prompt and producing logits or decode state.")
FIELD_OPTIONAL(ModelProto, decode, 9,
               "Optional model processing one generated token and updated decode state.")
FIELD_OPTIONAL(int64_t, max_new_tokens, 10, "Maximum number of tokens generated after the prompt.")
FIELD_OPTIONAL(float, temperature, 11, "Sampling temperature. Zero selects greedy decoding.")
FIELD_OPTIONAL(int64_t, seed, 12, "Optional nonnegative random seed.")
FIELD_OPTIONAL(int64_t, pad_token_id, 14, "Token emitted for already-finished batch rows.")
FIELD_OPTIONAL(int64_t, top_k, 15,
               "Number of highest-scoring tokens retained before sampling. Zero disables top-k.")
FIELD_OPTIONAL(float, top_p, 16,
               "Cumulative probability retained for nucleus sampling, in the interval (0, 1].")
FIELD_STR(input_ids_name, 17, "Name of the token ID input.")
FIELD_STR(logits_name, 18, "Name of the logits output.")
FIELD_STR(attention_mask_name, 19, "Name of the optional attention-mask input.")
FIELD_STR(position_ids_name, 20, "Name of the optional position-ID input.")
FIELD_REPEATED_PROTO(StringStringEntryProto, metadata_props, 21,
                     "Named metadata values; keys must be distinct.")
FIELD_REPEATED(int64_t, eos_token_ids, 22,
               "Tokens that terminate generation; an empty list disables EOS stopping.")
FIELD_OPTIONAL(ModelProto, encoder, 23, "Optional model producing fixed decoder inputs once.")
/** Rejects pipelines retaining deferred model sources before destination I/O. */
void ValidateDeferredExport() const;
END_PROTO()

// SequenceProto

class MapProto;
class OptionalProto;

// message SequenceProto {
//   optional string name = 1;
//   enum DataType {
//     UNDEFINED = 0;
//     TENSOR = 1;
//     SPARSE_TENSOR = 2;
//     SEQUENCE = 3;
//     MAP = 4;
//     OPTIONAL = 5;
//   }
//   optional int32 elem_type = 2;
//   repeated TensorProto tensor_values = 3;
//   repeated SparseTensorProto sparse_tensor_values = 4;
//   repeated SequenceProto sequence_values = 5;
//   repeated MapProto map_values = 6;
//   repeated OptionalProto optional_values = 7;
// }
BEGIN_PROTO_NOINIT(
    SequenceProto,
    "Defines a dense, ordered, collection of elements that are of homogeneous types. "
    "Sequences can be made out of tensors, maps, or sequences. "
    "If a sequence is made out of tensors, the tensors must have the same element "
    "type (i.e. int32). In some cases, the tensors in a sequence can have different "
    "shapes.  Whether the tensors can have different shapes or not depends on the "
    "type/shape associated with the corresponding `ValueInfo`. For example, "
    "`Sequence<Tensor<float, [M,N]>` means that all tensors have same shape. However, "
    "`Sequence<Tensor<float, [omitted,omitted]>` means they can have different "
    "shapes (all of rank 2), where `omitted` means the corresponding dimension has "
    "no symbolic/constant value. Finally, `Sequence<Tensor<float, omitted>>` means "
    "that the different tensors can have different ranks, when the `shape` itself "
    "is omitted from the tensor-type. For a more complete description")
enum DataType : int32_t {
  UNDEFINED = 0,
  TENSOR = 1,
  SPARSE_TENSOR = 2,
  SEQUENCE = 3,
  MAP = 4,
  OPTIONAL = 5
};
FIELD_STR(name, 1, "An optional identifier for this sequence.");
FIELD(DataType, elem_type, 2,
      "The type of the elements in the sequence. The type of each element MUST match the elem_type "
      "specified. This field MUST be present for this version of the IR.")
FIELD_REPEATED_PROTO(TensorProto, tensor_values, 3,
                     "For TensorProto values. "
                     "When this field is present, the elem_type field MUST be TENSOR. ")
FIELD_REPEATED_PROTO(SparseTensorProto, sparse_tensor_values, 4,
                     "For SparseTensorProto values. "
                     "When this field is present, the elem_type field MUST be SPARSE_TENSOR. ")
FIELD_REPEATED_PROTO(SequenceProto, sequence_values, 5,
                     "For SequenceProto values. "
                     "When this field is present, the elem_type field MUST be SEQUENCE. ")
FIELD_REPEATED_PROTO(MapProto, map_values, 6,
                     "For MapProto values. "
                     "When this field is present, the elem_type field MUST be MAP. ")
FIELD_REPEATED_PROTO(OptionalProto, optional_values, 7,
                     "For Optional values. "
                     "When this field is present, the elem_type field MUST be OPTIONAL. ")
inline SequenceProto() { elem_type_ = DataType::UNDEFINED; }
inline void set_elem_type(int t) { set_elem_type(static_cast<DataType>(t)); }
END_PROTO()

// MapProto

// message MapProto {
//   optional string name = 1;
//   optional int32 key_type = 2;
//   repeated int64 keys = 3;
//   repeated bytes string_keys = 4;
//   optional SequenceProto values = 5;
// }
BEGIN_PROTO_NOINIT(
    MapProto,
    "Specifies an associative table, defined by keys and values. MapProto is formed with a "
    "repeated field of keys (of type INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, "
    "UINT64, or STRING) and values (of type TENSOR, SPARSE_TENSOR, SEQUENCE, or MAP). Key "
    "types and value types have to remain the same throughout the instantiation of the "
    "MapProto.")

FIELD_STR(name, 1, "An optional identifier for this map.")
FIELD(TensorProto::DataType, key_type, 2,
      "The data type of the key. "
      "This field MUST have a valid TensorProto.DataType value of "
      "INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64, or STRING")
FIELD_REPEATED(int64_t, keys, 3,
               "Every element of keys has to be one of the following data types "
               "INT8, INT16, INT32, INT64, UINT8, UINT16, UINT32, UINT64, or STRING. "
               "The integer cases are represented by the repeated int64 field keys below.")
FIELD_REPEATED(utils::String, string_keys, 4,
               "If keys are strings, they are represented by the repeated bytes field "
               "string_keys below.")
FIELD(SequenceProto, values, 5,
      "MapProto values are represented in a SequenceProto of the same length as the "
      "repeated keys field and have to be one of the following data types "
      "TENSOR, SPARSE_TENSOR, MAP, SEQUENCE.")
inline MapProto() { key_type_ = TensorProto::DataType::UNDEFINED; }
inline void set_key_type(int t) { set_key_type(static_cast<TensorProto::DataType>(t)); }
END_PROTO()

// OptionalProto

// message OptionalProto {
//   optional string name = 1;
//   enum DataType {
//     UNDEFINED = 0;
//     TENSOR = 1;
//     SPARSE_TENSOR = 2;
//     SEQUENCE = 3;
//     MAP = 4;
//     OPTIONAL = 5;
//   }
//   optional int32 elem_type = 2;
//   optional TensorProto tensor_value = 3;
//   optional SparseTensorProto sparse_tensor_value = 4;
//   optional SequenceProto sequence_value = 5;
//   optional MapProto map_value = 6;
//   optional OptionalProto optional_value = 7;
// }
BEGIN_PROTO_NOINIT(OptionalProto,
                   "A container that may or may not hold a value. The value, if present, may be a "
                   "Tensor, Sparse Tensor, Sequence, Map, or another Optional. An absent value is "
                   "semantically different from a present value that contains an empty tensor, "
                   "sequence, or map. For example, an absent optional tensor means the absence of "
                   "the tensor itself, whereas a present optional tensor that contains an empty "
                   "tensor means the tensor is present but it has no elements.")
enum DataType : int32_t {
  UNDEFINED = 0,
  TENSOR = 1,
  SPARSE_TENSOR = 2,
  SEQUENCE = 3,
  MAP = 4,
  OPTIONAL = 5,
  // Flat protobuf-style enumerator aliases (drop-in compatibility).
  OptionalProto_DataType_UNDEFINED = 0,
  OptionalProto_DataType_TENSOR = 1,
  OptionalProto_DataType_SPARSE_TENSOR = 2,
  OptionalProto_DataType_SEQUENCE = 3,
  OptionalProto_DataType_MAP = 4,
  OptionalProto_DataType_OPTIONAL = 5
};
FIELD_STR(name, 1, "An optional identifier for this optional.");
FIELD(DataType, elem_type, 2,
      "The data type of the element, identifies if the OptionalProto value is Tensor, Sparse "
      "Tensor, Sequence, Map, or Optional. The type of the optional value MUST match the "
      "elem_type specified. This field MUST have a valid OptionalProto.DataType value.")
FIELD_OPTIONAL_ONEOF(TensorProto, tensor_value, 3, value,
                     "For TensorProto value. "
                     "When this field is present, the elem_type field MUST be TENSOR.")
FIELD_OPTIONAL_ONEOF(SparseTensorProto, sparse_tensor_value, 4, value,
                     "For SparseTensorProto value. "
                     "When this field is present, the elem_type field MUST be SPARSE_TENSOR.")
FIELD_OPTIONAL_ONEOF(
    SequenceProto, sequence_value, 5, value,
    "For SequenceProto value. When this field is present, the elem_type field MUST be SEQUENCE.")
FIELD_OPTIONAL_ONEOF(MapProto, map_value, 6, value,
                     "For MapProto value. "
                     "When this field is present, the elem_type field MUST be MAP.")
FIELD_OPTIONAL_ONEOF(OptionalProto, optional_value, 7, value,
                     "For OptionalProto value, allowing optional to be of itself (completeness) "
                     "When this field is present, the elem_type field MUST be OPTIONAL.")
ONEOF(value, tensor_value_, sparse_tensor_value_, sequence_value_, map_value_, optional_value_)
inline OptionalProto() { elem_type_ = DataType::UNDEFINED; }
inline bool has_value() const {
  return has_tensor_value() || has_sequence_value() || has_map_value() ||
         has_sparse_tensor_value() || has_optional_value();
}
inline void set_elem_type(int t) { set_elem_type(static_cast<DataType>(t)); }
END_PROTO()

// Protobuf-style flattened enum constants for SequenceProto::DataType.
inline constexpr auto SequenceProto_DataType_UNDEFINED = SequenceProto::DataType::UNDEFINED;
inline constexpr auto SequenceProto_DataType_TENSOR = SequenceProto::DataType::TENSOR;
inline constexpr auto SequenceProto_DataType_SPARSE_TENSOR = SequenceProto::DataType::SPARSE_TENSOR;
inline constexpr auto SequenceProto_DataType_SEQUENCE = SequenceProto::DataType::SEQUENCE;
inline constexpr auto SequenceProto_DataType_MAP = SequenceProto::DataType::MAP;
inline constexpr auto SequenceProto_DataType_OPTIONAL = SequenceProto::DataType::OPTIONAL;

// Protobuf-style type alias for OptionalProto::DataType.
using OptionalProto_DataType = OptionalProto::DataType;

} // namespace ONNX_LIGHT_NAMESPACE

#include "fields.hpp"
#include "stream_class_adapters.hpp"

#if defined(FIELD)
#undef FIELD
#undef FIELD_REPEATED
#endif
