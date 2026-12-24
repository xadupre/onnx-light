#include "onnx.h"
#include "blake3/blake3_hash.h"
#include "external_data_internal.h"
#include "onnx_helper.h"
#include "stream.h"
#include "stream_class.hpp"
#include <algorithm>
#include <charconv>
#include <cstddef>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <set>
#include <sstream>
#include <string_view>
#include <type_traits>

namespace ONNX_LIGHT_NAMESPACE {

namespace utils {

bool enforce_short_repr_length(std::stringstream &ss, const PrintOptions &options) {
  if (options.max_short_repr_length == 0) {
    return false;
  }
  const std::streampos pos = ss.tellp();
  if (pos < 0 || static_cast<size_t>(pos) <= options.max_short_repr_length) {
    return false;
  }
  static constexpr char ellipsis[] = "...";
  static constexpr size_t ellipsis_length = sizeof(ellipsis) - 1;
  std::string content = ss.str();
  if (options.max_short_repr_length <= ellipsis_length) {
    // No room for both content and a full ellipsis; keep the leading characters only.
    content.resize(options.max_short_repr_length);
  } else {
    content.resize(options.max_short_repr_length - ellipsis_length);
    content += ellipsis;
  }
  ss.str(content);
  ss.seekp(0, std::ios::end);
  return true;
}

} // namespace utils

namespace {

int64_t AttributeContentHash(const AttributeProto &attribute);

// Parses external-data numeric metadata (offset/size) without creating a temporary std::string.
int64_t ParseInt64Fast(const utils::OptionalString &value) {
  int64_t out = 0;
  const char *begin = value.data();
  const char *end = begin + value.size();
  auto parsed = std::from_chars(begin, end, out);
  EXT_ENFORCE(parsed.ec == std::errc() && parsed.ptr == end, "Unable to parse int64 from string ",
              ::ONNX_LIGHT_NAMESPACE::utils::quote_string((value).sv(), true), ".");
  return out;
}

bool TryParseInt64(const utils::OptionalString &value, int64_t &out) {
  const char *begin = value.data();
  const char *end = begin + value.size();
  auto parsed = std::from_chars(begin, end, out);
  return parsed.ec == std::errc() && parsed.ptr == end;
}

std::string BaseDirFromStream(utils::BinaryStream &stream) {
  const auto parent_dir = [](const std::string &path) {
    return std::filesystem::path(path).parent_path().string();
  };
  if (auto *file_stream = dynamic_cast<utils::FileStream *>(&stream)) {
    return parent_dir(file_stream->file_path());
  }
  if (auto *mmap_stream = dynamic_cast<utils::MmapFileStream *>(&stream)) {
    return parent_dir(mmap_stream->file_path());
  }
  return "";
}

// Sets external_data metadata for one tensor using location/offset/length fields.
void SetTensorExternalMetadata(TensorProto &tensor, const std::string &location, int64_t offset) {
  tensor.clr_external_data();
  tensor.ref_data_location() = TensorProto::DataLocation::EXTERNAL;
  StringStringEntryProto *loc = tensor.add_external_data();
  loc->set_key("location");
  loc->set_value(location);
  StringStringEntryProto *off = tensor.add_external_data();
  off->set_key("offset");
  off->set_value(onnx_light_helpers::MakeString(offset));
  StringStringEntryProto *length = tensor.add_external_data();
  length->set_key("length");
  length->set_value(onnx_light_helpers::MakeString(tensor.raw_data_.size()));
}

// Rounds a file offset up to the nearest alignment boundary (no-op when alignment <= 1 or offset ==
// 0).
static inline int64_t align_up_offset(int64_t offset, int64_t alignment) {
  if (alignment <= 1 || offset <= 0)
    return offset;
  return ((offset + alignment - 1) / alignment) * alignment;
}

// Assigns external-data locations and offsets so each generated weights file stays under max size.
// When alignment > 0 each tensor's offset within its file is rounded up to the next multiple of
// alignment, matching the padding that SerializeToStream will write before the raw bytes.
std::vector<std::string> AssignExternalDataChunks(ModelProto &model, size_t threshold,
                                                  size_t max_external_file_size,
                                                  const std::string &external_file_prefix,
                                                  int64_t alignment = 0) {
  EXT_ENFORCE(max_external_file_size > 0, "max_external_file_size must be > 0.");
  onnx_light_helpers::ValidateAlignmentOption(alignment, "SerializeOptions.alignment");
  std::vector<std::string> locations;
  size_t file_index = 0;
  int64_t file_offset = 0;
  std::string current_location = external_file_prefix + "_0.data";
  IteratorTensorProto it(&model);
  while (it.next()) {
    if (!it->has_raw_data() || it->raw_data_.size() < threshold) {
      continue;
    }
    const size_t tensor_size = it->raw_data_.size();
    EXT_ENFORCE(tensor_size <= max_external_file_size, "Tensor raw_data is too large (",
                tensor_size, ") for max_external_file_size=", max_external_file_size, " name='",
                it->ref_name(), "'.");
    // Align the current offset within the file before checking the size cap.
    int64_t aligned_offset = align_up_offset(file_offset, alignment);
    if (aligned_offset > 0 && aligned_offset + static_cast<int64_t>(tensor_size) >
                                  static_cast<int64_t>(max_external_file_size)) {
      ++file_index;
      current_location = external_file_prefix + "_" + std::to_string(file_index) + ".data";
      file_offset = 0;
      aligned_offset = 0;
    }
    if (locations.empty() || locations.back() != current_location) {
      locations.push_back(current_location);
    }
    SetTensorExternalMetadata(*it, current_location, aligned_offset);
    file_offset = aligned_offset + static_cast<int64_t>(tensor_size);
  }
  return locations;
}

// In-memory stream that keeps the main proto and all external payloads in buffers.
class MemoryExternalWriteStream : public utils::BinaryWriteStream {
public:
  explicit MemoryExternalWriteStream(std::string default_location = "default.data")
      : default_location_(std::move(default_location)) {}

  void write_raw_bytes(const uint8_t *data, utils::offset_t n_bytes) override {
    if (n_bytes <= 0) {
      return;
    }
    const size_t start = main_buffer_.size();
    main_buffer_.resize(start + static_cast<size_t>(n_bytes));
    std::copy(data, data + n_bytes, main_buffer_.begin() + start);
  }

  int64_t size() const override { return static_cast<int64_t>(main_buffer_.size()); }

  const uint8_t *data() const override {
    return main_buffer_.empty() ? nullptr : main_buffer_.data();
  }

  bool ExternalWeights() const override { return true; }

  void write_raw_bytes_in_second_stream(const uint8_t *data, utils::offset_t n_bytes) override {
    write_raw_bytes_in_second_stream(data, n_bytes, default_location_);
  }

  void write_raw_bytes_in_second_stream(const uint8_t *data, utils::offset_t n_bytes,
                                        const std::string &location) override {
    if (n_bytes <= 0) {
      return;
    }
    auto &buffer = external_buffers_[location];
    const size_t start = buffer.size();
    buffer.resize(start + static_cast<size_t>(n_bytes));
    std::copy(data, data + n_bytes, buffer.begin() + start);
  }

  int64_t weights_size() const override { return weights_size_for_location(default_location_); }

  int64_t weights_size_for_location(const std::string &location) const override {
    auto it = external_buffers_.find(location);
    if (it == external_buffers_.end()) {
      return 0;
    }
    return static_cast<int64_t>(it->second.size());
  }

  void CopyOutputsTo(std::string &main,
                     std::unordered_map<std::string, std::string> &external) const {
    if (main_buffer_.empty()) {
      main.clear();
    } else {
      main.assign(reinterpret_cast<const char *>(main_buffer_.data()), main_buffer_.size());
    }
    external.clear();
    for (const auto &kv : external_buffers_) {
      if (kv.second.empty()) {
        external[kv.first] = "";
      } else {
        external[kv.first].assign(reinterpret_cast<const char *>(kv.second.data()),
                                  kv.second.size());
      }
    }
  }

  void pre_allocate_main(size_t n_bytes) { main_buffer_.reserve(n_bytes); }

private:
  std::string default_location_;
  std::vector<uint8_t> main_buffer_;
  std::unordered_map<std::string, std::vector<uint8_t>> external_buffers_;
};

// Mixes ``value`` into the running hash ``seed`` (boost-style mixing).
inline void HashCombine(uint64_t &seed, uint64_t value) {
  seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6) + (seed >> 2);
}

} // namespace

// StringStringEntryProto

IMPLEMENT_PROTO(StringStringEntryProto)
SerializeSizeResult StringStringEntryProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                          SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, key)
  SIZE_FIELD(size, options, stream, value)
  return size;
}
void StringStringEntryProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                               SerializeOptions &options) const {
  WRITE_FIELD(options, stream, key)
  WRITE_FIELD(options, stream, value)
}
bool StringStringEntryProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, StringStringEntryProto) //
  READ_FIELD(options, stream, key)                    //
  READ_FIELD(options, stream, value)                  //
  READ_END(options, stream, StringStringEntryProto)   //  // NOLINT
  return true;
}
void StringStringEntryProto::PrintToStringStream(std::stringstream &ss,
                                                 utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(key), NAME_EXIST_VALUE(value));
}

// TensorAnnotation
IMPLEMENT_PROTO(TensorAnnotation)
SerializeSizeResult TensorAnnotation::SerializeSize(utils::BinaryWriteStream &stream,
                                                    SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, tensor_name)
  SIZE_REPEATED_FIELD(size, options, stream, quant_parameter_tensor_names)
  return size;
}
void TensorAnnotation::SerializeToStream(utils::BinaryWriteStream &stream,
                                         SerializeOptions &options) const {
  WRITE_FIELD(options, stream, tensor_name)
  WRITE_REPEATED_FIELD(options, stream, quant_parameter_tensor_names)
}
bool TensorAnnotation::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, TensorAnnotation)                      //
  READ_FIELD(options, stream, tensor_name)                           //
  READ_REPEATED_FIELD(options, stream, quant_parameter_tensor_names) //
  READ_END(options, stream, TensorAnnotation)                        //  // NOLINT
  return true;
}
void TensorAnnotation::PrintToStringStream(std::stringstream &ss,
                                           utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(tensor_name),
                                 NAME_EXIST_VALUE(quant_parameter_tensor_names));
}

// IntIntListEntryProto

IMPLEMENT_PROTO(IntIntListEntryProto)
SerializeSizeResult IntIntListEntryProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                        SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, key)
  SIZE_REPEATED_FIELD(size, options, stream, value)
  return size;
}
void IntIntListEntryProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                             SerializeOptions &options) const {
  WRITE_FIELD(options, stream, key)
  WRITE_REPEATED_FIELD(options, stream, value)
}
bool IntIntListEntryProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, IntIntListEntryProto) //
  READ_FIELD(options, stream, key)                  //
  READ_REPEATED_FIELD(options, stream, value)       //
  READ_END(options, stream, IntIntListEntryProto)   //
  return true;
}
void IntIntListEntryProto::PrintToStringStream(std::stringstream &ss,
                                               utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(key), NAME_EXIST_VALUE(value));
}

// DeviceConfigurationProto

IMPLEMENT_PROTO(DeviceConfigurationProto)
SerializeSizeResult DeviceConfigurationProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                            SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, name)
  SIZE_FIELD(size, options, stream, num_devices)
  SIZE_REPEATED_FIELD(size, options, stream, device)
  return size;
}
void DeviceConfigurationProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                                 SerializeOptions &options) const {
  WRITE_FIELD(options, stream, name)
  WRITE_FIELD(options, stream, num_devices)
  WRITE_REPEATED_FIELD(options, stream, device)
}
bool DeviceConfigurationProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, DeviceConfigurationProto) //
  READ_FIELD(options, stream, name)                     //
  READ_FIELD(options, stream, num_devices)              //
  READ_REPEATED_FIELD(options, stream, device)          //
  READ_END(options, stream, DeviceConfigurationProto)   //
  return true;
}
void DeviceConfigurationProto::PrintToStringStream(std::stringstream &ss,
                                                   utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(num_devices),
                                 NAME_EXIST_VALUE(device));
}

// SimpleShardedDimProto

IMPLEMENT_PROTO(SimpleShardedDimProto)
SerializeSizeResult SimpleShardedDimProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                         SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, dim_value)
  SIZE_FIELD(size, options, stream, dim_param)
  SIZE_FIELD(size, options, stream, num_shards)
  return size;
}
void SimpleShardedDimProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                              SerializeOptions &options) const {
  WRITE_FIELD(options, stream, dim_value)
  WRITE_FIELD(options, stream, dim_param)
  WRITE_FIELD(options, stream, num_shards)
}
bool SimpleShardedDimProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, SimpleShardedDimProto) //
  READ_FIELD(options, stream, dim_value)             //
  READ_FIELD(options, stream, dim_param)             //
  READ_FIELD(options, stream, num_shards)            //
  READ_END(options, stream, SimpleShardedDimProto)   //
  return true;
}
void SimpleShardedDimProto::PrintToStringStream(std::stringstream &ss,
                                                utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(dim_value),
                                 NAME_EXIST_VALUE(dim_param), NAME_EXIST_VALUE(num_shards));
}

// ShardedDimProto

IMPLEMENT_PROTO(ShardedDimProto)
SerializeSizeResult ShardedDimProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                   SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, axis)
  SIZE_REPEATED_FIELD(size, options, stream, simple_sharding)
  return size;
}
void ShardedDimProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                        SerializeOptions &options) const {
  WRITE_FIELD(options, stream, axis)
  WRITE_REPEATED_FIELD(options, stream, simple_sharding)
}

bool ShardedDimProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, ShardedDimProto)          //
  READ_FIELD(options, stream, axis)                     //
  READ_REPEATED_FIELD(options, stream, simple_sharding) //
  READ_END(options, stream, ShardedDimProto)            //
  return true;
}
void ShardedDimProto::PrintToStringStream(std::stringstream &ss,
                                          utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(axis),
                                 NAME_EXIST_VALUE(simple_sharding));
}

// ShardingSpecProto

IMPLEMENT_PROTO(ShardingSpecProto)
SerializeSizeResult ShardingSpecProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                     SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, tensor_name)
  SIZE_REPEATED_FIELD(size, options, stream, device)
  SIZE_REPEATED_FIELD(size, options, stream, index_to_device_group_map)
  SIZE_REPEATED_FIELD(size, options, stream, sharded_dim)
  return size;
}
void ShardingSpecProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                          SerializeOptions &options) const {
  WRITE_FIELD(options, stream, tensor_name)
  WRITE_REPEATED_FIELD(options, stream, device)
  WRITE_REPEATED_FIELD(options, stream, index_to_device_group_map)
  WRITE_REPEATED_FIELD(options, stream, sharded_dim)
}
bool ShardingSpecProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, ShardingSpecProto)                  //
  READ_FIELD(options, stream, tensor_name)                        //
  READ_REPEATED_FIELD(options, stream, device)                    //
  READ_REPEATED_FIELD(options, stream, index_to_device_group_map) //
  READ_REPEATED_FIELD(options, stream, sharded_dim)               //
  READ_END(options, stream, ShardingSpecProto)                    //  // NOLINT
  return true;
}
void ShardingSpecProto::PrintToStringStream(std::stringstream &ss,
                                            utils::PrintOptions &options) const {
  write_proto_into_vector_string(
      ss, options, NAME_EXIST_VALUE(tensor_name), NAME_EXIST_VALUE(device),
      NAME_EXIST_VALUE(index_to_device_group_map), NAME_EXIST_VALUE(sharded_dim));
}

// NodeDeviceConfigurationProto

IMPLEMENT_PROTO(NodeDeviceConfigurationProto)
SerializeSizeResult NodeDeviceConfigurationProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                                SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, configuration_id)
  SIZE_REPEATED_FIELD(size, options, stream, sharding_spec)
  SIZE_FIELD(size, options, stream, pipeline_stage)
  return size;
}
void NodeDeviceConfigurationProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                                     SerializeOptions &options) const {
  WRITE_FIELD(options, stream, configuration_id)
  WRITE_REPEATED_FIELD(options, stream, sharding_spec)
  WRITE_FIELD(options, stream, pipeline_stage)
}
bool NodeDeviceConfigurationProto::ParseFromStream(utils::BinaryStream &stream,
                                                   ParseOptions &options) {
  READ_BEGIN(options, stream, NodeDeviceConfigurationProto) //
  READ_FIELD(options, stream, configuration_id)             //
  READ_REPEATED_FIELD(options, stream, sharding_spec)       //
  READ_FIELD(options, stream, pipeline_stage)               //
  READ_END(options, stream, NodeDeviceConfigurationProto)   //
  return true;
}
void NodeDeviceConfigurationProto::PrintToStringStream(std::stringstream &ss,
                                                       utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(configuration_id),
                                 NAME_EXIST_VALUE(sharding_spec), NAME_EXIST_VALUE(pipeline_stage));
}

// OperatorSetIdProto

IMPLEMENT_PROTO(OperatorSetIdProto)
SerializeSizeResult OperatorSetIdProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                      SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD_EMPTY(size, options, stream, domain)
  SIZE_FIELD(size, options, stream, version)
  return size;
}
void OperatorSetIdProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                           SerializeOptions &options) const {
  WRITE_FIELD_EMPTY(options, stream, domain)
  WRITE_FIELD(options, stream, version)
}
bool OperatorSetIdProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, OperatorSetIdProto) //
  READ_FIELD(options, stream, domain)             //
  READ_FIELD(options, stream, version)            //
  READ_END(options, stream, OperatorSetIdProto)   //
  return true;
}
void OperatorSetIdProto::PrintToStringStream(std::stringstream &ss,
                                             utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(domain), NAME_EXIST_VALUE(version));
}

// TensorShapeProto::Dimension

IMPLEMENT_PROTO(TensorShapeProto::Dimension)
SerializeSizeResult TensorShapeProto::Dimension::SerializeSize(utils::BinaryWriteStream &stream,
                                                               SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, dim_value)
  SIZE_FIELD(size, options, stream, dim_param)
  SIZE_FIELD(size, options, stream, denotation)
  return size;
}
void TensorShapeProto::Dimension::SerializeToStream(utils::BinaryWriteStream &stream,
                                                    SerializeOptions &options) const {
  WRITE_FIELD(options, stream, dim_value)
  WRITE_FIELD(options, stream, dim_param)
  WRITE_FIELD(options, stream, denotation)
}
bool TensorShapeProto::Dimension::ParseFromStream(utils::BinaryStream &stream,
                                                  ParseOptions &options) {
  READ_BEGIN(options, stream, TensorShapeProto::Dimension) //
  READ_FIELD(options, stream, dim_value)                   //
  READ_FIELD(options, stream, dim_param)                   //
  READ_FIELD(options, stream, denotation)                  //
  READ_END(options, stream, TensorShapeProto::Dimension)   //
  return true;
}
void TensorShapeProto::Dimension::PrintToStringStream(std::stringstream &ss,
                                                      utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(dim_value),
                                 NAME_EXIST_VALUE(dim_param), NAME_EXIST_VALUE(denotation));
}

// TensorShapeProto

IMPLEMENT_PROTO(TensorShapeProto)
SerializeSizeResult TensorShapeProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                    SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_REPEATED_FIELD(size, options, stream, dim)
  return size;
}
void TensorShapeProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                         SerializeOptions &options) const {
  WRITE_REPEATED_FIELD(options, stream, dim)
}
bool TensorShapeProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, TensorShapeProto) //
  READ_REPEATED_FIELD(options, stream, dim)     //
  READ_END(options, stream, TensorShapeProto)   //
  return true;
}
void TensorShapeProto::PrintToStringStream(std::stringstream &ss,
                                           utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(dim));
}

// TensorProto::Segment

IMPLEMENT_PROTO(TensorProto::Segment)
SerializeSizeResult TensorProto::Segment::SerializeSize(utils::BinaryWriteStream &stream,
                                                        SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, begin)
  SIZE_FIELD(size, options, stream, end)
  return size;
}
void TensorProto::Segment::SerializeToStream(utils::BinaryWriteStream &stream,
                                             SerializeOptions &options) const {
  WRITE_FIELD(options, stream, begin)
  WRITE_FIELD(options, stream, end)
}
bool TensorProto::Segment::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, TensorProto::Segment) //
  READ_FIELD(options, stream, begin)                //
  READ_FIELD(options, stream, end)                  //
  READ_END(options, stream, TensorProto::Segment)   //
  return true;
}
void TensorProto::Segment::PrintToStringStream(std::stringstream &ss,
                                               utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(begin), NAME_EXIST_VALUE(end));
}

// TensorProto

void TensorProto::CopyFrom(const TensorProto &proto) {
  if (proto.HasDeferredWeight()) {
    *this = proto;
    return;
  }
  const auto &raw = proto.ref_raw_data();
  if (raw.is_borrowed() && raw.owner().use_count() != 0) {
    *this = proto;
  } else {
    TensorProto copied;
    CopyProtoFrom(copied, proto);
    *this = std::move(copied);
  }
}
SerializeSizeResult TensorProto::SerializeSize(utils::BinaryWriteStream &stream,
                                               SerializeOptions &options) const {
  EXT_ENFORCE(!HasDeferredWeight() || (has_raw_data() && !options.skip_raw_data),
              "Cannot serialize an unloaded deferred weight '", str_name(), "'.");
  SerializeSizeResult size;
  const bool write_external_raw_data = options.use_external_data_location && has_data_location() &&
                                       ref_data_location() == DataLocation::EXTERNAL &&
                                       stream.ExternalWeights();
  SIZE_REPEATED_FIELD(size, options, stream, dims)
  SIZE_ENUM_FIELD(size, options, stream, data_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, segment)
  if (!HasDeferredWeight() || write_external_raw_data) {
    SIZE_ENUM_FIELD(size, options, stream, data_location)
  }
  SIZE_FIELD_NULL(size, options, stream, name)
  if (has_raw_data()) {
    if (!write_external_raw_data) {
      size += size_field_limit(stream, order_raw_data(), raw_data_, options);
    } else {
      size.add_tensor_data_size(static_cast<int64_t>(raw_data_.size()), options.raw_data_threshold);
    }
  }
  SIZE_FIELD(size, options, stream, doc_string)
  if (!HasDeferredWeight() || write_external_raw_data) {
    SIZE_REPEATED_FIELD(size, options, stream, external_data)
  }
  SIZE_REPEATED_FIELD(size, options, stream, metadata_props)
  SIZE_REPEATED_FIELD(size, options, stream, double_data)
  SIZE_REPEATED_FIELD(size, options, stream, float_data)
  SIZE_REPEATED_FIELD(size, options, stream, int32_data)
  SIZE_REPEATED_FIELD(size, options, stream, int64_data)
  SIZE_REPEATED_FIELD(size, options, stream, uint64_data)
  SIZE_REPEATED_FIELD(size, options, stream, string_data)
  return size;
}
void TensorProto::WriteExternalData(utils::BinaryWriteStream &stream,
                                    const SerializeOptions &options) const {
  // Validation for external data.
  const utils::OptionalString *external_location = nullptr;
  if (options.use_external_data_location && has_data_location() &&
      ref_data_location() == DataLocation::EXTERNAL && stream.ExternalWeights()) {
    bool has_location = false;
    bool has_size = false;
    bool has_offset = false;
    int64_t expected_offset = -1;
    for (size_t i = 0; i < ref_external_data().size(); ++i) {
      const StringStringEntryProto &entry = ref_external_data()[i];
      if (entry.ref_key() == "location") {
        EXT_ENFORCE(!entry.ref_value().empty(), "External data location must not be empty.");
        EXT_ENFORCE(IsSafeExternalDataLocation(entry.ref_value().sv()),
                    "Unsafe external data location, name='", ref_name(), "', location='",
                    entry.ref_value(), "'");
        external_location = &entry.ref_value();
        has_location = true;
      } else if (entry.ref_key() == "size" || entry.ref_key() == "length") {
        int64_t size = entry.ref_value().toint64();
        if (size != static_cast<int64_t>(raw_data_.size())) {
          if (raw_data_.size() == 0) {
            EXT_THROW(
                "Tensor '", ref_name(),
                "' is marked EXTERNAL but its raw_data is empty while serializing external data. "
                "This usually means the model was loaded with load_external_data=False. "
                "Reload it with load_external_data=True, call load_external_data_for_model(), "
                "or use save_model_with_shared_external_data() to reuse the existing weights "
                "file.");
          }
          EXT_THROW("Size mismatch ", size, " != ", static_cast<int64_t>(raw_data_.size()),
                    " name='", ref_name(), "'");
        }
        has_size = true;
      } else if (entry.ref_key() == "offset") {
        expected_offset = entry.ref_value().toint64();
        has_offset = true;
      }
    }
    EXT_ENFORCE(has_location && has_size && has_offset,
                "External data is not fully specified. 'location', 'size', and 'offset' "
                "must be present in external_data, name='",
                ref_name(), "'");
    const int64_t current_offset =
        stream.weights_size_for_location(std::string(*(external_location)));
    // Write alignment padding before the tensor data if the expected offset is ahead of the
    // current write position.  This happens when PopulateExternalData (or
    // AssignExternalDataChunks) has rounded the offset up to an alignment boundary.
    // The padding is emitted from a small static zero buffer in fixed-size chunks rather than
    // a single allocation proportional to `padding`. This mirrors the mitigation in upstream
    // PR https://github.com/onnx/onnx/pull/8055 and prevents a crafted external-data offset
    // from triggering an unbounded allocation during serialization.
    if (expected_offset > current_offset) {
      const int64_t padding = expected_offset - current_offset;
      // A legitimate gap only aligns the tensor to the next boundary, so it is always below one
      // alignment boundary. Reject an offset that would pad the weights file with an unbounded,
      // untrusted amount of zeros. This mirrors upstream PR
      // https://github.com/onnx/onnx/pull/8260. The cap is the larger of the requested alignment
      // and 64 KiB, the largest alignment boundary offsets may use (see ExternalData.md).
      constexpr int64_t kMaxExternalDataPadding = 64 * 1024;
      const int64_t max_padding = std::max<int64_t>(kMaxExternalDataPadding, options.alignment);
      EXT_ENFORCE(padding <= max_padding, "External data offset ", expected_offset, " for tensor '",
                  ref_name(), "' requires ", padding,
                  " bytes of alignment padding which exceeds the maximum of ", max_padding,
                  " bytes.");
      static constexpr size_t CHUNK = 128;
      static const uint8_t zeros[CHUNK] = {};
      for (int64_t written = 0; written < padding;) {
        const int64_t to_write = std::min(padding - written, static_cast<int64_t>(CHUNK));
        stream.write_raw_bytes_in_second_stream(zeros, to_write, *(external_location));
        written += to_write;
      }
    }
    EXT_ENFORCE(expected_offset == stream.weights_size_for_location(*(external_location)),
                "Offset mismatch ", expected_offset,
                " != ", stream.weights_size_for_location(*(external_location)), " name='",
                ref_name(), "'");
    // TODO Checks sparse initializer as well.
    if (has_raw_data()) {
      stream.write_raw_bytes_in_second_stream(raw_data_.data(),
                                              static_cast<utils::offset_t>(raw_data_.size()),
                                              std::string(*(external_location)));
    }
  }
}
void TensorProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                    SerializeOptions &options) const {
  EXT_ENFORCE(!HasDeferredWeight() || (has_raw_data() && !options.skip_raw_data),
              "Cannot serialize an unloaded deferred weight '", str_name(), "'.");
  const bool write_external_raw_data = options.use_external_data_location && has_data_location() &&
                                       ref_data_location() == DataLocation::EXTERNAL &&
                                       stream.ExternalWeights();
  if (write_external_raw_data) {
    if (options._external_data_tensors != nullptr) {
      options._external_data_tensors->push_back(this);
    } else {
      WriteExternalData(stream, options);
    }
  }
  WRITE_REPEATED_FIELD(options, stream, dims)
  WRITE_ENUM_FIELD(options, stream, data_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, segment)
  if (!HasDeferredWeight() || write_external_raw_data) {
    WRITE_ENUM_FIELD(options, stream, data_location)
  }
  WRITE_FIELD_NULL(options, stream, name)
  if (has_raw_data() && !write_external_raw_data) {
    write_field_limit(stream, order_raw_data(), raw_data_, options);
  }
  WRITE_FIELD(options, stream, doc_string)
  if (!HasDeferredWeight() || write_external_raw_data) {
    WRITE_REPEATED_FIELD(options, stream, external_data)
  }
  WRITE_REPEATED_FIELD(options, stream, metadata_props)
  WRITE_REPEATED_FIELD(options, stream, double_data)
  WRITE_REPEATED_FIELD(options, stream, float_data)
  WRITE_REPEATED_FIELD(options, stream, int32_data)
  WRITE_REPEATED_FIELD(options, stream, int64_data)
  WRITE_REPEATED_FIELD(options, stream, uint64_data)
  WRITE_REPEATED_FIELD(options, stream, string_data)
}
bool TensorProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  const std::string source_identity = utils::detail::ValidateDeferredWeightParse(stream, options);
  deferred_weight_source.reset();
  READ_BEGIN(options, stream, TensorProto)                 //
  READ_REPEATED_FIELD(options, stream, dims)               //
  READ_ENUM_FIELD(options, stream, data_type)              //
  READ_OPTIONAL_PROTO_FIELD(options, stream, segment)      //
  READ_OPTIONAL_ENUM_FIELD(options, stream, data_location) //
  READ_FIELD(options, stream, name)                        //
  READ_FIELD(options, stream, doc_string)                  //
  else if (static_cast<int>(field_number.field_number) == order_raw_data()) {
    if (options.defer_weights) {
      EXT_ENFORCE(field_number.wire_type == FIELD_FIXED_SIZE,
                  "Deferred raw_data requires a length-delimited field.");
      const uint64_t length = stream.next_uint64();
      stream.CanRead(length, "Deferred raw_data exceeds stream bounds");
      EXT_ENFORCE(length <= static_cast<uint64_t>(std::numeric_limits<int64_t>::max()),
                  "Deferred raw_data length overflows.");
      EXT_ENFORCE(length <= static_cast<uint64_t>(std::numeric_limits<size_t>::max()),
                  "Deferred weight exceeds the addressable allocation size.");
      CheckAllocationLimit(length, options, "raw_data", "defer_weights");
      utils::detail::DeferInlineWeight(*this, stream, stream.tell(), static_cast<int64_t>(length),
                                       options);
      if (length > 0 && static_cast<int64_t>(length) < options.raw_data_threshold) {
        onnx_light_helpers::ValidateAlignmentOption(options.alignment, "ParseOptions.alignment");
        if (options.alignment > 1)
          raw_data_.resize_aligned(static_cast<size_t>(length),
                                   static_cast<size_t>(options.alignment));
        else
          raw_data_.resize(static_cast<size_t>(length));
        stream.read_bytes(static_cast<offset_t>(length), raw_data_.data());
      } else {
        stream.skip_bytes(static_cast<int64_t>(length));
      }
    } else {
      read_field_limit_parallel_nc(stream, static_cast<int>(field_number.wire_type), raw_data_,
                                   "raw_data", options);
    }
  }
  else if (options.defer_weights &&
           (field_number.field_number == 4 || field_number.field_number == 5 ||
            field_number.field_number == 6 || field_number.field_number == 7 ||
            field_number.field_number == 10 || field_number.field_number == 11)) {
    EXT_THROW("defer_weights does not support typed tensor payload fields; use raw_data.");
  } //
  READ_REPEATED_FIELD(options, stream, external_data)  //
  READ_REPEATED_FIELD(options, stream, metadata_props) //
  READ_REPEATED_FIELD(options, stream, double_data)    //
  READ_REPEATED_FIELD(options, stream, float_data)     //
  READ_REPEATED_FIELD(options, stream, int32_data)     //
  READ_REPEATED_FIELD(options, stream, int64_data)     //
  READ_REPEATED_FIELD(options, stream, uint64_data)    //
  READ_REPEATED_FIELD(options, stream, string_data)    //
  READ_END(options, stream, TensorProto)               //
  if (options.defer_weights) {
    utils::detail::FinishDeferredWeight(*this, stream, options);
    EXT_ENFORCE(source_identity == utils::detail::ValidateDeferredWeightParse(stream, options),
                "Deferred model backing file changed while parsing.");
    return true;
  }
  // After the reading, we need to check the data location.
  if (has_data_location() && ref_data_location() == DataLocation::EXTERNAL &&
      stream.ExternalWeights()) {
    for (const auto &entry : ref_external_data())
      EXT_ENFORCE(
          entry.key() != utils::detail::kExternalDataEncryptionKey,
          "Encrypted external weights require an encrypted-loading path; use "
          "LoadEncryptedModel(...) (recommended) or LoadEncryptedExternalDataForModel(...).");
    utils::TwoFilesStream &two_stream = dynamic_cast<utils::TwoFilesStream &>(stream);
    offset_t offset = 0;
    int64_t size = -1;
    std::string location;
    auto &external_data = ref_external_data();

    if (external_data.size() >= 3 && external_data[0].ref_key() == "location") {
      EXT_ENFORCE(!external_data[0].ref_value().empty(),
                  "External data location must not be empty.");
      EXT_ENFORCE(IsSafeExternalDataLocation(external_data[0].ref_value().sv()),
                  "Unsafe external data location, name='", ref_name(), "', location='",
                  external_data[0].ref_value(), "'");
      location = std::string(external_data[0].ref_value());
      const StringStringEntryProto &entry1 = external_data[1];
      const StringStringEntryProto &entry2 = external_data[2];
      if (entry1.ref_key() == "offset" &&
          (entry2.ref_key() == "size" || entry2.ref_key() == "length")) {
        offset = ParseInt64Fast(entry1.ref_value());
        size = ParseInt64Fast(entry2.ref_value());
      } else if ((entry1.ref_key() == "size" || entry1.ref_key() == "length") &&
                 entry2.ref_key() == "offset") {
        size = ParseInt64Fast(entry1.ref_value());
        offset = ParseInt64Fast(entry2.ref_value());
      }
    }

    if (offset < 0 || size <= 0) {
      for (size_t i = 0; i < external_data.size(); ++i) {
        const StringStringEntryProto &entry = external_data[i];
        if (entry.ref_key() == "location") {
          EXT_ENFORCE(!entry.ref_value().empty(), "External data location must not be empty.");
          EXT_ENFORCE(IsSafeExternalDataLocation(entry.ref_value().sv()),
                      "Unsafe external data location, name='", ref_name(), "', location='",
                      entry.ref_value(), "'");
          location = entry.ref_value();
          // Should check the value with the location of the second stream?
        } else if (entry.ref_key() == "length" || entry.ref_key() == "size") {
          size = ParseInt64Fast(entry.ref_value());
        } else if (entry.ref_key() == "offset") {
          offset = ParseInt64Fast(entry.ref_value());
        }
      }
    }
    EXT_ENFORCE(offset >= 0 && size > 0, "External data offset and size must be specified, name='",
                ref_name(), "'");
    if (options.max_tensor_size_bytes > 0 &&
        static_cast<int64_t>(size) > options.max_tensor_size_bytes) {
      EXT_THROW("TensorProto::ParseFromStream (external data): tensor '", ref_name(), "' requests ",
                size, " bytes which exceeds ParseOptions::max_tensor_size_bytes=",
                options.max_tensor_size_bytes,
                ". Increase max_tensor_size_bytes or set it to 0 to disable the limit.");
    }
    // For a separate weights file, file_load_mode=MMAP keeps a single model-owned memory map of
    // the weights file and lets every TensorProto borrow a view into it without copying, exactly
    // like the no_copy path. This is safe because each borrowed view retains a shared_ptr to the
    // mapping, so the map outlives the stream; a single-file mmap borrow is kept alive the same
    // way through MmapFileStream::zero_copy_owner().
    const bool borrow_weights = options.no_copy || two_stream.use_mmap_weights();
    onnx_light_helpers::ValidateAlignmentOption(options.alignment, "ParseOptions.alignment");
    if (options.alignment > 1 && offset % options.alignment != 0) {
      std::ostringstream oss;
      oss << "Serialized external-data offset " << offset << " for tensor '" << ref_name()
          << "' (location '" << location
          << "') is incompatible with ParseOptions.alignment=" << options.alignment << ".";
      if (borrow_weights) {
        EXT_THROW(oss.str(), options.no_copy
                                 ? " no_copy=true forbids automatic realignment."
                                 : " file_load_mode=MMAP forbids automatic realignment.");
      }
      std::cerr << "Warning: " << oss.str() << " Realigning tensor bytes into an aligned buffer."
                << std::endl;
    }
    const int64_t range_begin = offset;
    const int64_t range_end = size > (std::numeric_limits<int64_t>::max() - offset)
                                  ? std::numeric_limits<int64_t>::max()
                                  : offset + size;
    const std::string tensor_name = std::string(ref_name());
    try {
      two_stream.set_active_weights_location(location);
      const int64_t source_size = two_stream.weights_size(location);
      EXT_ENFORCE(source_size >= 0, "External data source has unknown size.");
      EXT_ENFORCE(offset >= 0 && size >= 0 && offset <= source_size && size <= source_size - offset,
                  "External data range [", range_begin, ", ", range_end,
                  ") is out of bounds for source size ", source_size, ".");
      if (borrow_weights) {
        std::shared_ptr<void> owner;
        const uint8_t *ptr = two_stream.borrow_weights_bytes(
            location, offset, size, static_cast<size_t>(std::max<int64_t>(options.alignment, 0)),
            owner);
        ref_raw_data().assign_borrowed(ptr, static_cast<size_t>(size), owner);
      } else {
        if (options.alignment > 1) {
          ref_raw_data().resize_aligned(static_cast<size_t>(size),
                                        static_cast<size_t>(options.alignment));
        } else {
          ref_raw_data().resize(size);
        }
        // Only submit this tensor's read as a delayed block when it clears the caller's
        // minimum block size: tiny external tensors below the threshold are cheaper to read
        // inline than to hand off to the thread pool (submission + synchronization overhead).
        if (options.is_parallel() && size >= options.min_parallel_block_size) {
          utils::DelayedBlock block;
          block.size = size;
          block.data = ref_raw_data().data();
          block.offset = offset;
          block.stream_id = 1; // The second stream is the weights stream.
          two_stream.ReadDelayedBlock(block);
        } else {
          two_stream.read_bytes_from_weights_stream(size, ref_raw_data().data(), offset);
        }
      }
    } catch (const std::exception &e) {
      EXT_THROW("TensorProto::ParseFromStream external-data read failure for tensor '", tensor_name,
                "', source '", location, "', range [", range_begin, ", ", range_end,
                "): ", e.what());
    }
  }
  // After raw_data (inline or external) has been resolved, gives the caller a chance to take
  // custom ownership of the tensor data and register a matching deleter.
  if (options.raw_data_callback && has_raw_data()) {
    std::function<void()> deleter = options.raw_data_callback(*this, options._current_graph);
    if (deleter) {
      ref_raw_data().attach_deleter(std::move(deleter));
    }
  }
  if (options.tiny_external_data_threshold >= 0 && has_data_location() &&
      ref_data_location() == DataLocation::EXTERNAL && !stream.ExternalWeights()) {
    int64_t length = -1;
    for (const StringStringEntryProto &entry : ref_external_data()) {
      if ((entry.ref_key() == "length" || entry.ref_key() == "size") &&
          TryParseInt64(entry.ref_value(), length)) {
        break;
      }
    }
    if (length >= 0 && length < options.tiny_external_data_threshold) {
      const std::string base_dir = BaseDirFromStream(stream);
      if (!base_dir.empty()) {
        LoadExternalData(base_dir);
        ref_data_location() = DataLocation::DEFAULT;
        clr_external_data();
      }
    }
  }
  return true;
}
void TensorProto::LoadExternalData(const std::string &base_dir) {
  if (HasDeferredWeight()) {
    LoadDeferredWeight();
    return;
  }
  for (const auto &entry : ref_external_data())
    EXT_ENFORCE(entry.key() != utils::detail::kExternalDataEncryptionKey,
                "Encrypted external weights require LoadEncryptedExternalDataForModel.");
  EXT_ENFORCE(has_data_location() && ref_data_location() == DataLocation::EXTERNAL,
              "TensorProto::LoadExternalData requires data_location == EXTERNAL, name='",
              ref_name(), "'.");
  std::string location;
  int64_t offset = 0;
  int64_t length = -1;
  for (const StringStringEntryProto &entry : ref_external_data()) {
    const utils::OptionalString &key = entry.ref_key();
    if (key == "location") {
      location = entry.ref_value();
    } else if (key == "offset") {
      offset = ParseInt64Fast(entry.ref_value());
      EXT_ENFORCE(offset >= 0, "TensorProto::LoadExternalData offset must be non-negative, name='",
                  ref_name(), "'.");
    } else if (key == "length" || key == "size") {
      length = ParseInt64Fast(entry.ref_value());
      EXT_ENFORCE(length >= 0, "TensorProto::LoadExternalData length must be non-negative, name='",
                  ref_name(), "'.");
    }
  }
  EXT_ENFORCE(!location.empty(),
              "TensorProto::LoadExternalData missing 'location' entry in external_data, name='",
              ref_name(), "'.");
  // Validate that location does not escape the base directory (path traversal).
  EXT_ENFORCE(IsSafeExternalDataLocation(location), "TensorProto::LoadExternalData: location '",
              location, "' must be a relative path that does not escape the base directory.");
  std::filesystem::path loc_normal = std::filesystem::path(location).lexically_normal();
  std::filesystem::path data_path =
      base_dir.empty() ? loc_normal : std::filesystem::path(base_dir) / loc_normal;
  // Reject symlinks: external data must be a regular file, never a symbolic
  // link, otherwise a malicious model could read arbitrary files on disk.
  EXT_ENFORCE(!std::filesystem::is_symlink(data_path),
              "TensorProto::LoadExternalData: external data file '", data_path.string(),
              "' is a symbolic link, which is not allowed, for tensor '", ref_name(), "'.");
  // Verify canonical containment to catch symlinks in any parent component
  // that would resolve outside the base directory.
  if (!base_dir.empty()) {
    std::error_code ec;
    std::filesystem::path canonical_data = std::filesystem::weakly_canonical(data_path, ec);
    EXT_ENFORCE(!ec, "TensorProto::LoadExternalData: external data path '", data_path.string(),
                "' could not be canonicalized: ", ec.message());
    std::filesystem::path canonical_base =
        std::filesystem::weakly_canonical(std::filesystem::path(base_dir), ec);
    EXT_ENFORCE(!ec, "TensorProto::LoadExternalData: base directory '", base_dir,
                "' could not be canonicalized: ", ec.message());
    std::filesystem::path::string_type base_str = canonical_base.native();
    if (!base_str.empty() && base_str.back() != std::filesystem::path::preferred_separator) {
      base_str += std::filesystem::path::preferred_separator;
    }
    EXT_ENFORCE(canonical_data.native().find(base_str) == 0 || canonical_data == canonical_base,
                "TensorProto::LoadExternalData: external data '", data_path.string(),
                "' resolves outside the base directory '", base_dir, "' for tensor '", ref_name(),
                "'.");
  }
  // Reject hardlinks: a hardlink to a sensitive file placed inside the model
  // directory would pass the path-traversal and symlink checks above, but
  // would allow reading arbitrary files on disk.
  {
    std::error_code ec_hc;
    auto hc = std::filesystem::hard_link_count(data_path, ec_hc);
    EXT_ENFORCE(!ec_hc, "TensorProto::LoadExternalData: could not determine hard link count for '",
                data_path.string(), "': ", ec_hc.message());
    EXT_ENFORCE(hc <= 1, "TensorProto::LoadExternalData: external data file '", data_path.string(),
                "' has multiple hard links (", static_cast<int64_t>(hc),
                "), which is not allowed for tensor '", ref_name(), "'.");
  }
  const auto file = utils::detail::OpenExternalDataFile(
      utils::detail::external_path_to_utf8(std::filesystem::path(base_dir)),
      utils::detail::external_path_to_utf8(loc_normal));
  const int64_t file_end = utils::detail::ExternalDataFileSize(*file);
  EXT_ENFORCE(file_end >= offset, "TensorProto::LoadExternalData offset ", offset,
              " is past end of file '", data_path.string(), "' (size=", file_end, ").");
  const int64_t available = file_end - offset;
  if (length < 0) {
    length = available;
  }
  EXT_ENFORCE(length <= available, "TensorProto::LoadExternalData length ", length,
              " exceeds available data (", available, " bytes) in '", data_path.string(), "'.");
  EXT_ENFORCE(static_cast<uint64_t>(length) <= std::numeric_limits<size_t>::max(),
              "TensorProto::LoadExternalData length exceeds addressable memory for '",
              data_path.string(), "'.");
  ref_raw_data().resize(static_cast<size_t>(length));
  if (length > 0) {
    utils::detail::ReadExternalDataFile(*file, ref_raw_data().data(), length, offset);
  }
}
int64_t TensorProto::ContentHash(bool include_content) const {
  if (!include_content) {
    // Cheap metadata-only hash: element type, shape, data location and the
    // size of every payload field, plus the external metadata entries.
    // Two tensors sharing this hash are candidates for an exact byte comparison,
    // nothing more.
    uint64_t seed = static_cast<uint64_t>(std::hash<int>()(static_cast<int>(data_type())));
    for (int64_t dim : dims().values()) {
      HashCombine(seed, dim);
    }
    const int location = has_data_location() ? static_cast<int>(data_location()) : 0;
    HashCombine(seed, static_cast<uint64_t>(location));
    HashCombine(seed, static_cast<uint64_t>(raw_data().size()));
    HashCombine(seed, static_cast<uint64_t>(float_data().size()));
    HashCombine(seed, static_cast<uint64_t>(int32_data().size()));
    HashCombine(seed, static_cast<uint64_t>(int64_data().size()));
    HashCombine(seed, static_cast<uint64_t>(double_data().size()));
    HashCombine(seed, static_cast<uint64_t>(uint64_data().size()));
    HashCombine(seed, static_cast<uint64_t>(string_data().size()));
    HashCombine(seed, static_cast<uint64_t>(external_data().size()));
    for (const auto &entry : external_data()) {
      HashCombine(seed, std::hash<std::string_view>()(entry.key().sv()));
      HashCombine(seed, std::hash<std::string_view>()(entry.value().sv()));
    }
    return static_cast<int64_t>(seed);
  }

  // Content-sensitive hash: BLAKE3 over the element type, shape, data location
  // and every payload byte. Large payloads are hashed in parallel through the
  // BLAKE3 tree (see onnx_proto/blake3), so the result is stable regardless of
  // the number of threads used.
  utils::Blake3Hasher hasher;
  auto absorb_size = [&hasher](uint64_t value) { hasher.Update(&value, sizeof(value)); };

  absorb_size(static_cast<uint64_t>(data_type()));
  for (int64_t dim : dims().values()) {
    absorb_size(dim);
  }
  absorb_size(static_cast<uint64_t>(has_data_location() ? static_cast<int>(data_location()) : 0));

  // Prefix each field with its element count so that, for example, an empty
  // float_data followed by populated int32_data cannot collide with the reverse.
  auto absorb_packed = [&hasher, &absorb_size](const auto &field) {
    absorb_size(static_cast<uint64_t>(field.size()));
    hasher.Update(field.data(), field.size() * sizeof(*field.data()));
  };

  absorb_size(static_cast<uint64_t>(raw_data().size()));
  hasher.Update(raw_data().data(), raw_data().size());
  absorb_packed(float_data());
  absorb_packed(int32_data());
  absorb_packed(int64_data());
  absorb_packed(double_data());
  absorb_packed(uint64_data());

  absorb_size(static_cast<uint64_t>(string_data().size()));
  for (const utils::String &value : string_data().values()) {
    absorb_size(static_cast<uint64_t>(value.size()));
    hasher.Update(value.data(), value.size());
  }

  absorb_size(static_cast<uint64_t>(external_data().size()));
  for (std::size_t i = 0; i < external_data().size(); ++i) {
    const std::string_view key = external_data()[i].key().sv();
    const std::string_view value = external_data()[i].value().sv();
    absorb_size(static_cast<uint64_t>(key.size()));
    hasher.Update(key.data(), key.size());
    absorb_size(static_cast<uint64_t>(value.size()));
    hasher.Update(value.data(), value.size());
  }
  return hasher.Finalize64();
}
void TensorProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(
      ss, options, NAME_EXIST_VALUE(dims), NAME_EXIST_VALUE(data_type),
      NAME_EXIST_VALUE(data_location), NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(segment),
      NAME_EXIST_VALUE(raw_data), NAME_EXIST_VALUE(doc_string), NAME_EXIST_VALUE(external_data),
      NAME_EXIST_VALUE(metadata_props), NAME_EXIST_VALUE(double_data), NAME_EXIST_VALUE(float_data),
      NAME_EXIST_VALUE(int32_data), NAME_EXIST_VALUE(int64_data), NAME_EXIST_VALUE(uint64_data),
      NAME_EXIST_VALUE(string_data));
}

// SparseTensorProto

IMPLEMENT_PROTO(SparseTensorProto)
SerializeSizeResult SparseTensorProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                     SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, values)
  SIZE_FIELD(size, options, stream, indices)
  SIZE_REPEATED_FIELD(size, options, stream, dims)
  return size;
}
void SparseTensorProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                          SerializeOptions &options) const {
  WRITE_FIELD(options, stream, values)
  WRITE_FIELD(options, stream, indices)
  WRITE_REPEATED_FIELD(options, stream, dims)
}
bool SparseTensorProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, SparseTensorProto) //
  READ_FIELD(options, stream, values)            //
  READ_FIELD(options, stream, indices)           //
  READ_REPEATED_FIELD(options, stream, dims)     //
  READ_END(options, stream, SparseTensorProto)   //
  return true;
}
void SparseTensorProto::PrintToStringStream(std::stringstream &ss,
                                            utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(values), NAME_EXIST_VALUE(indices),
                                 NAME_EXIST_VALUE(dims));
}

// TypeProto::Tensor

IMPLEMENT_PROTO(TypeProto::Tensor)
SerializeSizeResult TypeProto::Tensor::SerializeSize(utils::BinaryWriteStream &stream,
                                                     SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_ENUM_FIELD(size, options, stream, elem_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, shape)
  return size;
}
void TypeProto::Tensor::SerializeToStream(utils::BinaryWriteStream &stream,
                                          SerializeOptions &options) const {
  WRITE_ENUM_FIELD(options, stream, elem_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, shape)
}
bool TypeProto::Tensor::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, TypeProto::Tensor)       //
  READ_OPTIONAL_ENUM_FIELD(options, stream, elem_type) //
  READ_OPTIONAL_PROTO_FIELD(options, stream, shape)    //
  READ_END(options, stream, TypeProto::Tensor)         //
  return true;
}
void TypeProto::Tensor::PrintToStringStream(std::stringstream &ss,
                                            utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(elem_type), NAME_EXIST_VALUE(shape));
}

// TypeProto::SparseTensor

IMPLEMENT_PROTO(TypeProto::SparseTensor)
SerializeSizeResult TypeProto::SparseTensor::SerializeSize(utils::BinaryWriteStream &stream,
                                                           SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_ENUM_FIELD(size, options, stream, elem_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, shape)
  return size;
}
void TypeProto::SparseTensor::SerializeToStream(utils::BinaryWriteStream &stream,
                                                SerializeOptions &options) const {
  WRITE_ENUM_FIELD(options, stream, elem_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, shape)
}
bool TypeProto::SparseTensor::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, TypeProto::SparseTensor) //
  READ_OPTIONAL_ENUM_FIELD(options, stream, elem_type) //
  READ_OPTIONAL_PROTO_FIELD(options, stream, shape)    //
  READ_END(options, stream, TypeProto::SparseTensor)   //
  return true;
}
void TypeProto::SparseTensor::PrintToStringStream(std::stringstream &ss,
                                                  utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(elem_type), NAME_EXIST_VALUE(shape));
}

// TypeProto::Sequence

IMPLEMENT_PROTO(TypeProto::Sequence)
SerializeSizeResult TypeProto::Sequence::SerializeSize(utils::BinaryWriteStream &stream,
                                                       SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, elem_type)
  return size;
}
void TypeProto::Sequence::SerializeToStream(utils::BinaryWriteStream &stream,
                                            SerializeOptions &options) const {
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, elem_type)
}
bool TypeProto::Sequence::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, TypeProto::Sequence)      //
  READ_OPTIONAL_PROTO_FIELD(options, stream, elem_type) //
  READ_END(options, stream, TypeProto::Sequence)        //
  return true;
}
void TypeProto::Sequence::PrintToStringStream(std::stringstream &ss,
                                              utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(elem_type));
}

//  TypeProto::Map

IMPLEMENT_PROTO(TypeProto::Map)
SerializeSizeResult TypeProto::Map::SerializeSize(utils::BinaryWriteStream &stream,
                                                  SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, key_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, value_type)
  return size;
}
void TypeProto::Map::SerializeToStream(utils::BinaryWriteStream &stream,
                                       SerializeOptions &options) const {
  WRITE_FIELD(options, stream, key_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, value_type)
}
bool TypeProto::Map::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, TypeProto::Map)            //
  READ_FIELD(options, stream, key_type)                  //
  READ_OPTIONAL_PROTO_FIELD(options, stream, value_type) //
  READ_END(options, stream, TypeProto::Map)              //
  return true;
}
void TypeProto::Map::PrintToStringStream(std::stringstream &ss,
                                         utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(key_type),
                                 NAME_EXIST_VALUE(value_type));
}

// TypeProto::Opaque

IMPLEMENT_PROTO(TypeProto::Opaque)
SerializeSizeResult TypeProto::Opaque::SerializeSize(utils::BinaryWriteStream &stream,
                                                     SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, domain)
  SIZE_FIELD(size, options, stream, name)
  return size;
}
void TypeProto::Opaque::SerializeToStream(utils::BinaryWriteStream &stream,
                                          SerializeOptions &options) const {
  WRITE_FIELD(options, stream, domain)
  WRITE_FIELD(options, stream, name)
}
bool TypeProto::Opaque::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, TypeProto::Opaque) //
  READ_FIELD(options, stream, domain)            //
  READ_FIELD(options, stream, name)              //
  READ_END(options, stream, TypeProto::Opaque)   //
  return true;
}
void TypeProto::Opaque::PrintToStringStream(std::stringstream &ss,
                                            utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(domain), NAME_EXIST_VALUE(name));
}

// TypeProto::Optional

IMPLEMENT_PROTO(TypeProto::Optional)
SerializeSizeResult TypeProto::Optional::SerializeSize(utils::BinaryWriteStream &stream,
                                                       SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, elem_type)
  return size;
}
void TypeProto::Optional::SerializeToStream(utils::BinaryWriteStream &stream,
                                            SerializeOptions &options) const {
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, elem_type)
}
bool TypeProto::Optional::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, TypeProto::Optional)      //
  READ_OPTIONAL_PROTO_FIELD(options, stream, elem_type) //
  READ_END(options, stream, TypeProto::Optional)        //
  return true;
}
void TypeProto::Optional::PrintToStringStream(std::stringstream &ss,
                                              utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(elem_type));
}

// TypeProto

IMPLEMENT_PROTO(TypeProto)
SerializeSizeResult TypeProto::SerializeSize(utils::BinaryWriteStream &stream,
                                             SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, tensor_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, sequence_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, map_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, opaque_type)
  SIZE_FIELD(size, options, stream, denotation)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, sparse_tensor_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, optional_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, struct_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, view_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, chart_type)
  return size;
}
void TypeProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                  SerializeOptions &options) const {
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, tensor_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, sequence_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, map_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, opaque_type)
  WRITE_FIELD(options, stream, denotation)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, sparse_tensor_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, optional_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, struct_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, view_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, chart_type)
}
bool TypeProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, TypeProto)                      //
  READ_ONEOF_PROTO_FIELD(options, stream, tensor_type)        //
  READ_ONEOF_PROTO_FIELD(options, stream, sequence_type)      //
  READ_ONEOF_PROTO_FIELD(options, stream, map_type)           //
  READ_ONEOF_PROTO_FIELD(options, stream, opaque_type)        //
  READ_FIELD(options, stream, denotation)                     //
  READ_ONEOF_PROTO_FIELD(options, stream, sparse_tensor_type) //
  READ_ONEOF_PROTO_FIELD(options, stream, optional_type)      //
  READ_ONEOF_PROTO_FIELD(options, stream, struct_type)        //
  READ_ONEOF_PROTO_FIELD(options, stream, view_type)          //
  READ_ONEOF_PROTO_FIELD(options, stream, chart_type)         //
  READ_END(options, stream, TypeProto)                        //
  return true;
}
void TypeProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(
      ss, options, NAME_EXIST_VALUE(tensor_type), NAME_EXIST_VALUE(sequence_type),
      NAME_EXIST_VALUE(map_type), NAME_EXIST_VALUE(opaque_type), NAME_EXIST_VALUE(denotation),
      NAME_EXIST_VALUE(sparse_tensor_type), NAME_EXIST_VALUE(optional_type),
      NAME_EXIST_VALUE(struct_type), NAME_EXIST_VALUE(view_type), NAME_EXIST_VALUE(chart_type));
}

// AffineLayoutProto

IMPLEMENT_PROTO(AffineLayoutProto)
SerializeSizeResult AffineLayoutProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                     SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_ENUM_FIELD(size, options, stream, storage_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, scale)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, zero_point)
  SIZE_FIELD(size, options, stream, axis)
  SIZE_FIELD(size, options, stream, block_size)
  SIZE_FIELD(size, options, stream, signed_storage)
  return size;
}
void AffineLayoutProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                          SerializeOptions &options) const {
  WRITE_ENUM_FIELD(options, stream, storage_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, scale)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, zero_point)
  WRITE_FIELD(options, stream, axis)
  WRITE_FIELD(options, stream, block_size)
  WRITE_FIELD(options, stream, signed_storage)
}
bool AffineLayoutProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, AffineLayoutProto)          //
  READ_OPTIONAL_ENUM_FIELD(options, stream, storage_type) //
  READ_OPTIONAL_PROTO_FIELD(options, stream, scale)       //
  READ_OPTIONAL_PROTO_FIELD(options, stream, zero_point)  //
  READ_FIELD(options, stream, axis)                       //
  READ_FIELD(options, stream, block_size)                 //
  READ_FIELD(options, stream, signed_storage)             //
  READ_END(options, stream, AffineLayoutProto)            //
  return true;
}
void AffineLayoutProto::PrintToStringStream(std::stringstream &ss,
                                            utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(storage_type),
                                 NAME_EXIST_VALUE(scale), NAME_EXIST_VALUE(zero_point),
                                 NAME_EXIST_VALUE(axis), NAME_EXIST_VALUE(block_size),
                                 NAME_EXIST_VALUE(signed_storage));
}

// StructTypeProto::Structure::Field

IMPLEMENT_PROTO(StructTypeProto::Structure::Field)
SerializeSizeResult
StructTypeProto::Structure::Field::SerializeSize(utils::BinaryWriteStream &stream,
                                                 SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, name)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, type)
  SIZE_FIELD(size, options, stream, doc_string)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, constant)
  return size;
}
void StructTypeProto::Structure::Field::SerializeToStream(utils::BinaryWriteStream &stream,
                                                          SerializeOptions &options) const {
  WRITE_FIELD(options, stream, name)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, type)
  WRITE_FIELD(options, stream, doc_string)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, constant)
}
bool StructTypeProto::Structure::Field::ParseFromStream(utils::BinaryStream &stream,
                                                        ParseOptions &options) {
  READ_BEGIN(options, stream, StructTypeProto::Structure::Field) //
  READ_FIELD(options, stream, name)                              //
  READ_ONEOF_PROTO_FIELD(options, stream, type)                  //
  READ_FIELD(options, stream, doc_string)                        //
  READ_ONEOF_PROTO_FIELD(options, stream, constant)              //
  READ_END(options, stream, StructTypeProto::Structure::Field)   //
  return true;
}
void StructTypeProto::Structure::Field::PrintToStringStream(std::stringstream &ss,
                                                            utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(type),
                                 NAME_EXIST_VALUE(doc_string), NAME_EXIST_VALUE(constant));
}

// StructTypeProto::Structure

IMPLEMENT_PROTO(StructTypeProto::Structure)
SerializeSizeResult StructTypeProto::Structure::SerializeSize(utils::BinaryWriteStream &stream,
                                                              SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_REPEATED_FIELD(size, options, stream, field)
  return size;
}
void StructTypeProto::Structure::SerializeToStream(utils::BinaryWriteStream &stream,
                                                   SerializeOptions &options) const {
  WRITE_REPEATED_FIELD(options, stream, field)
}
bool StructTypeProto::Structure::ParseFromStream(utils::BinaryStream &stream,
                                                 ParseOptions &options) {
  READ_BEGIN(options, stream, StructTypeProto::Structure) //
  READ_REPEATED_FIELD(options, stream, field)             //
  READ_END(options, stream, StructTypeProto::Structure)   //
  return true;
}
void StructTypeProto::Structure::PrintToStringStream(std::stringstream &ss,
                                                     utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(field));
}

// StructTypeProto::BitPacking::Component

IMPLEMENT_PROTO(StructTypeProto::BitPacking::Component)
SerializeSizeResult
StructTypeProto::BitPacking::Component::SerializeSize(utils::BinaryWriteStream &stream,
                                                      SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, name)
  SIZE_FIELD(size, options, stream, bit_width)
  return size;
}
void StructTypeProto::BitPacking::Component::SerializeToStream(utils::BinaryWriteStream &stream,
                                                               SerializeOptions &options) const {
  WRITE_FIELD(options, stream, name)
  WRITE_FIELD(options, stream, bit_width)
}
bool StructTypeProto::BitPacking::Component::ParseFromStream(utils::BinaryStream &stream,
                                                             ParseOptions &options) {
  READ_BEGIN(options, stream, StructTypeProto::BitPacking::Component) //
  READ_FIELD(options, stream, name)                                   //
  READ_FIELD(options, stream, bit_width)                              //
  READ_END(options, stream, StructTypeProto::BitPacking::Component)   //
  return true;
}
void StructTypeProto::BitPacking::Component::PrintToStringStream(
    std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(bit_width));
}

// StructTypeProto::BitPacking

IMPLEMENT_PROTO(StructTypeProto::BitPacking)
SerializeSizeResult StructTypeProto::BitPacking::SerializeSize(utils::BinaryWriteStream &stream,
                                                               SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_REPEATED_FIELD(size, options, stream, component)
  SIZE_FIELD(size, options, stream, dimension)
  return size;
}
void StructTypeProto::BitPacking::SerializeToStream(utils::BinaryWriteStream &stream,
                                                    SerializeOptions &options) const {
  WRITE_REPEATED_FIELD(options, stream, component)
  WRITE_FIELD(options, stream, dimension)
}
bool StructTypeProto::BitPacking::ParseFromStream(utils::BinaryStream &stream,
                                                  ParseOptions &options) {
  READ_BEGIN(options, stream, StructTypeProto::BitPacking) //
  READ_REPEATED_FIELD(options, stream, component)          //
  READ_FIELD(options, stream, dimension)                   //
  READ_END(options, stream, StructTypeProto::BitPacking)   //
  return true;
}
void StructTypeProto::BitPacking::PrintToStringStream(std::stringstream &ss,
                                                      utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(component),
                                 NAME_EXIST_VALUE(dimension));
}

// StructTypeProto::Array

IMPLEMENT_PROTO(StructTypeProto::Array)
SerializeSizeResult StructTypeProto::Array::SerializeSize(utils::BinaryWriteStream &stream,
                                                          SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, element_type)
  SIZE_FIELD(size, options, stream, dimension)
  return size;
}
void StructTypeProto::Array::SerializeToStream(utils::BinaryWriteStream &stream,
                                               SerializeOptions &options) const {
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, element_type)
  WRITE_FIELD(options, stream, dimension)
}
bool StructTypeProto::Array::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, StructTypeProto::Array)      //
  READ_OPTIONAL_PROTO_FIELD(options, stream, element_type) //
  READ_FIELD(options, stream, dimension)                   //
  READ_END(options, stream, StructTypeProto::Array)        //
  return true;
}
void StructTypeProto::Array::PrintToStringStream(std::stringstream &ss,
                                                 utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(element_type),
                                 NAME_EXIST_VALUE(dimension));
}

// StructTypeProto

IMPLEMENT_PROTO(StructTypeProto)
SerializeSizeResult StructTypeProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                   SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, array)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, structure)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, bit_packing)
  SIZE_FIELD(size, options, stream, type_ref)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, decoder)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, encoder)
  SIZE_FIELD(size, options, stream, name)
  SIZE_FIELD(size, options, stream, doc_string)
  SIZE_REPEATED_FIELD(size, options, stream, metadata_props)
  SIZE_FIELD(size, options, stream, type_id)
  return size;
}
void StructTypeProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                        SerializeOptions &options) const {
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, array)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, structure)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, bit_packing)
  WRITE_FIELD(options, stream, type_ref)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, decoder)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, encoder)
  WRITE_FIELD(options, stream, name)
  WRITE_FIELD(options, stream, doc_string)
  WRITE_REPEATED_FIELD(options, stream, metadata_props)
  WRITE_FIELD(options, stream, type_id)
}
bool StructTypeProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  EXT_ENFORCE(!options.defer_weights, "defer_weights does not support StructTypeProto.");
  READ_BEGIN(options, stream, StructTypeProto)              //
  READ_ONEOF_PROTO_FIELD(options, stream, array)            //
  READ_ONEOF_PROTO_FIELD(options, stream, structure)        //
  READ_ONEOF_PROTO_FIELD(options, stream, bit_packing)      //
  READ_ONEOF_FIELD(options, stream, type_ref, FIELD_VARINT) //
  READ_OPTIONAL_PROTO_FIELD(options, stream, decoder)       //
  READ_OPTIONAL_PROTO_FIELD(options, stream, encoder)       //
  READ_FIELD(options, stream, name)                         //
  READ_FIELD(options, stream, doc_string)                   //
  READ_REPEATED_FIELD(options, stream, metadata_props)      //
  READ_FIELD(options, stream, type_id)                      //
  READ_END(options, stream, StructTypeProto)                //
  return true;
}
void StructTypeProto::PrintToStringStream(std::stringstream &ss,
                                          utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(array), NAME_EXIST_VALUE(structure),
                                 NAME_EXIST_VALUE(bit_packing), NAME_EXIST_VALUE(type_ref),
                                 NAME_EXIST_VALUE(decoder), NAME_EXIST_VALUE(encoder),
                                 NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(doc_string),
                                 NAME_EXIST_VALUE(metadata_props), NAME_EXIST_VALUE(type_id));
}

// EncodedValueProto

IMPLEMENT_PROTO(EncodedValueProto)
SerializeSizeResult EncodedValueProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                     SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, affine)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, struct_type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, logical_type)
  SIZE_FIELD(size, options, stream, raw_data)
  SIZE_REPEATED_FIELD(size, options, stream, external_data)
  SIZE_ENUM_FIELD(size, options, stream, data_location)
  SIZE_FIELD(size, options, stream, name)
  SIZE_FIELD(size, options, stream, doc_string)
  SIZE_FIELD(size, options, stream, parameter_ref)
  return size;
}
void EncodedValueProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                          SerializeOptions &options) const {
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, affine)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, struct_type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, logical_type)
  WRITE_FIELD(options, stream, raw_data)
  WRITE_REPEATED_FIELD(options, stream, external_data)
  WRITE_ENUM_FIELD(options, stream, data_location)
  WRITE_FIELD(options, stream, name)
  WRITE_FIELD(options, stream, doc_string)
  WRITE_FIELD(options, stream, parameter_ref)
}
bool EncodedValueProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  EXT_ENFORCE(!options.defer_weights, "defer_weights does not support EncodedValueProto.");
  READ_BEGIN(options, stream, EncodedValueProto)           //
  READ_ONEOF_PROTO_FIELD(options, stream, affine)          //
  READ_ONEOF_PROTO_FIELD(options, stream, struct_type)     //
  READ_OPTIONAL_PROTO_FIELD(options, stream, logical_type) //
  else if (static_cast<int>(field_number.field_number) == order_raw_data()) {
    read_field_limit_parallel_nc(stream, static_cast<int>(field_number.wire_type), raw_data_,
                                 "raw_data", options);
  } //
  READ_REPEATED_FIELD(options, stream, external_data)      //
  READ_OPTIONAL_ENUM_FIELD(options, stream, data_location) //
  READ_FIELD(options, stream, name)                        //
  READ_FIELD(options, stream, doc_string)                  //
  READ_FIELD(options, stream, parameter_ref)               //
  READ_END(options, stream, EncodedValueProto)             //
  return true;
}
void EncodedValueProto::PrintToStringStream(std::stringstream &ss,
                                            utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(affine),
                                 NAME_EXIST_VALUE(struct_type), NAME_EXIST_VALUE(logical_type),
                                 NAME_EXIST_VALUE(raw_data), NAME_EXIST_VALUE(external_data),
                                 NAME_EXIST_VALUE(data_location), NAME_EXIST_VALUE(name),
                                 NAME_EXIST_VALUE(doc_string), NAME_EXIST_VALUE(parameter_ref));
}

void PagedCacheBlockProto::CopyFrom(const PagedCacheBlockProto &proto) {
  if (this == &proto)
    return;
  PagedCacheBlockProto copy;
  copy.start_ = proto.start_;
  copy.length_ = proto.length_;
  if (proto.has_key())
    *copy.mutable_key() = proto.key();
  else if (proto.has_encoded_key())
    *copy.mutable_encoded_key() = proto.encoded_key();
  if (proto.has_value())
    *copy.mutable_value() = proto.value();
  else if (proto.has_encoded_value())
    *copy.mutable_encoded_value() = proto.encoded_value();
  *this = std::move(copy);
}
SerializeSizeResult PagedCacheBlockProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                        SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, start)
  SIZE_FIELD(size, options, stream, length)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, key)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, encoded_key)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, value)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, encoded_value)
  return size;
}
void PagedCacheBlockProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                             SerializeOptions &options) const {
  WRITE_FIELD(options, stream, start)
  WRITE_FIELD(options, stream, length)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, key)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, encoded_key)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, value)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, encoded_value)
}
bool PagedCacheBlockProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  EXT_ENFORCE(!options.defer_weights, "defer_weights does not support PagedCacheBlockProto.");
  READ_BEGIN(options, stream, PagedCacheBlockProto)
  READ_FIELD(options, stream, start)
  READ_FIELD(options, stream, length)
  READ_ONEOF_PROTO_FIELD(options, stream, key)
  READ_ONEOF_PROTO_FIELD(options, stream, encoded_key)
  READ_ONEOF_PROTO_FIELD(options, stream, value)
  READ_ONEOF_PROTO_FIELD(options, stream, encoded_value)
  READ_END(options, stream, PagedCacheBlockProto)
  return true;
}
void PagedCacheBlockProto::PrintToStringStream(std::stringstream &ss,
                                               utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(start), NAME_EXIST_VALUE(length),
                                 NAME_EXIST_VALUE(key), NAME_EXIST_VALUE(encoded_key),
                                 NAME_EXIST_VALUE(value), NAME_EXIST_VALUE(encoded_value));
}

void PagedCacheProto::CopyFrom(const PagedCacheProto &proto) {
  PagedCacheProto copy;
  CopyProtoFrom(copy, proto);
  *this = std::move(copy);
}
SerializeSizeResult PagedCacheProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                   SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_REPEATED_FIELD(size, options, stream, blocks)
  SIZE_FIELD(size, options, stream, name)
  SIZE_FIELD(size, options, stream, doc_string)
  return size;
}
void PagedCacheProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                        SerializeOptions &options) const {
  WRITE_REPEATED_FIELD(options, stream, blocks)
  WRITE_FIELD(options, stream, name)
  WRITE_FIELD(options, stream, doc_string)
}
bool PagedCacheProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, PagedCacheProto)
  READ_REPEATED_FIELD(options, stream, blocks)
  READ_FIELD(options, stream, name)
  READ_FIELD(options, stream, doc_string)
  READ_END(options, stream, PagedCacheProto)
  return true;
}
void PagedCacheProto::PrintToStringStream(std::stringstream &ss,
                                          utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(blocks), NAME_EXIST_VALUE(name),
                                 NAME_EXIST_VALUE(doc_string));
}

void ViewBlockProto::CopyFrom(const ViewBlockProto &proto) {
  if (this == &proto)
    return;
  ViewBlockProto copy;
  copy.column_names_ = proto.column_names_;
  copy.type_ = proto.type_;
  if (proto.has_initializer())
    copy.set_initializer(proto.initializer());
  else if (proto.has_tensor())
    *copy.mutable_tensor() = proto.tensor();
  else if (proto.has_encoded_value())
    *copy.mutable_encoded_value() = proto.encoded_value();
  copy.doc_string_ = proto.doc_string_;
  copy.validity_ = proto.validity_;
  copy.dictionary_ = proto.dictionary_;
  *this = std::move(copy);
}
SerializeSizeResult ViewBlockProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                  SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_REPEATED_FIELD(size, options, stream, column_names)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, type)
  SIZE_FIELD(size, options, stream, initializer)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, tensor)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, encoded_value)
  SIZE_FIELD(size, options, stream, doc_string)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, validity)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, dictionary)
  return size;
}
void ViewBlockProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                       SerializeOptions &options) const {
  WRITE_REPEATED_FIELD(options, stream, column_names)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, type)
  WRITE_FIELD(options, stream, initializer)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, tensor)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, encoded_value)
  WRITE_FIELD(options, stream, doc_string)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, validity)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, dictionary)
}
bool ViewBlockProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  EXT_ENFORCE(!options.defer_weights, "defer_weights does not support ViewBlockProto.");
  READ_BEGIN(options, stream, ViewBlockProto)
  READ_REPEATED_FIELD(options, stream, column_names)
  READ_OPTIONAL_PROTO_FIELD(options, stream, type)
  READ_ONEOF_FIELD(options, stream, initializer, FIELD_FIXED_SIZE)
  READ_ONEOF_PROTO_FIELD(options, stream, tensor)
  READ_ONEOF_PROTO_FIELD(options, stream, encoded_value)
  READ_FIELD(options, stream, doc_string)
  READ_OPTIONAL_PROTO_FIELD(options, stream, validity)
  READ_OPTIONAL_PROTO_FIELD(options, stream, dictionary)
  READ_END(options, stream, ViewBlockProto)
  return true;
}
void ViewBlockProto::PrintToStringStream(std::stringstream &ss,
                                         utils::PrintOptions &options) const {
  write_proto_into_vector_string(
      ss, options, NAME_EXIST_VALUE(column_names), NAME_EXIST_VALUE(type),
      NAME_EXIST_VALUE(initializer), NAME_EXIST_VALUE(tensor), NAME_EXIST_VALUE(encoded_value),
      NAME_EXIST_VALUE(doc_string), NAME_EXIST_VALUE(validity), NAME_EXIST_VALUE(dictionary));
}

void ViewProto::CopyFrom(const ViewProto &proto) {
  ViewProto copy;
  CopyProtoFrom(copy, proto);
  *this = std::move(copy);
}
SerializeSizeResult ViewProto::SerializeSize(utils::BinaryWriteStream &stream,
                                             SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, name)
  SIZE_FIELD(size, options, stream, num_rows)
  SIZE_REPEATED_FIELD(size, options, stream, blocks)
  SIZE_FIELD(size, options, stream, doc_string)
  SIZE_REPEATED_FIELD(size, options, stream, column_order)
  SIZE_REPEATED_FIELD(size, options, stream, metadata_props)
  SIZE_REPEATED_FIELD(size, options, stream, index_columns)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, column_index)
  return size;
}
void ViewProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                  SerializeOptions &options) const {
  WRITE_FIELD(options, stream, name)
  WRITE_FIELD(options, stream, num_rows)
  WRITE_REPEATED_FIELD(options, stream, blocks)
  WRITE_FIELD(options, stream, doc_string)
  WRITE_REPEATED_FIELD(options, stream, column_order)
  WRITE_REPEATED_FIELD(options, stream, metadata_props)
  WRITE_REPEATED_FIELD(options, stream, index_columns)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, column_index)
}
bool ViewProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, ViewProto)
  READ_FIELD(options, stream, name)
  READ_FIELD(options, stream, num_rows)
  READ_REPEATED_FIELD(options, stream, blocks)
  READ_FIELD(options, stream, doc_string)
  READ_REPEATED_FIELD(options, stream, column_order)
  READ_REPEATED_FIELD(options, stream, metadata_props)
  READ_REPEATED_FIELD(options, stream, index_columns)
  READ_OPTIONAL_PROTO_FIELD(options, stream, column_index)
  READ_END(options, stream, ViewProto)
  return true;
}
void ViewProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(num_rows),
                                 NAME_EXIST_VALUE(blocks), NAME_EXIST_VALUE(doc_string),
                                 NAME_EXIST_VALUE(column_order), NAME_EXIST_VALUE(metadata_props),
                                 NAME_EXIST_VALUE(index_columns), NAME_EXIST_VALUE(column_index));
}

void ViewTypeProto::CopyFrom(const ViewTypeProto &proto) {
  ViewTypeProto copy;
  CopyProtoFrom(copy, proto);
  *this = std::move(copy);
}
SerializeSizeResult ViewTypeProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                 SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, num_rows)
  SIZE_REPEATED_FIELD(size, options, stream, blocks)
  SIZE_REPEATED_FIELD(size, options, stream, column_order)
  return size;
}
void ViewTypeProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                      SerializeOptions &options) const {
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, num_rows)
  WRITE_REPEATED_FIELD(options, stream, blocks)
  WRITE_REPEATED_FIELD(options, stream, column_order)
}
bool ViewTypeProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, ViewTypeProto)
  READ_OPTIONAL_PROTO_FIELD(options, stream, num_rows)
  READ_REPEATED_FIELD(options, stream, blocks)
  READ_REPEATED_FIELD(options, stream, column_order)
  READ_END(options, stream, ViewTypeProto)
  return true;
}
void ViewTypeProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(num_rows), NAME_EXIST_VALUE(blocks),
                                 NAME_EXIST_VALUE(column_order));
}

void ChartTypeProto::CopyFrom(const ChartTypeProto &proto) {
  ChartTypeProto copy;
  CopyProtoFrom(copy, proto);
  *this = std::move(copy);
}
SerializeSizeResult ChartTypeProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                  SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, type)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, view)
  return size;
}
void ChartTypeProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                       SerializeOptions &options) const {
  WRITE_FIELD(options, stream, type)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, view)
}
bool ChartTypeProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, ChartTypeProto)
  READ_FIELD(options, stream, type)
  READ_OPTIONAL_PROTO_FIELD(options, stream, view)
  READ_END(options, stream, ChartTypeProto)
  return true;
}
void ChartTypeProto::PrintToStringStream(std::stringstream &ss,
                                         utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(type), NAME_EXIST_VALUE(view));
}

void ChartProto::CopyFrom(const ChartProto &proto) {
  ChartProto copy;
  CopyProtoFrom(copy, proto);
  *this = std::move(copy);
}
SerializeSizeResult ChartProto::SerializeSize(utils::BinaryWriteStream &stream,
                                              SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, name)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, view)
  SIZE_FIELD(size, options, stream, type)
  SIZE_REPEATED_FIELD(size, options, stream, metadata_props)
  SIZE_FIELD(size, options, stream, doc_string)
  return size;
}
void ChartProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                   SerializeOptions &options) const {
  WRITE_FIELD(options, stream, name)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, view)
  WRITE_FIELD(options, stream, type)
  WRITE_REPEATED_FIELD(options, stream, metadata_props)
  WRITE_FIELD(options, stream, doc_string)
}
bool ChartProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, ChartProto)
  READ_FIELD(options, stream, name)
  READ_OPTIONAL_PROTO_FIELD(options, stream, view)
  READ_FIELD(options, stream, type)
  READ_REPEATED_FIELD(options, stream, metadata_props)
  READ_FIELD(options, stream, doc_string)
  READ_END(options, stream, ChartProto)
  return true;
}
void ChartProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(view),
                                 NAME_EXIST_VALUE(type), NAME_EXIST_VALUE(metadata_props),
                                 NAME_EXIST_VALUE(doc_string));
}

void ExtendedInitializerProto::CopyFrom(const ExtendedInitializerProto &proto) {
  if (this == &proto)
    return;
  ExtendedInitializerProto copy;
  if (proto.has_encoded_value())
    *copy.mutable_encoded_value() = proto.encoded_value();
  else if (proto.has_paged_cache())
    *copy.mutable_paged_cache() = proto.paged_cache();
  else if (proto.has_view())
    *copy.mutable_view() = proto.view();
  else if (proto.has_chart())
    *copy.mutable_chart() = proto.chart();
  *this = std::move(copy);
}
SerializeSizeResult ExtendedInitializerProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                            SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, encoded_value)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, paged_cache)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, view)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, chart)
  return size;
}
void ExtendedInitializerProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                                 SerializeOptions &options) const {
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, encoded_value)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, paged_cache)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, view)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, chart)
}
bool ExtendedInitializerProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, ExtendedInitializerProto)
  READ_ONEOF_PROTO_FIELD(options, stream, encoded_value)
  READ_ONEOF_PROTO_FIELD(options, stream, paged_cache)
  READ_ONEOF_PROTO_FIELD(options, stream, view)
  READ_ONEOF_PROTO_FIELD(options, stream, chart)
  READ_END(options, stream, ExtendedInitializerProto)
  return true;
}
void ExtendedInitializerProto::PrintToStringStream(std::stringstream &ss,
                                                   utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(encoded_value),
                                 NAME_EXIST_VALUE(paged_cache), NAME_EXIST_VALUE(view),
                                 NAME_EXIST_VALUE(chart));
}

// ValueInfoProto

IMPLEMENT_PROTO(ValueInfoProto)
SerializeSizeResult ValueInfoProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                  SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, name)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, type)
  SIZE_FIELD(size, options, stream, doc_string)
  SIZE_REPEATED_FIELD(size, options, stream, metadata_props)
  return size;
}
void ValueInfoProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                       SerializeOptions &options) const {
  WRITE_FIELD(options, stream, name)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, type)
  WRITE_FIELD(options, stream, doc_string)
  WRITE_REPEATED_FIELD(options, stream, metadata_props)
}

bool ValueInfoProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, ValueInfoProto)          //
  READ_FIELD(options, stream, name)                    //
  READ_OPTIONAL_PROTO_FIELD(options, stream, type)     //
  READ_FIELD(options, stream, doc_string)              //
  READ_REPEATED_FIELD(options, stream, metadata_props) //
  READ_END(options, stream, ValueInfoProto)            //
  return true;
}
void ValueInfoProto::PrintToStringStream(std::stringstream &ss,
                                         utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(type),
                                 NAME_EXIST_VALUE(doc_string), NAME_EXIST_VALUE(metadata_props));
}

// AttributeProto

IMPLEMENT_PROTO(AttributeProto)
SerializeSizeResult AttributeProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                  SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, name)
  SIZE_FIELD(size, options, stream, ref_attr_name)
  SIZE_ENUM_FIELD(size, options, stream, type)
  SIZE_FIELD(size, options, stream, doc_string)
  SIZE_FIELD(size, options, stream, f)
  SIZE_FIELD(size, options, stream, i)
  SIZE_FIELD_NULL(size, options, stream, s)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, t)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, sparse_tensor)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, g)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, tp)
  SIZE_REPEATED_FIELD(size, options, stream, floats)
  SIZE_REPEATED_FIELD(size, options, stream, ints)
  SIZE_REPEATED_FIELD(size, options, stream, strings)
  SIZE_REPEATED_FIELD(size, options, stream, tensors)
  SIZE_REPEATED_FIELD(size, options, stream, sparse_tensors)
  SIZE_REPEATED_FIELD(size, options, stream, graphs)
  SIZE_REPEATED_FIELD(size, options, stream, type_protos)
  return size;
}
void AttributeProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                       SerializeOptions &options) const {
  WRITE_FIELD(options, stream, name)
  WRITE_FIELD(options, stream, ref_attr_name)
  WRITE_ENUM_FIELD(options, stream, type)
  WRITE_FIELD(options, stream, doc_string)
  WRITE_FIELD(options, stream, f)
  WRITE_FIELD(options, stream, i)
  WRITE_FIELD_NULL(options, stream, s)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, t)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, sparse_tensor)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, g)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, tp)
  WRITE_REPEATED_FIELD(options, stream, floats)
  WRITE_REPEATED_FIELD(options, stream, ints)
  WRITE_REPEATED_FIELD(options, stream, strings)
  WRITE_REPEATED_FIELD(options, stream, tensors)
  WRITE_REPEATED_FIELD(options, stream, sparse_tensors)
  WRITE_REPEATED_FIELD(options, stream, graphs)
  WRITE_REPEATED_FIELD(options, stream, type_protos)
}
bool AttributeProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, AttributeProto)               //
  READ_FIELD(options, stream, name)                         //
  READ_FIELD(options, stream, ref_attr_name)                //
  READ_ENUM_FIELD(options, stream, type)                    //
  READ_FIELD(options, stream, doc_string)                   //
  READ_FIELD(options, stream, f)                            //
  READ_FIELD(options, stream, i)                            //
  READ_FIELD(options, stream, s)                            //
  READ_OPTIONAL_PROTO_FIELD(options, stream, t)             //
  READ_OPTIONAL_PROTO_FIELD(options, stream, sparse_tensor) //
  READ_OPTIONAL_PROTO_FIELD(options, stream, g)             //
  READ_OPTIONAL_PROTO_FIELD(options, stream, tp)            //
  READ_REPEATED_FIELD(options, stream, floats)              //
  READ_REPEATED_FIELD(options, stream, ints)                //
  READ_REPEATED_FIELD(options, stream, strings)             //
  READ_REPEATED_FIELD(options, stream, tensors)             //
  READ_REPEATED_FIELD(options, stream, sparse_tensors)      //
  READ_REPEATED_FIELD(options, stream, graphs)              //
  READ_REPEATED_FIELD(options, stream, type_protos)         //
  READ_END(options, stream, AttributeProto)                 //
  return true;
}
void AttributeProto::PrintToStringStream(std::stringstream &ss,
                                         utils::PrintOptions &options) const {
  switch (type_) {
  case AttributeType::UNDEFINED:
    ss << "{ " << name_ << ": UNDEFINED }";
    return;
  case AttributeType::FLOAT:
    ss << "{ " << std::string(name_) << ": " << (has_f() ? MakeString(*f_) : "?") << " }";
    return;
  case AttributeType::INT:
    ss << "{ " << std::string(name_) << ": " << (has_i() ? MakeString(*i_) : "?") << " }";
    return;
  case AttributeType::STRING:
    ss << "{ " << name_ << ": " << s_ << " }";
    return;
  case AttributeType::FLOATS:
    ss << "{ " << name_ << ": " << write_as_string(options, floats_) << " }";
    return;
  case AttributeType::INTS:
    ss << "{ " << name_ << ": " << write_as_string(options, ints_) << " }";
    return;
  case AttributeType::STRINGS:
    ss << "{ " << name_ << ": " << write_as_string(options, strings_) << " }";
    return;
  default:
    write_proto_into_vector_string(
        ss, options, NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(ref_attr_name),
        NAME_EXIST_VALUE(doc_string), NAME_EXIST_VALUE(type), NAME_EXIST_VALUE(f),
        NAME_EXIST_VALUE(i), NAME_EXIST_VALUE(s), NAME_EXIST_VALUE(t),
        NAME_EXIST_VALUE(sparse_tensor), NAME_EXIST_VALUE(g), NAME_EXIST_VALUE(floats),
        NAME_EXIST_VALUE(ints), NAME_EXIST_VALUE(strings), NAME_EXIST_VALUE(tensors),
        NAME_EXIST_VALUE(sparse_tensors), NAME_EXIST_VALUE(graphs), NAME_EXIST_VALUE(tp),
        NAME_EXIST_VALUE(type_protos));
  }
}

// NodeProto

IMPLEMENT_PROTO(NodeProto)
SerializeSizeResult NodeProto::SerializeSize(utils::BinaryWriteStream &stream,
                                             SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_REPEATED_FIELD(size, options, stream, input)
  SIZE_REPEATED_FIELD(size, options, stream, output)
  SIZE_FIELD(size, options, stream, name)
  SIZE_FIELD(size, options, stream, op_type)
  SIZE_REPEATED_FIELD(size, options, stream, attribute)
  SIZE_FIELD_NULL(size, options, stream, domain)
  SIZE_FIELD(size, options, stream, overload)
  SIZE_FIELD(size, options, stream, doc_string)
  SIZE_REPEATED_FIELD(size, options, stream, metadata_props)
  SIZE_REPEATED_FIELD(size, options, stream, device_configurations)
  return size;
}
void NodeProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                  SerializeOptions &options) const {
  WRITE_REPEATED_FIELD(options, stream, input)
  WRITE_REPEATED_FIELD(options, stream, output)
  WRITE_FIELD(options, stream, name)
  WRITE_FIELD(options, stream, op_type)
  WRITE_REPEATED_FIELD(options, stream, attribute)
  WRITE_FIELD_NULL(options, stream, domain)
  WRITE_FIELD(options, stream, overload)
  WRITE_FIELD(options, stream, doc_string)
  WRITE_REPEATED_FIELD(options, stream, metadata_props)
  WRITE_REPEATED_FIELD(options, stream, device_configurations)
}
bool NodeProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, NodeProto)                      //
  READ_REPEATED_FIELD(options, stream, input)                 //
  READ_REPEATED_FIELD(options, stream, output)                //
  READ_FIELD(options, stream, name)                           //
  READ_FIELD(options, stream, op_type)                        //
  READ_REPEATED_FIELD(options, stream, attribute)             //
  READ_FIELD(options, stream, domain)                         //
  READ_FIELD(options, stream, overload)                       //
  READ_FIELD(options, stream, doc_string)                     //
  READ_REPEATED_FIELD(options, stream, metadata_props)        //
  READ_REPEATED_FIELD(options, stream, device_configurations) //
  READ_END(options, stream, NodeProto)                        //
  return true;
}
void NodeProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(
      ss, options, NAME_EXIST_VALUE(input), NAME_EXIST_VALUE(output), NAME_EXIST_VALUE(name),
      NAME_EXIST_VALUE(op_type), NAME_EXIST_VALUE(attribute), NAME_EXIST_VALUE(domain),
      NAME_EXIST_VALUE(overload), NAME_EXIST_VALUE(doc_string), NAME_EXIST_VALUE(metadata_props),
      NAME_EXIST_VALUE(device_configurations));
}

// PersistentBindingProto

IMPLEMENT_PROTO(PersistentBindingProto)
SerializeSizeResult PersistentBindingProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                          SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, input_name)
  SIZE_FIELD(size, options, stream, output_name)
  return size;
}
void PersistentBindingProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                               SerializeOptions &options) const {
  WRITE_FIELD(options, stream, input_name)
  WRITE_FIELD(options, stream, output_name)
}
bool PersistentBindingProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, PersistentBindingProto)
  READ_FIELD(options, stream, input_name)
  READ_FIELD(options, stream, output_name)
  else if (field_number.field_number == 3 || field_number.field_number == 4) {
    // Do not silently reinterpret an old partial binding as whole-input persistence.
    EXT_THROW_INVALID("Persistent bindings select whole graph inputs/outputs; field paths are "
                      "unsupported.");
  }
  READ_END(options, stream, PersistentBindingProto)
  return true;
}
void PersistentBindingProto::PrintToStringStream(std::stringstream &ss,
                                                 utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(input_name),
                                 NAME_EXIST_VALUE(output_name));
}

// GraphProto

IMPLEMENT_PROTO(GraphProto)
SerializeSizeResult GraphProto::SerializeSize(utils::BinaryWriteStream &stream,
                                              SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_REPEATED_FIELD(size, options, stream, node)
  SIZE_FIELD(size, options, stream, name)
  SIZE_REPEATED_FIELD(size, options, stream, initializer)
  SIZE_REPEATED_FIELD(size, options, stream, sparse_initializer)
  SIZE_FIELD(size, options, stream, doc_string)
  SIZE_REPEATED_FIELD(size, options, stream, input)
  SIZE_REPEATED_FIELD(size, options, stream, output)
  SIZE_REPEATED_FIELD(size, options, stream, value_info)
  SIZE_REPEATED_FIELD(size, options, stream, quantization_annotation)
  SIZE_REPEATED_FIELD(size, options, stream, metadata_props)
  SIZE_REPEATED_FIELD(size, options, stream, extended_initializer)
  SIZE_REPEATED_FIELD(size, options, stream, persistent_bindings)
  return size;
}
void GraphProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                   SerializeOptions &options) const {
  WRITE_REPEATED_FIELD(options, stream, node)
  WRITE_FIELD(options, stream, name)
  WRITE_REPEATED_FIELD(options, stream, initializer)
  WRITE_REPEATED_FIELD(options, stream, sparse_initializer)
  WRITE_FIELD(options, stream, doc_string)
  WRITE_REPEATED_FIELD(options, stream, input)
  WRITE_REPEATED_FIELD(options, stream, output)
  WRITE_REPEATED_FIELD(options, stream, value_info)
  WRITE_REPEATED_FIELD(options, stream, quantization_annotation)
  WRITE_REPEATED_FIELD(options, stream, metadata_props)
  WRITE_REPEATED_FIELD(options, stream, extended_initializer)
  WRITE_REPEATED_FIELD(options, stream, persistent_bindings)
}
bool GraphProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  // Expose this graph to raw_data_callback while its tensors are being parsed. The guard restores
  // the previous value on scope exit (including exceptions) so subgraphs (parsed recursively via
  // node attributes) correctly restore the enclosing graph pointer.
  CurrentGraphGuard current_graph_guard(options, this);
  READ_BEGIN(options, stream, GraphProto)                       //
  READ_REPEATED_FIELD(options, stream, node)                    //
  READ_FIELD(options, stream, name)                             //
  READ_REPEATED_FIELD(options, stream, initializer)             //
  READ_REPEATED_FIELD(options, stream, sparse_initializer)      //
  READ_FIELD(options, stream, doc_string)                       //
  READ_REPEATED_FIELD(options, stream, input)                   //
  READ_REPEATED_FIELD(options, stream, output)                  //
  READ_REPEATED_FIELD(options, stream, value_info)              //
  READ_REPEATED_FIELD(options, stream, quantization_annotation) //
  READ_REPEATED_FIELD(options, stream, metadata_props)          //
  READ_REPEATED_FIELD(options, stream, extended_initializer)    //
  READ_REPEATED_FIELD(options, stream, persistent_bindings)     //
  READ_END(options, stream, GraphProto)                         //  // NOLINT
  if (options.node_callback) {
    for (int i = 0; i < static_cast<int>(ref_node().size()); ++i) {
      options.node_callback(ref_node()[i], *this);
    }
  }
  if (options.graph_callback)
    options.graph_callback(*this);
  return true;
}
void GraphProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(
      ss, options, NAME_EXIST_VALUE(doc_string), NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(input),
      NAME_EXIST_VALUE(output), NAME_EXIST_VALUE(metadata_props), NAME_EXIST_VALUE(node),
      NAME_EXIST_VALUE(initializer), NAME_EXIST_VALUE(sparse_initializer),
      NAME_EXIST_VALUE(value_info), NAME_EXIST_VALUE(quantization_annotation),
      NAME_EXIST_VALUE(extended_initializer), NAME_EXIST_VALUE(persistent_bindings));
}

// FunctionProto

IMPLEMENT_PROTO(FunctionProto)
SerializeSizeResult FunctionProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                 SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, name)
  SIZE_REPEATED_FIELD(size, options, stream, input)
  SIZE_REPEATED_FIELD(size, options, stream, output)
  SIZE_REPEATED_FIELD(size, options, stream, attribute)
  SIZE_REPEATED_FIELD(size, options, stream, attribute_proto)
  SIZE_REPEATED_FIELD(size, options, stream, node)
  SIZE_FIELD(size, options, stream, doc_string)
  SIZE_REPEATED_FIELD(size, options, stream, opset_import)
  SIZE_FIELD_NULL(size, options, stream, domain)
  SIZE_FIELD(size, options, stream, overload)
  SIZE_REPEATED_FIELD(size, options, stream, value_info)
  SIZE_REPEATED_FIELD(size, options, stream, metadata_props)
  return size;
}
void FunctionProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                      SerializeOptions &options) const {
  WRITE_FIELD(options, stream, name)
  WRITE_REPEATED_FIELD(options, stream, input)
  WRITE_REPEATED_FIELD(options, stream, output)
  WRITE_REPEATED_FIELD(options, stream, attribute)
  WRITE_REPEATED_FIELD(options, stream, attribute_proto)
  WRITE_REPEATED_FIELD(options, stream, node)
  WRITE_FIELD(options, stream, doc_string)
  WRITE_REPEATED_FIELD(options, stream, opset_import)
  WRITE_FIELD_NULL(options, stream, domain)
  WRITE_FIELD(options, stream, overload)
  WRITE_REPEATED_FIELD(options, stream, value_info)
  WRITE_REPEATED_FIELD(options, stream, metadata_props)
}
bool FunctionProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, FunctionProto)            //
  READ_FIELD(options, stream, name)                     //
  READ_REPEATED_FIELD(options, stream, input)           //
  READ_REPEATED_FIELD(options, stream, output)          //
  READ_REPEATED_FIELD(options, stream, attribute)       //
  READ_REPEATED_FIELD(options, stream, attribute_proto) //
  READ_REPEATED_FIELD(options, stream, node)            //
  READ_FIELD(options, stream, doc_string)               //
  READ_REPEATED_FIELD(options, stream, opset_import)    //
  READ_FIELD(options, stream, domain)                   //
  READ_FIELD(options, stream, overload)                 //
  READ_REPEATED_FIELD(options, stream, value_info)      //
  READ_REPEATED_FIELD(options, stream, metadata_props)  //
  READ_END(options, stream, FunctionProto)              //  // NOLINT
  if (options.function_callback)
    options.function_callback(*this);
  return true;
}
void FunctionProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(domain),
                                 NAME_EXIST_VALUE(overload), NAME_EXIST_VALUE(doc_string),
                                 NAME_EXIST_VALUE(input), NAME_EXIST_VALUE(output),
                                 NAME_EXIST_VALUE(opset_import), NAME_EXIST_VALUE(attribute),
                                 NAME_EXIST_VALUE(attribute_proto), NAME_EXIST_VALUE(node),
                                 NAME_EXIST_VALUE(value_info), NAME_EXIST_VALUE(metadata_props));
}

IMPLEMENT_PROTO(LocalRewritingProto)
SerializeSizeResult LocalRewritingProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                       SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, pattern_name)
  SIZE_REPEATED_FIELD(size, options, stream, graph_path)
  SIZE_REPEATED_FIELD(size, options, stream, matched_nodes)
  SIZE_REPEATED_FIELD(size, options, stream, removed_initializers)
  SIZE_REPEATED_FIELD(size, options, stream, added_nodes)
  SIZE_REPEATED_FIELD(size, options, stream, added_nodes_positions)
  SIZE_REPEATED_FIELD(size, options, stream, added_initializers)
  SIZE_REPEATED_FIELD(size, options, stream, added_initializer_positions)
  SIZE_REPEATED_FIELD(size, options, stream, metadata_props)
  SIZE_REPEATED_FIELD(size, options, stream, initializer_calls)
  SIZE_REPEATED_FIELD(size, options, stream, computed_initializer_positions)
  SIZE_REPEATED_FIELD(size, options, stream, removed_extended_initializers)
  return size;
}
void LocalRewritingProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                            SerializeOptions &options) const {
  WRITE_FIELD(options, stream, pattern_name)
  WRITE_REPEATED_FIELD(options, stream, graph_path)
  WRITE_REPEATED_FIELD(options, stream, matched_nodes)
  WRITE_REPEATED_FIELD(options, stream, removed_initializers)
  WRITE_REPEATED_FIELD(options, stream, added_nodes)
  WRITE_REPEATED_FIELD(options, stream, added_nodes_positions)
  WRITE_REPEATED_FIELD(options, stream, added_initializers)
  WRITE_REPEATED_FIELD(options, stream, added_initializer_positions)
  WRITE_REPEATED_FIELD(options, stream, metadata_props)
  WRITE_REPEATED_FIELD(options, stream, initializer_calls)
  WRITE_REPEATED_FIELD(options, stream, computed_initializer_positions)
  WRITE_REPEATED_FIELD(options, stream, removed_extended_initializers)
}
bool LocalRewritingProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, LocalRewritingProto)
  READ_FIELD(options, stream, pattern_name)
  READ_REPEATED_FIELD(options, stream, graph_path)
  READ_REPEATED_FIELD(options, stream, matched_nodes)
  READ_REPEATED_FIELD(options, stream, removed_initializers)
  READ_REPEATED_FIELD(options, stream, added_nodes)
  READ_REPEATED_FIELD(options, stream, added_nodes_positions)
  READ_REPEATED_FIELD(options, stream, added_initializers)
  READ_REPEATED_FIELD(options, stream, added_initializer_positions)
  else if (field_number.field_number == 9) {
    EXT_THROW_INVALID("LocalRewritingProto: retired field 9 (value_renames) is unsupported; "
                      "regenerate the rewriting plan.");
  }
  READ_REPEATED_FIELD(options, stream, metadata_props)
  READ_REPEATED_FIELD(options, stream, initializer_calls)
  READ_REPEATED_FIELD(options, stream, computed_initializer_positions)
  READ_REPEATED_FIELD(options, stream, removed_extended_initializers)
  READ_END(options, stream, LocalRewritingProto)
  return true;
}
void LocalRewritingProto::PrintToStringStream(std::stringstream &ss,
                                              utils::PrintOptions &options) const {
  write_proto_into_vector_string(
      ss, options, NAME_EXIST_VALUE(pattern_name), NAME_EXIST_VALUE(graph_path),
      NAME_EXIST_VALUE(matched_nodes), NAME_EXIST_VALUE(removed_initializers),
      NAME_EXIST_VALUE(added_nodes), NAME_EXIST_VALUE(added_nodes_positions),
      NAME_EXIST_VALUE(added_initializers), NAME_EXIST_VALUE(added_initializer_positions),
      NAME_EXIST_VALUE(metadata_props), NAME_EXIST_VALUE(initializer_calls),
      NAME_EXIST_VALUE(computed_initializer_positions),
      NAME_EXIST_VALUE(removed_extended_initializers));
}

IMPLEMENT_PROTO(MoveNodeProto)
SerializeSizeResult MoveNodeProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                 SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, from_position)
  SIZE_FIELD(size, options, stream, to_position)
  SIZE_REPEATED_FIELD(size, options, stream, graph_path)
  SIZE_FIELD(size, options, stream, function_id)
  return size;
}
void MoveNodeProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                      SerializeOptions &options) const {
  WRITE_FIELD(options, stream, from_position)
  WRITE_FIELD(options, stream, to_position)
  WRITE_REPEATED_FIELD(options, stream, graph_path)
  WRITE_FIELD(options, stream, function_id)
}
bool MoveNodeProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, MoveNodeProto)
  READ_FIELD(options, stream, from_position)
  READ_FIELD(options, stream, to_position)
  READ_REPEATED_FIELD(options, stream, graph_path)
  READ_FIELD(options, stream, function_id)
  READ_END(options, stream, MoveNodeProto)
  return true;
}
void MoveNodeProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(from_position),
                                 NAME_EXIST_VALUE(to_position), NAME_EXIST_VALUE(graph_path),
                                 NAME_EXIST_VALUE(function_id));
}

IMPLEMENT_PROTO(RewritingProto)
SerializeSizeResult RewritingProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                  SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_REPEATED_FIELD(size, options, stream, rewrites)
  SIZE_REPEATED_FIELD(size, options, stream, required_opset_imports)
  SIZE_REPEATED_FIELD(size, options, stream, metadata_props)
  SIZE_REPEATED_FIELD(size, options, stream, added_functions)
  SIZE_REPEATED_FIELD(size, options, stream, replaced_function_ids)
  SIZE_FIELD(size, options, stream, hash_before)
  SIZE_FIELD(size, options, stream, hash_after)
  SIZE_REPEATED_FIELD(size, options, stream, moved_nodes)
  return size;
}
void RewritingProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                       SerializeOptions &options) const {
  WRITE_REPEATED_FIELD(options, stream, rewrites)
  WRITE_REPEATED_FIELD(options, stream, required_opset_imports)
  WRITE_REPEATED_FIELD(options, stream, metadata_props)
  WRITE_REPEATED_FIELD(options, stream, added_functions)
  WRITE_REPEATED_FIELD(options, stream, replaced_function_ids)
  WRITE_FIELD(options, stream, hash_before)
  WRITE_FIELD(options, stream, hash_after)
  WRITE_REPEATED_FIELD(options, stream, moved_nodes)
}
bool RewritingProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, RewritingProto)
  READ_REPEATED_FIELD(options, stream, rewrites)
  READ_REPEATED_FIELD(options, stream, required_opset_imports)
  READ_REPEATED_FIELD(options, stream, metadata_props)
  READ_REPEATED_FIELD(options, stream, added_functions)
  READ_REPEATED_FIELD(options, stream, replaced_function_ids)
  READ_FIELD(options, stream, hash_before)
  READ_FIELD(options, stream, hash_after)
  READ_REPEATED_FIELD(options, stream, moved_nodes)
  READ_END(options, stream, RewritingProto)
  return true;
}
void RewritingProto::PrintToStringStream(std::stringstream &ss,
                                         utils::PrintOptions &options) const {
  write_proto_into_vector_string(
      ss, options, NAME_EXIST_VALUE(rewrites), NAME_EXIST_VALUE(required_opset_imports),
      NAME_EXIST_VALUE(metadata_props), NAME_EXIST_VALUE(added_functions),
      NAME_EXIST_VALUE(replaced_function_ids), NAME_EXIST_VALUE(hash_before),
      NAME_EXIST_VALUE(hash_after), NAME_EXIST_VALUE(moved_nodes));
}

// ModelProto

void ModelProto::CopyFrom(const ModelProto &proto) {
  if (this == &proto)
    return;
  if (proto.HasDeferredWeights()) {
    ModelProto copied = utils::CopyWithSharedTensorStorage(proto);
    IteratorTensorProto iterator(&copied);
    while (iterator.next()) {
      auto &raw = iterator->ref_raw_data();
      raw = utils::ByteSpan(raw);
    }
    *this = std::move(copied);
  } else {
    CopyProtoFrom(*this, proto);
  }
}
SerializeSizeResult ModelProto::SerializeSize(utils::BinaryWriteStream &stream,
                                              SerializeOptions &options) const {
  EXT_ENFORCE(!HasDeferredWeights() || options.format == SerializeFormat::kOnnx,
              "Models retaining deferred sources support single-file ONNX export only.");
  if (options.raw_data_callback || options.node_callback) {
    // Apply the callbacks in place and restore afterwards instead of copying the whole model.
    // Serialization is logically const: the restorer reverts every touched tensor/node before
    // returning, so the model is observably unchanged.
    ModelProto &mutable_self = const_cast<ModelProto &>(*this);
    SerializeCallbackRestorer restorer = ApplySerializeRawDataCallback(mutable_self, options);
    SerializeOptions local_opts = options;
    local_opts.raw_data_callback = {};
    local_opts.node_callback = {};
    return SerializeSize(stream, local_opts);
  }
  if (options.format == SerializeFormat::kOrtFlatbuffers) {
    EXT_ENFORCE(!stream.ExternalWeights(),
                "ORT FlatBuffers serialization does not support external weights output.");
    SerializeOptions size_options = options;
    size_options.max_serialized_size_bytes = 0;
    std::string buffer;
    SerializeModelToOrtFlatbuffers(*this, buffer, size_options);
    return SerializeSizeResult(0, 0, static_cast<int64_t>(buffer.size()));
  }
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, ir_version)
  SIZE_REPEATED_FIELD(size, options, stream, opset_import)
  SIZE_FIELD(size, options, stream, producer_name)
  SIZE_FIELD(size, options, stream, producer_version)
  SIZE_FIELD(size, options, stream, domain)
  SIZE_FIELD(size, options, stream, model_version)
  SIZE_FIELD(size, options, stream, doc_string)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, graph)
  SIZE_REPEATED_FIELD(size, options, stream, metadata_props)
  SIZE_REPEATED_FIELD(size, options, stream, functions)
  SIZE_REPEATED_FIELD(size, options, stream, configuration)
  SIZE_REPEATED_FIELD(size, options, stream, struct_types)
  size += size_map_field(stream, order_rewritings(), rewritings_, options);
  return size;
}
void ModelProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                   SerializeOptions &options) const {
  EXT_ENFORCE(!HasDeferredWeights() || options.format == SerializeFormat::kOnnx,
              "Models retaining deferred sources support single-file ONNX export only.");
  if (options.format == SerializeFormat::kOrtFlatbuffers) {
    EXT_ENFORCE(!stream.ExternalWeights(),
                "ORT FlatBuffers serialization does not support external weights output.");
    std::string buffer;
    EXT_ENFORCE(SerializeModelToOrtFlatbuffers(*this, buffer, options),
                "SerializeToStream: output exceeded SerializeOptions.max_serialized_size_bytes.");
    stream.write_raw_bytes(reinterpret_cast<const uint8_t *>(buffer.data()),
                           static_cast<utils::offset_t>(buffer.size()));
    return;
  }
  if (stream.ExternalWeights() && options.use_external_data_location &&
      options._external_data_tensors == nullptr) {
    std::vector<const TensorProto *> tensors;
    SerializeOptions local_options = options;
    local_options._external_data_tensors = &tensors;
    SerializeToStream(stream, local_options);

    // Keep graph order in the protobuf, but validate and append payloads in the order
    // their preassigned offsets describe (onnx/onnx#8484). Every payload gets a sort key
    // holding the destination file, then the offset and the graph position as big-endian
    // integers, so tensors sharing a location and an offset keep their graph order. Keys
    // end with the graph position, so they are unique and an ordered std::set<std::string>,
    // already instantiated elsewhere, replaces a dedicated sort instantiation because the
    // library keeps a strict binary-size budget (see .github/workflows/ci_core.yml).
    constexpr size_t kKeyIntegerBytes = sizeof(uint64_t);
    const auto append_big_endian = [](std::string &key, uint64_t value) {
      for (size_t byte = kKeyIntegerBytes; byte > 0; --byte)
        key.push_back(static_cast<char>((value >> ((byte - 1) * 8)) & 0xFF));
    };
    std::set<std::string> keys;
    for (size_t index = 0; index < tensors.size(); ++index) {
      std::string location;
      int64_t offset = 0;
      for (const auto &entry : tensors[index]->ref_external_data()) {
        if (entry.ref_key() == "location")
          location = entry.ref_value();
        else if (entry.ref_key() == "offset")
          offset = entry.ref_value().toint64();
      }
      std::string key(std::filesystem::path(location).lexically_normal().string());
      // '\0' sorts before every other byte so a location is never confused with a longer one.
      key.push_back('\0');
      // Flipping the sign bit keeps the big-endian encoding ordered like the signed offset,
      // so a malformed negative offset sorts first and is rejected by WriteExternalData.
      append_big_endian(key, static_cast<uint64_t>(offset) ^ (uint64_t{1} << 63));
      append_big_endian(key, static_cast<uint64_t>(index));
      keys.insert(std::move(key));
    }
    for (const std::string &key : keys) {
      size_t index = 0;
      for (size_t byte = key.size() - kKeyIntegerBytes; byte < key.size(); ++byte)
        index = (index << 8) | static_cast<unsigned char>(key[byte]);
      tensors[index]->WriteExternalData(stream, options);
    }
    return;
  }
  WRITE_FIELD(options, stream, ir_version)
  WRITE_REPEATED_FIELD(options, stream, opset_import)
  WRITE_FIELD(options, stream, producer_name)
  WRITE_FIELD(options, stream, producer_version)
  WRITE_FIELD(options, stream, domain)
  WRITE_FIELD(options, stream, model_version)
  WRITE_FIELD(options, stream, doc_string)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, graph)
  WRITE_REPEATED_FIELD(options, stream, metadata_props)
  WRITE_REPEATED_FIELD(options, stream, functions)
  WRITE_REPEATED_FIELD(options, stream, configuration)
  WRITE_REPEATED_FIELD(options, stream, struct_types)
  write_map_field(stream, order_rewritings(), rewritings_, options);
}
bool ModelProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  const std::string source_identity = utils::detail::ValidateDeferredWeightParse(stream, options);
  if (options.format == SerializeFormat::kOrtFlatbuffers) {
    ParseModelFromOrtFlatbuffers(*this, stream, options);
    return true;
  }
  READ_BEGIN(options, stream, ModelProto)              //
  READ_FIELD(options, stream, ir_version)              //
  READ_REPEATED_FIELD(options, stream, opset_import)   //
  READ_FIELD(options, stream, producer_name)           //
  READ_FIELD(options, stream, producer_version)        //
  READ_FIELD(options, stream, domain)                  //
  READ_FIELD(options, stream, model_version)           //
  READ_FIELD(options, stream, doc_string)              //
  READ_OPTIONAL_PROTO_FIELD(options, stream, graph)    //
  READ_REPEATED_FIELD(options, stream, metadata_props) //
  READ_REPEATED_FIELD(options, stream, functions)      //
  READ_REPEATED_FIELD(options, stream, configuration)  //
  READ_REPEATED_FIELD(options, stream, struct_types)   //
  else if (field_number.field_number == static_cast<uint64_t>(order_rewritings())) {
    read_map_field(stream, static_cast<int>(field_number.wire_type), rewritings_, "rewritings",
                   options);
  }
  READ_END(options, stream, ModelProto) //  // NOLINT
  EXT_ENFORCE(!options.defer_weights ||
                  source_identity == utils::detail::ValidateDeferredWeightParse(stream, options),
              "Deferred model backing file changed while parsing.");
  return true;
}
void ModelProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(ir_version),
                                 NAME_EXIST_VALUE(opset_import), NAME_EXIST_VALUE(producer_name),
                                 NAME_EXIST_VALUE(producer_version), NAME_EXIST_VALUE(domain),
                                 NAME_EXIST_VALUE(model_version), NAME_EXIST_VALUE(doc_string),
                                 NAME_EXIST_VALUE(graph), NAME_EXIST_VALUE(metadata_props),
                                 NAME_EXIST_VALUE(functions), NAME_EXIST_VALUE(configuration),
                                 NAME_EXIST_VALUE(struct_types), NAME_EXIST_VALUE(rewritings));
}

bool ModelProto::SerializeToString(std::string &out,
                                   std::unordered_map<std::string, std::string> &external_files,
                                   size_t max_external_file_size,
                                   const std::string &external_file_prefix) const {
  SerializeOptions opts;
  return SerializeToString(out, external_files, max_external_file_size, external_file_prefix, opts);
}

bool ModelProto::SerializeToString(std::string &out,
                                   std::unordered_map<std::string, std::string> &external_files,
                                   size_t max_external_file_size,
                                   const std::string &external_file_prefix,
                                   const SerializeOptions &opts) const {
  EXT_ENFORCE(!HasDeferredWeights(),
              "Reload a single-file export eagerly before exporting external weight files.");
  EXT_ENFORCE(opts.format == SerializeFormat::kOnnx,
              "ModelProto::SerializeToString: external files output requires "
              "SerializeFormat::kOnnx.");
  ModelProto copy;
  copy.CopyFrom(*this);
  SerializeOptions local_opts = opts;
  // The restorer is kept alive until the end of the function so the callbacks' in-place edits
  // remain visible while ``copy`` is serialized. ``copy`` is a throw-away local, so the restore
  // it performs on destruction is harmless.
  SerializeCallbackRestorer restorer;
  if (local_opts.raw_data_callback || local_opts.node_callback) {
    restorer = ApplySerializeRawDataCallback(copy, local_opts);
    local_opts.raw_data_callback = {};
    local_opts.node_callback = {};
  }
  local_opts.num_threads = 1;
  local_opts.use_external_data_location = true;
  AssignExternalDataChunks(copy, static_cast<size_t>(local_opts.raw_data_threshold),
                           max_external_file_size, external_file_prefix, local_opts.alignment);
  MemoryExternalWriteStream stream;
  SerializeSizeResult total_size = copy.SerializeSize(stream, local_opts);
  if (!EnforceMaxSerializedSize(total_size, local_opts, "ModelProto::SerializeToString")) {
    out.clear();
    external_files.clear();
    return false;
  }
  stream.pre_allocate_main(static_cast<size_t>(total_size.proto_size));
  copy.SerializeToStream(stream, local_opts);
  stream.CopyOutputsTo(out, external_files);
  return true;
}

// PipelineProto

IMPLEMENT_PROTO(PipelineProto)
SerializeSizeResult PipelineProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                 SerializeOptions &options) const {
  ValidateDeferredExport();
  if (options.raw_data_callback || options.node_callback) {
    PipelineProto &mutable_self = const_cast<PipelineProto &>(*this);
    SerializeCallbackRestorer restorer = ApplySerializeRawDataCallback(mutable_self, options);
    SerializeOptions local_options = options;
    local_options.raw_data_callback = {};
    local_options.node_callback = {};
    return SerializeSize(stream, local_options);
  }
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, name)
  SIZE_FIELD(size, options, stream, producer_name)
  SIZE_FIELD(size, options, stream, producer_version)
  SIZE_FIELD(size, options, stream, domain)
  SIZE_FIELD(size, options, stream, pipeline_version)
  SIZE_FIELD(size, options, stream, doc_string)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, embedding)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, prefill)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, decode)
  SIZE_FIELD(size, options, stream, max_new_tokens)
  SIZE_FIELD(size, options, stream, temperature)
  SIZE_FIELD(size, options, stream, seed)
  SIZE_FIELD(size, options, stream, pad_token_id)
  SIZE_FIELD(size, options, stream, top_k)
  SIZE_FIELD(size, options, stream, top_p)
  SIZE_FIELD(size, options, stream, input_ids_name)
  SIZE_FIELD(size, options, stream, logits_name)
  SIZE_FIELD(size, options, stream, attention_mask_name)
  SIZE_FIELD(size, options, stream, position_ids_name)
  SIZE_REPEATED_FIELD(size, options, stream, metadata_props)
  SIZE_REPEATED_FIELD(size, options, stream, eos_token_ids)
  SIZE_OPTIONAL_PROTO_FIELD(size, options, stream, encoder)
  return size;
}
void PipelineProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                      SerializeOptions &options) const {
  ValidateDeferredExport();
  WRITE_FIELD(options, stream, name)
  WRITE_FIELD(options, stream, producer_name)
  WRITE_FIELD(options, stream, producer_version)
  WRITE_FIELD(options, stream, domain)
  WRITE_FIELD(options, stream, pipeline_version)
  WRITE_FIELD(options, stream, doc_string)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, embedding)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, prefill)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, decode)
  WRITE_FIELD(options, stream, max_new_tokens)
  WRITE_FIELD(options, stream, temperature)
  WRITE_FIELD(options, stream, seed)
  WRITE_FIELD(options, stream, pad_token_id)
  WRITE_FIELD(options, stream, top_k)
  WRITE_FIELD(options, stream, top_p)
  WRITE_FIELD(options, stream, input_ids_name)
  WRITE_FIELD(options, stream, logits_name)
  WRITE_FIELD(options, stream, attention_mask_name)
  WRITE_FIELD(options, stream, position_ids_name)
  WRITE_REPEATED_FIELD(options, stream, metadata_props)
  WRITE_REPEATED_FIELD(options, stream, eos_token_ids)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, encoder)
}
bool PipelineProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  EXT_ENFORCE(!options.defer_weights, "defer_weights does not support PipelineProto.");
  READ_BEGIN(options, stream, PipelineProto)            //
  READ_FIELD(options, stream, name)                     //
  READ_FIELD(options, stream, producer_name)            //
  READ_FIELD(options, stream, producer_version)         //
  READ_FIELD(options, stream, domain)                   //
  READ_FIELD(options, stream, pipeline_version)         //
  READ_FIELD(options, stream, doc_string)               //
  READ_OPTIONAL_PROTO_FIELD(options, stream, embedding) //
  READ_OPTIONAL_PROTO_FIELD(options, stream, prefill)   //
  READ_OPTIONAL_PROTO_FIELD(options, stream, decode)    //
  READ_FIELD(options, stream, max_new_tokens)           //
  READ_FIELD(options, stream, temperature)              //
  READ_FIELD(options, stream, seed)                     //
  READ_FIELD(options, stream, pad_token_id)             //
  READ_FIELD(options, stream, top_k)                    //
  READ_FIELD(options, stream, top_p)                    //
  READ_FIELD(options, stream, input_ids_name)           //
  READ_FIELD(options, stream, logits_name)              //
  READ_FIELD(options, stream, attention_mask_name)      //
  READ_FIELD(options, stream, position_ids_name)        //
  READ_REPEATED_FIELD(options, stream, metadata_props)  //
  READ_REPEATED_FIELD(options, stream, eos_token_ids)   //
  READ_OPTIONAL_PROTO_FIELD(options, stream, encoder)   //
  READ_END(options, stream, PipelineProto)              //
  return true;
}
void PipelineProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(
      ss, options, NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(producer_name),
      NAME_EXIST_VALUE(producer_version), NAME_EXIST_VALUE(domain),
      NAME_EXIST_VALUE(pipeline_version), NAME_EXIST_VALUE(doc_string), NAME_EXIST_VALUE(embedding),
      NAME_EXIST_VALUE(prefill), NAME_EXIST_VALUE(decode), NAME_EXIST_VALUE(max_new_tokens),
      NAME_EXIST_VALUE(temperature), NAME_EXIST_VALUE(seed), NAME_EXIST_VALUE(pad_token_id),
      NAME_EXIST_VALUE(top_k), NAME_EXIST_VALUE(top_p), NAME_EXIST_VALUE(input_ids_name),
      NAME_EXIST_VALUE(logits_name), NAME_EXIST_VALUE(attention_mask_name),
      NAME_EXIST_VALUE(position_ids_name), NAME_EXIST_VALUE(metadata_props),
      NAME_EXIST_VALUE(eos_token_ids), NAME_EXIST_VALUE(encoder));
}

// SequenceProto

IMPLEMENT_PROTO(SequenceProto)
SerializeSizeResult SequenceProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                 SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, name)
  SIZE_ENUM_FIELD(size, options, stream, elem_type)
  SIZE_REPEATED_FIELD(size, options, stream, tensor_values)
  SIZE_REPEATED_FIELD(size, options, stream, sparse_tensor_values)
  SIZE_REPEATED_FIELD(size, options, stream, sequence_values)
  SIZE_REPEATED_FIELD(size, options, stream, map_values)
  SIZE_REPEATED_FIELD(size, options, stream, optional_values)
  return size;
}
void SequenceProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                      SerializeOptions &options) const {
  WRITE_FIELD(options, stream, name)
  WRITE_ENUM_FIELD(options, stream, elem_type)
  WRITE_REPEATED_FIELD(options, stream, tensor_values)
  WRITE_REPEATED_FIELD(options, stream, sparse_tensor_values)
  WRITE_REPEATED_FIELD(options, stream, sequence_values)
  WRITE_REPEATED_FIELD(options, stream, map_values)
  WRITE_REPEATED_FIELD(options, stream, optional_values)
}
bool SequenceProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, SequenceProto)                 //
  READ_FIELD(options, stream, name)                          //
  READ_ENUM_FIELD(options, stream, elem_type)                //
  READ_REPEATED_FIELD(options, stream, tensor_values)        //
  READ_REPEATED_FIELD(options, stream, sparse_tensor_values) //
  READ_REPEATED_FIELD(options, stream, sequence_values)      //
  READ_REPEATED_FIELD(options, stream, map_values)           //
  READ_REPEATED_FIELD(options, stream, optional_values)      //
  READ_END(options, stream, SequenceProto)                   // NOLINT
  return true;
}
void SequenceProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(elem_type),
                                 NAME_EXIST_VALUE(tensor_values),
                                 NAME_EXIST_VALUE(sparse_tensor_values),
                                 NAME_EXIST_VALUE(sequence_values), NAME_EXIST_VALUE(map_values),
                                 NAME_EXIST_VALUE(optional_values));
}

// MapProto

IMPLEMENT_PROTO(MapProto)
SerializeSizeResult MapProto::SerializeSize(utils::BinaryWriteStream &stream,
                                            SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, name)
  SIZE_ENUM_FIELD(size, options, stream, key_type)
  SIZE_REPEATED_FIELD(size, options, stream, keys)
  SIZE_REPEATED_FIELD(size, options, stream, string_keys)
  SIZE_FIELD(size, options, stream, values)
  return size;
}
void MapProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                 SerializeOptions &options) const {
  WRITE_FIELD(options, stream, name)
  WRITE_ENUM_FIELD(options, stream, key_type)
  WRITE_REPEATED_FIELD(options, stream, keys)
  WRITE_REPEATED_FIELD(options, stream, string_keys)
  WRITE_FIELD(options, stream, values)
}
bool MapProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, MapProto)             //
  READ_FIELD(options, stream, name)                 //
  READ_ENUM_FIELD(options, stream, key_type)        //
  READ_REPEATED_FIELD(options, stream, keys)        //
  READ_REPEATED_FIELD(options, stream, string_keys) //
  READ_FIELD(options, stream, values)               //
  READ_END(options, stream, MapProto)               // NOLINT
  return true;
}
void MapProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(key_type),
                                 NAME_EXIST_VALUE(keys), NAME_EXIST_VALUE(string_keys),
                                 NAME_EXIST_VALUE(values));
}

// OptionalProto

IMPLEMENT_PROTO(OptionalProto)
SerializeSizeResult OptionalProto::SerializeSize(utils::BinaryWriteStream &stream,
                                                 SerializeOptions &options) const {
  SerializeSizeResult size;
  SIZE_FIELD(size, options, stream, name)
  SIZE_ENUM_FIELD(size, options, stream, elem_type)
  SIZE_FIELD(size, options, stream, tensor_value)
  SIZE_FIELD(size, options, stream, sparse_tensor_value)
  SIZE_FIELD(size, options, stream, sequence_value)
  SIZE_FIELD(size, options, stream, map_value)
  SIZE_FIELD(size, options, stream, optional_value)
  return size;
}
void OptionalProto::SerializeToStream(utils::BinaryWriteStream &stream,
                                      SerializeOptions &options) const {
  WRITE_FIELD(options, stream, name)           //
  WRITE_ENUM_FIELD(options, stream, elem_type) //
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, tensor_value)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, sparse_tensor_value)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, sequence_value)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, map_value)
  WRITE_OPTIONAL_PROTO_FIELD(options, stream, optional_value)
}
bool OptionalProto::ParseFromStream(utils::BinaryStream &stream, ParseOptions &options) {
  READ_BEGIN(options, stream, OptionalProto)                   //
  READ_FIELD(options, stream, name)                            //
  READ_ENUM_FIELD(options, stream, elem_type)                  //
  READ_ONEOF_PROTO_FIELD(options, stream, tensor_value)        //
  READ_ONEOF_PROTO_FIELD(options, stream, sparse_tensor_value) //
  READ_ONEOF_PROTO_FIELD(options, stream, sequence_value)      //
  READ_ONEOF_PROTO_FIELD(options, stream, map_value)           //
  READ_ONEOF_PROTO_FIELD(options, stream, optional_value)      //
  READ_END(options, stream, OptionalProto)                     // NOLINT
  return true;
}
void OptionalProto::PrintToStringStream(std::stringstream &ss, utils::PrintOptions &options) const {
  write_proto_into_vector_string(ss, options, NAME_EXIST_VALUE(name), NAME_EXIST_VALUE(elem_type),
                                 NAME_EXIST_VALUE(tensor_value),
                                 NAME_EXIST_VALUE(sparse_tensor_value),
                                 NAME_EXIST_VALUE(sequence_value), NAME_EXIST_VALUE(map_value),
                                 NAME_EXIST_VALUE(optional_value));
}

// Convenience builder methods for proto classes.
// These keep the proto-native overloads (replace-by-name for attributes,
// idempotent-by-key for metadata, ``(domain, version)`` for opsets).

namespace {

// Sets metadata property *key* to *value* on a metadata_props field, updating
// an existing entry with the same key in place, and returns a reference to it.
template <typename RepeatedT>
StringStringEntryProto &SetOrAddMetadataEntry(RepeatedT &metadata_props, const std::string &key,
                                              const std::string &value) {
  for (size_t i = 0; i < metadata_props.size(); ++i) {
    if (std::string(metadata_props[i].ref_key()) == key) {
      metadata_props[i].set_value(value);
      return metadata_props[i];
    }
  }
  StringStringEntryProto entry;
  entry.set_key(key);
  entry.set_value(value);
  metadata_props.push_back(entry);
  return metadata_props.back();
}

// Appends an OperatorSetIdProto ``(domain, version)`` to *opset_import* and
// returns a reference to the new entry.
template <typename RepeatedT>
OperatorSetIdProto &AddOpsetEntry(RepeatedT &opset_import, const std::string &domain,
                                  int64_t version) {
  OperatorSetIdProto opset;
  opset.set_domain(domain);
  opset.set_version(version);
  opset_import.push_back(opset);
  return opset_import.back();
}

} // namespace

AttributeProto &NodeProto::set_attribute(const AttributeProto &attr) {
  const std::string name = attr.ref_name();
  for (size_t i = 0; i < attribute_.size(); ++i) {
    if (std::string(attribute_[i].ref_name()) == name) {
      attribute_[i] = attr;
      return attribute_[i];
    }
  }
  attribute_.push_back(attr);
  return attribute_.back();
}

StringStringEntryProto &NodeProto::add_metadata(const std::string &key, const std::string &value) {
  return SetOrAddMetadataEntry(metadata_props_, key, value);
}

std::string NodeProto::Signature(const std::vector<std::string> &resolved_inputs) const {
  std::ostringstream signature;
  signature << op_type().value() << '\x1f'
            << NormaliseDomain(domain().empty() ? std::string() : domain().value()) << '\x1f';
  for (const std::string &input : resolved_inputs) {
    signature << input << '\x1e';
  }
  signature << '\x1f';
  signature << overload().sv() << '\x1f';
  std::vector<int64_t> attributes;
  attributes.reserve(static_cast<std::size_t>(attribute().size()));
  for (const auto &attr : attribute()) {
    attributes.push_back(AttributeContentHash(attr));
  }
  std::sort(attributes.begin(), attributes.end());
  for (const int64_t hash : attributes)
    signature.write(reinterpret_cast<const char *>(&hash), sizeof(hash));
  return signature.str();
}

NodeProto &GraphProto::add_node(const std::string &op_type, const std::vector<std::string> &inputs,
                                const std::vector<std::string> &outputs, const std::string &domain,
                                const std::string &name) {
  node_.push_back(MakeNode(op_type.c_str(), inputs, outputs,
                           domain.empty() ? nullptr : domain.c_str(),
                           name.empty() ? nullptr : name.c_str()));
  return node_.back();
}

StringStringEntryProto &GraphProto::add_metadata(const std::string &key, const std::string &value) {
  return SetOrAddMetadataEntry(metadata_props_, key, value);
}

NodeProto &FunctionProto::add_node(const std::string &op_type,
                                   const std::vector<std::string> &inputs,
                                   const std::vector<std::string> &outputs,
                                   const std::string &domain, const std::string &name) {
  node_.push_back(MakeNode(op_type.c_str(), inputs, outputs,
                           domain.empty() ? nullptr : domain.c_str(),
                           name.empty() ? nullptr : name.c_str()));
  return node_.back();
}

OperatorSetIdProto &FunctionProto::add_opset(const std::string &domain, int64_t version) {
  return AddOpsetEntry(opset_import_, domain, version);
}

StringStringEntryProto &FunctionProto::add_metadata(const std::string &key,
                                                    const std::string &value) {
  return SetOrAddMetadataEntry(metadata_props_, key, value);
}

FunctionProto &ModelProto::add_function(const FunctionProto &function) {
  functions_.push_back(function);
  return functions_.back();
}

OperatorSetIdProto &ModelProto::add_opset(const std::string &domain, int64_t version) {
  return AddOpsetEntry(opset_import_, domain, version);
}

StringStringEntryProto &ModelProto::add_metadata(const std::string &key, const std::string &value) {
  return SetOrAddMetadataEntry(metadata_props_, key, value);
}

namespace {

// Shares the field catalogue between comparison and explicit payload copying.
#define VISIT_FIELD(name)                                                                          \
  if (!visitor(#name, left.has_##name(), right.has_##name(), left.name##_, right.name##_))         \
    return false;

class ProtoComparison {
public:
  explicit ProtoComparison(std::string *difference) : difference_(difference) {
    if (difference_)
      difference_->clear();
  }

  template <typename T>
  bool operator()(const char *name, bool left_present, bool right_present, const T &left,
                  const T &right) {
    if (left_present != right_present)
      return FailPresence(name);
    if (!left_present)
      return true;
    const bool equal = [&] {
      if constexpr (requires {
                      left.has_value();
                      *left;
                    })
        return Compare(*left, *right);
      else
        return Compare(left, right);
    }();
    if (!equal)
      Prefix(name);
    return equal;
  }

  template <typename T>
    requires(!std::is_base_of_v<Message, T>)
  bool Compare(const T &left, const T &right) {
    if constexpr (std::is_floating_point_v<T>) {
      if (std::memcmp(&left, &right, sizeof(T)) == 0)
        return true;
    } else if (left == right) {
      return true;
    }
    return Fail(": values differ");
  }

  template <typename T> bool CompareRepeated(const T &left, const T &right) {
    const size_t size = left.size();
    if (size != right.size())
      return FailSize(size, right.size());
    for (size_t i = 0; i < size; ++i) {
      if (!Compare(left[i], right[i])) {
        PrefixIndex(i);
        return false;
      }
    }
    return true;
  }

  template <typename T>
  bool Compare(const utils::RepeatedField<T> &left, const utils::RepeatedField<T> &right) {
    return CompareRepeated(left, right);
  }

  template <typename T>
  bool Compare(const utils::RepeatedProtoField<T> &left,
               const utils::RepeatedProtoField<T> &right) {
    return CompareRepeated(left, right);
  }

  bool Compare(const utils::RepeatedStringField &left, const utils::RepeatedStringField &right) {
    return CompareRepeated(left, right);
  }

  template <typename T>
  bool Compare(const std::map<std::string, T> &left, const std::map<std::string, T> &right) {
    if (left.size() != right.size())
      return Fail(": size differs");
    for (const auto &[key, value] : left) {
      const auto found = right.find(key);
      if (found == right.end())
        return FailMissingKey(key);
      if (!Compare(value, found->second)) {
        PrefixKey(key);
        return false;
      }
    }
    return true;
  }

  template <typename T>
    requires(std::is_base_of_v<Message, T>)
  bool Compare(const T &left, const T &right) {
    return left.Equals(right, difference_);
  }

private:
  ONNX_LIGHT_NOINLINE bool Fail(const char *reason);
  ONNX_LIGHT_NOINLINE bool FailPresence(const char *name);
  ONNX_LIGHT_NOINLINE bool FailSize(size_t left, size_t right);
  ONNX_LIGHT_NOINLINE bool FailMissingKey(const std::string &key);
  ONNX_LIGHT_NOINLINE void Prefix(std::string_view field);
  ONNX_LIGHT_NOINLINE void PrefixIndex(size_t index);
  ONNX_LIGHT_NOINLINE void PrefixKey(const std::string &key);

  std::string *difference_;
};

bool ProtoComparison::Fail(const char *reason) {
  if (difference_)
    *difference_ = reason;
  return false;
}

bool ProtoComparison::FailPresence(const char *name) {
  if (difference_)
    *difference_ = std::string(name) + ": presence differs";
  return false;
}

bool ProtoComparison::FailSize(size_t left, size_t right) {
  if (difference_)
    *difference_ = ": size differs (" + std::to_string(left) + " != " + std::to_string(right) + ")";
  return false;
}

bool ProtoComparison::FailMissingKey(const std::string &key) {
  if (difference_)
    *difference_ = ": missing key '" + key + "'";
  return false;
}

void ProtoComparison::Prefix(std::string_view field) {
  if (!difference_)
    return;
  auto &difference = *difference_;
  if (!difference.starts_with("[") && !difference.starts_with(":"))
    difference.insert(0, 1, '.');
  difference.insert(0, field);
}

void ProtoComparison::PrefixIndex(size_t index) {
  if (difference_)
    Prefix("[" + std::to_string(index) + "]");
}

void ProtoComparison::PrefixKey(const std::string &key) {
  if (difference_)
    Prefix("[" + key + "]");
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const TypeProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(tensor_type)
  VISIT_FIELD(sequence_type)
  VISIT_FIELD(map_type)
  VISIT_FIELD(opaque_type)
  VISIT_FIELD(denotation)
  VISIT_FIELD(sparse_tensor_type)
  VISIT_FIELD(optional_type)
  VISIT_FIELD(struct_type)
  VISIT_FIELD(view_type)
  VISIT_FIELD(chart_type)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const TypeProto::Tensor &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(elem_type)
  VISIT_FIELD(shape)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const TypeProto::SparseTensor &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(elem_type)
  VISIT_FIELD(shape)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const TypeProto::Sequence &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(elem_type)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const TypeProto::Optional &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(elem_type)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const TypeProto::Map &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(key_type)
  VISIT_FIELD(value_type)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const TypeProto::Opaque &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(domain)
  VISIT_FIELD(name)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const TensorShapeProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(dim)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const TensorShapeProto::Dimension &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(dim_value)
  VISIT_FIELD(dim_param)
  VISIT_FIELD(denotation)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const StructTypeProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(array)
  VISIT_FIELD(structure)
  VISIT_FIELD(bit_packing)
  VISIT_FIELD(type_ref)
  VISIT_FIELD(decoder)
  VISIT_FIELD(encoder)
  VISIT_FIELD(name)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(metadata_props)
  VISIT_FIELD(type_id)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const StructTypeProto::Array &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(element_type)
  VISIT_FIELD(dimension)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const StructTypeProto::Structure &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(field)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const StructTypeProto::Structure::Field &left, Right &right,
                      Visitor &&visitor) {
  VISIT_FIELD(name)
  VISIT_FIELD(type)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(constant)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const StructTypeProto::BitPacking &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(component)
  VISIT_FIELD(dimension)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const StructTypeProto::BitPacking::Component &left, Right &right,
                      Visitor &&visitor) {
  VISIT_FIELD(name)
  VISIT_FIELD(bit_width)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const StringStringEntryProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(key)
  VISIT_FIELD(value)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const TensorProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(dims)
  VISIT_FIELD(data_type)
  VISIT_FIELD(segment)
  VISIT_FIELD(data_location)
  VISIT_FIELD(name)
  VISIT_FIELD(raw_data)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(external_data)
  VISIT_FIELD(metadata_props)
  VISIT_FIELD(double_data)
  VISIT_FIELD(float_data)
  VISIT_FIELD(int32_data)
  VISIT_FIELD(int64_data)
  VISIT_FIELD(uint64_data)
  VISIT_FIELD(string_data)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const TensorProto::Segment &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(begin)
  VISIT_FIELD(end)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const SparseTensorProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(values)
  VISIT_FIELD(indices)
  VISIT_FIELD(dims)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const LocalRewritingProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(pattern_name)
  VISIT_FIELD(graph_path)
  VISIT_FIELD(matched_nodes)
  VISIT_FIELD(removed_initializers)
  VISIT_FIELD(removed_extended_initializers)
  VISIT_FIELD(added_nodes)
  VISIT_FIELD(added_nodes_positions)
  VISIT_FIELD(added_initializers)
  VISIT_FIELD(added_initializer_positions)
  VISIT_FIELD(metadata_props)
  VISIT_FIELD(initializer_calls)
  VISIT_FIELD(computed_initializer_positions)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const MoveNodeProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(from_position)
  VISIT_FIELD(to_position)
  VISIT_FIELD(graph_path)
  VISIT_FIELD(function_id)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const RewritingProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(rewrites)
  VISIT_FIELD(required_opset_imports)
  VISIT_FIELD(metadata_props)
  VISIT_FIELD(added_functions)
  VISIT_FIELD(replaced_function_ids)
  VISIT_FIELD(hash_before)
  VISIT_FIELD(hash_after)
  VISIT_FIELD(moved_nodes)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const FunctionProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(name)
  VISIT_FIELD(input)
  VISIT_FIELD(output)
  VISIT_FIELD(attribute)
  VISIT_FIELD(attribute_proto)
  VISIT_FIELD(node)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(opset_import)
  VISIT_FIELD(domain)
  VISIT_FIELD(overload)
  VISIT_FIELD(value_info)
  VISIT_FIELD(metadata_props)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const OperatorSetIdProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(domain)
  VISIT_FIELD(version)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const ValueInfoProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(name)
  VISIT_FIELD(type)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(metadata_props)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const NodeProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(input)
  VISIT_FIELD(output)
  VISIT_FIELD(name)
  VISIT_FIELD(op_type)
  VISIT_FIELD(attribute)
  VISIT_FIELD(domain)
  VISIT_FIELD(overload)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(metadata_props)
  VISIT_FIELD(device_configurations)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const AttributeProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(name)
  VISIT_FIELD(ref_attr_name)
  VISIT_FIELD(type)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(f)
  VISIT_FIELD(i)
  VISIT_FIELD(s)
  VISIT_FIELD(t)
  VISIT_FIELD(sparse_tensor)
  VISIT_FIELD(g)
  VISIT_FIELD(tp)
  VISIT_FIELD(floats)
  VISIT_FIELD(ints)
  VISIT_FIELD(strings)
  VISIT_FIELD(tensors)
  VISIT_FIELD(sparse_tensors)
  VISIT_FIELD(graphs)
  VISIT_FIELD(type_protos)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const GraphProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(node)
  VISIT_FIELD(name)
  VISIT_FIELD(initializer)
  VISIT_FIELD(sparse_initializer)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(input)
  VISIT_FIELD(output)
  VISIT_FIELD(value_info)
  VISIT_FIELD(quantization_annotation)
  VISIT_FIELD(metadata_props)
  VISIT_FIELD(extended_initializer)
  VISIT_FIELD(persistent_bindings)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const TensorAnnotation &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(tensor_name)
  VISIT_FIELD(quant_parameter_tensor_names)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const PersistentBindingProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(input_name)
  VISIT_FIELD(output_name)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const PagedCacheBlockProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(start)
  VISIT_FIELD(length)
  VISIT_FIELD(key)
  VISIT_FIELD(encoded_key)
  VISIT_FIELD(value)
  VISIT_FIELD(encoded_value)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const PagedCacheProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(blocks)
  VISIT_FIELD(name)
  VISIT_FIELD(doc_string)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const ViewBlockProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(column_names)
  VISIT_FIELD(type)
  VISIT_FIELD(initializer)
  VISIT_FIELD(tensor)
  VISIT_FIELD(encoded_value)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(validity)
  VISIT_FIELD(dictionary)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const ViewProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(name)
  VISIT_FIELD(num_rows)
  VISIT_FIELD(blocks)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(column_order)
  VISIT_FIELD(metadata_props)
  VISIT_FIELD(index_columns)
  VISIT_FIELD(column_index)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const ViewTypeProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(num_rows)
  VISIT_FIELD(blocks)
  VISIT_FIELD(column_order)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const ChartTypeProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(type)
  VISIT_FIELD(view)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const ChartProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(name)
  VISIT_FIELD(view)
  VISIT_FIELD(type)
  VISIT_FIELD(metadata_props)
  VISIT_FIELD(doc_string)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const ExtendedInitializerProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(encoded_value)
  VISIT_FIELD(paged_cache)
  VISIT_FIELD(view)
  VISIT_FIELD(chart)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const EncodedValueProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(affine)
  VISIT_FIELD(struct_type)
  VISIT_FIELD(logical_type)
  VISIT_FIELD(raw_data)
  VISIT_FIELD(external_data)
  VISIT_FIELD(data_location)
  VISIT_FIELD(name)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(parameter_ref)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const AffineLayoutProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(storage_type)
  VISIT_FIELD(scale)
  VISIT_FIELD(zero_point)
  VISIT_FIELD(axis)
  VISIT_FIELD(block_size)
  VISIT_FIELD(signed_storage)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const NodeDeviceConfigurationProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(configuration_id)
  VISIT_FIELD(sharding_spec)
  VISIT_FIELD(pipeline_stage)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const ShardingSpecProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(tensor_name)
  VISIT_FIELD(device)
  VISIT_FIELD(index_to_device_group_map)
  VISIT_FIELD(sharded_dim)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const IntIntListEntryProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(key)
  VISIT_FIELD(value)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const ShardedDimProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(axis)
  VISIT_FIELD(simple_sharding)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const SimpleShardedDimProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(dim_value)
  VISIT_FIELD(dim_param)
  VISIT_FIELD(num_shards)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const DeviceConfigurationProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(name)
  VISIT_FIELD(num_devices)
  VISIT_FIELD(device)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const ModelProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(ir_version)
  VISIT_FIELD(opset_import)
  VISIT_FIELD(producer_name)
  VISIT_FIELD(producer_version)
  VISIT_FIELD(domain)
  VISIT_FIELD(model_version)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(graph)
  VISIT_FIELD(metadata_props)
  VISIT_FIELD(functions)
  VISIT_FIELD(configuration)
  VISIT_FIELD(struct_types)
  VISIT_FIELD(rewritings)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const PipelineProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(name)
  VISIT_FIELD(producer_name)
  VISIT_FIELD(producer_version)
  VISIT_FIELD(domain)
  VISIT_FIELD(pipeline_version)
  VISIT_FIELD(doc_string)
  VISIT_FIELD(embedding)
  VISIT_FIELD(prefill)
  VISIT_FIELD(decode)
  VISIT_FIELD(max_new_tokens)
  VISIT_FIELD(temperature)
  VISIT_FIELD(seed)
  VISIT_FIELD(pad_token_id)
  VISIT_FIELD(top_k)
  VISIT_FIELD(top_p)
  VISIT_FIELD(input_ids_name)
  VISIT_FIELD(logits_name)
  VISIT_FIELD(attention_mask_name)
  VISIT_FIELD(position_ids_name)
  VISIT_FIELD(metadata_props)
  VISIT_FIELD(eos_token_ids)
  VISIT_FIELD(encoder)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const SequenceProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(name)
  VISIT_FIELD(elem_type)
  VISIT_FIELD(tensor_values)
  VISIT_FIELD(sparse_tensor_values)
  VISIT_FIELD(sequence_values)
  VISIT_FIELD(map_values)
  VISIT_FIELD(optional_values)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const MapProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(name)
  VISIT_FIELD(key_type)
  VISIT_FIELD(keys)
  VISIT_FIELD(string_keys)
  VISIT_FIELD(values)
  return true;
}

template <typename Right, typename Visitor>
bool VisitProtoFields(const OptionalProto &left, Right &right, Visitor &&visitor) {
  VISIT_FIELD(name)
  VISIT_FIELD(elem_type)
  VISIT_FIELD(tensor_value)
  VISIT_FIELD(sparse_tensor_value)
  VISIT_FIELD(sequence_value)
  VISIT_FIELD(map_value)
  VISIT_FIELD(optional_value)
  return true;
}

#undef VISIT_FIELD

class ExternalDataStorageVisitor {
public:
  template <typename T> bool operator()(const char *, bool, bool present, const T &, T &value) {
    if (present)
      Visit(value);
    return true;
  }

  template <typename T> void Visit(T &value) {
    if constexpr (std::is_same_v<T, utils::ByteSpan>) {
      // A null managed pointer can still have a lifetime-retaining control block.
      if (value.is_borrowed() && (!value.is_memory_borrowed() || value.owner().use_count() == 0)) {
        utils::ByteSpan snapshot;
        const auto &raw = std::as_const(value);
        snapshot.assign(raw.data(), raw.size());
        snapshots_.push_back({&value, std::move(snapshot), value.owner()});
      }
    } else if constexpr (requires { T::proto_id; }) {
      VisitProtoFields(value, value, *this);
    } else if constexpr (requires {
                           value.has_value();
                           *value;
                         }) {
      if (value.has_value())
        Visit(*value);
    } else if constexpr (requires { typename T::mapped_type; }) {
      for (auto &entry : value)
        Visit(entry.second);
    } else if constexpr (requires { value.begin(); }) {
      using Element = std::remove_cvref_t<decltype(*value.begin())>;
      if constexpr (std::is_base_of_v<Message, Element>)
        for (auto &element : value)
          Visit(element);
    }
  }

  void Apply() {
    for (auto &snapshot : snapshots_)
      *snapshot.destination = std::move(snapshot.bytes);
  }

private:
  struct Snapshot {
    utils::ByteSpan *destination;
    utils::ByteSpan bytes;
    std::shared_ptr<void> owner;
  };
  // Retain every original owner until all aliases have been snapshotted and replaced.
  std::vector<Snapshot> snapshots_;
};

template <auto Matches> class TensorPredicateVisitor {
public:
  template <typename T>
  bool operator()(const char *, bool present, bool, const T &value, const T &) {
    return !present || !Contains(value);
  }

  template <typename T> bool Contains(const T &value) {
    if constexpr (std::is_same_v<T, TensorProto>) {
      return Matches(value);
    } else if constexpr (requires { T::proto_id; }) {
      return !VisitProtoFields(value, value, *this);
    } else if constexpr (requires {
                           value.has_value();
                           *value;
                         }) {
      return value.has_value() && Contains(*value);
    } else if constexpr (requires { typename T::mapped_type; }) {
      for (const auto &entry : value)
        if (Contains(entry.second))
          return true;
    } else if constexpr (requires { value.begin(); }) {
      using Element = std::remove_cvref_t<decltype(*value.begin())>;
      if constexpr (std::is_base_of_v<Message, Element>)
        for (const auto &element : value)
          if (Contains(element))
            return true;
    }
    return false;
  }
};

class LayoutTensorVisitor {
public:
  explicit LayoutTensorVisitor(std::vector<utils::detail::LayoutTensor> &tensors, GraphProto *graph)
      : tensors_(tensors), graph_(graph) {}

  template <typename T> bool operator()(const char *, bool, bool present, const T &, T &value) {
    if (present)
      Visit(value);
    return true;
  }

  template <typename T> void Visit(T &value) {
    if constexpr (std::is_same_v<T, TensorProto>) {
      tensors_.push_back({&value, graph_, embedded_only_});
    } else if constexpr (std::is_same_v<T, StructTypeProto>) {
      const bool parent = embedded_only_;
      embedded_only_ = true;
      VisitProtoFields(value, value, *this);
      embedded_only_ = parent;
    } else if constexpr (std::is_same_v<T, GraphProto> || std::is_same_v<T, FunctionProto>) {
      GraphProto *parent = graph_;
      if constexpr (std::is_same_v<T, GraphProto>)
        graph_ = &value;
      else
        graph_ = nullptr;
      VisitProtoFields(value, value, *this);
      graph_ = parent;
    } else if constexpr (requires { T::proto_id; }) {
      VisitProtoFields(value, value, *this);
    } else if constexpr (requires {
                           value.has_value();
                           *value;
                         }) {
      if (value.has_value())
        Visit(*value);
    } else if constexpr (requires { typename T::mapped_type; }) {
      for (auto &entry : value)
        Visit(entry.second);
    } else if constexpr (requires { value.begin(); }) {
      using Element = std::remove_cvref_t<decltype(*value.begin())>;
      if constexpr (std::is_base_of_v<Message, Element>)
        for (auto &element : value)
          Visit(element);
    }
  }

private:
  std::vector<utils::detail::LayoutTensor> &tensors_;
  GraphProto *graph_;
  bool embedded_only_ = false;
};

class ParseScopeCallbackVisitor {
public:
  explicit ParseScopeCallbackVisitor(const ParseOptions &options) : options_(options) {}

  template <typename T> bool operator()(const char *, bool, bool present, const T &, T &value) {
    if (present)
      Visit(value);
    return true;
  }

  template <typename T> void Visit(T &value) {
    if constexpr (requires { T::proto_id; }) {
      VisitProtoFields(value, value, *this);
      if constexpr (std::is_same_v<T, GraphProto>) {
        if (options_.node_callback)
          for (int i = 0; i < static_cast<int>(value.ref_node().size()); ++i)
            options_.node_callback(value.ref_node()[i], value);
        if (options_.graph_callback)
          options_.graph_callback(value);
      } else if constexpr (std::is_same_v<T, FunctionProto>) {
        if (options_.function_callback)
          options_.function_callback(value);
      }
    } else if constexpr (requires {
                           value.has_value();
                           *value;
                         }) {
      if (value.has_value())
        Visit(*value);
    } else if constexpr (requires { typename T::mapped_type; }) {
      for (auto &entry : value)
        Visit(entry.second);
    } else if constexpr (requires { value.begin(); }) {
      using Element = std::remove_cvref_t<decltype(*value.begin())>;
      if constexpr (std::is_base_of_v<Message, Element>)
        for (auto &element : value)
          Visit(element);
    }
  }

private:
  const ParseOptions &options_;
};

class ProtoContentHasher {
public:
  ProtoContentHasher() { blake3_hasher_init(&hasher_); }

  template <typename T>
  bool operator()(const char *, bool present, bool, const T &value, const T &) {
    Add(present);
    if (present)
      Add(value);
    return true;
  }

  template <typename T> void Add(const T &value) {
    if constexpr (std::is_arithmetic_v<T> || std::is_enum_v<T>) {
      blake3_hasher_update(&hasher_, &value, sizeof(value));
    } else if constexpr (requires {
                           value.has_value();
                           *value;
                         }) {
      Add(value.has_value());
      if (value.has_value())
        Add(*value);
    } else if constexpr (requires { T::proto_id; }) {
      Add(static_cast<uint16_t>(T::proto_id));
      VisitProtoFields(value, value, *this);
    } else if constexpr (requires {
                           value.data();
                           value.size();
                         }) {
      Add(static_cast<uint64_t>(value.size()));
      using Element = std::remove_cv_t<std::remove_pointer_t<decltype(value.data())>>;
      if constexpr (std::is_arithmetic_v<Element> || std::is_enum_v<Element>)
        blake3_hasher_update(&hasher_, value.data(), value.size() * sizeof(Element));
      else
        for (const auto &element : value)
          Add(element);
    } else {
      Add(static_cast<uint64_t>(value.size()));
      for (const auto &element : value) {
        if constexpr (requires { typename T::mapped_type; }) {
          Add(element.first);
          Add(element.second);
        } else {
          Add(element);
        }
      }
    }
  }

  int64_t Finalize() const {
    uint8_t digest[8];
    blake3_hasher_finalize(&hasher_, digest, sizeof(digest));
    uint64_t value = 0;
    for (size_t index = 0; index < sizeof(digest); ++index)
      value |= static_cast<uint64_t>(digest[index]) << (8 * index);
    return static_cast<int64_t>(value);
  }

private:
  // Serial hashing avoids worker-stack allocations under the export memory budget.
  blake3_hasher hasher_;
};

int64_t AttributeContentHash(const AttributeProto &attribute) {
  ProtoContentHasher hasher;
  hasher.Add(attribute);
  return hasher.Finalize();
}

class RewritingHasher {
public:
  RewritingHasher() { blake3_hasher_init(&hasher_); }

  void Add(uint64_t value) {
    uint8_t bytes[8];
    for (std::size_t index = 0; index < sizeof(bytes); ++index)
      bytes[index] = static_cast<uint8_t>(value >> (8 * index));
    blake3_hasher_update(&hasher_, bytes, sizeof(bytes));
  }

  void Add(const std::string &value) {
    Add(static_cast<uint64_t>(value.size()));
    blake3_hasher_update(&hasher_, value.data(), value.size());
  }

  uint64_t Finalize() const {
    uint8_t bytes[8];
    blake3_hasher_finalize(&hasher_, bytes, sizeof(bytes));
    uint64_t value = 0;
    for (std::size_t index = 0; index < sizeof(bytes); ++index)
      value |= static_cast<uint64_t>(bytes[index]) << (8 * index);
    return value;
  }

private:
  blake3_hasher hasher_;
};

std::string NormaliseRewritingDomain(const std::string &domain) {
  auto normalized = NormaliseDomain(domain);
  if (normalized == kDefaultOnnxDomain)
    normalized.clear();
  return normalized;
}

void HashRewritingNodes(RewritingHasher &combined,
                        const utils::RepeatedProtoField<NodeProto> &nodes, std::size_t depth);

void HashRewritingGraphs(RewritingHasher &combined,
                         const utils::RepeatedProtoField<AttributeProto> &attributes,
                         std::size_t depth) {
  for (std::size_t index = 0; index < attributes.size(); ++index) {
    const auto &attribute = attributes[index];
    if (attribute.has_g()) {
      combined.Add(uint64_t{1});
      combined.Add(static_cast<uint64_t>(index));
      HashRewritingNodes(combined, attribute.g().node(), depth + 1);
    }
    for (std::size_t graph = 0; graph < attribute.graphs().size(); ++graph) {
      combined.Add(uint64_t{2});
      combined.Add(static_cast<uint64_t>(index));
      combined.Add(static_cast<uint64_t>(graph));
      HashRewritingNodes(combined, attribute.graphs(graph).node(), depth + 1);
    }
  }
  combined.Add(uint64_t{0});
}

void HashRewritingNodes(RewritingHasher &combined,
                        const utils::RepeatedProtoField<NodeProto> &nodes, std::size_t depth) {
  EXT_ENFORCE(depth < 64, "RewritingHash: graph nesting exceeds 64.");
  combined.Add(static_cast<uint64_t>(nodes.size()));
  for (std::size_t position = 0; position < nodes.size(); ++position) {
    const auto &node = nodes[position];
    RewritingHasher hash;
    hash.Add(static_cast<uint64_t>(position));
    hash.Add(NormaliseRewritingDomain(node.domain().value()));
    hash.Add(node.op_type().value());
    hash.Add(static_cast<uint64_t>(node.input().size()));
    hash.Add(static_cast<uint64_t>(node.output().size()));
    hash.Add(static_cast<uint64_t>(node.attribute().size()));
    combined.Add(hash.Finalize());
    HashRewritingGraphs(combined, node.attribute(), depth);
  }
}

} // namespace

uint64_t ModelProto::RewritingHash() const {
  RewritingHasher hash;
  HashRewritingNodes(hash, graph().node(), 0);
  std::vector<const FunctionProto *> ordered;
  ordered.reserve(functions().size());
  for (const auto &function : functions())
    ordered.push_back(&function);
  std::sort(ordered.begin(), ordered.end(), [](const auto *left, const auto *right) {
    const auto domain = [](const FunctionProto *function) {
      return NormaliseRewritingDomain(function->domain().value());
    };
    return std::make_tuple(domain(left), left->name().value(), left->overload().value()) <
           std::make_tuple(domain(right), right->name().value(), right->overload().value());
  });
  hash.Add(static_cast<uint64_t>(ordered.size()));
  for (const auto *function : ordered) {
    HashRewritingNodes(hash, function->node(), 0);
    HashRewritingGraphs(hash, function->attribute_proto(), 0);
  }
  return hash.Finalize();
}

void utils::detail::ApplyParseScopeCallbacks(ModelProto &model, const ParseOptions &options) {
  ParseScopeCallbackVisitor(options).Visit(model);
}

ModelProto utils::detail::MakeExternalDataExportCopy(ModelProto &model) {
  ExternalDataStorageVisitor visitor;
  visitor.Visit(model);
  visitor.Apply();
  return utils::CopyWithSharedTensorStorage(model);
}

bool HasUnavailableTensorData(const TensorProto &tensor) {
  if (tensor.HasDeferredWeight() && !tensor.has_raw_data())
    return true;
  return tensor.has_data_location() && tensor.data_location() == TensorProto::EXTERNAL &&
         tensor.raw_data().empty() && tensor.float_data().empty() && tensor.int32_data().empty() &&
         tensor.int64_data().empty() && tensor.double_data().empty() &&
         tensor.uint64_data().empty() && tensor.string_data().empty();
}

using UnavailableTensorVisitor = TensorPredicateVisitor<[](const TensorProto &tensor) {
  return tensor.HasDeferredWeight() || HasUnavailableTensorData(tensor);
}>;

bool HasDeferredOrUnloadedTensorData(const NodeProto &node) {
  return UnavailableTensorVisitor().Contains(node);
}

bool HasDeferredOrUnloadedTensorData(const GraphProto &graph) {
  return UnavailableTensorVisitor().Contains(graph);
}

bool HasDeferredOrUnloadedTensorData(const FunctionProto &function) {
  return UnavailableTensorVisitor().Contains(function);
}

void utils::detail::CollectLayoutTensors(void *source, uint16_t proto_id,
                                         std::vector<LayoutTensor> &tensors, GraphProto *graph) {
  ValidateDeferredSubmessageExport(source, proto_id);
  LayoutTensorVisitor visitor(tensors, graph);
  switch (static_cast<onnx_light::proto_serialization_detail::ProtoId>(proto_id)) {
  case onnx_light::proto_serialization_detail::ProtoId::TypeProto:
    visitor.Visit(*static_cast<TypeProto *>(source));
    break;
  case onnx_light::proto_serialization_detail::ProtoId::StructTypeProto:
    visitor.Visit(*static_cast<StructTypeProto *>(source));
    break;
  case onnx_light::proto_serialization_detail::ProtoId::ValueInfoProto:
    visitor.Visit(*static_cast<ValueInfoProto *>(source));
    break;
  case onnx_light::proto_serialization_detail::ProtoId::ExtendedInitializerProto:
    visitor.Visit(*static_cast<ExtendedInitializerProto *>(source));
    break;
  case onnx_light::proto_serialization_detail::ProtoId::ViewProto:
    visitor.Visit(*static_cast<ViewProto *>(source));
    break;
  case onnx_light::proto_serialization_detail::ProtoId::ChartProto:
    visitor.Visit(*static_cast<ChartProto *>(source));
    break;
  default:
    EXT_THROW("Unsupported proto type for layout tensor traversal: ", proto_id, ".");
  }
}

void utils::detail::ValidateDeferredSubmessageExport(const void *source, uint16_t proto_id) {
  using DeferredSourceVisitor =
      TensorPredicateVisitor<[](const TensorProto &tensor) { return tensor.HasDeferredWeight(); }>;
  bool contains_sources;
#define CHECK_DEFERRED_CASE(cls, id)                                                               \
  case onnx_light::proto_serialization_detail::ProtoId::id:                                        \
    contains_sources = DeferredSourceVisitor().Contains(*static_cast<const cls *>(source));        \
    break;
  switch (static_cast<onnx_light::proto_serialization_detail::ProtoId>(proto_id)) {
    CHECK_DEFERRED_CASE(TypeProto, TypeProto)
    CHECK_DEFERRED_CASE(TypeProto::Tensor, Tensor)
    CHECK_DEFERRED_CASE(TypeProto::SparseTensor, SparseTensor)
    CHECK_DEFERRED_CASE(TypeProto::Sequence, Sequence)
    CHECK_DEFERRED_CASE(TypeProto::Optional, Optional)
    CHECK_DEFERRED_CASE(TypeProto::Map, Map)
    CHECK_DEFERRED_CASE(TypeProto::Opaque, Opaque)
    CHECK_DEFERRED_CASE(TensorShapeProto, TensorShapeProto)
    CHECK_DEFERRED_CASE(TensorShapeProto::Dimension, Dimension)
    CHECK_DEFERRED_CASE(StructTypeProto, StructTypeProto)
    CHECK_DEFERRED_CASE(StructTypeProto::Array, Array)
    CHECK_DEFERRED_CASE(StructTypeProto::Structure, Structure)
    CHECK_DEFERRED_CASE(StructTypeProto::Structure::Field, Field)
    CHECK_DEFERRED_CASE(StructTypeProto::BitPacking, BitPacking)
    CHECK_DEFERRED_CASE(StructTypeProto::BitPacking::Component, Component)
    CHECK_DEFERRED_CASE(StringStringEntryProto, StringStringEntryProto)
    CHECK_DEFERRED_CASE(TensorProto, TensorProto)
    CHECK_DEFERRED_CASE(TensorProto::Segment, Segment)
    CHECK_DEFERRED_CASE(SparseTensorProto, SparseTensorProto)
    CHECK_DEFERRED_CASE(LocalRewritingProto, LocalRewritingProto)
    CHECK_DEFERRED_CASE(RewritingProto, RewritingProto)
    CHECK_DEFERRED_CASE(MoveNodeProto, MoveNodeProto)
    CHECK_DEFERRED_CASE(FunctionProto, FunctionProto)
    CHECK_DEFERRED_CASE(OperatorSetIdProto, OperatorSetIdProto)
    CHECK_DEFERRED_CASE(ValueInfoProto, ValueInfoProto)
    CHECK_DEFERRED_CASE(NodeProto, NodeProto)
    CHECK_DEFERRED_CASE(AttributeProto, AttributeProto)
    CHECK_DEFERRED_CASE(GraphProto, GraphProto)
    CHECK_DEFERRED_CASE(TensorAnnotation, TensorAnnotation)
    CHECK_DEFERRED_CASE(PersistentBindingProto, PersistentBindingProto)
    CHECK_DEFERRED_CASE(PagedCacheBlockProto, PagedCacheBlockProto)
    CHECK_DEFERRED_CASE(PagedCacheProto, PagedCacheProto)
    CHECK_DEFERRED_CASE(ViewBlockProto, ViewBlockProto)
    CHECK_DEFERRED_CASE(ViewProto, ViewProto)
    CHECK_DEFERRED_CASE(ChartProto, ChartProto)
    CHECK_DEFERRED_CASE(ViewTypeProto, ViewTypeProto)
    CHECK_DEFERRED_CASE(ChartTypeProto, ChartTypeProto)
    CHECK_DEFERRED_CASE(ExtendedInitializerProto, ExtendedInitializerProto)
    CHECK_DEFERRED_CASE(EncodedValueProto, EncodedValueProto)
    CHECK_DEFERRED_CASE(AffineLayoutProto, AffineLayoutProto)
    CHECK_DEFERRED_CASE(NodeDeviceConfigurationProto, NodeDeviceConfigurationProto)
    CHECK_DEFERRED_CASE(ShardingSpecProto, ShardingSpecProto)
    CHECK_DEFERRED_CASE(IntIntListEntryProto, IntIntListEntryProto)
    CHECK_DEFERRED_CASE(ShardedDimProto, ShardedDimProto)
    CHECK_DEFERRED_CASE(SimpleShardedDimProto, SimpleShardedDimProto)
    CHECK_DEFERRED_CASE(DeviceConfigurationProto, DeviceConfigurationProto)
    CHECK_DEFERRED_CASE(ModelProto, ModelProto)
    CHECK_DEFERRED_CASE(PipelineProto, PipelineProto)
    CHECK_DEFERRED_CASE(SequenceProto, SequenceProto)
    CHECK_DEFERRED_CASE(MapProto, MapProto)
    CHECK_DEFERRED_CASE(OptionalProto, OptionalProto)
  default:
    EXT_THROW("Unsupported proto type for deferred export validation: ", proto_id, ".");
  }
#undef CHECK_DEFERRED_CASE
  EXT_ENFORCE(!contains_sources,
              "Standalone submessage export with deferred sources is unsupported; export the "
              "owning model.");
}

#define DEFINE_PROTO_EQUALS(cls)                                                                   \
  bool cls::Equals(const cls &right, std::string *difference) const {                              \
    return VisitProtoFields(*this, right, ProtoComparison(difference));                            \
  }

DEFINE_PROTO_EQUALS(TypeProto)
DEFINE_PROTO_EQUALS(TypeProto::Tensor)
DEFINE_PROTO_EQUALS(TypeProto::SparseTensor)
DEFINE_PROTO_EQUALS(TypeProto::Sequence)
DEFINE_PROTO_EQUALS(TypeProto::Optional)
DEFINE_PROTO_EQUALS(TypeProto::Map)
DEFINE_PROTO_EQUALS(TypeProto::Opaque)
DEFINE_PROTO_EQUALS(TensorShapeProto)
DEFINE_PROTO_EQUALS(TensorShapeProto::Dimension)
DEFINE_PROTO_EQUALS(StructTypeProto)
DEFINE_PROTO_EQUALS(StructTypeProto::Array)
DEFINE_PROTO_EQUALS(StructTypeProto::Structure)
DEFINE_PROTO_EQUALS(StructTypeProto::Structure::Field)
DEFINE_PROTO_EQUALS(StructTypeProto::BitPacking)
DEFINE_PROTO_EQUALS(StructTypeProto::BitPacking::Component)
DEFINE_PROTO_EQUALS(StringStringEntryProto)
DEFINE_PROTO_EQUALS(TensorProto)
DEFINE_PROTO_EQUALS(TensorProto::Segment)
DEFINE_PROTO_EQUALS(SparseTensorProto)
DEFINE_PROTO_EQUALS(LocalRewritingProto)
DEFINE_PROTO_EQUALS(RewritingProto)
DEFINE_PROTO_EQUALS(MoveNodeProto)
DEFINE_PROTO_EQUALS(FunctionProto)
DEFINE_PROTO_EQUALS(OperatorSetIdProto)
DEFINE_PROTO_EQUALS(ValueInfoProto)
DEFINE_PROTO_EQUALS(NodeProto)
DEFINE_PROTO_EQUALS(AttributeProto)
DEFINE_PROTO_EQUALS(GraphProto)
DEFINE_PROTO_EQUALS(TensorAnnotation)
DEFINE_PROTO_EQUALS(PersistentBindingProto)
DEFINE_PROTO_EQUALS(PagedCacheBlockProto)
DEFINE_PROTO_EQUALS(PagedCacheProto)
DEFINE_PROTO_EQUALS(ViewBlockProto)
DEFINE_PROTO_EQUALS(ViewProto)
DEFINE_PROTO_EQUALS(ChartProto)
DEFINE_PROTO_EQUALS(ViewTypeProto)
DEFINE_PROTO_EQUALS(ChartTypeProto)
DEFINE_PROTO_EQUALS(ExtendedInitializerProto)
DEFINE_PROTO_EQUALS(EncodedValueProto)
DEFINE_PROTO_EQUALS(AffineLayoutProto)
DEFINE_PROTO_EQUALS(NodeDeviceConfigurationProto)
DEFINE_PROTO_EQUALS(ShardingSpecProto)
DEFINE_PROTO_EQUALS(IntIntListEntryProto)
DEFINE_PROTO_EQUALS(ShardedDimProto)
DEFINE_PROTO_EQUALS(SimpleShardedDimProto)
DEFINE_PROTO_EQUALS(DeviceConfigurationProto)
DEFINE_PROTO_EQUALS(ModelProto)
DEFINE_PROTO_EQUALS(PipelineProto)
DEFINE_PROTO_EQUALS(SequenceProto)
DEFINE_PROTO_EQUALS(MapProto)
DEFINE_PROTO_EQUALS(OptionalProto)

#undef DEFINE_PROTO_EQUALS

namespace {

template <typename T> struct SharedCopyField {
  using Message = void;
};
template <typename M>
  requires requires { M::proto_id; }
struct SharedCopyField<utils::OptionalField<M>> {
  using Message = M;
};
template <typename M> struct SharedCopyField<utils::RepeatedProtoField<M>> {
  using Message = M;
};

// Copies one field per call so every message type shares the code for each field type.
// Nested messages are filled in place through the type-erased dispatcher instead of
// constructing and move-assigning a temporary of each message type.
class SharedTensorStorageCopy {
public:
  template <typename T> bool operator()(const char *, bool, bool, const T &from, T &to) const {
    Copy(from, to);
    return true;
  }

private:
  template <typename T> ONNX_LIGHT_NOINLINE static void Copy(const T &from, T &to) {
    using Message = typename SharedCopyField<T>::Message;
    if constexpr (std::is_void_v<Message>) {
      to = utils::CopyWithSharedTensorStorage(from);
    } else if constexpr (std::is_same_v<T, utils::OptionalField<Message>>) {
      to.reset();
      if (from.has_value()) {
        to.set_empty_value();
        utils::detail::CopyProtoWithSharedTensorStorage(&*to, &*from, Message::proto_id);
      }
    } else {
      to.clear();
      to.reserve(from.size());
      for (const auto &value : from)
        utils::detail::CopyProtoWithSharedTensorStorage(&to.add(), &value, Message::proto_id);
    }
  }
};

} // namespace

void utils::detail::CopyProtoWithSharedTensorStorage(void *destination, const void *source,
                                                     uint16_t proto_id) {
  const SharedTensorStorageCopy copy;
#define COPY_ONEOF(name) to.oneof_case_##name##_ = from.oneof_case_##name##_;
#define COPY_PROTO_CASE(cls, id, ...)                                                              \
  case onnx_light::proto_serialization_detail::ProtoId::id: {                                      \
    const auto &from = *static_cast<const cls *>(source);                                          \
    auto &to = *static_cast<cls *>(destination);                                                   \
    VisitProtoFields(from, to, copy);                                                              \
    __VA_ARGS__                                                                                    \
    return;                                                                                        \
  }

  switch (static_cast<onnx_light::proto_serialization_detail::ProtoId>(proto_id)) {
    COPY_PROTO_CASE(TypeProto, TypeProto, COPY_ONEOF(type))
    COPY_PROTO_CASE(TypeProto::Tensor, Tensor)
    COPY_PROTO_CASE(TypeProto::SparseTensor, SparseTensor)
    COPY_PROTO_CASE(TypeProto::Sequence, Sequence)
    COPY_PROTO_CASE(TypeProto::Optional, Optional)
    COPY_PROTO_CASE(TypeProto::Map, Map)
    COPY_PROTO_CASE(TypeProto::Opaque, Opaque)
    COPY_PROTO_CASE(TensorShapeProto, TensorShapeProto)
    COPY_PROTO_CASE(TensorShapeProto::Dimension, Dimension)
    COPY_PROTO_CASE(StructTypeProto, StructTypeProto, COPY_ONEOF(kind))
    COPY_PROTO_CASE(StructTypeProto::Array, Array)
    COPY_PROTO_CASE(StructTypeProto::Structure, Structure)
    COPY_PROTO_CASE(StructTypeProto::Structure::Field, Field, COPY_ONEOF(content))
    COPY_PROTO_CASE(StructTypeProto::BitPacking, BitPacking)
    COPY_PROTO_CASE(StructTypeProto::BitPacking::Component, Component)
    COPY_PROTO_CASE(StringStringEntryProto, StringStringEntryProto)
    COPY_PROTO_CASE(TensorProto, TensorProto,
                    to.deferred_weight_source = from.deferred_weight_source;)
    COPY_PROTO_CASE(TensorProto::Segment, Segment)
    COPY_PROTO_CASE(SparseTensorProto, SparseTensorProto)
    COPY_PROTO_CASE(LocalRewritingProto, LocalRewritingProto)
    COPY_PROTO_CASE(RewritingProto, RewritingProto)
    COPY_PROTO_CASE(MoveNodeProto, MoveNodeProto)
    COPY_PROTO_CASE(FunctionProto, FunctionProto)
    COPY_PROTO_CASE(OperatorSetIdProto, OperatorSetIdProto)
    COPY_PROTO_CASE(ValueInfoProto, ValueInfoProto)
    COPY_PROTO_CASE(NodeProto, NodeProto)
    COPY_PROTO_CASE(AttributeProto, AttributeProto)
    COPY_PROTO_CASE(GraphProto, GraphProto)
    COPY_PROTO_CASE(TensorAnnotation, TensorAnnotation)
    COPY_PROTO_CASE(PersistentBindingProto, PersistentBindingProto)
    COPY_PROTO_CASE(PagedCacheBlockProto, PagedCacheBlockProto,
                    COPY_ONEOF(key_payload) COPY_ONEOF(value_payload))
    COPY_PROTO_CASE(PagedCacheProto, PagedCacheProto)
    COPY_PROTO_CASE(ViewBlockProto, ViewBlockProto, COPY_ONEOF(data))
    COPY_PROTO_CASE(ViewProto, ViewProto)
    COPY_PROTO_CASE(ChartProto, ChartProto)
    COPY_PROTO_CASE(ViewTypeProto, ViewTypeProto)
    COPY_PROTO_CASE(ChartTypeProto, ChartTypeProto)
    COPY_PROTO_CASE(ExtendedInitializerProto, ExtendedInitializerProto, COPY_ONEOF(value))
    COPY_PROTO_CASE(EncodedValueProto, EncodedValueProto, COPY_ONEOF(layout))
    COPY_PROTO_CASE(AffineLayoutProto, AffineLayoutProto)
    COPY_PROTO_CASE(NodeDeviceConfigurationProto, NodeDeviceConfigurationProto)
    COPY_PROTO_CASE(ShardingSpecProto, ShardingSpecProto)
    COPY_PROTO_CASE(IntIntListEntryProto, IntIntListEntryProto)
    COPY_PROTO_CASE(ShardedDimProto, ShardedDimProto)
    COPY_PROTO_CASE(SimpleShardedDimProto, SimpleShardedDimProto)
    COPY_PROTO_CASE(DeviceConfigurationProto, DeviceConfigurationProto)
    COPY_PROTO_CASE(ModelProto, ModelProto)
    COPY_PROTO_CASE(PipelineProto, PipelineProto)
    COPY_PROTO_CASE(SequenceProto, SequenceProto)
    COPY_PROTO_CASE(MapProto, MapProto)
    COPY_PROTO_CASE(OptionalProto, OptionalProto, COPY_ONEOF(value))
  default:
    EXT_THROW("Unsupported proto type for explicit payload copying: ", proto_id, ".");
  }
#undef COPY_PROTO_CASE
#undef COPY_ONEOF
}

} // namespace ONNX_LIGHT_NAMESPACE
