#pragma once

#include "onnx_ort_flatbuffers.h"
#include <cstdint>
#include <cstring>
#include <istream>
#include <iterator>
#include <ostream>
#include <string>
#include <type_traits>
#ifdef _WIN32
#include <io.h>
#else
#include <unistd.h>
#endif
#ifdef __linux__
#include <sys/mman.h>
#endif

namespace ONNX_LIGHT_NAMESPACE {

namespace proto_adapter_detail {

enum class ProtoBoolParseStatus { kOk, kRejected };

template <typename ParseFn> ProtoBoolParseStatus RunProtoBoolParse(ParseFn &&parse_fn) {
  try {
    std::forward<ParseFn>(parse_fn)();
    return ProtoBoolParseStatus::kOk;
  } catch (const onnx_light_helpers::ParseLimitExceeded &) {
    throw;
  } catch (const std::exception &) {
    return ProtoBoolParseStatus::kRejected;
  }
}

/// Resizes `str` to `size` without zero-filling new characters when the standard library allows
/// it. The caller must overwrite every new character before reading it.
template <typename String> inline void ResizeUninitialized(String &str, size_t size) {
  auto keep = [](char *, size_t n) { return n; };
  if constexpr (requires { str.resize_and_overwrite(size, keep); })
    str.resize_and_overwrite(size, keep);
  else if constexpr (requires { str.__resize_and_overwrite(size, keep); })
    str.__resize_and_overwrite(size, keep);
  else if constexpr (requires { str._Resize_and_overwrite(size, keep); })
    str._Resize_and_overwrite(size, keep);
  else
    str.resize(size);
}

/// Minimum buffer size for which AdviseHugePages asks for transparent huge pages. glibc serves
/// allocations of this size with a dedicated mmap, so the advice does not touch the shared heap.
inline constexpr size_t kHugePageAdviceMinBytes = size_t{32} << 20;

/// Asks Linux to back the 2 MiB-aligned interior of a large, not yet written buffer with
/// transparent huge pages, which divides the number of first-touch page faults by 512. This is
/// only a hint: failures are ignored and other platforms do nothing.
inline void AdviseHugePages(void *data, size_t size) noexcept {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
  if (data == nullptr || size < kHugePageAdviceMinBytes)
    return;
  constexpr uintptr_t kHugePage = uintptr_t{2} << 20;
  const uintptr_t begin = (reinterpret_cast<uintptr_t>(data) + kHugePage - 1) & ~(kHugePage - 1);
  const uintptr_t end = (reinterpret_cast<uintptr_t>(data) + size) & ~(kHugePage - 1);
  if (end > begin)
    (void)::madvise(reinterpret_cast<void *>(begin), end - begin, MADV_HUGEPAGE);
#else
  (void)data;
  (void)size;
#endif
}

} // namespace proto_adapter_detail

template <typename Derived> Derived ProtoMessageAdapter<Derived>::SharedCopy() const {
  Derived result;
  utils::detail::CopyProtoWithSharedTensorStorage(&result, &derived(), Derived::proto_id);
  return result;
}

template <typename Derived>
SerializeSizeResult ProtoMessageAdapter<Derived>::SerializeSize() const {
  SerializeOptions opts;
  utils::StringWriteStream stream;
  return derived().SerializeSize(stream, opts);
}

template <typename Derived> size_t ProtoMessageAdapter<Derived>::ByteSizeLong() const {
  return static_cast<size_t>(SerializeSize().size());
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::ParseFromString(const std::string &raw) {
  ParseOptions opts;
  return ParseFromString(raw, opts);
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::ParseFromString(const std::string &raw, ParseOptions &opts) {
  if (opts.format == SerializeFormat::kOrtFlatbuffers) {
    EXT_ENFORCE(opts.max_recursion_depth > 0,
                "ParseFromString: ParseOptions::max_recursion_depth must be > 0 (got ",
                opts.max_recursion_depth, ").");
    EXT_ENFORCE(opts.max_tensor_size_bytes >= 0,
                "ParseFromString: ParseOptions::max_tensor_size_bytes must be >= 0 (got ",
                opts.max_tensor_size_bytes, ").");
    if constexpr (std::is_same_v<Derived, ModelProto>) {
      utils::StringStream stream(reinterpret_cast<const uint8_t *>(raw.data()),
                                 static_cast<int64_t>(raw.size()));
      ParseModelFromOrtFlatbuffers(derived(), stream, opts);
      return true;
    } else {
      EXT_THROW("ParseFromString: ORT FlatBuffers parsing requires ModelProto.");
    }
  }
  EXT_ENFORCE(opts.format == SerializeFormat::kOnnx,
              "ParseFromString: unrecognised SerializeFormat value ", static_cast<int>(opts.format),
              "; only kOnnx is currently supported.");
  return proto_adapter_detail::RunProtoBoolParse([&]() {
           const uint8_t *ptr = reinterpret_cast<const uint8_t *>(raw.data());
           utils::StringStream stream(ptr, raw.size());
           if (opts.is_parallel())
             stream.StartThreadPool(opts.num_threads);
           derived().ParseFromStream(stream, opts);
           if (opts.is_parallel())
             stream.WaitForDelayedBlock();
         }) == proto_adapter_detail::ProtoBoolParseStatus::kOk;
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::ParseFromArray(const void *data, int size) {
  EXT_ENFORCE(data != nullptr || size == 0, "ParseFromArray: data pointer must not be null.");
  EXT_ENFORCE(size >= 0, "ParseFromArray: size must be non-negative.");
  ParseOptions opts;
  utils::StringStream stream(data, static_cast<int64_t>(size));
  return proto_adapter_detail::RunProtoBoolParse([&]() {
           derived().ParseFromStream(stream, opts);
         }) == proto_adapter_detail::ProtoBoolParseStatus::kOk;
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::ParseFromZeroCopyStream(utils::BinaryStream *stream) {
  ParseOptions opts;
  return ParseFromZeroCopyStream(stream, opts);
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::ParseFromZeroCopyStream(utils::BinaryStream *stream,
                                                           ParseOptions &opts) {
  EXT_ENFORCE(stream != nullptr, "ParseFromZeroCopyStream: stream pointer must not be null.");
  if (opts.format == SerializeFormat::kOrtFlatbuffers) {
    EXT_ENFORCE(opts.max_recursion_depth > 0,
                "ParseFromZeroCopyStream: ParseOptions::max_recursion_depth must be > 0 (got ",
                opts.max_recursion_depth, ").");
    EXT_ENFORCE(opts.max_tensor_size_bytes >= 0,
                "ParseFromZeroCopyStream: ParseOptions::max_tensor_size_bytes must be >= 0 (got ",
                opts.max_tensor_size_bytes, ").");
    if constexpr (std::is_same_v<Derived, ModelProto>) {
      ParseModelFromOrtFlatbuffers(derived(), *stream, opts);
      return true;
    } else {
      EXT_THROW("ParseFromZeroCopyStream: ORT FlatBuffers parsing requires ModelProto.");
    }
  }
  EXT_ENFORCE(opts.format == SerializeFormat::kOnnx,
              "ParseFromZeroCopyStream: unrecognised SerializeFormat value ",
              static_cast<int>(opts.format), "; only kOnnx is currently supported.");
  if (opts.is_parallel())
    stream->StartThreadPool(opts.num_threads);
  derived().ParseFromStream(*stream, opts);
  if (opts.is_parallel())
    stream->WaitForDelayedBlock();
  return true;
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::ParseFromIstream(std::istream *input) {
  EXT_ENFORCE(input != nullptr, "ParseFromIstream: input stream pointer must not be null.");
  std::string buffer;
  bool seekable_read_done = false;
  const std::streampos start = input->tellg();
  if (start != std::streampos(-1) && input->seekg(0, std::ios::end)) {
    const std::streampos end_pos = input->tellg();
    input->seekg(start);
    if (end_pos != std::streampos(-1) && end_pos >= start) {
      const auto size = static_cast<std::streamsize>(end_pos - start);
      proto_adapter_detail::ResizeUninitialized(buffer, static_cast<size_t>(size));
      proto_adapter_detail::AdviseHugePages(buffer.data(), buffer.size());
      input->read(buffer.data(), size);
      buffer.resize(static_cast<size_t>(input->gcount()));
      seekable_read_done = true;
    }
  }
  if (!seekable_read_done)
    buffer.assign(std::istreambuf_iterator<char>(*input), std::istreambuf_iterator<char>());
  if (input->fail() && !input->eof())
    return false;
  ParseOptions opts;
  const uint8_t *ptr = reinterpret_cast<const uint8_t *>(buffer.data());
  utils::StringStream stream(ptr, static_cast<int64_t>(buffer.size()));
  return proto_adapter_detail::RunProtoBoolParse([&]() {
           derived().ParseFromStream(stream, opts);
         }) == proto_adapter_detail::ProtoBoolParseStatus::kOk;
}

template <typename Derived> bool ProtoMessageAdapter<Derived>::ParseFromFileDescriptor(int fd) {
  ParseOptions opts;
  utils::FdReadStream stream(fd);
  if (proto_adapter_detail::RunProtoBoolParse([&]() { derived().ParseFromStream(stream, opts); }) !=
      proto_adapter_detail::ProtoBoolParseStatus::kOk) {
    return false;
  }
  return !stream.failed();
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::SerializeToString(std::string &out) const {
  SerializeOptions opts;
  return SerializeToString(out, opts);
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::SerializeToString(std::string *out) const {
  EXT_ENFORCE(out != nullptr, "SerializeToString: output pointer must not be null.");
  return SerializeToString(*out);
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::SerializeToString(std::string &out,
                                                     SerializeOptions &opts) const {
  if constexpr (std::is_same_v<Derived, PipelineProto>)
    derived().ValidateDeferredExport();
  if constexpr (std::is_same_v<Derived, ModelProto> || std::is_same_v<Derived, PipelineProto>) {
    if (opts.raw_data_callback || opts.node_callback) {
      Derived &mutable_proto = const_cast<Derived &>(derived());
      SerializeCallbackRestorer restorer = ApplySerializeRawDataCallback(mutable_proto, opts);
      SerializeOptions local_opts = opts;
      local_opts.raw_data_callback = {};
      local_opts.node_callback = {};
      return SerializeToString(out, local_opts);
    }
    if constexpr (std::is_same_v<Derived, ModelProto>) {
      if (opts.format == SerializeFormat::kOrtFlatbuffers)
        return SerializeModelToOrtFlatbuffers(derived(), out, opts);
    }
  }
  EXT_ENFORCE(opts.format == SerializeFormat::kOnnx,
              "SerializeToString: ORT FlatBuffers serialization requires ModelProto; "
              "other messages require SerializeFormat::kOnnx.");
  utils::StringWriteStream size_stream;
  SerializeSizeResult total_size = derived().SerializeSize(size_stream, opts);
  if (!EnforceMaxSerializedSize(total_size, opts, "SerializeToString")) {
    out.clear();
    return false;
  }
  proto_adapter_detail::ResizeUninitialized(out, static_cast<size_t>(total_size.size()));
  proto_adapter_detail::AdviseHugePages(out.data(), out.size());
  // The buffer is not zero-filled: on failure, clear it rather than expose uninitialized bytes.
  try {
    utils::BorrowedStringWriteStream stream(reinterpret_cast<uint8_t *>(out.data()),
                                            total_size.size());
    size_stream.swap_size_cache(stream);
    if (opts.is_parallel())
      stream.StartThreadPool(opts.num_threads);
    derived().SerializeToStream(stream, opts);
    if (stream.HasParallelizationStarted())
      stream.WaitForDelayedBlock();
    EXT_ENFORCE(stream.size() == total_size.size(), "SerializeToString: wrote ", stream.size(),
                " bytes but SerializeSize predicted ", total_size.size(), ".");
  } catch (...) {
    out.clear();
    throw;
  }
  return true;
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::SerializeToFileDescriptor(int fd) const {
  SerializeOptions opts;
  return SerializeToFileDescriptor(fd, opts);
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::SerializeToFileDescriptor(int fd, SerializeOptions &opts) const {
  if constexpr (std::is_same_v<Derived, PipelineProto>)
    derived().ValidateDeferredExport();
  if constexpr (std::is_same_v<Derived, TensorProto>)
    EXT_ENFORCE(!derived().HasDeferredWeight(),
                "Standalone deferred tensor export is unsupported; export the owning model.");
  if constexpr (!std::is_same_v<Derived, ModelProto> && !std::is_same_v<Derived, PipelineProto> &&
                !std::is_same_v<Derived, TensorProto>)
    utils::detail::ValidateDeferredSubmessageExport(&derived(), Derived::proto_id);
  if constexpr (std::is_same_v<Derived, ModelProto>)
    derived().ValidateWeightSaveDescriptor(fd);
  if constexpr (std::is_same_v<Derived, ModelProto> || std::is_same_v<Derived, PipelineProto>) {
    if (opts.raw_data_callback || opts.node_callback) {
      Derived &mutable_proto = const_cast<Derived &>(derived());
      SerializeCallbackRestorer restorer = ApplySerializeRawDataCallback(mutable_proto, opts);
      SerializeOptions local_opts = opts;
      local_opts.raw_data_callback = {};
      local_opts.node_callback = {};
      return SerializeToFileDescriptor(fd, local_opts);
    }
    if constexpr (std::is_same_v<Derived, ModelProto>) {
      if (opts.format == SerializeFormat::kOrtFlatbuffers) {
        std::string buffer;
        if (!SerializeModelToOrtFlatbuffers(derived(), buffer, opts))
          return false;
        utils::FdWriteStream stream(fd);
        stream.write_raw_bytes(reinterpret_cast<const uint8_t *>(buffer.data()),
                               static_cast<utils::offset_t>(buffer.size()));
        return stream.Flush();
      }
    }
  }
  EXT_ENFORCE(opts.format == SerializeFormat::kOnnx,
              "SerializeToFileDescriptor: ORT FlatBuffers serialization requires ModelProto; "
              "other messages require SerializeFormat::kOnnx.");
  SerializeOptions local_opts = opts;
  local_opts.num_threads = 1;
  utils::StringWriteStream size_stream;
  SerializeSizeResult total_size = derived().SerializeSize(size_stream, local_opts);
  if (!EnforceMaxSerializedSize(total_size, local_opts, "SerializeToFileDescriptor"))
    return false;
  utils::FdWriteStream stream(fd);
  size_stream.swap_size_cache(stream);
  derived().SerializeToStream(stream, local_opts);
  return stream.Flush();
}

template <typename Derived> bool ProtoMessageAdapter<Derived>::SaveToFileDescriptor(int fd) const {
  return SerializeToFileDescriptor(fd);
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::SaveToFileDescriptor(int fd, SerializeOptions &opts) const {
  return SerializeToFileDescriptor(fd, opts);
}

template <typename Derived> std::string ProtoMessageAdapter<Derived>::SerializeAsString() const {
  std::string out;
  SerializeToString(out);
  return out;
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::SerializeToArray(void *data, int size) const {
  EXT_ENFORCE(data != nullptr, "SerializeToArray: data pointer must not be null.");
  EXT_ENFORCE(size >= 0, "SerializeToArray: size must be non-negative.");
  std::string out;
  if (!SerializeToString(out))
    return false;
  EXT_ENFORCE(static_cast<size_t>(size) >= out.size(), "SerializeToArray: buffer too small (need ",
              out.size(), " bytes, got ", size, ").");
  std::memcpy(data, out.data(), out.size());
  return true;
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::SerializeToOstream(std::ostream *output) const {
  EXT_ENFORCE(output != nullptr, "SerializeToOstream: output stream pointer must not be null.");
  if constexpr (std::is_same_v<Derived, TensorProto>)
    EXT_ENFORCE(!derived().HasDeferredWeight(),
                "Standalone deferred tensor export is unsupported; export the owning model.");
  if constexpr (!std::is_same_v<Derived, ModelProto> && !std::is_same_v<Derived, PipelineProto> &&
                !std::is_same_v<Derived, TensorProto>)
    utils::detail::ValidateDeferredSubmessageExport(&derived(), Derived::proto_id);
  std::string out;
  if (!SerializeToString(out))
    return false;
  output->write(out.data(), static_cast<std::streamsize>(out.size()));
  return output->good();
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::SerializeToOStream(std::ostream *output) const {
  return SerializeToOstream(output);
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::SerializeToZeroCopyStream(
    utils::BinaryWriteStream *output) const {
  EXT_ENFORCE(output != nullptr, "SerializeToZeroCopyStream: output pointer must not be null.");
  if constexpr (std::is_same_v<Derived, TensorProto>)
    EXT_ENFORCE(!derived().HasDeferredWeight(),
                "Standalone deferred tensor export is unsupported; export the owning model.");
  if constexpr (!std::is_same_v<Derived, ModelProto> && !std::is_same_v<Derived, PipelineProto> &&
                !std::is_same_v<Derived, TensorProto>)
    utils::detail::ValidateDeferredSubmessageExport(&derived(), Derived::proto_id);
  std::string buffer;
  if (!SerializeToString(buffer))
    return false;
  output->write_raw_bytes(reinterpret_cast<const uint8_t *>(buffer.data()), buffer.size());
  return true;
}

template <typename Derived>
bool ProtoMessageAdapter<Derived>::ParseFromStream(utils::BinaryStream &stream) {
  ParseOptions opts;
  return derived().ParseFromStream(stream, opts);
}

template <typename Derived>
void ProtoMessageAdapter<Derived>::SerializeToStream(utils::BinaryWriteStream &stream) const {
  SerializeOptions opts;
  derived().SerializeToStream(stream, opts);
}

} // namespace ONNX_LIGHT_NAMESPACE
