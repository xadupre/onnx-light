// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "common.h"
#include "onnx_proto/stream.h"
#include "path.h"
#include "proto_utils.h"
#include "scoped_resource.h"

#include <cstdint>
#include <fcntl.h>
#include <limits>
#include <string>
#include <utility>

#ifdef _WIN32
#include <io.h>
#include <share.h>
#endif

namespace ONNX_LIGHT_NAMESPACE {

namespace detail {
class ProtoFileReadStream final : public utils::FdReadStream {
public:
  using FdReadStream::FdReadStream;

  bool HasKnownSize() const { return size() != std::numeric_limits<int64_t>::max(); }
  bool ReadFailed() const { return failed() || (eof_ && HasKnownSize() && tell() < size()); }

  // Probe physical EOF even if the parser stopped at a logical byte limit.
  bool HasUnreadInput() const { return !eof_ && EnsureAvailable(); }
};
} // namespace detail

/**
 * Loads a serialized protobuf message from a filesystem path.
 *
 * Parses the entire binary input through a bounded stream. Inputs without
 * a reliable size (such as pipes) are buffered up to the protobuf size limit.
 *
 * @tparam T Protobuf-like message type supporting ParseFromZeroCopyStream().
 * @param proto_path UTF-8 path to the serialized protobuf file.
 * @param proto Destination message that receives the parsed file contents.
 *
 * @throws std::runtime_error Throws when the file cannot be opened, cannot be
 * read, or cannot be parsed as the requested protobuf type.
 */
template <typename T> void LoadProtoFromPath(const std::string &proto_path, T &proto) {
  const auto path = utf8_to_path(proto_path);
#ifdef _WIN32
  int raw_fd = -1;
  const auto error =
      ::_wsopen_s(&raw_fd, path.c_str(), _O_RDONLY | _O_BINARY | _O_NOINHERIT, _SH_DENYNO, 0);
  const ScopedFd fd(error == 0 ? raw_fd : -1);
#else
  const ScopedFd fd(::open(path.c_str(), O_RDONLY | O_CLOEXEC));
#endif
  if (fd.get() == -1) {
    ONNX_THROW("Unable to open proto file: ", proto_path, ". Please check if it is a valid proto.");
  }
  detail::ProtoFileReadStream stream(fd.get());
  T parsed;
  bool valid = false;
  constexpr auto max_bytes = std::numeric_limits<std::int32_t>::max();
  if (!stream.HasKnownSize()) {
    // The parser uses the remaining size to validate lengths before allocating.
    // On a pipe only the bytes actually received are safe to count.
    std::string data;
    const void *chunk = nullptr;
    int size = 0;
    while (stream.Next(&chunk, &size) && stream.tell() <= max_bytes)
      data.append(static_cast<const char *>(chunk), size);
    if (!stream.failed() && stream.tell() <= max_bytes)
      valid = ParseProtoFromBytes(&parsed, data.data(), data.size());
  } else if (stream.size() <= max_bytes) {
    try {
      valid = parsed.ParseFromZeroCopyStream(&stream) && !stream.HasUnreadInput();
    } catch (const std::runtime_error &) {
      valid = false;
    } catch (const std::invalid_argument &) {
      valid = false;
    }
  }
  if (stream.ReadFailed()) {
    ONNX_THROW("Unable to read proto file: ", proto_path, ". Please check if it is a valid proto.");
  }
  if (!valid) {
    ONNX_THROW("Unable to parse proto from file: ", proto_path,
               ". Please check if it is a valid protobuf file of proto.");
  }
  proto = std::move(parsed);
}

} // namespace ONNX_LIGHT_NAMESPACE
