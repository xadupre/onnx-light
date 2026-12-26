#pragma once

#include "onnx_light_helpers.h"
#include "simple_string.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE {

class ModelProto;
struct SerializeOptions;

constexpr int64_t kSmallTensorDataThresholdBytes = 8 * static_cast<int64_t>(sizeof(int64_t));

/** Splits serialized bytes between the protobuf payload and separate tensor data. */
struct SerializeSizeResult {
  /** Stores the number of bytes written to small external tensor data blocks. */
  int64_t small_data_size = 0;
  /** Stores the number of bytes written to big external tensor data blocks. */
  int64_t big_data_size = 0;
  /** Stores the number of bytes kept in the protobuf payload. */
  int64_t proto_size = 0;

  /** Initializes an empty size split. */
  constexpr SerializeSizeResult() = default;
  /** Initializes the size split from small data, big data, and protobuf byte counts. */
  constexpr SerializeSizeResult(int64_t small_data_size, int64_t big_data_size, int64_t proto_size)
      : small_data_size(small_data_size), big_data_size(big_data_size), proto_size(proto_size) {}

  /** Adds tensor bytes to the small or big bucket depending on threshold. */
  constexpr void add_tensor_data_size(int64_t tensor_data_size, int64_t threshold) {
    if (tensor_data_size < threshold) {
      small_data_size += tensor_data_size;
    } else {
      big_data_size += tensor_data_size;
    }
  }

  /** Accumulates another serialized size split into this result. */
  constexpr SerializeSizeResult &operator+=(const SerializeSizeResult &other) {
    small_data_size += other.small_data_size;
    big_data_size += other.big_data_size;
    proto_size += other.proto_size;
    return *this;
  }

  /** Returns the total serialized size across protobuf and external data. */
  constexpr int64_t size() const { return small_data_size + big_data_size + proto_size; }
};

/** Returns the sum of two serialized size splits. */
inline constexpr SerializeSizeResult operator+(SerializeSizeResult left,
                                               const SerializeSizeResult &right) {
  left += right;
  return left;
}

namespace utils {

class ThreadPool;

/** Signed byte-offset type used by stream seek and length operations. */
typedef int64_t offset_t;

/** Decodes a 64-bit integer from its ZigZag-encoded unsigned representation.
 *  ZigZag maps signed integers to unsigned values so that small negative numbers
 *  have a short varint encoding: 0 -> 0, -1 -> 1, 1 -> 2, -2 -> 3, ... */
inline int64_t decodeZigZag64(uint64_t n) {
  return static_cast<int64_t>(n >> 1) ^ -static_cast<int64_t>(n & 1);
}

/** Encodes a signed 64-bit integer using ZigZag encoding.
 *  The resulting unsigned value is suitable for efficient varint serialization
 *  of values that are likely to be small in magnitude. */
inline uint64_t encodeZigZag64(int64_t n) {
  return (static_cast<uint64_t>(n) << 1) ^ static_cast<uint64_t>(n >> 63);
}

class StringStream;

/** Decoded protobuf tag containing the field number and wire type. */
struct ONNX_LIGHT_PROTO_API FieldNumber {
  /** Identifies which field in the message this tag belongs to. */
  uint64_t field_number;
  /** Wire type that describes the on-wire encoding of the field value. */
  uint64_t wire_type;
  /** Returns a human-readable representation of the field number and wire type. */
  std::string string() const;
};

/** Throws std::runtime_error reporting an invalid (zero) field number read while parsing class
 * @p cls. Shared out-of-line by every generated parser. */
[[noreturn]] ONNX_LIGHT_PROTO_API void ThrowUnexpectedFieldNumber(const FieldNumber &field_number,
                                                                  const char *cls);

/** Descriptor for a block of data that should be processed asynchronously by a thread pool. */
struct DelayedBlock {
  /** Number of bytes in the block. */
  uint64_t size;
  /** Pointer to the destination buffer that will receive the decoded bytes. */
  uint8_t *data;
  /** Byte offset within the source stream where the block starts. */
  offset_t offset;
  /** Identifies the substream the data should be read from (0 = primary stream). */
  uint8_t stream_id = 0;
};

/** Descriptor for a block of data that should be written asynchronously by a thread pool. */
struct DelayedWriteBlock {
  /** Number of bytes to write. */
  uint64_t size;
  /** Pointer to the source data. The caller must keep this buffer alive until
   *  WaitForDelayedBlock() returns. */
  const uint8_t *data;
  /** Byte offset within the destination stream where the block should be written.
   *  A value of -1 means the current sequential write position is used. */
  offset_t offset = -1;
  /** Identifies the substream the data should be written to (0 = primary stream). */
  uint8_t stream_id = 0;
};

/** Base class for binary input streams.
 *  Concrete subclasses provide byte-level reading from different sources
 *  (memory buffers, files) and expose higher-level helpers for varint,
 *  float, string, and protobuf tag decoding built on top of the primitives. */
class ONNX_LIGHT_PROTO_API BinaryStream {
public:
  /** Initializes a base binary stream with no active limits. */
  explicit inline BinaryStream() {}
  virtual ~BinaryStream();
  /** Returns true if this stream delivers tensor weights from a separate storage backend. */
  virtual bool ExternalWeights() const { return false; }
  /** Returns true if read_bytes(n, nullptr) returns a stable pointer into the backing buffer.
   *  When true, the returned pointer remains valid as long as the underlying data buffer lives.
   *  In-memory streams (StringStream) return true; file-backed streams return false. */
  virtual bool CanNoCopy() const { return false; }
  /** Returns a shared_ptr that keeps the backing buffer alive for zero-copy borrows.
   *  Borrowed ByteSpans capture this token so the buffer outlives the stream itself.
   *  The default is an empty pointer: plain in-memory streams (StringStream) borrow from a
   *  buffer owned by the caller, so the caller is responsible for its lifetime.  Streams that
   *  own the mapped memory (MmapFileStream) return the owning pointer so a memory-mapped file
   *  stays mapped for as long as any tensor references it. */
  virtual std::shared_ptr<void> zero_copy_owner() const { return {}; }
  // to overwrite
  /** Reads and decodes the next base-128 varint as an unsigned 64-bit integer. */
  virtual uint64_t next_uint64() = 0;
  /** Raises an exception if fewer than *len* bytes remain before the current limit.
   *  The *msg* parameter is included in the error message for diagnostics. */
  virtual void CanRead(uint64_t len, const char *msg) = 0;
  /** Returns true if the current read position has not yet reached the active limit. */
  virtual bool NotEnd() const = 0;
  /** Returns the current byte offset from the beginning of the stream. */
  virtual offset_t tell() const = 0;
  /** Returns a short human-readable excerpt of bytes around the current position.
   *  Useful for error messages and debugging. */
  virtual std::string tell_around() const = 0;
  /** Reads *n_bytes* bytes and returns a pointer to the data.
   *  If *pre_allocated_buffer* is non-null the bytes are copied into it;
   *  otherwise the stream may return a pointer into its internal buffer. */
  virtual const uint8_t *read_bytes(offset_t n_bytes, uint8_t *pre_allocated_buffer = nullptr) = 0;
  /** Advances the read position by *n_bytes* without returning the data. */
  virtual void skip_bytes(offset_t n_bytes) = 0;
  /** Returns the total number of bytes in the stream. */
  virtual int64_t size() const = 0;
  // defines from the previous ones
  /** Reads the next length-prefixed byte sequence and returns a non-owning view. */
  virtual RefString next_string();
  /** Reads the next varint and interprets it as a ZigZag-encoded signed 64-bit integer. */
  virtual int64_t next_int64();
  /** Reads the next varint and interprets it as a ZigZag-encoded signed 32-bit integer. */
  virtual int32_t next_int32();
  /** Reads the next 4 bytes and interprets them as a little-endian IEEE 754 float. */
  virtual float next_float();
  /** Reads the next 8 bytes and interprets them as a little-endian IEEE 754 double. */
  virtual double next_double();
  /** Reads the next protobuf tag and returns a FieldNumber struct. */
  virtual FieldNumber next_field();
  /** Reads a single packed element of type *T* from the stream into *value*.
   *  Always copies into *value* via an explicit destination buffer (matching
   *  next_float()/next_double()) rather than relying on read_bytes()'s
   *  zero-copy mode (pre_allocated_buffer == nullptr): file-descriptor-backed
   *  streams (FdReadStream) cannot hand out a stable pointer into their own
   *  buffer, since a fresh internal block is filled by every Next() call, so
   *  requesting a zero-copy read for a scalar element would throw. */
  template <typename T> void next_packed_element(T &value) {
    read_bytes(sizeof(T), reinterpret_cast<uint8_t *>(&value));
  }
  // Reading substream
  /** Pushes a new read limit of *len* bytes relative to the current position.
   *  NotEnd() will return false once this many bytes have been consumed. */
  virtual void LimitToNext(uint64_t len);
  /** Pops the most recently pushed read limit, restoring the previous limit. */
  virtual void Restore();

  // parallelization of big blocks.
  /** Returns true once StartThreadPool() has been called and is still active. */
  virtual bool HasParallelizationStarted() const { return false; }
  /** Starts an internal thread pool with *n_threads* worker threads for parallel block reads. */
  virtual void StartThreadPool(size_t n_threads);
  /** Submits *block* to the thread pool so its data is read asynchronously. */
  virtual void ReadDelayedBlock(DelayedBlock &block);
  /** Blocks until all pending asynchronous read blocks have completed. */
  virtual void WaitForDelayedBlock();
  /** Returns the total number of bytes submitted as delayed blocks and not yet awaited, i.e.
   *  the "bytes in flight" under the current submit-then-wait model. Zero when no delayed
   *  block has been submitted (including every metadata-only or wholly mapped/borrowed parse,
   *  which never submits one). */
  virtual int64_t TotalDelayedBlockBytes() const { return 0; }

  // protobuf ZeroCopyInputStream-compatible interface. These mirror the methods
  // of google::protobuf::io::ArrayInputStream (see ArrayInputStream in
  // google_protobuf_compat.h) so a BinaryStream can be consumed anywhere a
  // ZeroCopyInputStream is expected. They are implemented on top of the
  // primitives above (tell/size/read_bytes) and require a no-copy stream
  // (CanNoCopy() == true) because Next() hands out a pointer into the buffer.
  /** Returns the next contiguous block of data and advances past it.
   *  Sets the data pointer and size to the block and returns true, or returns
   *  false at end. */
  virtual bool Next(const void **data, int *size);
  /** Pushes the last *count* bytes returned by Next() back so the following
   *  Next() call serves them again. *count* must not exceed the last block. */
  virtual void BackUp(int count);
  /** Returns the number of bytes consumed so far (logical read position). */
  virtual int64_t ByteCount() const;

protected:
  /** Sets the internal read limit to *len* bytes from the current position. */
  virtual void LimitTo(uint64_t len) = 0;
  /** Validates the internal limit stack; throws if the state is inconsistent. */
  virtual void _check();
  /** Stack of absolute byte offsets used to implement nested LimitToNext/Restore pairs. */
  std::vector<uint64_t> limits_;
  /** Pointer to the block last returned by Next(); used to implement BackUp(). */
  const uint8_t *last_next_data_ = nullptr;
  /** Size of the block last returned by Next(); used to bound BackUp(). */
  int64_t last_next_size_ = 0;
  /** Number of bytes pushed back by BackUp() and pending re-delivery by Next(). */
  int64_t backed_up_ = 0;
};

class StringWriteStream;
class BorrowedWriteStream;
class FileStream;

/** Base class for binary output streams.
 *  Concrete subclasses persist bytes to different backends (memory buffers, files).
 *  Higher-level helpers for varint, float, string, and protobuf tag encoding
 *  are implemented on top of the write_raw_bytes() primitive. */
class ONNX_LIGHT_PROTO_API BinaryWriteStream {
public:
  /** Initializes an empty binary write stream. */
  explicit inline BinaryWriteStream() {}
  virtual ~BinaryWriteStream() {}
  // to overwrite
  /** Appends *n_bytes* bytes starting at *data* to the stream. */
  virtual void write_raw_bytes(const uint8_t *data, offset_t n_bytes) = 0;
  /** Returns the number of bytes written so far. */
  virtual int64_t size() const = 0;
  /** Returns a pointer to the beginning of the stream's internal buffer.
   *  Only valid for in-memory streams; file-backed streams return nullptr. */
  virtual const uint8_t *data() const = 0;
  // defined from the previous ones
  /** Encodes *value* as a base-128 varint and appends it to the stream. */
  virtual void write_variant_uint64(uint64_t value);
  /** Encodes *value* as a ZigZag varint and appends it to the stream. */
  virtual void write_int64(int64_t value);
  /** Encodes *value* as a ZigZag varint and appends it to the stream. */
  virtual void write_int32(int32_t value);
  /** Appends the 4-byte little-endian IEEE 754 representation of *value*. */
  virtual void write_float(float value);
  /** Appends the 8-byte little-endian IEEE 754 representation of *value*. */
  virtual void write_double(double value);
  /** Encodes *value* as a length-prefixed byte sequence and appends it. */
  virtual void write_string(const std::string &value);
  /** Encodes *value* as a length-prefixed byte sequence and appends it. */
  virtual void write_string(const RefString &value);
  /** Encodes the contents of *stream* as a length-prefixed byte sequence and appends it. */
  virtual void write_string_stream(const StringWriteStream &stream);
  /** Encodes the contents of *stream* as a length-prefixed byte sequence and appends it. */
  virtual void write_string_stream(const BorrowedWriteStream &stream);
  /** Encodes a protobuf field tag from *field_number* and *wire_type* and appends it. */
  virtual void write_field_header(uint32_t field_number, uint8_t wire_type);
  /** Appends a single packed element of type *T* to the stream. */
  template <typename T> void write_packed_element(const T &value) {
    write_raw_bytes(reinterpret_cast<const uint8_t *>(&value), sizeof(T));
  }
  // size
  /** Returns the serialized byte size of the protobuf field tag for the given field number and
   * wire type. */
  virtual uint64_t size_field_header(uint32_t field_number, uint8_t wire_type);
  /** Returns the number of bytes required to encode *value* as a base-128 varint. */
  virtual uint64_t VarintSize(uint64_t value);
  /** Returns the encoded byte size of *value* as a varint. */
  virtual uint64_t size_variant_uint64(uint64_t value);
  /** Returns the encoded byte size of *value* as a ZigZag varint. */
  virtual uint64_t size_int64(int64_t value);
  /** Returns the encoded byte size of *value* as a ZigZag varint. */
  virtual uint64_t size_int32(int32_t value);
  /** Returns the encoded byte size of *value* (always 4). */
  virtual uint64_t size_float(float value);
  /** Returns the encoded byte size of *value* (always 8). */
  virtual uint64_t size_double(double value);
  /** Returns the encoded byte size of the length-prefixed string *value*. */
  virtual uint64_t size_string(const std::string &value);
  /** Returns the encoded byte size of the length-prefixed string *value*. */
  virtual uint64_t size_string(const RefString &value);
  /** Returns the encoded byte size of the contents of *stream* as a length-prefixed sequence. */
  virtual uint64_t size_string_stream(const StringWriteStream &stream);
  /** Returns the encoded byte size of the contents of *stream* as a length-prefixed sequence. */
  virtual uint64_t size_string_stream(const BorrowedWriteStream &stream);
  // weights
  /** Returns true if this stream routes tensor weight data to a separate backend. */
  virtual bool ExternalWeights() const { return false; }
  /** Appends *n_bytes* from *data* to the external weights backend. */
  virtual void write_raw_bytes_in_second_stream(const uint8_t *, offset_t) {
    EXT_THROW("write_raw_bytes_in_second_stream is not implemented.");
  }
  /** Appends *n_bytes* from *data* to the external weights backend selected by *location*. */
  virtual void write_raw_bytes_in_second_stream(const uint8_t *data, offset_t n_bytes,
                                                const std::string &) {
    write_raw_bytes_in_second_stream(data, n_bytes);
  }
  /** Returns number of bytes written to the default external weights backend. */
  virtual int64_t weights_size() const { return 0; }
  /** Returns number of bytes written to the external weights backend selected by *location*. */
  virtual int64_t weights_size_for_location(const std::string &) const { return weights_size(); }

  // cache
  /** Associates serialized size information with the object and field type in the size cache. */
  virtual void CacheSize(const void *ptr, uint16_t proto_id, SerializeSizeResult size);
  /** Looks up the cached serialized size for the object and field type.
   *  Returns true and writes the result into *size* if found. */
  virtual bool GetCachedSize(const void *ptr, uint16_t proto_id, SerializeSizeResult &size);
  /** Swaps the size cache with *other*, transferring cached sizes between streams
   *  in O(1) so the write pass can reuse sizes computed by a separate size pass. */
  void swap_size_cache(BinaryWriteStream &other) { std::swap(size_cache_, other.size_cache_); }
  // parallelization of big blocks.
  /** Returns true once StartThreadPool() has been called and is still active. */
  virtual bool HasParallelizationStarted() const { return false; }
  /** Starts an internal thread pool with *n_threads* worker threads for parallel block writes. */
  virtual void StartThreadPool(size_t n_threads);
  /** Submits *block* to the thread pool so its data is written asynchronously. */
  virtual void WriteDelayedBlock(DelayedWriteBlock &block);
  /** Blocks until all pending asynchronous write blocks have completed. */
  virtual void WaitForDelayedBlock();

  // protobuf ZeroCopyOutputStream-compatible interface. These mirror the methods
  // of google::protobuf::io::StringOutputStream (see StringOutputStream in
  // google_protobuf_compat.h) so a BinaryWriteStream can be used anywhere a
  // ZeroCopyOutputStream is expected. Only growable in-memory streams
  // (StringWriteStream / BorrowedStringWriteStream) implement Next()/BackUp();
  // other backends throw.
  /** Hands out a writable block and advances the write position past it.
   *  Sets the data pointer and size to the block and returns true, or returns
   *  false when no space is available. Bytes left unwritten must be returned via
   *  BackUp(). */
  virtual bool Next(void **data, int *size) {
    (void)data;
    (void)size;
    EXT_THROW("BinaryWriteStream::Next is only supported by in-memory write streams.");
  }
  /** Returns the last *count* bytes handed out by Next() that were not used. */
  virtual void BackUp(int count) {
    (void)count;
    EXT_THROW("BinaryWriteStream::BackUp is only supported by in-memory write streams.");
  }
  /** Returns the number of bytes produced so far (logical write position). */
  virtual int64_t ByteCount() const { return size(); }

protected:
  struct SizeCacheKey {
    const void *ptr;
    uint16_t proto_id;

    bool operator==(const SizeCacheKey &other) const {
      return ptr == other.ptr && proto_id == other.proto_id;
    }
  };

  struct SizeCacheKeyHash {
    std::size_t operator()(const SizeCacheKey &key) const {
      // Same-address type variants share a bucket; operator== keeps their entries distinct.
      return std::hash<const void *>{}(key.ptr);
    }
  };

  /** Per-object-and-type serialized-size cache used to avoid redundant recomputation. */
  std::unordered_map<SizeCacheKey, SerializeSizeResult, SizeCacheKeyHash> size_cache_;
};

///////////
/// strings
///////////

/** Binary reader backed by an in-memory buffer.
 *  Provides fast sequential access to a caller-owned byte range without
 *  copying the underlying data. */
class ONNX_LIGHT_PROTO_API StringStream : public BinaryStream {
  friend class FileStream;

public:
  /** Initializes an empty stream pointing to no data. */
  explicit StringStream();
  /** Initializes a stream that reads *size* bytes starting at *data*.
   *  Accepts protobuf-style const void* buffers so StringStream can serve as the
   *  google::protobuf::io::ArrayInputStream alias. */
  explicit StringStream(const void *data, int64_t size);
  ~StringStream() override;
  /** Resets the stream to read *size* bytes starting at *data*. */
  void Setup(const uint8_t *data, int64_t size);
  virtual void CanRead(uint64_t len, const char *msg) override;
  virtual uint64_t next_uint64() override;
  virtual const uint8_t *read_bytes(offset_t n_bytes,
                                    uint8_t *pre_allocated_buffer = nullptr) override;
  virtual void skip_bytes(offset_t n_bytes) override;
  /** Returns true while the read position is before the end of the active limit. */
  virtual bool NotEnd() const override { return pos_ < size_; }
  /** Returns true: read_bytes(n, nullptr) yields a stable pointer into data_. */
  virtual bool CanNoCopy() const override { return true; }
  /** Returns the current byte offset from the beginning of the buffer. */
  virtual offset_t tell() const override { return static_cast<offset_t>(pos_); }
  virtual std::string tell_around() const override;
  /** Returns the total number of bytes in the buffer. */
  virtual inline int64_t size() const override { return size_; }

  // parallelization of big blocks.
  /** Returns true once StartThreadPool() has been called and is still active. */
  virtual bool HasParallelizationStarted() const override;
  virtual void StartThreadPool(size_t n_threads) override;
  virtual void ReadDelayedBlock(DelayedBlock &block) override;
  virtual void WaitForDelayedBlock() override;

protected:
  virtual void LimitTo(uint64_t len) override;

protected:
  /** Current read offset within data_. */
  offset_t pos_;
  /** Active read limit; equals the buffer size when no sub-limit is active. */
  offset_t size_;
  /** Non-owning pointer to the backing byte buffer. */
  const uint8_t *data_;
  /** Prefaults large copy sources in one call; set by streams backed by a file mapping. */
  bool populate_before_copy_ = false;

protected:
  // parallelization
  /** List of blocks scheduled for parallel asynchronous processing. */
  std::vector<DelayedBlock> blocks_;
  /** Thread pool used for parallel block reads. */
  std::unique_ptr<ThreadPool> thread_pool_;
};

/** Binary writer backed by an owned memory buffer.
 *  All bytes are accumulated in an internal std::vector<uint8_t>.
 *  Supports optional parallel writes via an internal thread pool after the
 *  buffer has been pre-allocated with pre_allocate(). */
class ONNX_LIGHT_PROTO_API StringWriteStream : public BinaryWriteStream {
public:
  /** Initializes an empty write stream with no pre-allocated storage. */
  explicit StringWriteStream();
  ~StringWriteStream() override;
  virtual void write_raw_bytes(const uint8_t *data, offset_t n_bytes) override;
  /** Returns the number of bytes written so far. */
  virtual int64_t size() const override;
  /** Returns a pointer to the beginning of the internal buffer. */
  virtual const uint8_t *data() const override;

  /** Pre-allocates the buffer to *total_bytes* bytes (zero-filled).
   *  Requires calling before StartThreadPool; ensures buffer_.data() remains
   *  stable so no reallocation occurs during concurrent writes. */
  void pre_allocate(int64_t total_bytes);

  // ZeroCopyOutputStream-compatible interface (see BinaryWriteStream).
  /** Grows the buffer as needed and returns a writable block past the current
   *  write position; advances the write position to the end of that block. */
  virtual bool Next(void **data, int *size) override;
  /** Rewinds the write position by *count* bytes handed out by the last Next(). */
  virtual void BackUp(int count) override;

  // parallelization of big blocks.
  /** Returns true once StartThreadPool() has been called and is still active. */
  virtual bool HasParallelizationStarted() const override;
  virtual void StartThreadPool(size_t n_threads) override;
  virtual void WriteDelayedBlock(DelayedWriteBlock &block) override;
  virtual void WaitForDelayedBlock() override;

protected:
  /** Owned byte buffer that accumulates written data. */
  std::vector<uint8_t> buffer_;
  /** Current sequential write offset within buffer_. */
  offset_t write_pos_;

  // parallelization
  /** Thread pool used for parallel block writes; destroyed before buffer_. */
  std::unique_ptr<ThreadPool> thread_pool_;
};

/** Binary writer backed by a caller-provided fixed-capacity memory buffer.
 *  Inherits string-writing helpers from StringWriteStream but never reallocates.
 *  Throws std::runtime_error if a write would exceed the initial capacity. */
class ONNX_LIGHT_PROTO_API BorrowedStringWriteStream : public StringWriteStream {
public:
  /** Initializes a write stream that borrows `size` bytes starting at `data`.
   *  The caller must ensure the buffer outlives this stream. */
  explicit inline BorrowedStringWriteStream(uint8_t *data, int64_t size)
      : StringWriteStream(), data_(data), capacity_(size) {
    write_pos_ = 0;
  }
  virtual void write_raw_bytes(const uint8_t *data, offset_t n_bytes) override;
  /** Submits *block* to the thread pool to write directly into the borrowed buffer. */
  virtual void WriteDelayedBlock(DelayedWriteBlock &block) override;
  /** Returns the number of bytes written so far. */
  virtual int64_t size() const override { return write_pos_; }
  /** Returns a pointer to the beginning of the borrowed buffer. */
  virtual const uint8_t *data() const override { return data_; }

  /** Returns a writable block from the remaining borrowed capacity without
   *  growing; returns false once the fixed buffer is exhausted. */
  virtual bool Next(void **data, int *size) override;

protected:
  /** Non-owning pointer to writable backing storage. */
  uint8_t *data_;
  /** Maximum number of writable bytes in data_. */
  int64_t capacity_;
};

/** Binary writer backed by externally provided memory.
 *  Wraps a caller-owned byte range and exposes the BinaryWriteStream interface
 *  without owning or copying the underlying storage. */
class ONNX_LIGHT_PROTO_API BorrowedWriteStream : public BinaryWriteStream {
public:
  /** Initializes a write stream that borrows *size* bytes starting at *data*.
   *  The caller must ensure the buffer outlives this stream. */
  explicit inline BorrowedWriteStream(const uint8_t *data, int64_t size)
      : BinaryWriteStream(), data_(data), size_(size) {}
  virtual void write_raw_bytes(const uint8_t *data, offset_t n_bytes) override;
  /** Returns the number of bytes in the borrowed buffer. */
  virtual int64_t size() const override { return size_; }
  /** Returns a pointer to the beginning of the borrowed buffer. */
  virtual const uint8_t *data() const override { return data_; }

protected:
  /** Non-owning pointer to the backing byte buffer. */
  const uint8_t *data_;
  /** Total number of bytes in the borrowed buffer. */
  int64_t size_;
};

/** Write stream that forwards its bytes to a raw file descriptor.
 *  Implements the BinaryWriteStream interface plus the protobuf
 *  ZeroCopyOutputStream methods (Next / BackUp / ByteCount / Flush / Close), so
 *  it can back google::protobuf::io::FileOutputStream as a pure alias.
 *  Unlike the previous compat stub this performs real platform writes. */
class ONNX_LIGHT_PROTO_API FdWriteStream : public BinaryWriteStream {
public:
  /** Initializes a write stream over the open file descriptor *fd*. */
  explicit inline FdWriteStream(int fd) : BinaryWriteStream(), fd_(fd), used_(0), written_(0) {}
  /** Initializes a write stream over *fd* with an ignored block-size hint
   *  (kept for protobuf API compatibility with FileOutputStream). */
  inline FdWriteStream(int fd, int /*block_size*/) : FdWriteStream(fd) {}
  inline ~FdWriteStream() override { Flush(); }
  virtual void write_raw_bytes(const uint8_t *data, offset_t n_bytes) override;
  /** Returns the number of bytes produced so far (written plus pending). */
  virtual int64_t size() const override { return written_ + static_cast<int64_t>(used_); }
  /** Returns nullptr; fd-backed streams do not expose an in-memory buffer. */
  virtual const uint8_t *data() const override { return nullptr; }

  // ZeroCopyOutputStream-compatible interface (see BinaryWriteStream).
  /** Flushes any pending bytes and hands out the internal block buffer. */
  virtual bool Next(void **data, int *size) override {
    Flush();
    *data = buffer_;
    *size = static_cast<int>(sizeof(buffer_));
    used_ = sizeof(buffer_);
    return true;
  }
  /** Returns the last *count* bytes handed out by Next() that were not written. */
  virtual void BackUp(int count) override { used_ -= static_cast<size_t>(count); }
  /** Returns the number of bytes produced so far (written plus pending). */
  virtual int64_t ByteCount() const override { return written_ + static_cast<int64_t>(used_); }
  /** Writes any pending buffered bytes to the file descriptor. */
  bool Flush();
  /** Flushes and returns true; the descriptor itself is not closed. */
  inline bool Close() { return Flush(); }
  /** No-op for protobuf FileOutputStream compatibility. */
  inline void SetCloseOnDelete(bool) {}
  /** Returns 0; onnx-light throws on I/O errors rather than setting errno. */
  inline int GetErrno() const { return 0; }

protected:
  /** File descriptor the bytes are written to (not owned). */
  int fd_;
  /** Scratch buffer backing the current Next() block. */
  char buffer_[4096];
  /** Number of valid bytes currently pending in buffer_. */
  size_t used_;
  /** Number of bytes already written to the descriptor. */
  int64_t written_;
};

/** Read stream that reads bytes from a raw file descriptor.
 *  Provides the ZeroCopyInputStream-compatible interface so it can back
 *  google::protobuf::io::FileInputStream as a pure alias. */
/** Buffered input stream over a file descriptor that also implements
 *  the full BinaryStream interface.  This allows it to be passed directly to
 *  ParseFromZeroCopyStream(BinaryStream*) without loading the entire file into
 *  memory first. Non-seekable descriptors use buffered reads and discover their
 *  bound at EOF. */
class ONNX_LIGHT_PROTO_API FdReadStream : public BinaryStream {
public:
  /** Initializes a read stream over the open file descriptor *fd*.
   *  \p block_size is the internal buffer size used for reads, or zero to select
   *  a bounded size based on the remaining input. */
  explicit FdReadStream(int fd, int block_size = 0);
  ~FdReadStream() override;

  // --- BinaryStream pure virtual overrides ---

  /** Decodes the next base-128 varint as an unsigned 64-bit integer. */
  virtual uint64_t next_uint64() override;
  /** Raises an exception if fewer than *len* bytes remain before the current limit. */
  virtual void CanRead(uint64_t len, const char *msg) override;
  /** Returns true while buffered or descriptor bytes remain before the active limit. */
  virtual bool NotEnd() const override;
  /** Returns the current byte offset from stream construction (bytes consumed). */
  virtual offset_t tell() const override { return pos_; }
  /** Returns the effective end of the stream (file size or active sub-limit). */
  virtual int64_t size() const override { return limit_; }
  /** Returns a short human-readable excerpt around the current position. */
  virtual std::string tell_around() const override;
  /** Reads *n_bytes* into *pre_allocated_buffer*, or -- when *pre_allocated_buffer*
   *  is nullptr -- into a small heap block owned by this stream (see owned_blocks_)
   *  whose pointer stays valid for the lifetime of this FdReadStream. This supports
   *  the RefString/String zero-copy read path (BinaryStream::next_string(),
   *  next_packed_element()) used for scalar/string field values: FdReadStream's own
   *  4KB rotating buffer_ is overwritten by every Next() call and cannot be handed
   *  out as a stable pointer, but a short-lived owned copy is fine since ONNX
   *  messages hold RefStrings/spans only as long as the source stream is alive. */
  virtual const uint8_t *read_bytes(offset_t n_bytes, uint8_t *pre_allocated_buffer) override;
  /** Advances by *n_bytes*, consuming buffered bytes before seeking on regular files.
   *  Falls back to buffered reads for nonseekable descriptors. */
  virtual void skip_bytes(offset_t n_bytes) override;
  /** Returns false: fd streams do not support zero-copy pointer-into-buffer mode. */
  virtual bool CanNoCopy() const override { return false; }
  /** Returns the number of bytes consumed, including bytes skipped by seeking. */
  virtual int64_t ByteCount() const override {
    return total_read_ - static_cast<int64_t>(available_);
  }

  // --- ZeroCopyInputStream (override BinaryStream::Next / BackUp) ---

  /** Hands out a pointer into the next chunk of unread data.
   *  Returns false when EOF or an error is reached. */
  virtual bool Next(const void **data, int *size) override;
  /** Returns the last *count* bytes handed out by Next() that were not consumed. */
  virtual void BackUp(int count) override;

  // --- protobuf compat helpers ---

  /** Skips forward by *count* bytes.  Returns false if EOF is reached first. */
  bool Skip(int count);
  /** No-op: onnx-light does not close the fd on delete. */
  inline void SetCloseOnDelete(bool) {}
  /** No-op placeholder; the fd is managed by the caller. */
  inline bool Close() { return true; }
  /** Returns 0; onnx-light throws on I/O errors rather than setting errno. */
  inline int GetErrno() const { return 0; }
  /** Returns true when the descriptor reported a read error. */
  inline bool failed() const { return failed_; }

protected:
  virtual void LimitTo(uint64_t len) override { limit_ = static_cast<int64_t>(len); }

  /** Computes the remaining byte count from the current fd position to the file end.
   *  Returns INT64_MAX when the descriptor cannot report a seekable file size.
   *  Uses native Windows handles to avoid unsafe CRT position probes. */
  static int64_t InitLimit(int fd) noexcept;
  /** Selects a bounded read buffer from the known remaining input size. */
  static int AdaptiveBlockSize(int64_t limit) noexcept;
  /** Fills the internal buffer when it has no unread bytes. */
  bool EnsureAvailable() const;

private:
  /** Skips a validated forward distance, returning false on EOF or a read error. */
#if !defined(_WIN32) && (defined(__GNUC__) || defined(__clang__))
  __attribute__((visibility("hidden")))
#endif
  bool SkipForward(int64_t remaining);

protected:
  int fd_;
  int block_size_;
  char *buffer_;
  mutable int available_;
  mutable int position_;
  int last_returned_;
  mutable int64_t total_read_;
  /** Logical read position shared by the BinaryStream and zero-copy interfaces. */
  int64_t pos_;
  /** Effective end position: file-remaining-bytes at construction, or an active sub-limit. */
  int64_t limit_;
  /** Set to true by Next() when ::read() returns ≤ 0 (end-of-file or error). */
  mutable bool eof_;
  /** Set to true when the descriptor reports a read error rather than clean EOF. */
  mutable bool failed_;
  /** Owned copies handed out by read_bytes(n, nullptr) (the RefString/scalar zero-copy
   *  path). Kept alive for the lifetime of this stream since those callers only hold a
   *  non-owning pointer/RefString into the returned block. */
  std::vector<std::unique_ptr<uint8_t[]>> owned_blocks_;
};

} // namespace utils
} // namespace ONNX_LIGHT_NAMESPACE
