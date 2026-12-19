#pragma once

#include "binary_stream.h"
#include "thread_pool.h"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <istream>
#include <iterator>
#include <ostream>

namespace ONNX_LIGHT_NAMESPACE {

namespace utils {

/** Maps an entire file into read-only virtual memory and returns a shared_ptr<uint8_t>
 *  whose deleter unmaps the region. On POSIX, mmap(MAP_PRIVATE|PROT_READ) is used;
 *  on Windows, CreateFileMapping + MapViewOfFile.
 *  Returns an empty shared_ptr when *file_size* is 0.
 *  The mapped base address is page-aligned and therefore satisfies any typical
 *  tensor alignment requirement (16 / 32 / 64 bytes) when combined with an
 *  aligned file offset. */
std::shared_ptr<uint8_t> mmap_file_as_shared_ptr(const std::string &file_path, int64_t file_size);

/** Validates that *candidate_path* is not a symlink, resolves inside *base_dir*, and has
 *  no more than one hard link, before it is opened, mapped, or read as external tensor
 *  data. Throws (EXT_ENFORCE/EXT_THROW) on any violation: a symlink, a path that
 *  canonicalizes outside *base_dir*, or a file with additional hard links. */
void validate_external_weights_read_path(const std::filesystem::path &candidate_path,
                                         const std::filesystem::path &base_dir);

/** Binary reader backed by a memory-mapped file.
 *  Inherits all in-memory parsing fast paths from StringStream and adds
 *  ownership of the mmap region via a shared_ptr so the mapping stays alive
 *  as long as this stream (or any borrowed ByteSpan that captured the owner)
 *  is in use.  Use this in place of FileStream for single-file loads to avoid
 *  the double-buffered ifstream-then-read_buf path: the OS page cache is
 *  exposed directly as contiguous memory, eliminating per-byte std::ifstream
 *  bookkeeping and the seek-to-invalidate sequences triggered by large
 *  payload reads. */
class ONNX_LIGHT_PROTO_API MmapFileStream : public StringStream {
public:
  /** Maps the file at *file_path* and exposes its contents as a binary stream. */
  explicit MmapFileStream(const std::string &file_path);
  ~MmapFileStream() override;
  /** Pins a securely opened source before deferred parsing starts. */
  void PinDeferredSource();
  /** Returns the descriptor pinned for deferred parsing. */
  const std::shared_ptr<int> &deferred_file() const { return deferred_file_; }
  /** Returns the path of the mapped file. */
  inline const std::string &file_path() const { return file_path_; }
  /** Returns the shared_ptr that keeps the mmap region alive.
   *  Borrowed ByteSpans can capture this pointer so the mapping survives the
   *  stream's destruction, mirroring how TwoFilesStream tracks external
   *  weights buffers. */
  inline const std::shared_ptr<uint8_t> &mmap_owner() const { return mmap_; }
  /** Returns the mmap ownership token so borrowed ByteSpans keep the mapping alive.
   *  This makes zero-copy parsing (``no_copy``) safe on a single-file model: every tensor
   *  borrows a view into the mapped file and retains this pointer, so the mapping survives
   *  the stream's destruction. */
  inline std::shared_ptr<void> zero_copy_owner() const override { return mmap_; }

protected:
  /** Absolute path of the mapped file. */
  std::string file_path_;
  /** Shared ownership of the mmap region; munmap fires when the last reference dies. */
  std::shared_ptr<uint8_t> mmap_;
  std::shared_ptr<int> deferred_file_;
};

////////
// files
////////

/** Binary writer that persists bytes to a file.
 *  Uses an internal std::ofstream with an optional 4096-byte write buffer.
 *  Also supports parallel offset-based writes via an internal thread pool
 *  after the file has been pre-allocated with pre_allocate(). */
class ONNX_LIGHT_PROTO_API FileWriteStream : public BinaryWriteStream {
  friend class TwoFilesWriteStream;

  FileWriteStream(const std::string &file_path, std::shared_ptr<int> file, bool truncate);

public:
  /** Opens the file at *file_path* for writing (creates or truncates). */
  explicit FileWriteStream(const std::string &file_path);
  /** Truncates and writes through an already verified external-data file. */
  FileWriteStream(const std::string &file_path, std::shared_ptr<int> file);
  /** Returns the retained external-data file, or an empty pointer for normal model files. */
  const std::shared_ptr<int> &external_file() const { return external_file_; }
  virtual void write_raw_bytes(const uint8_t *data, offset_t n_bytes) override;
  /** Returns the number of bytes written so far. */
  virtual int64_t size() const override;
  /** Returns nullptr; file-backed streams do not expose an in-memory buffer. */
  virtual const uint8_t *data() const override;
  /** Returns the path of the file this stream writes to. */
  inline const std::string &file_path() const { return file_path_; }
  /** Returns true once StartThreadPool() has been called and is still active. */
  virtual bool HasParallelizationStarted() const override { return thread_pool_.IsStarted(); }
  virtual void StartThreadPool(size_t n_threads) override;
  virtual void WriteDelayedBlock(DelayedWriteBlock &block) override;
  virtual void WaitForDelayedBlock() override;
  /** Pre-allocates the file to *total_bytes* by seeking and writing a zero at the last position.
   *  Flushes immediately so the ofstream buffer is clear before parallel tasks write concurrently.
   */
  void pre_allocate(int64_t total_bytes);
  /** Writes *n_bytes* from *data* at the given random-access *offset*, seeking the stream's own
   *  already-open ``file_stream_`` first instead of opening a new file handle. Only safe to call
   *  from the single thread that owns this stream (no internal locking): used for below-threshold
   *  writes that skip the thread pool and therefore never run concurrently with another writer
   *  of this same stream. */
  void write_raw_bytes_at_offset(const uint8_t *data, offset_t n_bytes, int64_t offset);

protected:
  /** Absolute path of the destination file. */
  std::string file_path_;
  /** Underlying output stream used for sequential writes. */
  std::ofstream file_stream_;
  std::shared_ptr<int> external_file_;
  /** Running count of bytes written to the file. */
  uint64_t written_bytes_;
  /** Thread pool used for parallel block writes. */
  ThreadPool thread_pool_;
};

class TwoFilesStream;

/** Binary reader that streams bytes from a file.
 *  Uses a 4096-byte read-ahead buffer (read_buf_) so that sequential varint
 *  decoding does not issue a system call per byte.  Supports optional parallel
 *  block reads via an internal thread pool. */
class ONNX_LIGHT_PROTO_API FileStream : public BinaryStream {
  friend class TwoFilesStream;

public:
  /** Opens the file at *file_path* for reading. */
  explicit FileStream(const std::string &file_path);
  /** Reads through an already verified external-data file.
   *  Uses ordinary model-file I/O when *file* is empty. */
  FileStream(const std::string &file_path, std::shared_ptr<int> file);
  /** Returns the retained external-data file, or an empty pointer for normal model files. */
  const std::shared_ptr<int> &external_file() const { return external_file_; }
  virtual ~FileStream();
  /** Maps a securely pinned descriptor for deferred metadata reads without payload read-ahead. */
  void PinDeferredSource();
  /** Returns the path of the file this stream reads from. */
  inline const std::string &file_path() const { return file_path_; }
  virtual void CanRead(uint64_t len, const char *msg) override;
  virtual uint64_t next_uint64() override;
  virtual const uint8_t *read_bytes(offset_t n_bytes,
                                    uint8_t *pre_allocated_buffer = nullptr) override;
  virtual void skip_bytes(offset_t n_bytes) override;
  /**
   * This is a dangerous zone. StreamStream points to the buffer_.data().
   * buffer_ changes every time new bytes are read from the file.
   * So unlock() must be called or this class raises an exception.
   */
  virtual bool NotEnd() const override;
  /** Returns the current byte offset from the beginning of the file. */
  virtual offset_t tell() const override;
  virtual std::string tell_around() const override;
  /** Returns true if the underlying file stream is open. */
  virtual bool is_open() const;
  /** Returns the total number of bytes in the file. */
  virtual int64_t size() const override { return size_; }

  // parallelization of big blocks.
  /** Returns true once StartThreadPool() has been called and is still active. */
  virtual bool HasParallelizationStarted() const override { return thread_pool_.IsStarted(); }
  virtual void StartThreadPool(size_t n_threads) override;
  virtual void ReadDelayedBlock(DelayedBlock &block) override;
  virtual void WaitForDelayedBlock() override;
  /** Returns the sum of the sizes of every block submitted via ReadDelayedBlock since the last
   *  StartThreadPool() call; covers both this stream and TwoFilesStream (which reuses blocks_
   *  for both the primary and weights substream). */
  virtual int64_t TotalDelayedBlockBytes() const override;

protected:
  virtual void LimitTo(uint64_t len) override;

  /** Fills the read-ahead buffer from the current file position. */
  void _fill_read_buffer();
  /** Seeks the underlying file stream back to tell() and clears the buffer.
   *  Must be called before any direct file_stream_ seek or non-buffered read. */
  void _invalidate_read_buffer();

protected:
  /** Prevents concurrent access while a sub-stream is locked to a region. */
  bool lock_;
  /** Absolute path of the source file. */
  std::string file_path_;
  /** Underlying input stream used for file I/O. */
  std::ifstream file_stream_;
  std::shared_ptr<int> external_file_;
  /** Owns the pinned mapping used for deferred metadata reads. */
  std::shared_ptr<uint8_t> deferred_mapping_;
  offset_t external_position_ = 0;
#if !defined(_WIN32)
  /** POSIX file descriptor used for pread-based parallel reads on non-Windows platforms. */
  int file_descriptor_ = -1;
#endif
  /** Total size of the file in bytes. */
  int64_t size_;
  /** Scratch buffer used to hold bytes read for a single non-buffered read_bytes() call. */
  std::vector<uint8_t> buffer_;
  // parallelization
  /** List of blocks scheduled for parallel asynchronous processing. */
  std::vector<DelayedBlock> blocks_;
  /** Thread pool used for parallel block reads. */
  ThreadPool thread_pool_;

  // Read-ahead buffer for fast sequential varint/byte parsing.
  // Buffers up to READ_BUF_SIZE bytes so that next_uint64() can
  // read single bytes without calling file_stream_.read() each time.
  static constexpr size_t READ_BUF_SIZE = 4096;
  /** Circular read-ahead buffer of up to READ_BUF_SIZE bytes. */
  std::vector<uint8_t> read_buf_;
  /** Current read index within read_buf_. */
  size_t read_buf_pos_ = 0;
  /** One-past-last valid index within read_buf_. */
  size_t read_buf_end_ = 0;
};

//////////////////////////////
// Stream for external weights
//////////////////////////////

/** Two-file writer for external ONNX tensor data.
 *  Buffers the model protobuf structure in memory (main_buf_) and flushes it
 *  to the primary file in a single write via FlushMainToFile().  Tensor weight
 *  data is streamed directly to a separate weights file.  This separates the
 *  two I/O streams so the OS can coalesce writes efficiently and avoids the
 *  overhead of many small writes to the main file.
 *  Supports parallel offset-based writes to the weights file via
 *  StartWriteThreadPool(). */
class ONNX_LIGHT_PROTO_API TwoFilesWriteStream : public FileWriteStream {
  enum class WeightsMode { kTruncate, kOverwrite };

  TwoFilesWriteStream(const std::string &file_path, const std::string &weights_file,
                      WeightsMode mode);

public:
  /** Opens *file_path* for protobuf data and *weights_file* for weight data. */
  explicit TwoFilesWriteStream(const std::string &file_path, const std::string &weights_file);
  /** Serializes a model and its external weights, reusing the verified weights file in place
   *  when its entire contents can be overwritten. Returns false if the size limit is exceeded.
   *  As with the stream constructor, the output files are not transactional. */
  static bool SerializeModel(ModelProto &model, const std::string &file_path,
                             const std::string &weights_file, SerializeOptions &options);
  /** Returns the path of the separate weights file. */
  inline const std::string &weights_file_path() const { return weights_stream_.file_path(); }
  /** Selects the active external weights location for subsequent tensor raw-data writes. */
  void set_active_weights_location(const std::string &location);
  /** Returns true; this stream routes tensor data to a separate weights file. */
  virtual bool ExternalWeights() const override { return true; }
  /** Appends *n_bytes* bytes starting at *data* to the weights file. */
  virtual void write_raw_bytes_in_second_stream(const uint8_t *data, offset_t n_bytes) override;
  /** Appends *n_bytes* bytes to the weights file designated by *location*. */
  virtual void write_raw_bytes_in_second_stream(const uint8_t *data, offset_t n_bytes,
                                                const std::string &location) override;
  /** Returns the number of bytes written to the weights file so far. */
  virtual int64_t weights_size() const override;
  /** Returns the number of bytes written so far for one weights location. */
  int64_t weights_size(const std::string &location) const;
  /** Returns the number of bytes written so far for one weights location. */
  virtual int64_t weights_size_for_location(const std::string &location) const override;

  /** Sets the planned length of the weights file, growing it if needed outside full overwrites.
   *  Must be called before StartWriteThreadPool. */
  void pre_allocate_weights(int64_t total_bytes);

  /** Pre-allocates the weights file associated with *location* to *total_bytes*.
   *  If *location* refers to the default weights file, behaves like
   *  ``pre_allocate_weights(total_bytes)``.  Otherwise creates the matching extra
   *  ``FileWriteStream`` (if not already created) and pre-allocates it.
   *  Must be called before StartWriteThreadPool. */
  void pre_allocate_weights(const std::string &location, int64_t total_bytes);

  /** Starts a thread pool of *n_threads* workers for parallel offset-based writes.
   *  After this call write_raw_bytes_in_second_stream submits writes asynchronously. */
  void StartWriteThreadPool(int32_t n_threads);

  /** Sets the minimum block size (bytes) a single second-stream write must reach to be
   *  submitted to the write thread pool once parallel writing has started; writes below this
   *  threshold are written on the calling thread to avoid thread-pool overhead. Defaults to
   *  ``0`` (always parallel once ``StartWriteThreadPool`` has been called). May be called
   *  before or after ``StartWriteThreadPool``. */
  inline void SetMinParallelBlockSize(int64_t n_bytes) { min_parallel_block_size_ = n_bytes; }

  /** Blocks until all pending write tasks have completed and stops the thread pool. */
  void WaitForWriteCompletion();

  /** Flushes the in-memory main-file buffer to disk in a single write.
   *  Must be called after all serialization is complete (after WaitForWriteCompletion). */
  void FlushMainToFile();

  // Redirect main-content writes to the in-memory buffer so the two file
  // streams are kept separate and can be flushed independently.

  /** Writes *n_bytes* bytes from *data* into the in-memory main-content buffer.
   *  Overrides the base file write so that the two output files are kept
   *  separate and can be flushed independently. */
  virtual void write_raw_bytes(const uint8_t *data, offset_t n_bytes) override;
  /** Returns the number of bytes accumulated in the main-content buffer so far. */
  virtual int64_t size() const override;
  /** Does nothing: the main-content buffer grows dynamically and does not need
   *  thread-pool parallelism because all large tensor writes go to the weights
   *  stream. */
  virtual void StartThreadPool(size_t) override {}
  /** Returns false because no parallel writes are submitted for the main-content buffer. */
  virtual bool HasParallelizationStarted() const override { return false; }
  /** Throws unconditionally: main-content writes are sequential and this path is unreachable. */
  virtual void WriteDelayedBlock(DelayedWriteBlock &block) override;
  /** Does nothing because no delayed writes are outstanding for the main-content buffer. */
  virtual void WaitForDelayedBlock() override {}

protected:
  /** In-memory buffer that accumulates the main .onnx structure bytes.
   *  Flushed to the primary file in one shot by FlushMainToFile(). */
  StringWriteStream main_buf_;
  /** Writer for the separate weights file. */
  FileWriteStream weights_stream_;
  /** Additional writers when external_data.location points to multiple files. */
  std::unordered_map<std::string, std::unique_ptr<FileWriteStream>> extra_weights_streams_;
  /** Rejects differently cased names that may refer to an already-open weights file. */
  void reject_case_aliased_weights_location(const std::string &location) const;
  /** Active external location used by the current tensor raw-data write. */
  std::string active_weights_location_;
  /** Relative location key associated with the default weights stream. */
  std::string default_weights_location_;

  // Parallel-write state
  /** Set to true once StartWriteThreadPool() has been called. */
  bool parallel_write_ = false;
  /** Set for complete overwrites of a single default weights file. */
  bool overwrite_weights_ = false;
  /** Tracks the sequential write position for offset validation during parallel writes. */
  int64_t virtual_write_pos_ = 0;
  /** Per-location virtual write positions for parallel writes to extra weights files.
   *  Key is the relative location string (the same value used in external_data.location). */
  std::unordered_map<std::string, int64_t> extra_virtual_write_pos_;
  /** Thread pool used for parallel writes to the weights file. */
  ThreadPool write_thread_pool_;
  /** Minimum block size (bytes) required for a write to be submitted to
   *  write_thread_pool_ instead of being written inline. See SetMinParallelBlockSize. */
  int64_t min_parallel_block_size_ = 0;
};

/** Two-file reader for ONNX models with external tensor data.
 *  Reads the model protobuf from a primary file (inherited from FileStream)
 *  and tensor weight data from a separate weights file on demand. */
class ONNX_LIGHT_PROTO_API TwoFilesStream : public FileStream {
public:
  struct SharedWeightsBuffer {
    std::shared_ptr<uint8_t> data;
    int64_t size = 0;
    size_t alignment = 0;
  };

  /** Opens *file_path* for protobuf data and *weights_file* for weight data.
   *  When both paths name the model itself, weights-source validation is deferred until
   *  external bytes are read, allowing linked models to serve as discovery placeholders.
   *  When *use_mmap_weights* is true, ``file_load_mode=MMAP`` keeps a single model-owned
   *  memory map of each weights file and every ``TensorProto`` borrows a zero-copy view into
   *  it (as if ``no_copy`` were set for the weights), instead of copying the bytes through a
   *  buffered ``std::ifstream``. The borrowed views retain a shared_ptr to the mapping, so it
   *  outlives the stream. The flag is fixed at construction and not meant to change afterwards. */
  explicit TwoFilesStream(const std::string &file_path, const std::string &weights_file,
                          bool use_mmap_weights = false);
  /** Returns the path of the separate weights file. */
  inline const std::string &weights_file_path() const { return weights_stream_.file_path(); }
  /** Selects the active external weights location for subsequent reads. */
  void set_active_weights_location(const std::string &location);
  /** Returns true when tensors borrow a zero-copy view of a memory-mapped weights file. */
  inline bool use_mmap_weights() const { return use_mmap_weights_; }
  /** Returns true when the active location is the default weights file. */
  bool using_default_weights_location() const;
  /** Returns the current byte offset within the weights file. */
  inline uint64_t weights_tell() const { return weights_stream_.tell(); }
  /** Returns true; this stream reads tensor data from a separate weights file. */
  virtual bool ExternalWeights() const override { return true; }
  /** Reads *n_bytes* from the weights file at the given *offset* (or sequentially if -1)
   *  into *pre_allocated_buffer*. */
  virtual void read_bytes_from_weights_stream(offset_t n_bytes,
                                              uint8_t *pre_allocated_buffer = nullptr,
                                              offset_t offset = -1);
  /** Loads one external weights file once, then returns a shared borrowed view into it. */
  const uint8_t *borrow_weights_bytes(const std::string &location, offset_t offset,
                                      offset_t n_bytes, size_t alignment,
                                      std::shared_ptr<void> &owner);
  virtual void ReadDelayedBlock(DelayedBlock &block) override;
  /** Returns the total number of bytes in the weights file. */
  virtual int64_t weights_size() const { return weights_stream_.size(); }
  /** Returns the total number of bytes in one weights file. */
  int64_t weights_size(const std::string &location) const;

protected:
  FileStream &active_weights_stream();
  const FileStream &active_weights_stream() const;
  SharedWeightsBuffer &ensure_shared_weights_buffer(const std::string &location, size_t alignment);
  /** Reader for the separate weights file. */
  FileStream weights_stream_;
  /** Additional readers when external_data.location points to multiple files. */
  std::unordered_map<std::string, std::unique_ptr<FileStream>> extra_weights_streams_;
  /** Shared file buffers used by no-copy external-data loading. */
  std::unordered_map<std::string, SharedWeightsBuffer> shared_weights_buffers_;
  /** Active external location used by the current tensor read. */
  std::string active_weights_location_;
  /** Relative location key associated with the default weights stream. */
  std::string default_weights_location_;
  /** Caches validation of the default source, including a discovery placeholder used as weights. */
  bool default_weights_validated_ = false;
  /** Maps object pointers to their byte offsets in the weights file. */
  std::unordered_map<const void *, uint64_t> position_cache_;
  /** When true, ``file_load_mode=MMAP`` makes each weights-file tensor borrow a zero-copy
   *  view of a model-owned memory map (see the constructor). Set once during construction;
   *  not meant to change after reading has started. */
  bool use_mmap_weights_;
};

///////////////////////////////////////////////////////////////////////////////
// protobuf ZeroCopy adapter streams
///////////////////////////////////////////////////////////////////////////////

/** In-memory write stream whose bytes are appended to a caller-owned std::string.
 *  Implements the full BinaryWriteStream interface plus the protobuf
 *  ZeroCopyOutputStream methods (Next / BackUp / ByteCount), so it can back
 *  google::protobuf::io::StringOutputStream as a pure alias. */
class ONNX_LIGHT_PROTO_API StdStringWriteStream : public BinaryWriteStream {
public:
  /** Initializes a write stream that appends to *target*.
   *  The caller must ensure *target* outlives this stream. */
  explicit inline StdStringWriteStream(std::string *target)
      : BinaryWriteStream(), target_(target) {}
  virtual void write_raw_bytes(const uint8_t *data, offset_t n_bytes) override {
    target_->append(reinterpret_cast<const char *>(data), static_cast<size_t>(n_bytes));
  }
  /** Returns the number of bytes currently held by the target string. */
  virtual int64_t size() const override { return static_cast<int64_t>(target_->size()); }
  /** Returns a pointer to the beginning of the target string's storage. */
  virtual const uint8_t *data() const override {
    return reinterpret_cast<const uint8_t *>(target_->data());
  }

  // ZeroCopyOutputStream-compatible interface (see BinaryWriteStream).
  /** Grows the target string by a chunk and returns a writable block at its
   *  former end; the string size is advanced past that block. */
  virtual bool Next(void **data, int *size) override {
    size_t old_size = target_->size();
    size_t new_size = old_size + 1024;
    target_->resize(new_size);
    *data = &(*target_)[old_size];
    *size = static_cast<int>(new_size - old_size);
    return true;
  }
  /** Trims the last *count* bytes handed out by the previous Next(). */
  virtual void BackUp(int count) override {
    target_->resize(target_->size() - static_cast<size_t>(count));
  }
  /** Returns the number of bytes produced so far (target string size). */
  virtual int64_t ByteCount() const override { return static_cast<int64_t>(target_->size()); }

protected:
  /** Non-owning pointer to the destination string. */
  std::string *target_;
};

/** In-memory reader that owns a full copy of a std::istream's contents.
 *  The whole stream is drained into an owned std::string in the constructor and
 *  exposed through StringStream's zero-copy read interface, so it can back
 *  google::protobuf::io::IstreamInputStream as a pure alias. */
class ONNX_LIGHT_PROTO_API IstreamStream : public StringStream {
public:
  /** Reads the entire contents of *stream* into an owned buffer.
   *  *block_size* is accepted for protobuf API compatibility but ignored. */
  explicit inline IstreamStream(std::istream *stream, int block_size = 4096) : StringStream() {
    (void)block_size;
    owned_.assign(std::istreambuf_iterator<char>(*stream), std::istreambuf_iterator<char>());
    Setup(reinterpret_cast<const uint8_t *>(owned_.data()), static_cast<int64_t>(owned_.size()));
  }
  ~IstreamStream() override;

protected:
  /** Owned copy of the source stream's bytes; keeps data_ valid for the stream's life. */
  std::string owned_;
};

/** Write stream that forwards its bytes to a std::ostream.
 *  Implements the BinaryWriteStream interface plus the protobuf
 *  ZeroCopyOutputStream methods (Next / BackUp / ByteCount / Flush), so it can
 *  back google::protobuf::io::OstreamOutputStream as a pure alias. */
class ONNX_LIGHT_PROTO_API OstreamWriteStream : public BinaryWriteStream {
public:
  /** Initializes a write stream that writes to *stream* using *block_size* chunks. */
  explicit inline OstreamWriteStream(std::ostream *stream, int block_size = 4096)
      : BinaryWriteStream(), stream_(stream), block_size_(block_size),
        buffer_(static_cast<size_t>(block_size)), used_(0), written_(0) {}
  inline ~OstreamWriteStream() override { Flush(); }
  virtual void write_raw_bytes(const uint8_t *data, offset_t n_bytes) override {
    Flush();
    stream_->write(reinterpret_cast<const char *>(data), static_cast<std::streamsize>(n_bytes));
    written_ += static_cast<int64_t>(n_bytes);
  }
  /** Returns the number of bytes produced so far (flushed plus pending). */
  virtual int64_t size() const override { return written_ + static_cast<int64_t>(used_); }
  /** Returns nullptr; ostream-backed streams do not expose an in-memory buffer. */
  virtual const uint8_t *data() const override { return nullptr; }

  // ZeroCopyOutputStream-compatible interface (see BinaryWriteStream).
  /** Flushes any pending bytes and hands out the internal block buffer. */
  virtual bool Next(void **data, int *size) override {
    Flush();
    *data = buffer_.data();
    *size = block_size_;
    used_ = block_size_;
    return true;
  }
  /** Returns the last *count* bytes handed out by Next() that were not written. */
  virtual void BackUp(int count) override { used_ -= count; }
  /** Returns the number of bytes produced so far (flushed plus pending). */
  virtual int64_t ByteCount() const override { return written_ + static_cast<int64_t>(used_); }
  /** Writes any pending buffered bytes to the underlying ostream. */
  inline bool Flush() {
    if (used_ > 0) {
      stream_->write(buffer_.data(), used_);
      written_ += static_cast<int64_t>(used_);
      used_ = 0;
    }
    return stream_->good();
  }

protected:
  /** Non-owning pointer to the destination stream. */
  std::ostream *stream_;
  /** Size of each block handed out by Next(). */
  int block_size_;
  /** Scratch buffer backing the current Next() block. */
  std::vector<char> buffer_;
  /** Number of valid bytes currently pending in buffer_. */
  int used_;
  /** Number of bytes already flushed to the ostream. */
  int64_t written_;
};

/** Minimal coded input stream wrapping a BinaryStream, providing the protobuf
 *  total-bytes-limit accessors so it can back google::protobuf::io::CodedInputStream.
 *  Accepts any BinaryStream subclass (StringStream, FdReadStream, etc.). */
class CodedInputStream {
public:
  /** Opaque type returned by PushLimit / consumed by PopLimit. */
  using Limit = int;

  /** Wraps *input* with a default total-bytes limit of INT32_MAX. */
  explicit inline CodedInputStream(BinaryStream *input)
      : input_(input), limit_(0x7FFFFFFF), position_(0) {}
  /** Sets the maximum number of bytes that may be read. */
  inline void SetTotalBytesLimit(int total_bytes_limit) { limit_ = total_bytes_limit; }
  /** Returns the configured total-bytes limit. */
  inline int TotalBytesLimit() const { return limit_; }
  /** Returns the current read position (bytes consumed so far). */
  inline int CurrentPosition() const { return position_; }

  /** Reads a varint32 from the underlying stream.  Returns true on success. */
  inline bool ReadVarint32(uint32_t *value) {
    uint32_t result = 0;
    int shift = 0;
    for (;;) {
      uint8_t byte = 0;
      if (!ReadRaw(&byte, 1))
        return false;
      result |= static_cast<uint32_t>(byte & 0x7F) << shift;
      if ((byte & 0x80) == 0)
        break;
      shift += 7;
      if (shift >= 35)
        return false;
    }
    *value = result;
    return true;
  }

  /** Reads exactly *size* bytes into *buffer*.  Returns true on success. */
  inline bool ReadRaw(void *buffer, int size) {
    if (size <= 0)
      return size == 0;
    if (!input_)
      return false;
    const void *data = nullptr;
    int avail = 0;
    auto *dst = static_cast<char *>(buffer);
    int remaining = size;
    while (remaining > 0) {
      if (!input_->Next(&data, &avail))
        return false;
      int to_copy = (avail < remaining) ? avail : remaining;
      std::memcpy(dst, data, static_cast<size_t>(to_copy));
      dst += to_copy;
      remaining -= to_copy;
      if (to_copy < avail)
        input_->BackUp(avail - to_copy);
    }
    position_ += size;
    return true;
  }

  /** Skips *size* bytes.  Returns true on success. */
  inline bool Skip(int size) {
    if (size <= 0)
      return size == 0;
    if (!input_)
      return false;
    // Consume via Next/BackUp to stay compatible with all BinaryStream subclasses.
    int remaining = size;
    while (remaining > 0) {
      const void *data = nullptr;
      int avail = 0;
      if (!input_->Next(&data, &avail))
        return false;
      int consumed = (avail < remaining) ? avail : remaining;
      remaining -= consumed;
      if (consumed < avail)
        input_->BackUp(avail - consumed);
    }
    position_ += size;
    return true;
  }

  /** Saves the current limit and installs a new one.
   *  The new limit is CurrentPosition() + *byte_limit*.  Returns the previous limit. */
  inline Limit PushLimit(int byte_limit) {
    int old = limit_;
    limit_ = position_ + byte_limit;
    return old;
  }

  /** Restores a previous limit saved by PushLimit(). */
  inline void PopLimit(Limit old_limit) { limit_ = old_limit; }

  /** Returns true if the entire stream has been consumed (stub: always true). */
  inline bool ConsumedEntireMessage() const { return true; }

protected:
  /** Non-owning pointer to the wrapped input stream. */
  BinaryStream *input_;
  /** Configured maximum number of readable bytes. */
  int limit_;
  /** Current read position (bytes consumed). */
  int position_;
};

} // namespace utils
} // namespace ONNX_LIGHT_NAMESPACE
