// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "onnx_light_helpers.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <new>
#include <type_traits>
#include <utility>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

/**
 * DefaultInitAllocator — allocator that default-initialises elements.
 *
 * A drop-in ``std::allocator`` replacement whose only difference is that a
 * value-initialisation request with no arguments (as issued by
 * ``std::vector::resize(n)`` or ``std::vector(n)``) performs *default*
 * initialisation instead. For a trivially constructible element type such as
 * ``uint8_t`` this leaves the newly created bytes uninitialised rather than
 * zero-filling them, which avoids a needless ``memset`` when the buffer will be
 * fully overwritten (for example a kernel result). All other construction (with
 * explicit arguments) behaves exactly like ``std::allocator``.
 */
template <typename T, typename Allocator = std::allocator<T>>
class DefaultInitAllocator : public Allocator {
  using traits = std::allocator_traits<Allocator>;

public:
  template <typename U> struct rebind {
    using other = DefaultInitAllocator<U, typename traits::template rebind_alloc<U>>;
  };

  using Allocator::Allocator;
  DefaultInitAllocator() noexcept = default;

  template <typename U, typename A>
  explicit DefaultInitAllocator(const DefaultInitAllocator<U, A> &other) noexcept
      : Allocator(static_cast<const A &>(other)) {}

  /// Default-initialises (leaves uninitialised for scalars) instead of
  /// value-initialising.
  template <typename U>
  void construct(U *ptr) noexcept(std::is_nothrow_default_constructible_v<U>) {
    ::new (static_cast<void *>(ptr)) U;
  }

  /// Forwards all other constructions to the wrapped allocator unchanged.
  template <typename U, typename... Args> void construct(U *ptr, Args &&...args) {
    traits::construct(static_cast<Allocator &>(*this), ptr, std::forward<Args>(args)...);
  }
};

/// Byte storage that skips zero-initialisation on resize/allocation.
using RawByteBuffer = std::vector<uint8_t, DefaultInitAllocator<uint8_t>>;

/**
 * RawBuffer — an owned byte buffer equivalent to ``std::vector<uint8_t>``.
 *
 * Wraps a ``std::vector<uint8_t>`` (backed by :cpp:class:`DefaultInitAllocator`)
 * under a dedicated type name to make the ownership semantics of raw element
 * bytes explicit in the ``Tensor`` struct and to provide a natural extension
 * point should the storage strategy change in the future. Because the backing
 * allocator default-initialises, :cpp:func:`resize` and the size constructor
 * leave the fresh bytes uninitialised rather than zero-filling them.
 *
 * The full ``std::vector<uint8_t>`` interface subset needed by the codebase
 * is exposed: ``size``, ``empty``, ``data``, ``begin``/``end``, indexed
 * access, ``assign``, and ``resize``.  Implicit conversions to and from
 * ``std::vector<uint8_t>`` are provided for backward compatibility.
 */
struct RawBuffer {
  RawBuffer() = default;

  /// Constructs a buffer of ``n`` bytes whose contents are left uninitialised.
  explicit RawBuffer(size_t n) { storage_.resize(n); }

  RawBuffer(const std::vector<uint8_t> &v) : storage_(v.begin(), v.end()) {}
  // ``std::vector<uint8_t>`` uses the default allocator, so its storage cannot
  // be adopted by ``RawByteBuffer`` (different allocator type); this rvalue
  // overload therefore copies element-by-element like the const-ref one. It is
  // kept only for source compatibility with callers that pass an rvalue. Prefer
  // the ``RawByteBuffer&&`` overload below when a genuine move is wanted.
  RawBuffer(std::vector<uint8_t> &&v) : storage_(v.begin(), v.end()) {}
  RawBuffer(RawByteBuffer &&v) noexcept : storage_(std::move(v)) {}

  RawBuffer(const RawBuffer &) = default;
  RawBuffer(RawBuffer &&) noexcept = default;
  RawBuffer &operator=(const RawBuffer &) = default;
  RawBuffer &operator=(RawBuffer &&) noexcept = default;

  RawBuffer &operator=(const std::vector<uint8_t> &v) {
    storage_.assign(v.begin(), v.end());
    return *this;
  }

  // Copies rather than moves: ``std::vector<uint8_t>`` uses a different
  // allocator than ``RawByteBuffer``, so its storage cannot be adopted. Kept
  // for source compatibility with callers that assign from an rvalue.
  RawBuffer &operator=(std::vector<uint8_t> &&v) {
    storage_.assign(v.begin(), v.end());
    return *this;
  }

  /// Implicitly converts to ``std::vector<uint8_t>`` for backward compatibility.
  operator std::vector<uint8_t>() const { return {storage_.begin(), storage_.end()}; }

  bool operator==(const RawBuffer &other) const noexcept { return storage_ == other.storage_; }
  bool operator!=(const RawBuffer &other) const noexcept { return storage_ != other.storage_; }
  bool operator==(const std::vector<uint8_t> &v) const noexcept {
    return storage_.size() == v.size() && std::equal(storage_.begin(), storage_.end(), v.begin());
  }
  bool operator!=(const std::vector<uint8_t> &v) const noexcept { return !(*this == v); }

  size_t size() const noexcept { return storage_.size(); }
  size_t capacity() const noexcept { return storage_.capacity(); }
  bool empty() const noexcept { return storage_.empty(); }

  uint8_t *data() noexcept { return storage_.data(); }
  const uint8_t *data() const noexcept { return storage_.data(); }

  uint8_t &operator[](size_t i) noexcept { return storage_[i]; }
  const uint8_t &operator[](size_t i) const noexcept { return storage_[i]; }

  auto begin() noexcept { return storage_.begin(); }
  auto end() noexcept { return storage_.end(); }
  auto begin() const noexcept { return storage_.begin(); }
  auto end() const noexcept { return storage_.end(); }

  /// Moves the underlying byte storage out of the buffer, leaving it empty.
  ///
  /// Returns the owned :cpp:type:`RawByteBuffer` by move so callers can take
  /// ownership of the bytes (for example to hand them to NumPy through a
  /// DLPack-style capsule) without copying. After the call the buffer is
  /// empty (``size() == 0``).
  RawByteBuffer release() noexcept { return std::move(storage_); }

  /// Fills the buffer with ``count`` copies of ``value``, resizing as needed.
  void assign(size_t count, uint8_t value) { storage_.assign(count, value); }

  /// Replaces the buffer contents with the bytes from ``[first, last)``.
  template <typename InputIt> void assign(InputIt first, InputIt last) {
    storage_.assign(first, last);
  }

  /// Resizes the buffer to ``count`` bytes. Newly added bytes are left
  /// uninitialised (the backing allocator default-initialises), so callers must
  /// fully overwrite the buffer before reading it.
  void resize(size_t count) { storage_.resize(count); }

private:
  RawByteBuffer storage_;
};

class RawBufferAllocator;
class IOLease;

/**
 * Owns one allocator-backed raw buffer and returns it exactly once.
 *
 * The handle is move-only. Moving it transfers ownership without moving or
 * copying the payload. Destruction and :cpp:func:`Reset` return the buffer to
 * its allocator; an empty or moved-from handle is a no-op.
 *
 * A handle may instead own an :cpp:class:`IOLease` (see the lease-adopting
 * constructor). Such a handle keeps its owning :cpp:class:`IOArena` alive on
 * its own, so it may outlive the :cpp:class:`RuntimeContext` that produced it —
 * making it suitable for ownership by a cross-boundary consumer such as a NumPy
 * capsule. Its accessors describe the leased allocation exactly like a plain
 * allocator-backed handle, but :cpp:func:`Reset` returns the buffer through the
 * lease rather than the allocator interface.
 */
class AllocationHandle {
public:
  AllocationHandle() noexcept;
  AllocationHandle(RawBufferAllocator *owner, RawBuffer *buffer);
  /**
   * Adopts an :cpp:class:`IOLease` so the handle keeps its arena alive.
   *
   * @param owner  The :cpp:class:`IOArena` that produced ``lease`` (reported by
   *               :cpp:func:`owner`).
   * @param lease  A lease pinning the exported allocation. Its buffer, logical
   *               size, and retained capacity are captured by the handle.
   */
  AllocationHandle(RawBufferAllocator *owner, IOLease lease);
  ~AllocationHandle() {
    if (buffer_ != nullptr || lease_ != nullptr)
      Reset();
  }

  AllocationHandle(const AllocationHandle &) = delete;
  AllocationHandle &operator=(const AllocationHandle &) = delete;
  AllocationHandle(AllocationHandle &&other) noexcept
      : owner_(other.owner_), buffer_(other.buffer_), logical_size_(other.logical_size_),
        retained_capacity_(other.retained_capacity_), lease_(std::move(other.lease_)) {
    other.owner_ = nullptr;
    other.buffer_ = nullptr;
    other.logical_size_ = 0;
    other.retained_capacity_ = 0;
  }
  AllocationHandle &operator=(AllocationHandle &&other) noexcept {
    if (this == &other)
      return *this;
    if (buffer_ != nullptr || lease_ != nullptr)
      Reset();
    owner_ = other.owner_;
    buffer_ = other.buffer_;
    logical_size_ = other.logical_size_;
    retained_capacity_ = other.retained_capacity_;
    lease_ = std::move(other.lease_);
    other.owner_ = nullptr;
    other.buffer_ = nullptr;
    other.logical_size_ = 0;
    other.retained_capacity_ = 0;
    return *this;
  }

  /// Returns whether this handle owns an allocation.
  explicit operator bool() const noexcept { return buffer_ != nullptr; }

  /// Returns the owned buffer, or ``nullptr`` for an empty handle.
  RawBuffer *buffer() const noexcept { return buffer_; }

  /// Returns the allocator that owns the buffer, or ``nullptr`` when empty.
  RawBufferAllocator *owner() const noexcept { return owner_; }

  /// Returns the logical byte size captured when the handle was created.
  size_t logical_size() const noexcept { return logical_size_; }

  /// Returns the retained byte capacity captured when the handle was created.
  size_t retained_capacity() const noexcept { return retained_capacity_; }

  /// Returns whether this handle keeps its arena alive through an
  /// :cpp:class:`IOLease` (as opposed to a plain allocator reference).
  bool holds_lease() const noexcept { return static_cast<bool>(lease_); }

  /// Relinquishes ownership of an allocator-backed buffer without returning it
  /// to the allocator, and makes this handle empty.
  ///
  /// Returns the previously owned buffer for a plain allocator-backed handle so
  /// the caller can take over its lifetime (for example to re-export it through
  /// an :cpp:class:`IOArena` lease). A lease-backed handle owns no transferable
  /// raw buffer, so its lease is released to the arena and ``nullptr`` is
  /// returned.
  RawBuffer *Release() noexcept;

  /// Returns the allocation to its owner and makes this handle empty.
  void Reset() noexcept;

private:
  friend struct Tensor;
  RawBufferAllocator *owner_ = nullptr;
  RawBuffer *buffer_ = nullptr;
  size_t logical_size_ = 0;
  size_t retained_capacity_ = 0;
  /// Non-null for a leased allocation. Asynchronous workspace retention can
  /// share the lease without changing the owning tensor's copy semantics.
  std::shared_ptr<IOLease> lease_;
};

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
