// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/compute/raw_buffer_allocator.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>

using namespace ONNX_LIGHT_NAMESPACE;
using core::runtime::AllocationHandle;
using core::runtime::ExecutionArena;
using core::runtime::IOArena;
using core::runtime::IOLease;
using core::runtime::RawBuffer;
using core::runtime::RawBufferAllocator;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeContextOptions;
using core::runtime::SimpleRawBufferAllocator;
using core::runtime::Tensor;

namespace Test {

// ---------------------------------------------------------------------------
// SimpleRawBufferAllocator tests
// ---------------------------------------------------------------------------

TEST(SimpleRawBufferAllocator, CapacityReturnsConstructedValue) {
  SimpleRawBufferAllocator alloc(4);
  EXPECT_EQ(alloc.capacity(), 4u);
}

TEST(SimpleRawBufferAllocator, InitialStateIsEmpty) {
  SimpleRawBufferAllocator alloc(3);
  EXPECT_EQ(alloc.allocated_count(), 0u);
  EXPECT_EQ(alloc.TotalAllocatedSize(), 0u);
}

TEST(SimpleRawBufferAllocator, AllocateReturnsDifferentPointers) {
  SimpleRawBufferAllocator alloc(2);
  RawBuffer *a = alloc.Allocate(8);
  RawBuffer *b = alloc.Allocate(16);
  ASSERT_NE(a, nullptr);
  ASSERT_NE(b, nullptr);
  EXPECT_NE(a, b);
}

TEST(SimpleRawBufferAllocator, AllocateSetsCorrectSize) {
  SimpleRawBufferAllocator alloc(2);
  RawBuffer *buf = alloc.Allocate(32);
  ASSERT_NE(buf, nullptr);
  EXPECT_EQ(buf->size(), 32u);
}

TEST(SimpleRawBufferAllocator, AllocatedCountIncrements) {
  SimpleRawBufferAllocator alloc(3);
  alloc.Allocate(4);
  EXPECT_EQ(alloc.allocated_count(), 1u);
  alloc.Allocate(8);
  EXPECT_EQ(alloc.allocated_count(), 2u);
}

TEST(SimpleRawBufferAllocator, TotalAllocatedSizeSumsAllocatedBuffers) {
  SimpleRawBufferAllocator alloc(3);
  alloc.Allocate(10);
  alloc.Allocate(20);
  EXPECT_EQ(alloc.TotalAllocatedSize(), 30u);
}

TEST(SimpleRawBufferAllocator, FreeReleasesSlot) {
  SimpleRawBufferAllocator alloc(2);
  RawBuffer *buf = alloc.Allocate(16);
  EXPECT_EQ(alloc.allocated_count(), 1u);
  alloc.Free(buf);
  EXPECT_EQ(alloc.allocated_count(), 0u);
  EXPECT_EQ(alloc.TotalAllocatedSize(), 0u);
}

TEST(SimpleRawBufferAllocator, FreedSlotCanBeReallocated) {
  SimpleRawBufferAllocator alloc(1);
  RawBuffer *first = alloc.Allocate(8);
  alloc.Free(first);
  // After freeing, the same slot should be available again.
  RawBuffer *second = alloc.Allocate(16);
  ASSERT_NE(second, nullptr);
  EXPECT_EQ(second->size(), 16u);
  EXPECT_EQ(alloc.allocated_count(), 1u);
}

TEST(SimpleRawBufferAllocator, AllocateThrowsWhenFull) {
  SimpleRawBufferAllocator alloc(2);
  alloc.Allocate(4);
  alloc.Allocate(4);
  EXPECT_THROW(alloc.Allocate(4), std::bad_alloc);
}

TEST(SimpleRawBufferAllocator, FreeThrowsForUnknownPointer) {
  SimpleRawBufferAllocator alloc(2);
  RawBuffer external;
  EXPECT_THROW(alloc.Free(&external), std::invalid_argument);
}

TEST(SimpleRawBufferAllocator, ZeroCapacity) {
  SimpleRawBufferAllocator alloc(0);
  EXPECT_EQ(alloc.capacity(), 0u);
  EXPECT_THROW(alloc.Allocate(1), std::bad_alloc);
}

// ---------------------------------------------------------------------------
// Memory peak tests
// ---------------------------------------------------------------------------

TEST(SimpleRawBufferAllocator, InitialPeakIsZero) {
  SimpleRawBufferAllocator alloc(3);
  EXPECT_EQ(alloc.PeakAllocatedSize(), 0u);
}

TEST(SimpleRawBufferAllocator, PeakTracksMaximumTotalAllocatedSize) {
  SimpleRawBufferAllocator alloc(3);
  RawBuffer *a = alloc.Allocate(10);
  RawBuffer *b = alloc.Allocate(20);
  // Peak reaches 30 while both buffers are alive.
  EXPECT_EQ(alloc.TotalAllocatedSize(), 30u);
  EXPECT_EQ(alloc.PeakAllocatedSize(), 30u);

  // Freeing lowers the total but the peak is retained.
  alloc.Free(a);
  EXPECT_EQ(alloc.TotalAllocatedSize(), 20u);
  EXPECT_EQ(alloc.PeakAllocatedSize(), 30u);

  alloc.Free(b);
  EXPECT_EQ(alloc.TotalAllocatedSize(), 0u);
  EXPECT_EQ(alloc.PeakAllocatedSize(), 30u);
}

TEST(SimpleRawBufferAllocator, PeakGrowsAfterReallocation) {
  SimpleRawBufferAllocator alloc(2);
  RawBuffer *a = alloc.Allocate(16);
  EXPECT_EQ(alloc.PeakAllocatedSize(), 16u);
  alloc.Free(a);
  // A larger single allocation raises the peak above the previous value.
  RawBuffer *b = alloc.Allocate(40);
  EXPECT_EQ(alloc.PeakAllocatedSize(), 40u);
  alloc.Free(b);
}

TEST(SimpleRawBufferAllocator, ResetPeakSetsPeakToCurrentTotal) {
  SimpleRawBufferAllocator alloc(3);
  RawBuffer *a = alloc.Allocate(10);
  alloc.Allocate(20);
  EXPECT_EQ(alloc.PeakAllocatedSize(), 30u);

  alloc.Free(a);
  EXPECT_EQ(alloc.TotalAllocatedSize(), 20u);
  // Reset lowers the peak to the current total.
  alloc.ResetPeak();
  EXPECT_EQ(alloc.PeakAllocatedSize(), 20u);

  // Subsequent allocations grow the peak again from the reset baseline.
  alloc.Allocate(5);
  EXPECT_EQ(alloc.PeakAllocatedSize(), 25u);
}

TEST(SimpleRawBufferAllocator, ResetPeakOnEmptyAllocatorIsZero) {
  SimpleRawBufferAllocator alloc(2);
  alloc.Free(alloc.Allocate(64));
  EXPECT_EQ(alloc.PeakAllocatedSize(), 64u);
  alloc.ResetPeak();
  EXPECT_EQ(alloc.PeakAllocatedSize(), 0u);
}

TEST(RawBufferAllocatorPolymorphism, PeakAccessibleViaBasePointer) {
  SimpleRawBufferAllocator concrete(3);
  RawBufferAllocator *alloc = &concrete;

  RawBuffer *buf = alloc->Allocate(64);
  EXPECT_EQ(alloc->PeakAllocatedSize(), 64u);
  alloc->Free(buf);
  EXPECT_EQ(alloc->PeakAllocatedSize(), 64u);
  alloc->ResetPeak();
  EXPECT_EQ(alloc->PeakAllocatedSize(), 0u);
}

TEST(ExecutionArena, RetainsAndReusesPayloadStorage) {
  ExecutionArena arena(1);
  RawBuffer *first = arena.Allocate(64);
  uint8_t *payload = first->data();
  const size_t retained_capacity = first->capacity();

  arena.Free(first);
  EXPECT_EQ(arena.allocated_count(), 0u);
  EXPECT_EQ(arena.retained_count(), 1u);
  EXPECT_EQ(arena.RetainedSize(), retained_capacity);

  RawBuffer *second = arena.Allocate(32);
  EXPECT_EQ(second, first);
  EXPECT_EQ(second->data(), payload);
  EXPECT_EQ(second->size(), 32u);
  EXPECT_EQ(arena.RetainedSize(), 0u);
}

TEST(ExecutionArena, HeldSizeIsReadThroughTheArenaInterface) {
  ExecutionArena arena(1);
  RawBuffer *buffer = arena.Allocate(64);
  const RawBufferAllocator &allocator = arena;
  const core::runtime::ArenaCapacity &capacity = allocator;
  EXPECT_EQ(capacity.HeldSize(), buffer->capacity());
  arena.Free(buffer);
}

TEST(ExecutionArena, HeldSizeKeepsReusedCapacity) {
  ExecutionArena arena(1);
  RawBuffer *buffer = arena.Allocate(64);
  const size_t capacity = buffer->capacity();
  EXPECT_EQ(arena.HeldSize(), capacity);
  arena.Free(buffer);
  EXPECT_EQ(arena.HeldSize(), capacity);

  // A smaller request reuses the larger buffer: the arena still holds it whole.
  arena.Allocate(16);
  EXPECT_LT(arena.TotalAllocatedSize() + arena.RetainedSize(), capacity);
  EXPECT_EQ(arena.HeldSize(), capacity);
  arena.Trim();
  EXPECT_EQ(arena.HeldSize(), capacity);
}

TEST(ExecutionArena, ChoosesSmallestSufficientCapacity) {
  ExecutionArena arena(2);
  RawBuffer *small = arena.Allocate(64);
  RawBuffer *large = arena.Allocate(128);
  uint8_t *small_payload = small->data();
  uint8_t *large_payload = large->data();
  arena.Free(small);
  arena.Free(large);

  RawBuffer *selected = arena.Allocate(48);
  EXPECT_EQ(selected->data(), small_payload);
  EXPECT_NE(selected->data(), large_payload);
}

TEST(ExecutionArena, GrowsAFreeSlotWhenRetainedBuffersAreTooSmall) {
  ExecutionArena arena(1);
  RawBuffer *first = arena.Allocate(16);
  arena.Free(first);

  RawBuffer *grown = arena.Allocate(256);
  EXPECT_EQ(grown, first);
  EXPECT_EQ(grown->size(), 256u);
  EXPECT_GE(grown->capacity(), 256u);
  EXPECT_EQ(arena.retained_count(), 0u);
}

TEST(ExecutionArena, TracksLivePeakAndEnforcesSlotLimit) {
  ExecutionArena arena(2);
  RawBuffer *first = arena.Allocate(10);
  RawBuffer *second = arena.Allocate(20);
  EXPECT_EQ(arena.TotalAllocatedSize(), 30u);
  EXPECT_EQ(arena.PeakAllocatedSize(), 30u);
  EXPECT_EQ(arena.allocated_count(), 2u);
  EXPECT_THROW(arena.Allocate(1), std::bad_alloc);

  arena.Free(first);
  EXPECT_EQ(arena.TotalAllocatedSize(), 20u);
  EXPECT_EQ(arena.PeakAllocatedSize(), 30u);
  arena.ResetPeak();
  EXPECT_EQ(arena.PeakAllocatedSize(), 20u);
  arena.Free(second);
}

TEST(ExecutionArena, RejectsUnknownAndAlreadyFreedBuffers) {
  ExecutionArena arena(1);
  RawBuffer unknown;
  EXPECT_THROW(arena.Free(&unknown), std::invalid_argument);

  RawBuffer *buffer = arena.Allocate(8);
  arena.Free(buffer);
  EXPECT_THROW(arena.Free(buffer), std::invalid_argument);
}

TEST(ExecutionArena, WorksThroughAllocatorInterfaceAndRuntimeContext) {
  ExecutionArena arena(2);
  RawBufferAllocator *allocator = &arena;
  RuntimeContext ctx(RuntimeContextOptions{.allocator = allocator});

  ctx.Set("x", core::runtime::Tensor::FromInt32("", {2}, {1, 2}));
  EXPECT_EQ(ctx.allocator(), allocator);
  EXPECT_EQ(arena.allocated_count(), 1u);
  EXPECT_TRUE(ctx.Remove("x"));
  EXPECT_EQ(arena.allocated_count(), 0u);
  EXPECT_EQ(arena.retained_count(), 1u);
  EXPECT_GE(arena.RetainedSize(), 2u * sizeof(int32_t));
}

TEST(ExecutionArena, TrimReleasesRetainedStorageAndReusesSlots) {
  ExecutionArena arena(2);
  RawBuffer *first = arena.Allocate(64);
  RawBuffer *second = arena.Allocate(128);
  const size_t retained_capacity = first->capacity() + second->capacity();
  arena.Free(first);
  arena.Free(second);
  EXPECT_EQ(arena.retained_count(), 2u);
  EXPECT_EQ(arena.RetainedSize(), retained_capacity);

  EXPECT_EQ(arena.Trim(), retained_capacity);
  EXPECT_EQ(arena.retained_count(), 0u);
  EXPECT_EQ(arena.RetainedSize(), 0u);

  // A second trim releases nothing and stays a no-op.
  EXPECT_EQ(arena.Trim(), 0u);

  // Trimmed slots remain usable for later allocations.
  RawBuffer *reused = arena.Allocate(16);
  EXPECT_EQ(reused->size(), 16u);
  EXPECT_EQ(arena.allocated_count(), 1u);
}

TEST(ExecutionArena, TrimLeavesLiveBuffersUntouched) {
  ExecutionArena arena(2);
  RawBuffer *live = arena.Allocate(32);
  RawBuffer *freed = arena.Allocate(48);
  const size_t retained_capacity = freed->capacity();
  arena.Free(freed);
  EXPECT_EQ(arena.RetainedSize(), retained_capacity);

  EXPECT_EQ(arena.Trim(), retained_capacity);
  EXPECT_EQ(arena.retained_count(), 0u);
  EXPECT_EQ(arena.allocated_count(), 1u);
  EXPECT_EQ(arena.TotalAllocatedSize(), 32u);
  EXPECT_EQ(live->size(), 32u);
  arena.Free(live);
}

TEST(ExecutionArena, DefaultRetentionCapIsUnbounded) {
  ExecutionArena arena(1);
  EXPECT_EQ(arena.retention_cap(), std::numeric_limits<size_t>::max());
}

TEST(ExecutionArena, RetentionCapEvictsLeastRecentlyFreedBuffer) {
  ExecutionArena arena(2);
  RawBuffer *first = arena.Allocate(64);
  RawBuffer *second = arena.Allocate(64);
  const size_t cap_second = second->capacity();

  arena.Free(first); // freed first, so least recently freed
  arena.Free(second);
  EXPECT_EQ(arena.retained_count(), 2u);

  // Lowering the cap keeps only the most-recently-freed buffer.
  arena.SetRetentionCap(cap_second);
  EXPECT_EQ(arena.retention_cap(), cap_second);
  EXPECT_EQ(arena.retained_count(), 1u);
  EXPECT_EQ(arena.RetainedSize(), cap_second);

  // The retained buffer is the most-recently-freed one; reusing its size returns
  // the same slot, confirming the least-recently-freed buffer was evicted.
  RawBuffer *reused = arena.Allocate(64);
  EXPECT_EQ(reused, second);
  EXPECT_EQ(arena.retained_count(), 0u);
  arena.Free(reused);
}

TEST(ExecutionArena, RetentionCapFromConstructorNeverEvictsLiveBuffers) {
  ExecutionArena arena(2, /*retention_cap=*/0);
  EXPECT_EQ(arena.retention_cap(), 0u);
  RawBuffer *live = arena.Allocate(64);
  RawBuffer *temp = arena.Allocate(32);

  // Freeing releases the storage immediately because nothing may be retained.
  arena.Free(temp);
  EXPECT_EQ(arena.retained_count(), 0u);
  EXPECT_EQ(arena.RetainedSize(), 0u);

  // The live buffer is untouched by the cap.
  EXPECT_EQ(arena.allocated_count(), 1u);
  EXPECT_EQ(arena.TotalAllocatedSize(), 64u);
  EXPECT_EQ(live->size(), 64u);
  arena.Free(live);
  EXPECT_EQ(arena.retained_count(), 0u);
}

template <typename Arena> void ExpectRunBasedRetentionPolicies(Arena &arena) {
  using core::runtime::ArenaRetention;
  arena.SetRetentionPolicy(ArenaRetention::kShrinkAfterRun);
  EXPECT_EQ(arena.retention_policy(), ArenaRetention::kShrinkAfterRun);
  arena.BeginRun();
  arena.BeginRun();
  arena.Free(arena.Allocate(32));
  arena.EndRun();
  // Only the outermost run releases the free buffers.
  EXPECT_EQ(arena.retained_count(), 1u);
  arena.EndRun();
  EXPECT_EQ(arena.retained_count(), 0u);

  arena.SetRetentionPolicy(ArenaRetention::kRunPeak);
  EXPECT_EQ(arena.retention_cap(), std::numeric_limits<size_t>::max());
  RawBuffer *weights = arena.Allocate(100);
  arena.BeginRun();
  RawBuffer *first = arena.Allocate(32);
  RawBuffer *second = arena.Allocate(16);
  const size_t run_capacity = first->capacity() + second->capacity();
  arena.Free(first);
  arena.Free(second);
  arena.EndRun();
  // The run held both temporaries beyond the weights, so both stay reusable.
  EXPECT_EQ(arena.retention_cap(), run_capacity);
  EXPECT_EQ(arena.RetainedSize(), run_capacity);
  // Freeing the weights outside a run enforces the measured cap.
  arena.Free(weights);
  EXPECT_LE(arena.RetainedSize(), run_capacity);

  arena.SetRetentionPolicy(ArenaRetention::kFixed, 0);
  EXPECT_EQ(arena.RetainedSize(), 0u);
  arena.SetRetentionCap(std::numeric_limits<size_t>::max());
  EXPECT_EQ(arena.retention_policy(), ArenaRetention::kUnbounded);
}

TEST(ExecutionArena, FrozenRefusesAllocationsNoRetainedBufferServes) {
  ExecutionArena arena(4);
  arena.Free(arena.Allocate(64));
  arena.SetRetentionPolicy(core::runtime::ArenaRetention::kFrozen);
  const size_t held = arena.HeldSize();
  arena.Free(arena.Allocate(32));
  EXPECT_THROW(arena.Allocate(65), std::runtime_error);
  EXPECT_EQ(arena.HeldSize(), held);
  EXPECT_EQ(arena.RetainedSize(), held);
  arena.Free(arena.Allocate(0));
}

TEST(IOArena, FrozenRefusesNewSlotsAndGrowth) {
  auto arena = IOArena::Create(1);
  arena->Free(arena->Allocate(64));
  arena->SetRetentionPolicy(core::runtime::ArenaRetention::kFrozen);
  RawBuffer *buffer = arena->Allocate(64);
  EXPECT_THROW(arena->Allocate(1), std::runtime_error);
  EXPECT_THROW(arena->Allocate(65), std::runtime_error);
  arena->Free(buffer);
  EXPECT_EQ(arena->capacity(), 1u);
}

TEST(ExecutionArena, AppliesRunBasedRetentionPolicies) {
  ExecutionArena arena(4);
  ExpectRunBasedRetentionPolicies(arena);
}

// ---------------------------------------------------------------------------
// IOArena tests
// ---------------------------------------------------------------------------

TEST(IOArena, RetainsAndReusesPayloadStorage) {
  auto arena = IOArena::Create(1);
  RawBuffer *first = arena->Allocate(64);
  uint8_t *payload = first->data();
  const size_t retained_capacity = first->capacity();

  arena->Free(first);
  EXPECT_EQ(arena->allocated_count(), 0u);
  EXPECT_EQ(arena->retained_count(), 1u);
  EXPECT_EQ(arena->RetainedSize(), retained_capacity);

  RawBuffer *second = arena->Allocate(32);
  EXPECT_EQ(second, first);
  EXPECT_EQ(second->data(), payload);
  EXPECT_EQ(second->size(), 32u);
  EXPECT_EQ(arena->RetainedSize(), 0u);
}

TEST(IOArena, HeldSizeCountsLiveLeasedAndRetainedCapacity) {
  auto arena = IOArena::Create(2);
  RawBuffer *live = arena->Allocate(64);
  RawBuffer *freed = arena->Allocate(32);
  const size_t capacity = live->capacity() + freed->capacity();
  arena->Free(freed);
  IOLease lease = arena->Export(live);
  EXPECT_EQ(arena->HeldSize(), capacity);
  lease.Reset();
  EXPECT_EQ(arena->HeldSize(), capacity);
  arena->Trim();
  EXPECT_EQ(arena->HeldSize(), 0u);
}

TEST(IOArena, ChoosesSmallestSufficientCapacity) {
  auto arena = IOArena::Create(2);
  RawBuffer *small = arena->Allocate(64);
  RawBuffer *large = arena->Allocate(128);
  uint8_t *small_payload = small->data();
  uint8_t *large_payload = large->data();
  arena->Free(small);
  arena->Free(large);

  RawBuffer *selected = arena->Allocate(48);
  EXPECT_EQ(selected->data(), small_payload);
  EXPECT_NE(selected->data(), large_payload);
}

TEST(IOArena, TracksLivePeakAndGrowsStableSlots) {
  auto arena = IOArena::Create(2);
  RawBuffer *first = arena->Allocate(10);
  RawBuffer *second = arena->Allocate(20);
  EXPECT_EQ(arena->TotalAllocatedSize(), 30u);
  EXPECT_EQ(arena->PeakAllocatedSize(), 30u);
  EXPECT_EQ(arena->allocated_count(), 2u);
  RawBuffer *third = arena->Allocate(1);
  EXPECT_EQ(arena->capacity(), 3u);
  EXPECT_EQ(first->size(), 10u);
  EXPECT_EQ(second->size(), 20u);
  EXPECT_EQ(arena->TotalAllocatedSize(), 31u);
  EXPECT_EQ(arena->PeakAllocatedSize(), 31u);
  EXPECT_EQ(arena->allocated_count(), 3u);

  arena->Free(first);
  EXPECT_EQ(arena->TotalAllocatedSize(), 21u);
  EXPECT_EQ(arena->PeakAllocatedSize(), 31u);
  arena->ResetPeak();
  EXPECT_EQ(arena->PeakAllocatedSize(), 21u);
  arena->Free(second);
  arena->Free(third);
}

TEST(IOArena, RejectsUnknownAndAlreadyFreedBuffers) {
  auto arena = IOArena::Create(1);
  RawBuffer unknown;
  EXPECT_THROW(arena->Free(&unknown), std::invalid_argument);

  RawBuffer *buffer = arena->Allocate(8);
  arena->Free(buffer);
  EXPECT_THROW(arena->Free(buffer), std::invalid_argument);
}

TEST(IOArena, ExportPinsBufferAndKeepsItLive) {
  auto arena = IOArena::Create(1);
  RawBuffer *buffer = arena->Allocate(64);
  uint8_t *payload = buffer->data();

  IOLease lease = arena->Export(buffer);
  EXPECT_TRUE(static_cast<bool>(lease));
  EXPECT_EQ(lease.buffer(), buffer);
  EXPECT_EQ(lease.buffer()->data(), payload);
  EXPECT_EQ(lease.logical_size(), 64u);

  // The exported buffer is still live but no longer owned directly by the arena.
  EXPECT_EQ(arena->allocated_count(), 0u);
  EXPECT_EQ(arena->leased_count(), 1u);
  EXPECT_EQ(arena->TotalAllocatedSize(), 64u);
  EXPECT_EQ(arena->retained_count(), 0u);

  // A leased buffer cannot be freed through the allocator interface.
  EXPECT_THROW(arena->Free(buffer), std::invalid_argument);
  // Nor exported twice.
  EXPECT_THROW(arena->Export(buffer), std::invalid_argument);
}

TEST(IOArena, ReleasingLeaseReturnsStorageForReuse) {
  auto arena = IOArena::Create(1);
  RawBuffer *buffer = arena->Allocate(64);
  uint8_t *payload = buffer->data();
  const size_t retained_capacity = buffer->capacity();

  {
    IOLease lease = arena->Export(buffer);
    EXPECT_EQ(arena->leased_count(), 1u);
  }

  // Destroying the lease returns the buffer to the retained free list.
  EXPECT_EQ(arena->leased_count(), 0u);
  EXPECT_EQ(arena->TotalAllocatedSize(), 0u);
  EXPECT_EQ(arena->retained_count(), 1u);
  EXPECT_EQ(arena->RetainedSize(), retained_capacity);

  RawBuffer *reused = arena->Allocate(32);
  EXPECT_EQ(reused->data(), payload);
}

TEST(IOArena, ResetReleasesLeaseExactlyOnce) {
  auto arena = IOArena::Create(1);
  RawBuffer *buffer = arena->Allocate(16);
  IOLease lease = arena->Export(buffer);

  lease.Reset();
  EXPECT_FALSE(static_cast<bool>(lease));
  EXPECT_EQ(lease.buffer(), nullptr);
  EXPECT_EQ(arena->leased_count(), 0u);
  EXPECT_EQ(arena->retained_count(), 1u);

  // A second reset is a no-op and does not double-return the buffer.
  lease.Reset();
  EXPECT_EQ(arena->retained_count(), 1u);
}

TEST(IOArena, MovedLeaseTransfersOwnership) {
  auto arena = IOArena::Create(1);
  RawBuffer *buffer = arena->Allocate(16);
  IOLease lease = arena->Export(buffer);

  IOLease moved = std::move(lease);
  EXPECT_FALSE(static_cast<bool>(lease));
  EXPECT_TRUE(static_cast<bool>(moved));
  EXPECT_EQ(moved.buffer(), buffer);
  EXPECT_EQ(arena->leased_count(), 1u);

  moved.Reset();
  EXPECT_EQ(arena->leased_count(), 0u);
}

TEST(IOArena, LeaseKeepsArenaAliveAfterSharedPointerReset) {
  auto arena = IOArena::Create(1);
  RawBuffer *buffer = arena->Allocate(16);
  buffer->data()[0] = 42;
  IOLease lease = arena->Export(buffer);

  // Drop the local strong reference; the lease must keep the arena alive so the
  // exported buffer remains valid (mirrors a NumPy capsule outliving the runtime).
  arena.reset();
  ASSERT_TRUE(static_cast<bool>(lease));
  EXPECT_EQ(lease.buffer()->data()[0], 42);

  // Releasing the lease drops the final reference without dangling.
  lease.Reset();
  EXPECT_FALSE(static_cast<bool>(lease));
}

TEST(IOArena, WorksThroughAllocatorInterface) {
  auto arena = IOArena::Create(2);
  RawBufferAllocator *allocator = arena.get();

  RawBuffer *buf = allocator->Allocate(64);
  EXPECT_EQ(allocator->TotalAllocatedSize(), 64u);
  EXPECT_EQ(allocator->PeakAllocatedSize(), 64u);
  allocator->Free(buf);
  EXPECT_EQ(allocator->TotalAllocatedSize(), 0u);
  EXPECT_EQ(allocator->PeakAllocatedSize(), 64u);
}

TEST(IOArena, TrimReleasesRetainedStorageAndReusesSlots) {
  auto arena = IOArena::Create(2);
  RawBuffer *first = arena->Allocate(64);
  RawBuffer *second = arena->Allocate(128);
  const size_t retained_capacity = first->capacity() + second->capacity();
  arena->Free(first);
  arena->Free(second);
  EXPECT_EQ(arena->retained_count(), 2u);
  EXPECT_EQ(arena->RetainedSize(), retained_capacity);

  EXPECT_EQ(arena->Trim(), retained_capacity);
  EXPECT_EQ(arena->retained_count(), 0u);
  EXPECT_EQ(arena->RetainedSize(), 0u);

  // A second trim releases nothing and stays a no-op.
  EXPECT_EQ(arena->Trim(), 0u);

  // Trimmed slots remain usable for later allocations.
  RawBuffer *reused = arena->Allocate(16);
  EXPECT_EQ(reused->size(), 16u);
  EXPECT_EQ(arena->allocated_count(), 1u);
}

TEST(IOArena, TrimLeavesLiveAndLeasedBuffersUntouched) {
  auto arena = IOArena::Create(3);
  RawBuffer *live = arena->Allocate(32);
  RawBuffer *leased = arena->Allocate(24);
  RawBuffer *freed = arena->Allocate(48);
  const size_t retained_capacity = freed->capacity();
  arena->Free(freed);
  IOLease lease = arena->Export(leased);
  EXPECT_EQ(arena->RetainedSize(), retained_capacity);
  EXPECT_EQ(arena->leased_count(), 1u);

  // Only the retained free buffer is released; the live and leased buffers stay.
  EXPECT_EQ(arena->Trim(), retained_capacity);
  EXPECT_EQ(arena->retained_count(), 0u);
  EXPECT_EQ(arena->allocated_count(), 1u);
  EXPECT_EQ(arena->leased_count(), 1u);
  EXPECT_EQ(live->size(), 32u);
  EXPECT_EQ(lease.buffer(), leased);

  lease.Reset();
  arena->Free(live);
}

TEST(IOArena, DefaultRetentionCapIsUnbounded) {
  auto arena = IOArena::Create(1);
  EXPECT_EQ(arena->retention_cap(), std::numeric_limits<size_t>::max());
}

TEST(IOArena, RetentionCapEvictsLeastRecentlyFreedBuffer) {
  auto arena = IOArena::Create(2);
  RawBuffer *first = arena->Allocate(64);
  RawBuffer *second = arena->Allocate(64);
  const size_t cap_second = second->capacity();

  arena->Free(first); // freed first, so least recently freed
  arena->Free(second);
  EXPECT_EQ(arena->retained_count(), 2u);

  // Lowering the cap keeps only the most-recently-freed buffer.
  arena->SetRetentionCap(cap_second);
  EXPECT_EQ(arena->retention_cap(), cap_second);
  EXPECT_EQ(arena->retained_count(), 1u);
  EXPECT_EQ(arena->RetainedSize(), cap_second);

  RawBuffer *reused = arena->Allocate(64);
  EXPECT_EQ(reused, second);
  EXPECT_EQ(arena->retained_count(), 0u);
  arena->Free(reused);
}

TEST(IOArena, RetentionCapNeverEvictsLiveOrLeasedBuffers) {
  auto arena = IOArena::Create(3, /*retention_cap=*/0);
  EXPECT_EQ(arena->retention_cap(), 0u);
  RawBuffer *live = arena->Allocate(64);
  RawBuffer *leased = arena->Allocate(48);
  IOLease lease = arena->Export(leased);
  RawBuffer *temp = arena->Allocate(32);

  // Freeing releases the storage immediately because nothing may be retained.
  arena->Free(temp);
  EXPECT_EQ(arena->retained_count(), 0u);
  EXPECT_EQ(arena->RetainedSize(), 0u);

  // Neither the live nor the leased buffer is evicted by the cap.
  EXPECT_EQ(arena->allocated_count(), 1u);
  EXPECT_EQ(arena->leased_count(), 1u);
  EXPECT_EQ(lease.buffer(), leased);
  EXPECT_EQ(live->size(), 64u);

  // Releasing the lease returns the buffer, which the zero cap evicts at once.
  lease.Reset();
  EXPECT_EQ(arena->leased_count(), 0u);
  EXPECT_EQ(arena->retained_count(), 0u);
  arena->Free(live);
}

// ---------------------------------------------------------------------------
// IOArena::ExportHandle — self-owning exported allocation handle (step 6 of the
// buffer-reuse arena plan, see docs/next_steps/2026/2026-08_buffer_reuse_arena.rst).
// ---------------------------------------------------------------------------

// ExportHandle turns a live buffer into an AllocationHandle that keeps the arena
// alive on its own and returns the buffer exactly once when destroyed.
TEST(IOArenaExportHandle, PinsBufferAndReturnsItOnce) {
  auto arena = IOArena::Create(1);
  RawBuffer *buffer = arena->Allocate(64);
  uint8_t *payload = buffer->data();
  const size_t retained_capacity = buffer->capacity();

  {
    AllocationHandle handle = arena->ExportHandle(buffer);
    EXPECT_TRUE(static_cast<bool>(handle));
    EXPECT_TRUE(handle.holds_lease());
    EXPECT_EQ(handle.buffer(), buffer);
    EXPECT_EQ(handle.owner(), arena.get());
    EXPECT_EQ(handle.logical_size(), 64u);

    // The buffer is leased (pinned), not owned directly by the arena.
    EXPECT_EQ(arena->allocated_count(), 0u);
    EXPECT_EQ(arena->leased_count(), 1u);
    EXPECT_EQ(arena->TotalAllocatedSize(), 64u);
  }

  // Destroying the handle returns the buffer to the retained free list once.
  EXPECT_EQ(arena->leased_count(), 0u);
  EXPECT_EQ(arena->TotalAllocatedSize(), 0u);
  EXPECT_EQ(arena->retained_count(), 1u);
  EXPECT_EQ(arena->RetainedSize(), retained_capacity);

  RawBuffer *reused = arena->Allocate(32);
  EXPECT_EQ(reused->data(), payload);
}

// A handle exported from the arena keeps the arena alive after every other
// strong reference is dropped, mirroring a NumPy capsule that outlives the
// RuntimeContext that produced its data.
TEST(IOArenaExportHandle, KeepsArenaAliveAfterSharedPointerReset) {
  auto arena = IOArena::Create(1);
  RawBuffer *buffer = arena->Allocate(16);
  buffer->data()[0] = 42;

  AllocationHandle handle = arena->ExportHandle(buffer);

  // Drop the local strong reference; the handle's lease must keep the arena
  // alive so the exported buffer remains valid.
  arena.reset();
  ASSERT_TRUE(static_cast<bool>(handle));
  EXPECT_EQ(handle.buffer()->data()[0], 42);

  // Releasing the handle drops the final reference without dangling.
  handle.Reset();
  EXPECT_FALSE(static_cast<bool>(handle));
  EXPECT_FALSE(handle.holds_lease());
}

// Moving a lease-backed handle transfers both the allocation and the arena
// reference, and the buffer is still returned exactly once.
TEST(IOArenaExportHandle, MovePreservesLeaseOwnership) {
  auto arena = IOArena::Create(1);
  RawBuffer *buffer = arena->Allocate(16);

  AllocationHandle first = arena->ExportHandle(buffer);
  AllocationHandle second(std::move(first));
  EXPECT_FALSE(static_cast<bool>(first));
  EXPECT_FALSE(first.holds_lease());
  EXPECT_TRUE(static_cast<bool>(second));
  EXPECT_TRUE(second.holds_lease());
  EXPECT_EQ(second.buffer(), buffer);
  EXPECT_EQ(arena->leased_count(), 1u);

  AllocationHandle third;
  third = std::move(second);
  EXPECT_FALSE(static_cast<bool>(second));
  EXPECT_TRUE(third.holds_lease());
  EXPECT_EQ(arena->leased_count(), 1u);

  third.Reset();
  EXPECT_EQ(arena->leased_count(), 0u);
  EXPECT_EQ(arena->retained_count(), 1u);
}

// ExportHandle(AllocationHandle&&) rejects an empty or already lease-backed
// handle instead of silently mis-exporting a null buffer.
TEST(IOArenaExportHandle, RejectsEmptyOrLeaseBackedHandle) {
  auto arena = IOArena::Create(1);

  AllocationHandle empty;
  EXPECT_THROW(arena->ExportHandle(std::move(empty)), std::invalid_argument);

  RawBuffer *buffer = arena->Allocate(16);
  AllocationHandle leased = arena->ExportHandle(buffer);
  ASSERT_TRUE(leased.holds_lease());
  EXPECT_THROW(arena->ExportHandle(std::move(leased)), std::invalid_argument);
  // The rejected handle keeps its lease intact.
  EXPECT_TRUE(leased.holds_lease());
  EXPECT_EQ(arena->leased_count(), 1u);
}

TEST(IOArenaExportHandle, RejectsForeignBufferWithoutConsumingHandle) {
  auto owner = IOArena::Create(1);
  auto foreign = IOArena::Create(1);
  RawBuffer *buffer = owner->Allocate(16);
  uint8_t *payload = buffer->data();
  const size_t retained_capacity = buffer->capacity();
  payload[0] = 42;

  {
    AllocationHandle handle(owner.get(), buffer);
    EXPECT_THROW(foreign->ExportHandle(std::move(handle)), std::invalid_argument);
    ASSERT_TRUE(static_cast<bool>(handle));
    EXPECT_FALSE(handle.holds_lease());
    EXPECT_EQ(handle.owner(), owner.get());
    EXPECT_EQ(handle.buffer(), buffer);
    EXPECT_EQ(handle.logical_size(), 16u);
    EXPECT_EQ(handle.retained_capacity(), retained_capacity);
    EXPECT_EQ(handle.buffer()->data()[0], 42);
    EXPECT_EQ(owner->allocated_count(), 1u);
    EXPECT_EQ(owner->leased_count(), 0u);
    EXPECT_EQ(owner->TotalAllocatedSize(), 16u);
    EXPECT_EQ(foreign->allocated_count(), 0u);
    EXPECT_EQ(foreign->leased_count(), 0u);
    EXPECT_EQ(foreign->TotalAllocatedSize(), 0u);
  }

  EXPECT_EQ(owner->allocated_count(), 0u);
  EXPECT_EQ(owner->leased_count(), 0u);
  EXPECT_EQ(owner->TotalAllocatedSize(), 0u);
  EXPECT_EQ(owner->retained_count(), 1u);
  EXPECT_EQ(owner->RetainedSize(), retained_capacity);
  RawBuffer *reused = owner->Allocate(16);
  EXPECT_EQ(reused, buffer);
  EXPECT_EQ(reused->data(), payload);
  owner->Free(reused);
}

// A graph output allocated from an IOArena can have its allocation released
// from the tensor and exported as a self-owning handle. The handle then keeps
// the arena's storage alive even after the arena's other owner is destroyed,
// which is exactly what an exported NumPy output requires.
TEST(IOArenaExportHandle, ExportedTensorOutputOutlivesArenaOwner) {
  auto arena = IOArena::Create(1);
  Tensor tensor = Tensor::FromFloat("y", {2}, {1.0f, 2.0f}, arena.get());
  ASSERT_TRUE(tensor.has_allocation());

  // Transfer the allocation out of the tensor and re-export it as a self-owning
  // handle (the tensor no longer owns the buffer once released).
  AllocationHandle exported = arena->ExportHandle(tensor.ReleaseAllocation());
  EXPECT_TRUE(exported.holds_lease());
  EXPECT_FALSE(tensor.has_allocation());

  const float *values = reinterpret_cast<const float *>(exported.buffer()->data());
  EXPECT_FLOAT_EQ(values[0], 1.0f);
  EXPECT_FLOAT_EQ(values[1], 2.0f);

  // Drop the arena's strong reference; the exported handle keeps it alive.
  arena.reset();
  ASSERT_TRUE(static_cast<bool>(exported));
  EXPECT_FLOAT_EQ(reinterpret_cast<const float *>(exported.buffer()->data())[1], 2.0f);

  exported.Reset();
  EXPECT_FALSE(static_cast<bool>(exported));
}

TEST(IOArena, AppliesRunBasedRetentionPolicies) {
  auto arena = IOArena::Create(1);
  ExpectRunBasedRetentionPolicies(*arena);
}

// ---------------------------------------------------------------------------
// RuntimeContext allocator accessor tests
// ---------------------------------------------------------------------------

TEST(RuntimeContextAllocator, SessionBindsPlanSizedOwnedArena) {
  RuntimeContext ctx;
  EXPECT_EQ(ctx.allocator(), nullptr);

  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  NodeProto *node = graph.add_node();
  node->set_op_type("Identity");
  node->add_input("x");
  node->add_output("y");
  core::runtime::ExecutionPlan plan(graph);
  ctx.BindExecutionPlan(plan);

  ASSERT_NE(ctx.allocator(), nullptr);
  EXPECT_EQ(ctx.allocator(), ctx.execution_allocator());
  EXPECT_EQ(ctx.kernel_ctx().allocator, ctx.execution_allocator());
  const auto *arena = dynamic_cast<const ExecutionArena *>(ctx.execution_allocator());
  ASSERT_NE(arena, nullptr);
  EXPECT_EQ(arena->capacity(), plan.arena_capacity());
}

TEST(RuntimeContextAllocator, GrownExecutionArenaKeepsItsRetentionPolicy) {
  const auto make_plan = [](int nodes) {
    GraphProto graph;
    graph.add_input()->set_name("x");
    graph.add_output()->set_name("y" + std::to_string(nodes));
    for (int i = 0; i < nodes; ++i) {
      NodeProto *node = graph.add_node();
      node->set_op_type("Identity");
      node->add_input(i == 0 ? "x" : "y" + std::to_string(i));
      node->add_output("y" + std::to_string(i + 1));
    }
    return core::runtime::ExecutionPlan(graph);
  };
  const core::runtime::ExecutionPlan small = make_plan(1);
  const core::runtime::ExecutionPlan large = make_plan(8);
  ASSERT_GT(large.arena_capacity(), small.arena_capacity());
  RuntimeContext ctx;
  ctx.BindExecutionPlan(small);
  auto *first = dynamic_cast<ExecutionArena *>(ctx.execution_allocator());
  ASSERT_NE(first, nullptr);
  first->SetRetentionPolicy(core::runtime::ArenaRetention::kFixed, 128);
  RawBuffer *outstanding = first->Allocate(64);
  ctx.BindExecutionPlan(large);
  const auto *grown = dynamic_cast<const ExecutionArena *>(ctx.execution_allocator());
  ASSERT_NE(grown, nullptr);
  ASSERT_NE(grown, first);
  EXPECT_EQ(grown->retention_policy(), core::runtime::ArenaRetention::kFixed);
  EXPECT_EQ(grown->retention_cap(), 128u);
  // No run scope brackets the retired arena any more: a buffer returned to it
  // is released instead of cached until the context is destroyed.
  first->Free(outstanding);
  EXPECT_EQ(first->RetainedSize(), 0u);
}

TEST(RuntimeContextAllocator, ChildGrowthKeepsTheParentArenaRetention) {
  const auto make_plan = [](int nodes) {
    GraphProto graph;
    graph.add_input()->set_name("x");
    graph.add_output()->set_name("y" + std::to_string(nodes));
    for (int i = 0; i < nodes; ++i) {
      NodeProto *node = graph.add_node();
      node->set_op_type("Abs");
      node->add_input(i == 0 ? "x" : "y" + std::to_string(i));
      node->add_output("y" + std::to_string(i + 1));
    }
    return core::runtime::ExecutionPlan(graph);
  };
  const core::runtime::ExecutionPlan small = make_plan(1);
  const core::runtime::ExecutionPlan large = make_plan(8);
  RuntimeContext parent;
  parent.BindExecutionPlan(small);
  auto *arena = dynamic_cast<ExecutionArena *>(parent.execution_allocator());
  ASSERT_NE(arena, nullptr);
  arena->SetRetentionPolicy(core::runtime::ArenaRetention::kFixed, 128);
  {
    RuntimeContext child = parent.MakeFunctionContext();
    child.BindExecutionPlan(large);
    ASSERT_NE(child.execution_allocator(), arena);
  }
  // The parent still allocates from this arena: its retention is unchanged.
  EXPECT_EQ(parent.execution_allocator(), arena);
  EXPECT_EQ(arena->retention_policy(), core::runtime::ArenaRetention::kFixed);
  EXPECT_EQ(arena->retention_cap(), 128u);
}

TEST(RuntimeContextAllocator, ArenaRetiredByTheParentStopsCachingWhenTheChildLeaves) {
  const auto make_plan = [](int nodes) {
    GraphProto graph;
    graph.add_input()->set_name("x");
    graph.add_output()->set_name("y" + std::to_string(nodes));
    for (int i = 0; i < nodes; ++i) {
      NodeProto *node = graph.add_node();
      node->set_op_type("Abs");
      node->add_input(i == 0 ? "x" : "y" + std::to_string(i));
      node->add_output("y" + std::to_string(i + 1));
    }
    return core::runtime::ExecutionPlan(graph);
  };
  const core::runtime::ExecutionPlan small = make_plan(1);
  const core::runtime::ExecutionPlan large = make_plan(8);
  RuntimeContext parent;
  parent.BindExecutionPlan(small);
  auto *arena = dynamic_cast<ExecutionArena *>(parent.execution_allocator());
  ASSERT_NE(arena, nullptr);
  arena->SetRetentionPolicy(core::runtime::ArenaRetention::kFixed, 128);
  RawBuffer *outstanding = arena->Allocate(64);
  {
    RuntimeContext child = parent.MakeFunctionContext();
    parent.BindExecutionPlan(large);
    ASSERT_NE(parent.execution_allocator(), arena);
    // The child still uses the retired arena, which keeps its policy.
    ASSERT_EQ(child.execution_allocator(), arena);
    arena->Free(outstanding);
    EXPECT_EQ(arena->RetainedSize(), 64u);
    outstanding = arena->Allocate(64);
  }
  arena->Free(outstanding);
  EXPECT_EQ(arena->RetainedSize(), 0u);
}

GraphProto AbsChain(int nodes) {
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y" + std::to_string(nodes));
  for (int i = 0; i < nodes; ++i) {
    NodeProto *node = graph.add_node();
    node->set_op_type("Abs");
    node->add_input(i == 0 ? "x" : "y" + std::to_string(i));
    node->add_output("y" + std::to_string(i + 1));
  }
  return graph;
}

// Runs ``graph`` on ``ctx`` through a custom executor, which switches the
// context's execution allocator to its scheduled arena.
void RunWithCustomExecutor(const GraphProto &graph, RuntimeContext &ctx) {
  ctx.Set("x", Tensor::FromFloat("x", {1}, {-1.0f}));
  core::runtime::RuntimeSession session(
      graph, {.execution_executor = [](const core::runtime::ExecutionPlan &plan,
                                       core::runtime::RuntimeDispatch &dispatch) {
        for (size_t i = 0; i < plan.nodes().size(); ++i)
          dispatch.Dispatch(i);
      }});
  session.Run(ctx);
}

TEST(RuntimeContextAllocator, RetiredArenaStopsCachingWhenTheChildSwitchesToACustomExecutor) {
  const GraphProto small_graph = AbsChain(1);
  const GraphProto large_graph = AbsChain(8);
  const core::runtime::ExecutionPlan small(small_graph);
  const core::runtime::ExecutionPlan large(large_graph);
  RuntimeContext parent;
  parent.BindExecutionPlan(small);
  auto *arena = dynamic_cast<ExecutionArena *>(parent.execution_allocator());
  ASSERT_NE(arena, nullptr);
  arena->SetRetentionPolicy(core::runtime::ArenaRetention::kFixed, 128);
  RuntimeContext child = parent.MakeFunctionContext();
  parent.BindExecutionPlan(large);
  ASSERT_EQ(child.execution_allocator(), arena);
  RawBuffer *outstanding = arena->Allocate(64);
  RunWithCustomExecutor(small_graph, child);
  // The child no longer allocates from the retired arena, which has no user left.
  ASSERT_NE(child.execution_allocator(), arena);
  arena->Free(outstanding);
  EXPECT_EQ(arena->RetainedSize(), 0u);
}

TEST(RuntimeContextAllocator, ArenaKeepsCachingWhileTheChildSwitchesBackToIt) {
  const GraphProto small_graph = AbsChain(1);
  const core::runtime::ExecutionPlan small(small_graph);
  const core::runtime::ExecutionPlan large(AbsChain(8));
  RuntimeContext parent;
  parent.BindExecutionPlan(small);
  auto *arena = dynamic_cast<ExecutionArena *>(parent.execution_allocator());
  ASSERT_NE(arena, nullptr);
  arena->SetRetentionPolicy(core::runtime::ArenaRetention::kFixed, 128);
  RuntimeContext child = parent.MakeFunctionContext();
  RunWithCustomExecutor(small_graph, child);
  ASSERT_NE(child.execution_allocator(), arena);
  child.BindExecutionPlan(small);
  ASSERT_EQ(child.execution_allocator(), arena);
  parent.BindExecutionPlan(large);
  ASSERT_NE(parent.execution_allocator(), arena);
  // The parent retired the arena, but the child allocates from it again.
  RawBuffer *buffer = arena->Allocate(64);
  arena->Free(buffer);
  EXPECT_EQ(arena->RetainedSize(), 64u);
}

TEST(RuntimeContextAllocator, ExternalArenasFollowTheConfiguredRetention) {
  ExecutionArena execution(2);
  auto io = core::runtime::IOArena::Create(2);
  RuntimeContext ctx(
      RuntimeContextOptions{.allocator = &execution,
                            .io_allocator = io.get(),
                            .arena_retention = core::runtime::ArenaRetention::kFixed,
                            .arena_retention_cap = 64,
                            .io_arena_retention = core::runtime::ArenaRetention::kShrinkAfterRun});
  EXPECT_EQ(execution.retention_policy(), core::runtime::ArenaRetention::kFixed);
  EXPECT_EQ(execution.retention_cap(), 64u);
  EXPECT_EQ(io->retention_policy(), core::runtime::ArenaRetention::kShrinkAfterRun);
}

TEST(RuntimeContextAllocator, OwnedArenasFollowTheConfiguredRetention) {
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  NodeProto *node = graph.add_node();
  node->set_op_type("Abs");
  node->add_input("x");
  node->add_output("y");
  const core::runtime::ExecutionPlan plan(graph);
  RuntimeContext ctx(RuntimeContextOptions{.arena_retention = core::runtime::ArenaRetention::kFixed,
                                           .arena_retention_cap = 256});
  ctx.BindExecutionPlan(plan);
  const auto *execution = dynamic_cast<const ExecutionArena *>(ctx.execution_allocator());
  const auto *io = dynamic_cast<const core::runtime::IOArena *>(ctx.io_allocator());
  ASSERT_NE(execution, nullptr);
  ASSERT_NE(io, nullptr);
  EXPECT_EQ(execution->retention_policy(), core::runtime::ArenaRetention::kFixed);
  EXPECT_EQ(execution->retention_cap(), 256u);
  EXPECT_EQ(io->retention_policy(), core::runtime::ArenaRetention::kFixed);
  EXPECT_EQ(io->retention_cap(), 256u);
}

TEST(RuntimeContextAllocator, SetAndGetAllocator) {
  SimpleRawBufferAllocator alloc(4);
  RuntimeContext ctx(RuntimeContextOptions{.allocator = &alloc});
  EXPECT_EQ(ctx.allocator(), &alloc);
}

TEST(RuntimeContextAllocator, ConstContextExposesAllocator) {
  SimpleRawBufferAllocator alloc(2);
  RuntimeContext ctx(RuntimeContextOptions{.allocator = &alloc});
  const RuntimeContext &cref = ctx;
  EXPECT_EQ(cref.allocator(), &alloc);
}

TEST(RuntimeContextAllocator, DefaultIOAllocatorIsNull) {
  RuntimeContext ctx;
  EXPECT_EQ(ctx.io_allocator(), nullptr);
  EXPECT_EQ(ctx.execution_allocator(), nullptr);
}

TEST(RuntimeContextAllocator, SetAndGetIOAllocator) {
  SimpleRawBufferAllocator execution_alloc(4);
  SimpleRawBufferAllocator io_alloc(4);
  RuntimeContext ctx(
      RuntimeContextOptions{.allocator = &execution_alloc, .io_allocator = &io_alloc});
  // Until SetActiveAllocator switches it, allocator() reports the execution
  // allocator, matching pre-existing single-allocator behaviour.
  EXPECT_EQ(ctx.allocator(), &execution_alloc);
  EXPECT_EQ(ctx.execution_allocator(), &execution_alloc);
  EXPECT_EQ(ctx.io_allocator(), &io_alloc);
}

TEST(RuntimeContextAllocator, SubgraphInheritsExecutionAndIOAllocators) {
  core::runtime::SimpleRawBufferAllocator execution_alloc(8);
  core::runtime::SimpleRawBufferAllocator io_alloc(8);
  RuntimeContext parent(core::runtime::KernelContext(core::runtime::DefaultOpset(18)),
                        core::runtime::RuntimeContextOptions{.allocator = &execution_alloc,
                                                             .io_allocator = &io_alloc});

  RuntimeContext child = parent.MakeSubgraphContext("body");

  EXPECT_EQ(child.execution_allocator(), &execution_alloc);
  EXPECT_EQ(child.allocator(), &execution_alloc);
  EXPECT_EQ(child.kernel_ctx().allocator, &execution_alloc);
  EXPECT_EQ(child.io_allocator(), &io_alloc);
  EXPECT_EQ(child.value_store_owner(), parent.value_store_owner());
}

TEST(RuntimeContextAllocator, SetActiveAllocatorSwitchesAllocatorAndKernelContext) {
  SimpleRawBufferAllocator execution_alloc(4);
  SimpleRawBufferAllocator io_alloc(4);
  RuntimeContext ctx(
      RuntimeContextOptions{.allocator = &execution_alloc, .io_allocator = &io_alloc});

  RawBufferAllocator *previous = ctx.SetActiveAllocator(&io_alloc);
  EXPECT_EQ(previous, &execution_alloc);
  EXPECT_EQ(ctx.allocator(), &io_alloc);
  EXPECT_EQ(ctx.kernel_ctx().allocator, &io_alloc);
  // execution_allocator() is unaffected by SetActiveAllocator.
  EXPECT_EQ(ctx.execution_allocator(), &execution_alloc);

  previous = ctx.SetActiveAllocator(&execution_alloc);
  EXPECT_EQ(previous, &io_alloc);
  EXPECT_EQ(ctx.allocator(), &execution_alloc);
  EXPECT_EQ(ctx.kernel_ctx().allocator, &execution_alloc);
}

TEST(RuntimeContextAllocator, SetStoresAllocatorBackedTensorData) {
  SimpleRawBufferAllocator alloc(2);
  RuntimeContext ctx(RuntimeContextOptions{.allocator = &alloc});

  ctx.Set("x", core::runtime::Tensor::FromInt32("", {2}, {1, 2}));
  const auto &stored = ctx.Get("x");
  EXPECT_TRUE(stored.has_allocation());
  EXPECT_EQ(stored.data.size(), 0u);
  EXPECT_EQ(stored.size_bytes(), 2u * sizeof(int32_t));
  EXPECT_EQ(alloc.allocated_count(), 1u);
}

TEST(RuntimeContextAllocator, SetPreservesBorrowedInputWithoutAllocation) {
  SimpleRawBufferAllocator alloc(1);
  RuntimeContext ctx(RuntimeContextOptions{.allocator = &alloc});
  const int32_t values[] = {1, 2};
  const auto *bytes = reinterpret_cast<const uint8_t *>(values);

  ctx.Set("x",
          Tensor::Borrow("", static_cast<int32_t>(core::runtime::DataType::INT32), {2}, bytes,
                         sizeof(values)),
          core::runtime::RuntimeEventKind::kInput);

  const Tensor &stored = ctx.Get("x");
  EXPECT_TRUE(stored.is_borrowed());
  EXPECT_EQ(stored.bytes(), bytes);
  EXPECT_EQ(alloc.allocated_count(), 0u);
}

TEST(RuntimeContextAllocator, PutMaterializesBorrowedIntermediate) {
  SimpleRawBufferAllocator alloc(1);
  RuntimeContext ctx(RuntimeContextOptions{.allocator = &alloc});
  const int32_t values[] = {3, 4};
  const auto *bytes = reinterpret_cast<const uint8_t *>(values);

  ctx.Put("x",
          Tensor::Borrow("", static_cast<int32_t>(core::runtime::DataType::INT32), {2}, bytes,
                         sizeof(values)),
          core::runtime::RuntimeEventKind::kIntermediate);

  const Tensor &stored = ctx.Get("x");
  EXPECT_FALSE(stored.is_borrowed());
  EXPECT_TRUE(stored.has_allocation());
  EXPECT_NE(stored.bytes(), bytes);
  EXPECT_EQ(alloc.allocated_count(), 1u);
}

TEST(RuntimeContextAllocator, PutReplacesAndReleasesPreviousAllocation) {
  SimpleRawBufferAllocator alloc(2);
  RuntimeContext ctx(RuntimeContextOptions{.allocator = &alloc});

  ctx.Put("x", core::runtime::Tensor::FromInt32("", {2}, {1, 2}));
  const uint8_t *first = ctx.Get("x").bytes();
  ctx.Put("x", core::runtime::Tensor::FromInt32("", {2}, {3, 4}));
  const uint8_t *second = ctx.Get("x").bytes();

  EXPECT_NE(first, second);
  EXPECT_EQ(alloc.allocated_count(), 1u);
}

TEST(RuntimeContextAllocator, RemoveReleasesAllocatorBackedTensorData) {
  SimpleRawBufferAllocator alloc(1);
  RuntimeContext ctx(RuntimeContextOptions{.allocator = &alloc});

  ctx.Set("x", core::runtime::Tensor::FromInt32("", {1}, {7}));
  EXPECT_EQ(alloc.allocated_count(), 1u);
  EXPECT_TRUE(ctx.Remove("x"));
  EXPECT_EQ(alloc.allocated_count(), 0u);
}

TEST(RuntimeContextAllocator, DestroyingContextReleasesAllocatorBackedTensorData) {
  SimpleRawBufferAllocator alloc(1);
  {
    RuntimeContext ctx(RuntimeContextOptions{.allocator = &alloc});
    ctx.Set("x", core::runtime::Tensor::FromInt32("", {1}, {7}));
    EXPECT_EQ(alloc.allocated_count(), 1u);
  }
  EXPECT_EQ(alloc.allocated_count(), 0u);
}

// ---------------------------------------------------------------------------
// Polymorphism: use RawBufferAllocator* interface
// ---------------------------------------------------------------------------

TEST(RawBufferAllocatorPolymorphism, AllocateAndFreeViaBasePointer) {
  SimpleRawBufferAllocator concrete(3);
  RawBufferAllocator *alloc = &concrete;

  RawBuffer *buf = alloc->Allocate(64);
  ASSERT_NE(buf, nullptr);
  EXPECT_EQ(buf->size(), 64u);
  EXPECT_EQ(alloc->TotalAllocatedSize(), 64u);

  alloc->Free(buf);
  EXPECT_EQ(alloc->TotalAllocatedSize(), 0u);
}

} // namespace Test
