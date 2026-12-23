// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/memory/device_arena.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_session.h"

#include "onnx_core/compute/raw_buffer_allocator.h"
#include "onnx_core/runtime/kernels/elementwise_helpers.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_proto/onnx.h"
#include "onnx_proto/onnx_helper.h"
#include "onnx_proto/stream.h"

#include <gtest/gtest.h>

#include <chrono>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::runtime::AllocationHandle;
using core::runtime::DataType;
using core::runtime::ElementSize;
using core::runtime::FillValueInfo;
using core::runtime::MakeOutputTensor;
using core::runtime::PackedByteSize;
using core::runtime::RawByteBuffer;
using core::runtime::Shape;
using core::runtime::SimpleRawBufferAllocator;
using core::runtime::Tensor;
using core::runtime::TensorFromProto;

namespace Test {

class DeferredInitializerLifetime : public testing::Test {
protected:
  std::filesystem::path directory =
      std::filesystem::temp_directory_path() /
      ("onnx_light_runtime_deferred_" +
       std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));

  void SetUp() override { ASSERT_TRUE(std::filesystem::create_directory(directory)); }
  void TearDown() override { std::filesystem::remove_all(directory); }
};

TEST_F(DeferredInitializerLifetime, PrepareRetainsStorageAcrossUnloadAndReload) {
  for (const bool external : {false, true}) {
    SCOPED_TRACE(external);
    ModelProto original;
    original.set_ir_version(10);
    original.add_opset("", 18);
    original.add_opset("test.deferred", 1);
    auto &graph = original.ref_graph();
    graph.set_name("deferred");
    auto *weight = graph.add_initializer();
    weight->set_name("W");
    weight->set_data_type(TensorProto::FLOAT);
    weight->add_dims(2);
    const std::vector<float> values{3, 4};
    weight->set_raw_data(values.data(), values.size() * sizeof(float));
    graph.add_node("Read", {"W"}, {"Y"}, "test.deferred");
    FillValueInfo(Tensor::FromFloat("Y", {1}, {0}), *graph.add_output());
    const auto path = (directory / "model.onnx").string();
    if (external) {
      utils::TwoFilesWriteStream output(path, (directory / "weights.bin").string());
      SerializeOptions save_options;
      save_options.raw_data_threshold = 0;
      save_options.num_threads = 1;
      ASSERT_TRUE(SerializeModelProtoToStream(original, output, save_options));
    } else {
      ASSERT_TRUE(original.SerializeToFile(path));
    }
    ModelProto model;
    utils::FileStream stream(path);
    ParseOptions options;
    options.defer_weights = true;
    options.raw_data_threshold = 0;
    ASSERT_TRUE(model.ParseFromStream(stream, options));
    core::runtime::RuntimeContext context(
        core::runtime::KernelContext(core::runtime::DefaultOpset(18)));
    context.RegisterCustomKernel(
        "test.deferred", "Read", [](const NodeProto &node, core::runtime::RuntimeContext &rt) {
          const auto weight = rt.Get(node.input(0)).AsFloat();
          rt.Put(node.output(0), Tensor::FromFloat(node.output(0), {1}, {weight[0] + weight[1]}));
        });
    core::runtime::RuntimeSession session(model);
    EXPECT_THROW(session.Prepare(context), std::invalid_argument);
    EXPECT_FALSE(context.HasValue("W"));
    ASSERT_TRUE(model.LoadWeight("W"));
    auto &raw = model.ref_graph().ref_initializer()[0].ref_raw_data();
    const auto *payload = std::as_const(raw).data();
    session.Prepare(context);
    ASSERT_TRUE(raw.has_active_exports());
    EXPECT_EQ(context.Get("W").bytes(), payload);
    ASSERT_TRUE(model.UnloadWeight("W"));
    ASSERT_TRUE(model.LoadWeight("W"));
    EXPECT_NE(std::as_const(raw).data(), payload);
    ASSERT_TRUE(model.UnloadWeight("W"));
    for (int run = 0; run < 2; ++run) {
      session.Run(context);
      EXPECT_EQ(context.Get("W").bytes(), payload);
      EXPECT_FLOAT_EQ(context.Get("Y").AsFloat()[0], 7);
    }
  }
}

TEST(SimpleTensorShape, VectorConstructionHandlesScalarsAndDimensions) {
  for (const auto &dims : {std::vector<int64_t>{}, std::vector<int64_t>{2, 0, 3},
                           std::vector<int64_t>(Shape::kMaxRank, 1)}) {
    const Shape copied(dims);
    EXPECT_EQ(static_cast<std::vector<int64_t>>(copied), dims);
    auto moved_dims = dims;
    const Shape moved(std::move(moved_dims));
    EXPECT_EQ(static_cast<std::vector<int64_t>>(moved), dims);
  }
}

TEST(SimpleTensorShape, EmptyProductsValidateDimensionsWithoutOverflow) {
  const int64_t max = std::numeric_limits<int64_t>::max();
  for (const Shape &shape : {Shape{0, max, 2}, Shape{max, 0, 2}, Shape{max, 2, 0}}) {
    EXPECT_EQ(shape.product(), 0);
    EXPECT_EQ(shape.product(0, shape.size(), "empty"), 0);
  }
  for (const Shape &shape : {Shape{0, -1}, Shape{-1, 0}})
    EXPECT_THROW(shape.product(0, shape.size(), "negative"), std::invalid_argument);
  const Shape shape{max, 2, 0};
  EXPECT_THROW(shape.product(0, 2, "nonempty"), std::invalid_argument);
  EXPECT_EQ(shape.product(2, 2, "scalar"), 1);
}

TEST(SimpleTensorShape, VectorAssignmentHandlesScalarTransitions) {
  Shape copied{2, 3};
  Shape moved{2, 3};
  for (const auto &dims : {std::vector<int64_t>{}, std::vector<int64_t>(Shape::kMaxRank, 1),
                           std::vector<int64_t>{}, std::vector<int64_t>{2, 0, 3}}) {
    copied = dims;
    EXPECT_EQ(static_cast<std::vector<int64_t>>(copied), dims);
    auto moved_dims = dims;
    moved = std::move(moved_dims);
    EXPECT_EQ(static_cast<std::vector<int64_t>>(moved), dims);
  }
}

TEST(SimpleTensorShape, VectorRankValidationPrecedesCopyAndAssignment) {
  const std::vector<int64_t> dims(Shape::kMaxRank + 1, 1);
  EXPECT_THROW({ Shape shape(dims); }, std::invalid_argument);
  EXPECT_THROW({ Shape shape{std::vector<int64_t>(dims)}; }, std::invalid_argument);
  Shape shape{2, 3};
  EXPECT_THROW(shape = dims, std::invalid_argument);
  EXPECT_EQ(shape, (Shape{2, 3}));
  EXPECT_THROW(shape = std::vector<int64_t>(dims), std::invalid_argument);
  EXPECT_EQ(shape, (Shape{2, 3}));
}

TEST(SimpleTensorShape, BinaryBroadcastKeepsStridesInlineThroughMaximumRank) {
  for (const size_t rank : {size_t{3}, Shape::kMaxRank}) {
    SCOPED_TRACE(rank);
    Shape a, b;
    a.assign(rank, 1);
    b.assign(rank, 1);
    a[0] = 2;
    b[rank - 1] = 3;
    const auto x = Tensor::FromFloat("X", a, {2, 3});
    const auto y = Tensor::FromFloat("Y", b, {5, 7, 11});
    const auto info =
        core::runtime::detail::CheckBinaryBroadcast("Mul", "FLOAT", DataType::FLOAT, x, y);
    const auto begin = reinterpret_cast<std::uintptr_t>(&info);
    const auto end = begin + sizeof(info);
    for (const auto *strides : {&info.strides_x, &info.strides_y}) {
      const auto data = reinterpret_cast<std::uintptr_t>(strides->data());
      EXPECT_GE(data, begin);
      EXPECT_LE(data + rank * sizeof(int64_t), end);
    }
    const auto output = core::runtime::detail::BinaryElementwiseAlloc<float, float>(
        "Mul", "FLOAT", DataType::FLOAT, x, y, [](float u, float v) { return u * v; });
    const std::vector<float> expected{10, 14, 22, 15, 21, 33};
    ASSERT_EQ(output.element_count(), static_cast<int64_t>(expected.size()));
    for (size_t i = 0; i < expected.size(); ++i)
      EXPECT_FLOAT_EQ(output.AsFloat()[i], expected[i]);
  }
}

TEST(SimpleTensorSharing, InlineStorageSurvivesSourceWithoutPayloadCopy) {
  Tensor value = Tensor::FromFloat("value", {2}, {3, 4});
  const uint8_t *payload = value.bytes();
  Tensor shared = std::move(value).RetainStorage();
  EXPECT_EQ(value.size_bytes(), 0u);
  EXPECT_EQ(shared.bytes(), payload);
  Tensor next = shared.BorrowView();
  value = Tensor();
  shared = Tensor();
  EXPECT_EQ(next.bytes(), payload);
  EXPECT_EQ(next.AsFloat()[1], 4);
}

TEST(SimpleTensorSharing, RejectsOwnedBorrowedAndEmptyStrings) {
  for (const auto &strings : {std::vector<std::string>{"value"}, std::vector<std::string>{}}) {
    Tensor value = Tensor::MakeString("strings", {static_cast<int64_t>(strings.size())}, strings);
    Tensor borrowed = value.BorrowView();
    EXPECT_THROW(std::move(value).RetainStorage(), std::invalid_argument);
    EXPECT_THROW(std::move(borrowed).RetainStorage(), std::invalid_argument);
    EXPECT_EQ(value.AsStrings(), strings);
    EXPECT_EQ(std::as_const(borrowed).AsStrings(), strings);
  }
}

TEST(SimpleTensorSharing, EmptyNumericStorageRetainsPointers) {
  Tensor empty = Tensor::FromFloat("empty", {0}, {});
  Tensor empty_shared = std::move(empty).RetainStorage();
  EXPECT_EQ(empty_shared.size_bytes(), 0u);
  EXPECT_EQ(empty_shared.bytes(), empty.bytes());
  EXPECT_GT(empty_shared.borrowed_owner().use_count(), 0);
}

TEST(SimpleTensorSharing, BorrowedOwnersRemainAliveAndOwnerlessBorrowsReject) {
  auto data = std::make_shared<std::vector<float>>(1, 3.0f);
  std::weak_ptr<std::vector<float>> weak = data;
  const auto *bytes = reinterpret_cast<const uint8_t *>(data->data());
  Tensor borrowed = Tensor::Borrow("value", DataType::FLOAT, {1}, bytes, sizeof(float), data);
  Tensor retained = std::move(borrowed).RetainStorage();
  borrowed = Tensor();
  data.reset();
  EXPECT_FALSE(weak.expired());
  EXPECT_EQ(retained.bytes(), bytes);
  retained = Tensor();
  EXPECT_TRUE(weak.expired());
  float ownerless = 0;
  Tensor unsafe = Tensor::Borrow("", DataType::FLOAT, {1},
                                 reinterpret_cast<const uint8_t *>(&ownerless), sizeof(float));
  EXPECT_THROW(std::move(unsafe).RetainStorage(), std::invalid_argument);
}

TEST(SimpleTensorSharing, InitializerViewsBorrowStorageAndPreserveProvenance) {
  for (bool raw : {false, true}) {
    SimpleRawBufferAllocator allocator(1);
    TensorProto proto;
    proto.set_data_type(DataType::FLOAT);
    proto.add_dims(1);
    const float initial = 3;
    if (raw)
      proto.set_raw_data(std::string(reinterpret_cast<const char *>(&initial), sizeof(initial)));
    else
      proto.add_float_data(initial);
    Tensor value = Tensor::BorrowInitializer(proto);
    const auto *payload = value.bytes();
    EXPECT_TRUE(value.is_initializer_view());
    EXPECT_EQ(value.borrowed_owner().use_count(), 0);
    Tensor copy(value);
    Tensor assigned;
    assigned = value;
    Tensor moved(std::move(copy));
    EXPECT_FALSE(copy.is_initializer_view());
    Tensor move_assigned;
    move_assigned = std::move(assigned);
    EXPECT_FALSE(assigned.is_initializer_view());
    Tensor view = moved.BorrowView();
    for (const Tensor *tensor : {&value, &moved, &move_assigned, &view}) {
      EXPECT_TRUE(tensor->is_initializer_view());
      EXPECT_EQ(tensor->bytes(), payload);
      EXPECT_FLOAT_EQ(tensor->AsFloat()[0], initial);
    }
    Tensor retained = std::move(view).RetainStorage();
    EXPECT_TRUE(retained.is_initializer_view());
    EXPECT_EQ(retained.bytes(), payload);
    EXPECT_FALSE(retained.ToOwned().is_initializer_view());
    retained.SetAllocation(&allocator, allocator.Allocate(sizeof(float)));
    EXPECT_FALSE(retained.is_initializer_view());
  }
}

TEST(SimpleTensorSharing, InitializerViewsDoNotCertifyOwnerlessExternalStorage) {
  const float external = 3;
  TensorProto proto;
  proto.set_data_type(DataType::FLOAT);
  proto.add_dims(1);
  proto.mutable_raw_data()->assign_borrowed(reinterpret_cast<const uint8_t *>(&external),
                                            sizeof(external));
  Tensor view = Tensor::BorrowInitializer(proto);
  EXPECT_FALSE(view.is_initializer_view());
  EXPECT_THROW(std::move(view).RetainStorage(), std::invalid_argument);
}

TEST(SimpleTensorSharing, IOLeaseSurvivesArenaAndRejectsUnleasedExecutionStorage) {
  auto arena = core::runtime::IOArena::Create(2);
  std::weak_ptr<core::runtime::IOArena> weak = arena;
  Tensor value = Tensor::FromFloat("", {1}, {3}, arena.get());
  const uint8_t *bytes = value.bytes();
  Tensor retained = std::move(value).RetainStorage();
  EXPECT_EQ(retained.bytes(), bytes);
  EXPECT_EQ(arena->TotalAllocatedSize(), sizeof(float));
  value = Tensor();
  arena.reset();
  EXPECT_FALSE(weak.expired());
  EXPECT_EQ(retained.AsFloat()[0], 3);
  retained = Tensor();
  EXPECT_TRUE(weak.expired());
  SimpleRawBufferAllocator execution(2);
  Tensor unsafe = Tensor::FromFloat("", {1}, {4}, &execution);
  EXPECT_THROW(std::move(unsafe).RetainStorage(), std::invalid_argument);
  EXPECT_TRUE(unsafe.has_allocation());
}

TEST(SimpleTensorSharing, ReplacingBorrowWithAllocationReplacesItsLifetimeOwner) {
  auto data = std::make_shared<std::vector<float>>(1, 3.0f);
  std::weak_ptr<std::vector<float>> old_owner = data;
  Tensor value =
      Tensor::Borrow("", DataType::FLOAT, {1}, reinterpret_cast<const uint8_t *>(data->data()),
                     sizeof(float), data);
  data.reset();
  auto arena = core::runtime::IOArena::Create(2);
  value.SetAllocation(arena.get(), arena->Allocate(sizeof(float)));
  value.AsFloat()[0] = 4;
  EXPECT_TRUE(old_owner.expired());
  Tensor retained = std::move(value).RetainStorage();
  value = Tensor();
  arena.reset();
  EXPECT_EQ(retained.AsFloat()[0], 4);
}

// ---------------------------------------------------------------------------
// ElementSize
// ---------------------------------------------------------------------------

TEST(SimpleTensorElementSize, KnownTypes) {
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::FLOAT)), sizeof(float));
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::DOUBLE)), sizeof(double));
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::INT32)), sizeof(int32_t));
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::INT64)), sizeof(int64_t));
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::UINT8)), 1u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::INT8)), 1u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::BOOL)), 1u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::FLOAT8E4M3FN)), 1u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::FLOAT8E4M3FNUZ)), 1u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::FLOAT8E5M2)), 1u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::FLOAT8E5M2FNUZ)), 1u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::FLOAT8E8M0)), 1u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::UINT16)), 2u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::INT16)), 2u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::FLOAT16)), 2u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::BFLOAT16)), 2u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::UINT32)), 4u);
  EXPECT_EQ(ElementSize(static_cast<int32_t>(DataType::UINT64)), 8u);
}

TEST(SimpleTensorElementSize, UnsupportedThrows) {
  EXPECT_THROW(ElementSize(static_cast<int32_t>(DataType::UNDEFINED)), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// PackedByteSize
// ---------------------------------------------------------------------------

TEST(SimpleTensorPackedByteSize, SubByteTypes) {
  EXPECT_EQ(PackedByteSize(static_cast<int32_t>(DataType::INT4), 0), 0u);
  EXPECT_EQ(PackedByteSize(static_cast<int32_t>(DataType::INT4), 1), 1u);
  EXPECT_EQ(PackedByteSize(static_cast<int32_t>(DataType::UINT4), 3), 2u);
  EXPECT_EQ(PackedByteSize(static_cast<int32_t>(DataType::FLOAT4E2M1), 4), 2u);
  EXPECT_EQ(PackedByteSize(static_cast<int32_t>(DataType::INT2), 4), 1u);
  EXPECT_EQ(PackedByteSize(static_cast<int32_t>(DataType::UINT2), 5), 2u);
  EXPECT_EQ(PackedByteSize(static_cast<int32_t>(DataType::FLOAT6E2M3), 4), 3u);
  EXPECT_EQ(PackedByteSize(static_cast<int32_t>(DataType::FLOAT6E3M2), 5), 4u);
}

TEST(SimpleTensorPackedByteSize, RegularTypes) {
  EXPECT_EQ(PackedByteSize(static_cast<int32_t>(DataType::FLOAT), 4), 16u);
  EXPECT_EQ(PackedByteSize(static_cast<int32_t>(DataType::INT64), 3), 24u);
}

TEST(SimpleTensorPackedByteSize, NegativeCountThrows) {
  EXPECT_THROW(PackedByteSize(static_cast<int32_t>(DataType::FLOAT), -1), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Typed factories
// ---------------------------------------------------------------------------

TEST(SimpleTensorFactories, FromFloat) {
  Tensor t = Tensor::FromFloat("x", {2}, {1.5f, -2.5f});
  EXPECT_EQ(t.name, "x");
  EXPECT_EQ(t.data_type, static_cast<int32_t>(DataType::FLOAT));
  ASSERT_EQ(t.element_count(), 2);
  EXPECT_FLOAT_EQ(t.AsFloat()[0], 1.5f);
  EXPECT_FLOAT_EQ(t.AsFloat()[1], -2.5f);
}

TEST(SimpleTensorFactories, FromDouble) {
  Tensor t = Tensor::FromDouble("d", {1}, {3.25});
  EXPECT_EQ(t.data_type, static_cast<int32_t>(DataType::DOUBLE));
  EXPECT_DOUBLE_EQ(t.AsDouble()[0], 3.25);
}

TEST(SimpleTensorFactories, FromInt32AndInt64) {
  Tensor i32 = Tensor::FromInt32("i32", {2}, {7, -3});
  EXPECT_EQ(i32.AsInt32()[0], 7);
  EXPECT_EQ(i32.AsInt32()[1], -3);
  Tensor i64 = Tensor::FromInt64("i64", {2}, {100, -200});
  EXPECT_EQ(i64.AsInt64()[0], 100);
  EXPECT_EQ(i64.AsInt64()[1], -200);
}

TEST(SimpleTensorFactories, FromInt8AndUint8) {
  Tensor i8 = Tensor::FromInt8("i8", {2}, {-1, 2});
  EXPECT_EQ(i8.AsInt8()[0], -1);
  EXPECT_EQ(i8.AsInt8()[1], 2);
  Tensor u8 = Tensor::FromUint8("u8", {2}, {200, 5});
  EXPECT_EQ(u8.AsUint8()[0], 200);
  EXPECT_EQ(u8.AsUint8()[1], 5);
}

TEST(SimpleTensorFactories, FromInt16AndUint16) {
  Tensor i16 = Tensor::FromInt16("i16", {2}, {-30000, 30000});
  EXPECT_EQ(i16.AsInt16()[0], -30000);
  EXPECT_EQ(i16.AsInt16()[1], 30000);
  Tensor u16 = Tensor::FromUint16("u16", {2}, {60000, 1});
  EXPECT_EQ(u16.AsUint16()[0], 60000);
  EXPECT_EQ(u16.AsUint16()[1], 1);
}

TEST(SimpleTensorFactories, FromUint32AndUint64) {
  Tensor u32 = Tensor::FromUint32("u32", {2}, {4000000000u, 1u});
  EXPECT_EQ(u32.AsUint32()[0], 4000000000u);
  EXPECT_EQ(u32.AsUint32()[1], 1u);
  Tensor u64 = Tensor::FromUint64("u64", {1}, {18000000000000000000ull});
  EXPECT_EQ(u64.AsUint64()[0], 18000000000000000000ull);
}

TEST(SimpleTensorFactories, FromBool) {
  Tensor b = Tensor::FromBool("b", {3}, {1, 0, 5});
  EXPECT_EQ(b.data_type, static_cast<int32_t>(DataType::BOOL));
  const uint8_t *v = b.AsBool();
  EXPECT_EQ(v[0], 1);
  EXPECT_EQ(v[1], 0);
  EXPECT_EQ(v[2], 1); // Any non-zero maps to 1.
}

TEST(SimpleTensorFactories, FromBoolWithAllocator) {
  SimpleRawBufferAllocator alloc(2);
  Tensor b = Tensor::FromBool("b", {2}, {0, 7}, &alloc);
  EXPECT_TRUE(b.has_allocation());
  EXPECT_EQ(b.AsBool()[0], 0);
  EXPECT_EQ(b.AsBool()[1], 1);
}

TEST(SimpleTensorFactories, FromStrings) {
  Tensor s = Tensor::FromStrings("s", {2}, {"foo", "bar"});
  EXPECT_EQ(s.data_type, static_cast<int32_t>(DataType::STRING));
  ASSERT_EQ(s.AsStrings().size(), 2u);
  EXPECT_EQ(s.AsStrings()[0], "foo");
  EXPECT_EQ(s.AsStrings()[1], "bar");
}

TEST(SimpleTensorFactories, ShapeMismatchThrows) {
  EXPECT_THROW(Tensor::FromFloat("x", {3}, {1.0f, 2.0f}), std::invalid_argument);
  EXPECT_THROW(Tensor::FromBool("b", {3}, {1, 0}), std::invalid_argument);
  EXPECT_THROW(Tensor::FromStrings("s", {3}, {"a", "b"}), std::invalid_argument);
}

TEST(SimpleTensorFactories, WithAllocator) {
  SimpleRawBufferAllocator alloc(2);
  Tensor t = Tensor::FromFloat("x", {2}, {1.0f, 2.0f}, &alloc);
  EXPECT_TRUE(t.has_allocation());
  EXPECT_FLOAT_EQ(t.AsFloat()[0], 1.0f);
  EXPECT_FLOAT_EQ(t.AsFloat()[1], 2.0f);
}

// ---------------------------------------------------------------------------
// element_count / element_size
// ---------------------------------------------------------------------------

TEST(SimpleTensorMeta, ElementCountAndSize) {
  Tensor t = Tensor::FromInt64("x", {2, 3}, {1, 2, 3, 4, 5, 6});
  EXPECT_EQ(t.element_count(), 6);
  EXPECT_EQ(t.element_size(), sizeof(int64_t));
}

// ---------------------------------------------------------------------------
// Typed accessors mismatch throws
// ---------------------------------------------------------------------------

TEST(SimpleTensorAccessors, WrongTypeThrows) {
  Tensor t = Tensor::FromFloat("x", {1}, {1.0f});
  EXPECT_THROW(t.AsInt64(), std::invalid_argument);
  const Tensor &ct = t;
  EXPECT_THROW(ct.AsInt64(), std::invalid_argument);
}

TEST(SimpleTensorAccessors, AsBoolWrongTypeThrows) {
  Tensor t = Tensor::FromFloat("x", {1}, {1.0f});
  EXPECT_THROW(t.AsBool(), std::invalid_argument);
  const Tensor &ct = t;
  EXPECT_THROW(ct.AsBool(), std::invalid_argument);
}

TEST(SimpleTensorAccessors, AsStringsWrongTypeThrows) {
  Tensor t = Tensor::FromFloat("x", {1}, {1.0f});
  EXPECT_THROW(t.AsStrings(), std::invalid_argument);
  const Tensor &ct = t;
  EXPECT_THROW(ct.AsStrings(), std::invalid_argument);
}

TEST(SimpleTensorAccessors, MutableAsFloatWrites) {
  Tensor t = Tensor::FromFloat("x", {2}, {1.0f, 2.0f});
  t.AsFloat()[0] = 9.0f;
  EXPECT_FLOAT_EQ(t.AsFloat()[0], 9.0f);
}

// ---------------------------------------------------------------------------
// Copy / move semantics
// ---------------------------------------------------------------------------

TEST(SimpleTensorCopyMove, InlineCopyIsIndependent) {
  Tensor a = Tensor::FromFloat("a", {2}, {1.0f, 2.0f});
  Tensor b = a; // copy ctor
  b.AsFloat()[0] = 42.0f;
  EXPECT_FLOAT_EQ(a.AsFloat()[0], 1.0f);
  EXPECT_FLOAT_EQ(b.AsFloat()[0], 42.0f);
}

TEST(SimpleTensorCopyMove, CopyAssign) {
  Tensor a = Tensor::FromInt32("a", {2}, {1, 2});
  Tensor b = Tensor::FromInt32("b", {1}, {9});
  b = a; // copy assignment
  ASSERT_EQ(b.element_count(), 2);
  EXPECT_EQ(b.AsInt32()[0], 1);
  EXPECT_EQ(b.AsInt32()[1], 2);
}

TEST(SimpleTensorCopyMove, SelfCopyAssign) {
  Tensor a = Tensor::FromInt32("a", {2}, {1, 2});
  const Tensor &ref = a;
  a = ref; // self assignment
  EXPECT_EQ(a.AsInt32()[0], 1);
  EXPECT_EQ(a.AsInt32()[1], 2);
}

TEST(SimpleTensorCopyMove, AllocatorBackedCopyIsDeep) {
  SimpleRawBufferAllocator alloc(4);
  Tensor a = Tensor::FromFloat("a", {2}, {1.0f, 2.0f}, &alloc);
  Tensor b = a; // deep copy from same allocator
  ASSERT_TRUE(b.has_allocation());
  EXPECT_NE(a.allocation(), b.allocation());
  b.AsFloat()[0] = 7.0f;
  EXPECT_FLOAT_EQ(a.AsFloat()[0], 1.0f);
  EXPECT_FLOAT_EQ(b.AsFloat()[0], 7.0f);
}

TEST(SimpleTensorCopyMove, AllocatorBackedCopyAssignIsDeep) {
  SimpleRawBufferAllocator alloc(4);
  Tensor a = Tensor::FromFloat("a", {2}, {1.0f, 2.0f}, &alloc);
  Tensor b = Tensor::FromFloat("b", {1}, {5.0f});
  b = a;
  ASSERT_TRUE(b.has_allocation());
  EXPECT_NE(a.allocation(), b.allocation());
  EXPECT_FLOAT_EQ(b.AsFloat()[1], 2.0f);
}

TEST(SimpleTensorCopyMove, MoveCtorTransfersAllocation) {
  SimpleRawBufferAllocator alloc(2);
  Tensor a = Tensor::FromFloat("a", {2}, {1.0f, 2.0f}, &alloc);
  Tensor b = std::move(a);
  EXPECT_TRUE(b.has_allocation());
  EXPECT_FALSE(a.has_allocation());
  EXPECT_FLOAT_EQ(b.AsFloat()[0], 1.0f);
}

TEST(SimpleTensorCopyMove, MoveAssignTransfersAllocation) {
  SimpleRawBufferAllocator alloc(2);
  Tensor a = Tensor::FromFloat("a", {2}, {1.0f, 2.0f}, &alloc);
  Tensor b = Tensor::FromFloat("b", {1}, {5.0f});
  b = std::move(a);
  EXPECT_TRUE(b.has_allocation());
  EXPECT_FALSE(a.has_allocation());
  EXPECT_FLOAT_EQ(b.AsFloat()[1], 2.0f);
}

TEST(SimpleTensorCopyMove, SelfMoveAssign) {
  Tensor a = Tensor::FromInt32("a", {1}, {5});
  Tensor &ref = a;
  a = std::move(ref); // self move assignment is a no-op
  EXPECT_EQ(a.AsInt32()[0], 5);
}

TEST(SimpleTensorCopyMove, RawByteBufferMoveKeepsStorage) {
  RawByteBuffer bytes(2 * sizeof(float));
  uint8_t *original = bytes.data();
  Tensor tensor = Tensor::FromRawBytes("moved", DataType::FLOAT, {2}, std::move(bytes));
  EXPECT_EQ(tensor.data.data(), original);
}

TEST(AllocationHandle, MoveTransfersAndReturnsAllocationOnce) {
  SimpleRawBufferAllocator allocator(2);
  auto *buffer = allocator.Allocate(16);
  ASSERT_NE(buffer, nullptr);
  const auto *data = buffer->data();

  {
    AllocationHandle first(&allocator, buffer);
    EXPECT_EQ(first.buffer()->data(), data);
    EXPECT_EQ(first.owner(), &allocator);
    EXPECT_EQ(first.logical_size(), 16u);
    EXPECT_GE(first.retained_capacity(), first.logical_size());

    AllocationHandle second(std::move(first));
    EXPECT_FALSE(first);
    EXPECT_TRUE(second);
    EXPECT_EQ(allocator.allocated_count(), 1u);

    AllocationHandle third;
    third = std::move(second);
    EXPECT_FALSE(second);
    EXPECT_TRUE(third);
    EXPECT_EQ(allocator.allocated_count(), 1u);
  }

  EXPECT_EQ(allocator.allocated_count(), 0u);
}

TEST(AllocationHandle, TensorReleaseOutlivesTensorAndReturnsOnLastOwner) {
  SimpleRawBufferAllocator allocator(2);
  AllocationHandle external;
  {
    Tensor tensor = Tensor::FromFloat("x", {2}, {1.0f, 2.0f}, &allocator);
    external = tensor.ReleaseAllocation();
    EXPECT_FALSE(tensor.has_allocation());
    EXPECT_TRUE(external);
    EXPECT_EQ(allocator.allocated_count(), 1u);
  }

  EXPECT_EQ(allocator.allocated_count(), 1u);
  external.Reset();
  EXPECT_EQ(allocator.allocated_count(), 0u);
  external.Reset();
  EXPECT_EQ(allocator.allocated_count(), 0u);
}

// ---------------------------------------------------------------------------
// Borrow / BorrowStrings / ToOwned / is_borrowed
// ---------------------------------------------------------------------------

TEST(SimpleTensorBorrow, BorrowBytes) {
  const float vals[] = {1.0f, 2.0f, 3.0f};
  Tensor t = Tensor::Borrow("b", static_cast<int32_t>(DataType::FLOAT), {3},
                            reinterpret_cast<const uint8_t *>(vals), sizeof(vals));
  EXPECT_TRUE(t.is_borrowed());
  EXPECT_EQ(t.size_bytes(), sizeof(vals));
  EXPECT_FLOAT_EQ(t.AsFloat()[2], 3.0f);
}

TEST(SimpleTensorBorrow, RetainsBorrowedOwnerAcrossProtoRelease) {
  TensorProto proto;
  proto.set_name("mapped");
  proto.set_data_type(TensorProto::DataType::FLOAT);
  proto.add_dims(1);
  auto storage = std::make_shared<std::vector<float>>(std::initializer_list<float>{4.0f});
  std::shared_ptr<void> owner = storage;
  proto.ref_raw_data().assign_borrowed(reinterpret_cast<const uint8_t *>(storage->data()),
                                       sizeof(float), owner);

  Tensor tensor = TensorFromProto(proto);
  const uint8_t *payload = tensor.bytes();
  proto.clear_raw_data();
  storage.reset();
  owner.reset();

  EXPECT_EQ(tensor.bytes(), payload);
  EXPECT_TRUE(tensor.borrowed_owner());
  EXPECT_FLOAT_EQ(tensor.AsFloat()[0], 4.0f);
}

TEST(SimpleTensorBorrow, BorrowViewReusesPayloadAndOwner) {
  auto storage = std::make_shared<std::vector<float>>(std::initializer_list<float>{2.0f, 3.0f});
  Tensor source = Tensor::Borrow("source", static_cast<int32_t>(DataType::FLOAT), {2},
                                 reinterpret_cast<const uint8_t *>(storage->data()),
                                 2 * sizeof(float), storage);

  Tensor view = source.BorrowView();

  EXPECT_EQ(view.bytes(), source.bytes());
  EXPECT_EQ(view.borrowed_owner(), source.borrowed_owner());
  EXPECT_TRUE(view.name.empty());
  EXPECT_EQ(view.slot, source.slot);
  EXPECT_EQ(view.shape, source.shape);
}

TEST(SimpleTensorBorrow, ToOwnedDetachesBytes) {
  const float vals[] = {4.0f, 5.0f};
  Tensor borrowed = Tensor::Borrow("b", static_cast<int32_t>(DataType::FLOAT), {2},
                                   reinterpret_cast<const uint8_t *>(vals), sizeof(vals));
  Tensor owned = borrowed.ToOwned();
  EXPECT_FALSE(owned.is_borrowed());
  EXPECT_FLOAT_EQ(owned.AsFloat()[0], 4.0f);
  EXPECT_FLOAT_EQ(owned.AsFloat()[1], 5.0f);
}

TEST(SimpleTensorBorrow, BorrowStringsAndToOwned) {
  std::vector<std::string> strings{"a", "b"};
  Tensor borrowed = Tensor::BorrowStrings("s", {2}, strings);
  EXPECT_TRUE(borrowed.is_borrowed());
  const Tensor &cborrowed = borrowed;
  ASSERT_EQ(cborrowed.AsStrings().size(), 2u);
  EXPECT_EQ(cborrowed.AsStrings()[1], "b");
  Tensor owned = borrowed.ToOwned();
  EXPECT_FALSE(owned.is_borrowed());
  EXPECT_EQ(owned.AsStrings()[0], "a");
}

TEST(SimpleTensorBorrow, BorrowedStringsMutableAsStringsThrows) {
  std::vector<std::string> strings{"a"};
  Tensor borrowed = Tensor::BorrowStrings("s", {1}, strings);
  EXPECT_THROW(borrowed.AsStrings(), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// MakeOutputTensor
// ---------------------------------------------------------------------------

TEST(SimpleTensorMakeOutput, WithoutAllocator) {
  Tensor t =
      MakeOutputTensor(static_cast<int32_t>(DataType::FLOAT), {2}, 2 * sizeof(float), nullptr);
  EXPECT_FALSE(t.has_allocation());
  EXPECT_EQ(t.size_bytes(), 2 * sizeof(float));
  // The buffer is left uninitialised; callers fully overwrite it. Verify it is
  // writable and reads back the written values.
  t.AsFloat()[0] = 1.5f;
  t.AsFloat()[1] = -2.5f;
  EXPECT_FLOAT_EQ(t.AsFloat()[0], 1.5f);
  EXPECT_FLOAT_EQ(t.AsFloat()[1], -2.5f);
}

TEST(SimpleTensorMakeOutput, WithAllocator) {
  SimpleRawBufferAllocator alloc(2);
  Tensor t =
      MakeOutputTensor(static_cast<int32_t>(DataType::FLOAT), {2}, 2 * sizeof(float), &alloc);
  EXPECT_TRUE(t.has_allocation());
  EXPECT_EQ(t.size_bytes(), 2 * sizeof(float));
}

// ---------------------------------------------------------------------------
// FillValueInfo
// ---------------------------------------------------------------------------

TEST(SimpleTensorFillValueInfo, PopulatesTypeAndShape) {
  Tensor t = Tensor::FromInt64("t", {2, 3}, {1, 2, 3, 4, 5, 6});
  ValueInfoProto vi;
  FillValueInfo(t, vi);
  EXPECT_EQ(vi.name(), "t");
  ASSERT_TRUE(vi.type().has_tensor_type());
  EXPECT_EQ(vi.type().tensor_type().elem_type(), static_cast<int32_t>(DataType::INT64));
  ASSERT_TRUE(vi.type().tensor_type().has_shape());
  const auto &shape = vi.type().tensor_type().shape();
  ASSERT_EQ(shape.dim().size(), 2);
  EXPECT_EQ(shape.dim()[0].dim_value(), 2);
  EXPECT_EQ(shape.dim()[1].dim_value(), 3);
}

// ---------------------------------------------------------------------------
// TensorFromProto — additional dtype paths
// ---------------------------------------------------------------------------

TEST(SimpleTensorFromProto, DoubleTypedField) {
  TensorProto tp;
  tp.set_name("d");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::DOUBLE);
  tp.add_double_data(1.5);
  tp.add_double_data(2.5);
  Tensor t = TensorFromProto(tp);
  EXPECT_DOUBLE_EQ(t.AsDouble()[0], 1.5);
  EXPECT_DOUBLE_EQ(t.AsDouble()[1], 2.5);
}

TEST(SimpleTensorFromProto, Complex64TypedField) {
  TensorProto tp;
  tp.set_name("c64");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::COMPLEX64);
  const float values[] = {1.0f, -2.0f, 3.5f, 4.5f};
  for (const float value : values) {
    tp.add_float_data(value);
  }
  Tensor t = TensorFromProto(tp);
  ASSERT_EQ(t.size_bytes(), sizeof(values));
  EXPECT_EQ(std::memcmp(t.bytes(), values, sizeof(values)), 0);
}

TEST(SimpleTensorFromProto, Complex128TypedField) {
  TensorProto tp;
  tp.set_name("c128");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::COMPLEX128);
  const double values[] = {1.0, -2.0, 3.5, 4.5};
  for (const double value : values) {
    tp.add_double_data(value);
  }
  Tensor t = TensorFromProto(tp);
  ASSERT_EQ(t.size_bytes(), sizeof(values));
  EXPECT_EQ(std::memcmp(t.bytes(), values, sizeof(values)), 0);
}

TEST(SimpleTensorFromProto, Uint64TypedField) {
  TensorProto tp;
  tp.set_name("u64");
  tp.ref_dims().push_back(1);
  tp.set_data_type(TensorProto::DataType::UINT64);
  tp.add_uint64_data(123456789ull);
  Tensor t = TensorFromProto(tp);
  EXPECT_EQ(t.AsUint64()[0], 123456789ull);
}

TEST(SimpleTensorFromProto, Uint32TypedField) {
  TensorProto tp;
  tp.set_name("u32");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::UINT32);
  tp.add_uint64_data(7u);
  tp.add_uint64_data(4000000000u);
  Tensor t = TensorFromProto(tp);
  EXPECT_EQ(t.AsUint32()[0], 7u);
  EXPECT_EQ(t.AsUint32()[1], 4000000000u);
}

TEST(SimpleTensorFromProto, Int16FromInt32Field) {
  TensorProto tp;
  tp.set_name("i16");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::INT16);
  tp.add_int32_data(-3);
  tp.add_int32_data(5);
  Tensor t = TensorFromProto(tp);
  EXPECT_EQ(t.AsInt16()[0], -3);
  EXPECT_EQ(t.AsInt16()[1], 5);
}

TEST(SimpleTensorFromProto, Int8FromInt32Field) {
  TensorProto tp;
  tp.set_name("i8");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::INT8);
  tp.add_int32_data(-1);
  tp.add_int32_data(2);
  Tensor t = TensorFromProto(tp);
  EXPECT_EQ(t.AsInt8()[0], -1);
  EXPECT_EQ(t.AsInt8()[1], 2);
}

TEST(SimpleTensorFromProto, SubByteInt4FromInt32Field) {
  TensorProto tp;
  tp.set_name("i4");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::INT4);
  // Two 4-bit elements packed into one byte.
  tp.add_int32_data(0x21);
  Tensor t = TensorFromProto(tp);
  EXPECT_EQ(t.size_bytes(), 1u);
  EXPECT_EQ(t.bytes()[0], 0x21);
}

TEST(SimpleTensorFromProto, Float6FromInt32Field) {
  TensorProto tp;
  tp.set_name("fp6");
  tp.ref_dims().push_back(4);
  tp.set_data_type(TensorProto::DataType::FLOAT6E2M3);
  tp.add_int32_data(1);
  tp.add_int32_data(2);
  tp.add_int32_data(3);
  tp.add_int32_data(4);
  Tensor t = TensorFromProto(tp);
  ASSERT_EQ(t.size_bytes(), 3u);
  EXPECT_EQ(t.bytes()[0], 0x81);
  EXPECT_EQ(t.bytes()[1], 0x30);
  EXPECT_EQ(t.bytes()[2], 0x10);
}

TEST(SimpleTensorFromProto, StringField) {
  TensorProto tp;
  tp.set_name("s");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::STRING);
  tp.add_string_data("hello");
  tp.add_string_data("world");
  Tensor t = TensorFromProto(tp);
  ASSERT_EQ(t.AsStrings().size(), 2u);
  EXPECT_EQ(t.AsStrings()[0], "hello");
  EXPECT_EQ(t.AsStrings()[1], "world");
}

TEST(SimpleTensorFromProto, RawDataIsBorrowed) {
  TensorProto tp;
  tp.set_name("r");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::INT32);
  const int32_t vals[] = {11, 22};
  const auto *raw_ptr = reinterpret_cast<const uint8_t *>(vals);
  tp.ref_raw_data() = std::vector<uint8_t>(raw_ptr, raw_ptr + sizeof(vals));
  Tensor t = TensorFromProto(tp);
  EXPECT_TRUE(t.is_borrowed());
  EXPECT_EQ(t.AsInt32()[0], 11);
  EXPECT_EQ(t.AsInt32()[1], 22);
}

TEST(SimpleTensorFromProto, WithAllocator) {
  SimpleRawBufferAllocator alloc(2);
  TensorProto tp;
  tp.set_name("f");
  tp.ref_dims().push_back(2);
  tp.set_data_type(TensorProto::DataType::FLOAT);
  tp.add_float_data(1.0f);
  tp.add_float_data(2.0f);
  Tensor t = TensorFromProto(tp, &alloc);
  EXPECT_TRUE(t.has_allocation());
  EXPECT_FLOAT_EQ(t.AsFloat()[1], 2.0f);
}

TEST(SimpleTensorFromProto, RejectsMismatchedTypedPayloads) {
  const std::vector<DataType> types = {
      DataType::FLOAT, DataType::DOUBLE,     DataType::COMPLEX64,  DataType::COMPLEX128,
      DataType::INT64, DataType::UINT64,     DataType::UINT32,     DataType::INT32,
      DataType::INT16, DataType::UINT16,     DataType::FLOAT16,    DataType::BFLOAT16,
      DataType::INT8,  DataType::UINT8,      DataType::BOOL,       DataType::FLOAT8E4M3FN,
      DataType::INT4,  DataType::UINT4,      DataType::FLOAT4E2M1, DataType::INT2,
      DataType::UINT2, DataType::FLOAT6E2M3, DataType::FLOAT6E3M2, DataType::STRING};
  for (DataType dtype : types) {
    for (size_t count : {0u, 1u, 3u, 11u}) {
      SCOPED_TRACE(static_cast<int32_t>(dtype));
      SCOPED_TRACE(count);
      TensorProto tp;
      tp.set_data_type(dtype);
      tp.ref_dims().push_back(5);
      for (size_t i = 0; i < count; ++i) {
        tp.add_float_data(1);
        tp.add_double_data(1);
        tp.add_int64_data(1);
        tp.add_uint64_data(1);
        tp.add_int32_data(1);
        tp.add_string_data("a");
      }
      // Packed 4-bit fields need three bytes for five elements.
      if (count == 3 &&
          (dtype == DataType::INT4 || dtype == DataType::UINT4 || dtype == DataType::FLOAT4E2M1))
        tp.ref_dims()[0] = 3;
      SimpleRawBufferAllocator allocator(1);
      EXPECT_THROW(TensorFromProto(tp), std::invalid_argument);
      EXPECT_THROW(TensorFromProto(tp, &allocator), std::invalid_argument);
    }
  }

  TensorProto tp;
  tp.set_data_type(DataType::FLOAT);
  tp.ref_dims().push_back(3);
  tp.add_float_data(1);
  tp.add_float_data(2);
  EXPECT_THROW(TensorFromProto(tp), std::invalid_argument);
}

TEST(SimpleTensorFromProto, PackedPayloadsMatchRoundedByteSizes) {
  for (DataType dtype : {DataType::INT4, DataType::UINT4, DataType::FLOAT4E2M1, DataType::INT2,
                         DataType::UINT2, DataType::FLOAT6E2M3, DataType::FLOAT6E3M2}) {
    for (int64_t count : {0, 1, 2, 3, 4, 5}) {
      SCOPED_TRACE(static_cast<int32_t>(dtype));
      SCOPED_TRACE(count);
      const size_t bytes = PackedByteSize(dtype, count);
      TensorProto tp;
      tp.set_data_type(dtype);
      tp.ref_dims().push_back(count);
      const bool float6 = dtype == DataType::FLOAT6E2M3 || dtype == DataType::FLOAT6E3M2;
      for (size_t i = 0; i < (float6 ? static_cast<size_t>(count) : bytes); ++i)
        tp.add_int32_data(1);
      Tensor typed = TensorFromProto(tp);
      EXPECT_EQ(typed.size_bytes(), bytes);
      if (float6 && count == 3) {
        tp.ref_dims()[0] = 4; // Three and four FLOAT6 elements both occupy three bytes.
        EXPECT_THROW(TensorFromProto(tp), std::invalid_argument);
        tp.ref_dims()[0] = count;
      }
      tp.ref_raw_data() = std::vector<uint8_t>(bytes, 1);
      EXPECT_EQ(TensorFromProto(tp).size_bytes(), bytes);
      tp.ref_raw_data() = std::vector<uint8_t>(bytes + 1, 1);
      EXPECT_THROW(TensorFromProto(tp), std::invalid_argument);
      if (bytes > 0) {
        tp.ref_raw_data() = std::vector<uint8_t>(bytes - 1, 1);
        EXPECT_THROW(TensorFromProto(tp), std::invalid_argument);
      }
    }
  }
}

TEST(SimpleTensorFromProto, ScalarsAndEmptyTensors) {
  for (DataType dtype : {DataType::FLOAT, DataType::STRING}) {
    TensorProto tp;
    tp.set_data_type(dtype);
    EXPECT_THROW(TensorFromProto(tp), std::invalid_argument);
    if (dtype == DataType::FLOAT)
      tp.add_float_data(2);
    else
      tp.add_string_data("scalar");
    EXPECT_EQ(TensorFromProto(tp).element_count(), 1);
    tp.ref_dims().push_back(0);
    EXPECT_THROW(TensorFromProto(tp), std::invalid_argument);

    TensorProto empty;
    empty.set_data_type(dtype);
    empty.ref_dims().push_back(3);
    empty.ref_dims().push_back(2);
    empty.ref_dims().push_back(0);
    Tensor t = TensorFromProto(empty);
    EXPECT_EQ(t.size_bytes(), 0u);
    EXPECT_EQ(t.shape.back(), 0);
    if (dtype == DataType::FLOAT) {
      tp.ref_dims().clear();
      tp.ref_raw_data() = std::vector<uint8_t>(sizeof(float), 0);
      EXPECT_EQ(TensorFromProto(tp).element_count(), 1);
      tp.ref_dims().push_back(0);
      EXPECT_THROW(TensorFromProto(tp), std::invalid_argument);
      tp.ref_raw_data() = std::vector<uint8_t>{};
      EXPECT_EQ(TensorFromProto(tp).size_bytes(), 0u);
    }
  }
}

TEST(SimpleTensorFromProto, RejectsInvalidDimensionsAndOverflow) {
  for (bool raw : {false, true}) {
    for (const std::vector<int64_t> &dims :
         {std::vector<int64_t>{std::numeric_limits<int64_t>::min()}, std::vector<int64_t>{0, -1},
          std::vector<int64_t>{std::numeric_limits<int64_t>::max(), 2},
          std::vector<int64_t>{std::numeric_limits<int64_t>::max()}}) {
      TensorProto tp;
      tp.set_data_type(DataType::FLOAT);
      for (int64_t dimension : dims)
        tp.ref_dims().push_back(dimension);
      if (raw)
        tp.ref_raw_data() = std::vector<uint8_t>{1};
      EXPECT_THROW(TensorFromProto(tp), std::invalid_argument);
    }
  }
  for (bool raw : {false, true}) {
    TensorProto tp;
    tp.set_data_type(DataType::FLOAT);
    tp.ref_dims().push_back(std::numeric_limits<int64_t>::max());
    tp.ref_dims().push_back(2);
    tp.ref_dims().push_back(0);
    if (raw)
      tp.ref_raw_data() = std::vector<uint8_t>{};
    const Tensor tensor = TensorFromProto(tp);
    EXPECT_EQ(tensor.size_bytes(), 0u);
    EXPECT_EQ(tensor.shape.back(), 0);
  }
  const int64_t max_count = std::numeric_limits<int64_t>::max();
  if (sizeof(size_t) >= sizeof(int64_t)) {
    EXPECT_EQ(PackedByteSize(DataType::INT4, max_count), static_cast<size_t>(max_count / 2 + 1));
    EXPECT_EQ(PackedByteSize(DataType::INT2, max_count), static_cast<size_t>(max_count / 4 + 1));
  }
  EXPECT_THROW(PackedByteSize(DataType::COMPLEX128, max_count), std::invalid_argument);
  for (bool raw : {false, true}) {
    TensorProto tp;
    tp.set_data_type(DataType::UNDEFINED);
    tp.ref_dims().push_back(0);
    if (raw)
      tp.ref_raw_data() = std::vector<uint8_t>{};
    EXPECT_THROW(TensorFromProto(tp), std::invalid_argument);
  }
}

TEST(SimpleTensorFromProto, ValidatesRawPayloadAndPreservesOwner) {
  auto owner = std::make_shared<std::vector<uint8_t>>(3 * sizeof(float), 0);
  TensorProto tp;
  tp.set_data_type(DataType::FLOAT);
  tp.ref_dims().push_back(3);
  tp.ref_raw_data().assign_borrowed(owner->data(), owner->size(), owner);
  SimpleRawBufferAllocator allocator(1);
  Tensor t = TensorFromProto(tp, &allocator);
  EXPECT_EQ(t.bytes(), owner->data());
  EXPECT_EQ(t.borrowed_owner(), owner);
  EXPECT_FALSE(t.has_allocation());
  for (size_t bytes : {0u, 8u, 11u, 13u, 16u}) {
    tp.ref_raw_data() = std::vector<uint8_t>(bytes, 0);
    EXPECT_THROW(TensorFromProto(tp), std::invalid_argument);
  }
}

namespace {

// Exercises adoption of external device storage without requiring a GPU.
class TestDeviceStorage : public core::runtime::DeviceStorage {
public:
  explicit TestDeviceStorage(size_t bytes,
                             core::symbolic::Device device = core::symbolic::Device::kGPU0)
      : values(bytes, 17), device_(device) {}

  core::symbolic::Device device() const noexcept override { return device_; }
  void *data() const noexcept override { return const_cast<uint8_t *>(values.data()); }
  size_t size_bytes() const noexcept override { return values.size(); }

  std::vector<uint8_t> values;

private:
  core::symbolic::Device device_;
};

// Simulates device memory with host blocks so the core-only suite needs no GPU.
class TestDeviceBlock : public core::runtime::DeviceBlock {
public:
  TestDeviceBlock(size_t bytes, std::shared_ptr<size_t> backend_bytes,
                  std::shared_ptr<std::function<void()>> destroy_hook = nullptr)
      : values(bytes, 17), backend_bytes_(std::move(backend_bytes)),
        destroy_hook_(std::move(destroy_hook)) {
    *backend_bytes_ += bytes;
  }
  ~TestDeviceBlock() override {
    *backend_bytes_ -= values.size();
    // Runs once, outside the arena lock, like a backend that reenters the arena.
    if (destroy_hook_ != nullptr && *destroy_hook_) {
      const std::function<void()> hook = std::move(*destroy_hook_);
      *destroy_hook_ = nullptr;
      hook();
    }
  }
  TestDeviceBlock(const TestDeviceBlock &) = delete;
  TestDeviceBlock &operator=(const TestDeviceBlock &) = delete;

  void *data() const noexcept override { return const_cast<uint8_t *>(values.data()); }
  size_t size_bytes() const noexcept override { return values.size(); }

  std::vector<uint8_t> values;

private:
  std::shared_ptr<size_t> backend_bytes_;
  std::shared_ptr<std::function<void()>> destroy_hook_;
};

class TestDeviceArena : public core::runtime::DeviceArena {
public:
  explicit TestDeviceArena(core::symbolic::Device device = core::symbolic::Device::kGPU0,
                           size_t retention_cap = std::numeric_limits<size_t>::max())
      : DeviceArena(device, retention_cap) {}

  /// Bytes currently held by the simulated backend, live or retained.
  std::shared_ptr<size_t> backend_bytes = std::make_shared<size_t>(0);
  /// Called once when the next backend block is destroyed.
  std::shared_ptr<std::function<void()>> destroy_hook = std::make_shared<std::function<void()>>();
  /// Overrides the capacity of the next backend block when nonzero.
  size_t next_block_size = 0;
  bool return_null_block = false;
  size_t fill_calls = 0;

protected:
  std::unique_ptr<core::runtime::DeviceBlock> AllocateBlock(size_t bytes) override {
    if (return_null_block)
      return nullptr;
    const size_t size = next_block_size != 0 ? next_block_size : bytes;
    next_block_size = 0;
    return std::make_unique<TestDeviceBlock>(size, backend_bytes, destroy_hook);
  }
  void CopyBlock(core::runtime::DeviceBlock &destination, const core::runtime::DeviceBlock &source,
                 size_t bytes) override {
    std::memcpy(destination.data(), source.data(), bytes);
  }
  void FillBlock(core::runtime::DeviceBlock &destination, uint8_t value, size_t bytes) override {
    std::memset(destination.data(), value, bytes);
    ++fill_calls;
  }
};

class NullDeviceStorage : public core::runtime::DeviceStorage {
public:
  explicit NullDeviceStorage(size_t bytes) : bytes_(bytes) {}
  core::symbolic::Device device() const noexcept override { return core::symbolic::Device::kGPU0; }
  void *data() const noexcept override { return nullptr; }
  size_t size_bytes() const noexcept override { return bytes_; }

private:
  size_t bytes_;
};

enum class DeviceValueStore { kStruct, kRetainedSequence, kSequence, kMapKeys, kMapValues };

Tensor MakeTestTensor(core::symbolic::Device device, int32_t dtype = DataType::FLOAT) {
  if (device == core::symbolic::Device::kCPU)
    return dtype == DataType::INT64 ? Tensor::FromInt64("", {1}, {1})
                                    : Tensor::FromFloat("", {1}, {1});
  // Runtime tensors come from an arena, so retained containers can deep-copy them.
  auto arena = std::make_shared<TestDeviceArena>(device);
  return Tensor::FromDeviceStorage("", dtype, {1}, arena->Allocate(ElementSize(dtype)));
}

// Publishes a container whose leaves live on ``home`` except one on ``device``.
void PublishTestContainer(core::runtime::RuntimeContext &ctx, DeviceValueStore store,
                          core::symbolic::Device device, bool use_mutable_store,
                          core::symbolic::Device home = core::symbolic::Device::kGPU0) {
  using namespace core::runtime;
  const auto gpu = home;
  switch (store) {
  case DeviceValueStore::kStruct:
  case DeviceValueStore::kRetainedSequence: {
    RuntimeValue value;
    value.fields.emplace("nested", RuntimeValue(MakeTestTensor(device)));
    if (store == DeviceValueStore::kRetainedSequence) {
      std::vector<RuntimeValue> elements;
      elements.emplace_back(std::move(value));
      value = RuntimeValue(std::move(elements)).Retain();
    }
    if (use_mutable_store)
      ctx.RestoreSlot(BindValueSlot(ctx, "out"), std::move(value));
    else
      ctx.PutValue("out", std::move(value));
    break;
  }
  case DeviceValueStore::kSequence: {
    Sequence sequence("out", DataType::FLOAT, {});
    sequence.values.push_back(MakeTestTensor(gpu));
    sequence.values.push_back(MakeTestTensor(device));
    if (use_mutable_store)
      ctx.RestoreSlot(BindValueSlot(ctx, "out"), std::move(sequence));
    else
      ctx.PutSequence("out", std::move(sequence));
    break;
  }
  case DeviceValueStore::kMapKeys:
  case DeviceValueStore::kMapValues: {
    Map map("out",
            MakeTestTensor(store == DeviceValueStore::kMapKeys ? device : gpu, DataType::INT64),
            MakeTestTensor(store == DeviceValueStore::kMapValues ? device : gpu));
    if (use_mutable_store)
      ctx.RestoreSlot(BindValueSlot(ctx, "out"), std::move(map));
    else
      ctx.PutMap("out", std::move(map));
    break;
  }
  }
}

constexpr DeviceValueStore kDeviceValueStores[] = {
    DeviceValueStore::kStruct,  DeviceValueStore::kRetainedSequence, DeviceValueStore::kSequence,
    DeviceValueStore::kMapKeys, DeviceValueStore::kMapValues,
};

} // namespace

TEST(RuntimeExecutor, ForwardsDeviceFencesWithoutWaitingOnTheHost) {
  using namespace core::runtime;
  class Fence final : public RuntimeCompletion {
  public:
    explicit Fence(bool &waited) : waited_(waited) {}
    std::exception_ptr Wait() noexcept override {
      waited_ = true;
      return {};
    }

  private:
    bool &waited_;
  };

  const auto arena = std::make_shared<TestDeviceArena>();
  RuntimeContext rt(
      RuntimeContextOptions{.device = core::symbolic::Device::kGPU0, .device_arena = arena});
  GraphProto graph;
  graph.add_output()->set_name("y");
  graph.add_node("DeviceProbe", {}, {"x"}, "test.runtime_executor");
  graph.add_node("DeviceProbe", {"x"}, {"y"}, "test.runtime_executor");
  rt.RegisterCustomKernel(
      "test.runtime_executor", "DeviceProbe", [](const NodeProto &node, RuntimeContext &ctx) {
        ctx.Put(node.output(0), ctx.MakeOutputTensor(0, DataType::FLOAT, {1}, sizeof(float)));
      });

  bool producer_waited = false;
  bool consumer_waited = false;
  RuntimeSession session(graph,
                         {.execution_executor = [&](const auto &, RuntimeDispatch &dispatch) {
                           RuntimeCompletion *producer_fence = nullptr;
                           dispatch.Dispatch(0, [&](auto dependencies, const auto &kernel) {
                             EXPECT_TRUE(dependencies.empty());
                             kernel();
                             auto fence = std::make_unique<Fence>(producer_waited);
                             producer_fence = fence.get();
                             return fence;
                           });
                           dispatch.Dispatch(1, [&](auto dependencies, const auto &kernel) {
                             EXPECT_EQ(dependencies.size(), 1u);
                             if (!dependencies.empty()) {
                               EXPECT_EQ(dependencies.front(), producer_fence);
                             }
                             EXPECT_FALSE(producer_waited);
                             kernel();
                             return std::make_unique<Fence>(consumer_waited);
                           });
                         }});
  session.Run(rt);
  EXPECT_TRUE(producer_waited);
  EXPECT_TRUE(consumer_waited);
  EXPECT_TRUE(rt.Get("y").is_device_resident());
}

TEST(SimpleTensorDevice, OwnsCopiesAndRetainsViewsWithoutHostAccess) {
  auto arena = std::make_shared<TestDeviceArena>();
  std::shared_ptr<core::runtime::DeviceStorage> storage = arena->Allocate(8);
  Tensor tensor = Tensor::FromDeviceStorage("x", DataType::FLOAT, {2}, storage);
  EXPECT_EQ(tensor.device(), core::symbolic::Device::kGPU0);
  EXPECT_EQ(tensor.device_data(), storage->data());
  EXPECT_EQ(tensor.size_bytes(), 8u);
  EXPECT_THROW(tensor.bytes(), std::invalid_argument);
  EXPECT_THROW(tensor.mutable_bytes(), std::invalid_argument);
  EXPECT_THROW(tensor.AsFloat(), std::invalid_argument);
  EXPECT_THROW(std::as_const(tensor).AsFloat(), std::invalid_argument);

  Tensor copy = tensor;
  EXPECT_NE(copy.device_data(), tensor.device_data());
  EXPECT_EQ(static_cast<uint8_t *>(copy.device_data())[0], 17);
  Tensor detached = tensor.ToOwned();
  EXPECT_NE(detached.device_data(), tensor.device_data());
  EXPECT_EQ(detached.device(), tensor.device());
  Tensor view = tensor.BorrowView();
  Tensor view_copy = view;
  EXPECT_EQ(view_copy.device_data(), tensor.device_data());
  Tensor assigned = Tensor::FromFloat("host", {1}, {1});
  assigned = tensor;
  EXPECT_NE(assigned.device_data(), tensor.device_data());
  EXPECT_EQ(arena->allocated_count(), 4u);
  Tensor moved = std::move(assigned);
  EXPECT_TRUE(moved.is_device_resident());
  EXPECT_FALSE(assigned.is_device_resident());
  assigned = Tensor::FromFloat("host", {1}, {1});
  EXPECT_FLOAT_EQ(assigned.AsFloat()[0], 1);
  tensor = Tensor{};
  storage.reset();
  EXPECT_EQ(static_cast<uint8_t *>(view_copy.device_data())[0], 17);
}

TEST(SimpleTensorDevice, RejectsCopiesOfStorageAdoptedOutsideAnArena) {
  Tensor tensor =
      Tensor::FromDeviceStorage("x", DataType::FLOAT, {2}, std::make_shared<TestDeviceStorage>(8));
  EXPECT_THROW(Tensor{tensor}, std::invalid_argument);
  EXPECT_THROW(tensor.ToOwned(), std::invalid_argument);
  Tensor view = tensor.BorrowView();
  EXPECT_EQ(Tensor{view}.device_data(), tensor.device_data());
  auto arena = std::make_shared<TestDeviceArena>();
  EXPECT_THROW(arena->Clone(*tensor.device_storage()), std::invalid_argument);
  EXPECT_EQ(arena->block_allocation_count(), 0u);
}

class NoCopyDeviceArena : public core::runtime::DeviceArena {
public:
  NoCopyDeviceArena() : DeviceArena(core::symbolic::Device::kGPU0) {}

protected:
  std::unique_ptr<core::runtime::DeviceBlock> AllocateBlock(size_t bytes) override {
    return std::make_unique<TestDeviceBlock>(bytes, std::make_shared<size_t>(0));
  }
};

TEST(DeviceArena, RejectsCopiesWithoutCopyBlock) {
  auto arena = std::make_shared<NoCopyDeviceArena>();
  Tensor tensor = Tensor::FromDeviceStorage("x", DataType::FLOAT, {2}, arena->Allocate(8));
  EXPECT_THROW(Tensor{tensor}, std::invalid_argument);
  EXPECT_THROW(tensor.ToOwned(), std::invalid_argument);
  EXPECT_EQ(Tensor{tensor.BorrowView()}.device_data(), tensor.device_data());
  EXPECT_EQ(arena->allocated_count(), 1u);
}

TEST(DeviceArena, ValidatesFillStorageAndSizeAndSkipsZeroByteFills) {
  auto arena = std::make_shared<TestDeviceArena>();
  auto storage = arena->Allocate(4);
  arena->Fill(*storage, 0x2a, 2);
  EXPECT_EQ(arena->fill_calls, 1u);
  auto *data = static_cast<const uint8_t *>(storage->data());
  EXPECT_EQ(data[0], 0x2a);
  EXPECT_EQ(data[1], 0x2a);
  EXPECT_EQ(data[2], 17);
  EXPECT_THROW(arena->Fill(*storage, 0, 5), std::invalid_argument);
  EXPECT_EQ(data[0], 0x2a);

  TestDeviceStorage external_storage(4);
  EXPECT_THROW(arena->Fill(external_storage, 0, 1), std::invalid_argument);
  EXPECT_THROW(arena->Fill(external_storage, 0, 0), std::invalid_argument);

  auto other_arena = std::make_shared<TestDeviceArena>();
  auto foreign_storage = other_arena->Allocate(4);
  EXPECT_THROW(arena->Fill(*foreign_storage, 0, 1), std::invalid_argument);
  EXPECT_THROW(arena->Fill(*foreign_storage, 0, 0), std::invalid_argument);
  EXPECT_EQ(arena->fill_calls, 1u);
  EXPECT_EQ(other_arena->fill_calls, 0u);

  auto no_fill_arena = std::make_shared<NoCopyDeviceArena>();
  auto no_fill_storage = no_fill_arena->Allocate(4);
  EXPECT_NO_THROW(no_fill_arena->Fill(*no_fill_storage, 0, 0));
  EXPECT_THROW(no_fill_arena->Fill(*no_fill_storage, 0, 1), std::invalid_argument);
  auto empty_storage = no_fill_arena->Allocate(0);
  EXPECT_EQ(empty_storage->data(), nullptr);
  EXPECT_NO_THROW(no_fill_arena->Fill(*empty_storage, 0, 0));
}

TEST(DeviceArena, ReusesBestFittingRetainedBlocks) {
  auto arena = std::make_shared<TestDeviceArena>();
  void *large = nullptr;
  void *small = nullptr;
  {
    auto a = arena->Allocate(64);
    auto b = arena->Allocate(16);
    large = a->data();
    small = b->data();
    EXPECT_EQ(arena->TotalAllocatedSize(), 80u);
    EXPECT_EQ(arena->allocated_count(), 2u);
  }
  EXPECT_EQ(arena->TotalAllocatedSize(), 0u);
  EXPECT_EQ(arena->RetainedSize(), 80u);
  EXPECT_EQ(arena->retained_count(), 2u);
  EXPECT_EQ(arena->ReservedSize(), 80u);
  EXPECT_EQ(*arena->backend_bytes, 80u);

  auto fits_small = arena->Allocate(12);
  EXPECT_EQ(fits_small->data(), small);
  EXPECT_EQ(fits_small->size_bytes(), 12u);
  auto fits_large = arena->Allocate(17);
  EXPECT_EQ(fits_large->data(), large);
  EXPECT_EQ(arena->block_allocation_count(), 2u);
  auto fresh = arena->Allocate(8);
  EXPECT_EQ(arena->block_allocation_count(), 3u);
  EXPECT_EQ(arena->PeakAllocatedSize(), 80u);
  arena->ResetPeak();
  EXPECT_EQ(arena->PeakAllocatedSize(), 37u);

  auto empty = arena->Allocate(0);
  EXPECT_EQ(empty->data(), nullptr);
  EXPECT_EQ(arena->block_allocation_count(), 3u);
}

class PoolDeviceArena : public TestDeviceArena {
public:
  size_t cached = 0;

protected:
  size_t BackendCachedSize() const noexcept override { return cached; }
};

TEST(DeviceArena, HeldSizeAddsTheBackendCacheToTheReservedBlocks) {
  auto arena = std::make_shared<PoolDeviceArena>();
  auto storage = arena->Allocate(64);
  EXPECT_EQ(arena->HeldSize(), arena->ReservedSize());
  arena->cached = 32;
  EXPECT_EQ(arena->HeldSize(), arena->ReservedSize() + 32);
}

TEST(DeviceArena, EvictsLeastRecentlyFreedBlocksAboveTheRetentionCap) {
  auto arena = std::make_shared<TestDeviceArena>(core::symbolic::Device::kGPU0, 48);
  auto first = arena->Allocate(32);
  auto second = arena->Allocate(16);
  auto third = arena->Allocate(32);
  first.reset();
  second.reset();
  EXPECT_EQ(arena->RetainedSize(), 48u);
  third.reset();
  // Retaining 80 bytes exceeds the cap: the oldest free block (32 bytes) goes back.
  EXPECT_EQ(arena->RetainedSize(), 48u);
  EXPECT_EQ(arena->retained_count(), 2u);
  EXPECT_EQ(*arena->backend_bytes, 48u);
  // Lowering the cap evicts the 16-byte block, the least recently freed one left.
  arena->SetRetentionCap(40);
  EXPECT_EQ(arena->RetainedSize(), 32u);
  EXPECT_EQ(arena->retained_count(), 1u);
  EXPECT_EQ(*arena->backend_bytes, 32u);
  EXPECT_EQ(arena->Trim(), 32u);
  EXPECT_EQ(arena->ReservedSize(), 0u);
  EXPECT_EQ(*arena->backend_bytes, 0u);
}

TEST(DeviceArena, FrozenRefusesNewBlocksWithoutCallingTheBackend) {
  auto arena = std::make_shared<TestDeviceArena>();
  arena->Allocate(64).reset();
  arena->SetRetentionPolicy(core::runtime::ArenaRetention::kFrozen);
  const size_t blocks = arena->block_allocation_count();
  arena->Allocate(32).reset();
  arena->Allocate(0).reset();
  EXPECT_EQ(arena->block_allocation_count(), blocks);
  EXPECT_THROW(arena->Allocate(65), std::exception);
  EXPECT_EQ(arena->block_allocation_count(), blocks);
  EXPECT_EQ(arena->RetainedSize(), 64u);
}

TEST(DeviceArena, RetentionPoliciesHaveStableNames) {
  using core::runtime::ArenaRetention;
  for (ArenaRetention policy :
       {ArenaRetention::kUnbounded, ArenaRetention::kFixed, ArenaRetention::kShrinkAfterRun,
        ArenaRetention::kRunPeak, ArenaRetention::kFrozen})
    EXPECT_EQ(core::runtime::ParseArenaRetention(core::runtime::ArenaRetentionName(policy)),
              policy);
  EXPECT_THROW(core::runtime::ParseArenaRetention("auto"), std::invalid_argument);

  auto arena = std::make_shared<TestDeviceArena>();
  EXPECT_EQ(arena->retention_policy(), ArenaRetention::kUnbounded);
  arena->SetRetentionCap(64);
  EXPECT_EQ(arena->retention_policy(), ArenaRetention::kFixed);
  arena->SetRetentionCap(std::numeric_limits<size_t>::max());
  EXPECT_EQ(arena->retention_policy(), ArenaRetention::kUnbounded);
}

TEST(DeviceArena, ShrinkAfterRunTrimsWhenTheOutermostRunEnds) {
  auto arena = std::make_shared<TestDeviceArena>();
  arena->SetRetentionPolicy(core::runtime::ArenaRetention::kShrinkAfterRun);
  {
    const core::runtime::ArenaRunScope<core::runtime::DeviceArena> outer(arena.get());
    {
      const core::runtime::ArenaRunScope<core::runtime::DeviceArena> inner(arena.get());
      arena->Allocate(32).reset();
    }
    // The nested run ends inside the outer one, so blocks stay reusable.
    EXPECT_EQ(arena->RetainedSize(), 32u);
    auto reused = arena->Allocate(24);
    EXPECT_EQ(arena->block_allocation_count(), 1u);
  }
  EXPECT_EQ(arena->RetainedSize(), 0u);
  EXPECT_EQ(*arena->backend_bytes, 0u);
}

TEST(DeviceArena, ShrinkAfterRunKeepsBlocksOfARunStartedDuringEviction) {
  auto arena = std::make_shared<TestDeviceArena>();
  arena->SetRetentionPolicy(core::runtime::ArenaRetention::kShrinkAfterRun);
  {
    const core::runtime::ArenaRunScope<core::runtime::DeviceArena> run(arena.get());
    auto oldest = arena->Allocate(32);
    auto newest = arena->Allocate(16);
    oldest.reset();
    newest.reset();
    // Evicting the oldest block lets another run start before the next eviction.
    *arena->destroy_hook = [&arena] {
      arena->BeginRun();
      arena->Allocate(16).reset();
    };
  }
  // The new run keeps the 16-byte block it reused.
  EXPECT_EQ(arena->RetainedSize(), 16u);
  EXPECT_EQ(arena->block_allocation_count(), 2u);
  arena->EndRun();
  EXPECT_EQ(arena->RetainedSize(), 0u);
  EXPECT_EQ(*arena->backend_bytes, 0u);
}

TEST(DeviceArena, RunPeakKeepsWhatThePreviousRunAllocated) {
  auto arena = std::make_shared<TestDeviceArena>();
  arena->SetRetentionPolicy(core::runtime::ArenaRetention::kRunPeak);
  EXPECT_EQ(arena->retention_cap(), std::numeric_limits<size_t>::max());
  auto weights = arena->Allocate(100);
  std::shared_ptr<core::runtime::DeviceStorage> output;
  {
    const core::runtime::ArenaRunScope<core::runtime::DeviceArena> run(arena.get());
    auto first = arena->Allocate(32);
    auto second = arena->Allocate(16);
    first.reset();
    second.reset();
    output = arena->Allocate(8);
  }
  // The run held at most 48 bytes beyond the weights; the output reuses the 16-byte block.
  EXPECT_EQ(arena->retention_cap(), 48u);
  EXPECT_EQ(arena->RetainedSize(), 32u);
  output.reset();
  EXPECT_EQ(arena->RetainedSize(), 48u);
  // Freeing the weights exceeds the measured cap: the oldest free blocks go back.
  weights.reset();
  EXPECT_LE(arena->RetainedSize(), 48u);

  // A smaller run lowers the cap and evicts what it no longer needs.
  {
    const core::runtime::ArenaRunScope<core::runtime::DeviceArena> run(arena.get());
    arena->Allocate(4).reset();
  }
  EXPECT_LE(arena->RetainedSize(), arena->retention_cap());
  EXPECT_GE(arena->retention_cap(), 4u);

  arena->SetRetentionPolicy(core::runtime::ArenaRetention::kFixed, 0);
  EXPECT_EQ(arena->RetainedSize(), 0u);
}

TEST(DeviceArena, StoragesKeepTheArenaAliveAndRejectInvalidBackends) {
  std::shared_ptr<size_t> backend_bytes;
  std::shared_ptr<core::runtime::DeviceStorage> storage;
  {
    auto arena = std::make_shared<TestDeviceArena>();
    backend_bytes = arena->backend_bytes;
    storage = arena->Allocate(4);
  }
  EXPECT_EQ(storage->arena()->TotalAllocatedSize(), 4u);
  storage.reset();
  EXPECT_EQ(*backend_bytes, 0u);

  TestDeviceArena unshared;
  EXPECT_THROW(unshared.Allocate(4), std::invalid_argument);
  EXPECT_THROW(TestDeviceArena{core::symbolic::Device::kCPU}, std::invalid_argument);
  auto arena = std::make_shared<TestDeviceArena>();
  arena->return_null_block = true;
  EXPECT_THROW(arena->Allocate(4), std::invalid_argument);
  arena->return_null_block = false;
  arena->next_block_size = 2;
  EXPECT_THROW(arena->Allocate(4), std::invalid_argument);
  EXPECT_EQ(arena->allocated_count(), 0u);
  EXPECT_EQ(arena->ReservedSize(), 0u);
  EXPECT_EQ(*arena->backend_bytes, 0u);
}

TEST(SimpleTensorDevice, ValidatesDeviceShapeAndStorageIncludingEmptyTensors) {
  auto storage = std::make_shared<TestDeviceStorage>(4);
  EXPECT_THROW(Tensor::FromDeviceStorage("x", DataType::FLOAT, {2}, storage),
               std::invalid_argument);
  EXPECT_THROW(Tensor::FromDeviceStorage("x", DataType::FLOAT, {-1}, storage),
               std::invalid_argument);
  EXPECT_THROW(Tensor::FromDeviceStorage("x", DataType::FLOAT,
                                         {std::numeric_limits<int64_t>::max(), 2}, storage),
               std::invalid_argument);
  EXPECT_THROW(Tensor::FromDeviceStorage("x", DataType::STRING, {1}, storage),
               std::invalid_argument);
  EXPECT_THROW(Tensor::FromDeviceStorage("x", DataType::FLOAT, {1}, nullptr),
               std::invalid_argument);
  EXPECT_THROW(
      Tensor::FromDeviceStorage("x", DataType::FLOAT, {1}, std::make_shared<NullDeviceStorage>(4)),
      std::invalid_argument);
  EXPECT_THROW(Tensor::FromDeviceStorage(
                   "x", DataType::FLOAT, {1},
                   std::make_shared<TestDeviceStorage>(4, core::symbolic::Device::kCPU)),
               std::invalid_argument);
  auto arena = std::make_shared<TestDeviceArena>();
  Tensor empty = Tensor::FromDeviceStorage("empty", DataType::FLOAT, {0}, arena->Allocate(0));
  EXPECT_EQ(empty.size_bytes(), 0u);
  EXPECT_TRUE(empty.ToOwned().is_device_resident());
  EXPECT_THROW(empty.bytes(), std::invalid_argument);
  Tensor invalid_clone = Tensor::FromDeviceStorage("empty", DataType::FLOAT, {0},
                                                   std::make_shared<NullDeviceStorage>(0));
  EXPECT_THROW(invalid_clone.ToOwned(), std::invalid_argument);
}

TEST(SimpleTensorDevice, RejectsPersistentDeviceStorageAndSafelyComparesDeviceViews) {
  using core::runtime::PersistentTensor;
  const Tensor device = MakeTestTensor(core::symbolic::Device::kGPU0);
  const PersistentTensor persistent(Tensor::FromFloat("host", {1}, {1}));
  EXPECT_THROW(static_cast<void>(PersistentTensor(device.BorrowView())), std::invalid_argument);
  EXPECT_FALSE(persistent.Matches(device.BorrowView()));
  EXPECT_TRUE(persistent.Matches(persistent.BorrowView()));
}

TEST(SimpleTensorDevice, RuntimeAllocatesPublishesAndLogsWithoutHostStaging) {
  using namespace core::runtime;
  auto arena = std::make_shared<TestDeviceArena>();
  RuntimeContext ctx(KernelContext(DefaultOpset(18)),
                     RuntimeContextOptions{.events_enabled = true,
                                           .device = core::symbolic::Device::kGPU0,
                                           .device_arena = arena});
  Tensor input = ctx.MakeTemporaryTensor(DataType::FLOAT, {2}, 8);
  void *pointer = input.device_data();
  ctx.Set("x", std::move(input));
  EXPECT_EQ(ctx.Get("x").device_data(), pointer);
  EXPECT_THROW(ctx.Set("host", Tensor::FromFloat("host", {1}, {1})), std::invalid_argument);
  EXPECT_THROW(ctx.MakeOutputTensor(0, DataType::FLOAT, {2}, 4), std::invalid_argument);
  EXPECT_THROW(ctx.MakeOutputTensor(0, DataType::STRING, {0}, 0), std::invalid_argument);
  EXPECT_EQ(arena->block_allocation_count(), 1u);
  auto child = ctx.MakeFunctionContext();
  EXPECT_EQ(child.MakeOutputTensor(0, DataType::FLOAT, {1}, 4).device(),
            core::symbolic::Device::kGPU0);
  EXPECT_EQ(arena->block_allocation_count(), 2u);
  const auto events = ctx.TakeEvents();
  ASSERT_EQ(events.size(), 1u);
  EXPECT_EQ(events[0].device, 0);
  EXPECT_EQ(events[0].value_count, 0);
  EXPECT_EQ(events[0].shape, (Shape{2}));
  EXPECT_EQ(events[0].allocated_bytes, 8);
  EXPECT_EQ(events[0].peak_bytes, 8);
  RuntimeContext cpu;
  EXPECT_THROW(cpu.Put("device", ctx.Get("x").BorrowView()), std::invalid_argument);
  EXPECT_THROW((RuntimeContext(RuntimeContextOptions{.device_arena = arena})),
               std::invalid_argument);
  EXPECT_THROW(
      ctx.Put("wrong-device", Tensor::FromDeviceStorage("wrong-device", DataType::FLOAT, {1},
                                                        std::make_shared<TestDeviceStorage>(
                                                            4, core::symbolic::MakeGPUDevice(1)))),
      std::invalid_argument);
  ctx.RestoreSlot(BindValueSlot(ctx, "bypassed"), Tensor::FromFloat("bypassed", {1}, {1}));
  EXPECT_THROW(ctx.Get("bypassed"), std::invalid_argument);
}

TEST(SimpleTensorDevice, SessionKeepsIntermediateAndOutputStorageOnDevice) {
  using namespace core::runtime;
  auto arena = std::make_shared<TestDeviceArena>();
  const auto device = core::symbolic::Device::kGPU0;
  RuntimeContext ctx(KernelContext(DefaultOpset(18)),
                     RuntimeContextOptions{.device = device, .device_arena = arena});
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  graph.add_node("Copy", {"x"}, {"middle"}, "test.device");
  graph.add_node("Copy", {"middle"}, {"y"}, "test.device");
  ctx.RegisterCustomKernel("test.device", "Copy", [](const NodeProto &node, RuntimeContext &rt) {
    const Tensor &input = rt.Get(node.input(0));
    Tensor output = rt.MakeOutputTensor(0, input.data_type, input.shape, input.size_bytes());
    // The test backend's device copy is explicit; the runtime must never read these bytes.
    std::memcpy(output.device_data(), input.device_data(), input.size_bytes());
    rt.Put(node.output(0), std::move(output));
  });
  ctx.Set("x", ctx.MakeTemporaryTensor(DataType::FLOAT, {2}, 8));
  RuntimeSession session(ctx.GetExecutionPlan(graph));
  session.Run(ctx);
  EXPECT_EQ(ctx.execution_allocator(), nullptr);
  EXPECT_EQ(ctx.io_allocator(), nullptr);
  EXPECT_TRUE(ctx.Get("middle").is_device_resident());
  EXPECT_TRUE(ctx.Get("y").is_device_resident());
  EXPECT_EQ(arena->block_allocation_count(), 3u);
  Tensor output = ctx.Get("y").ToOwned();
  ctx.Clear();
  EXPECT_EQ(static_cast<uint8_t *>(output.device_data())[0], 17);
  EXPECT_EQ(arena->retained_count(), 3u);

  // A second run reuses the retained blocks instead of reaching the backend.
  ctx.Set("x", ctx.MakeTemporaryTensor(DataType::FLOAT, {2}, 8));
  session.Run(ctx);
  EXPECT_EQ(arena->block_allocation_count(), 4u);
  EXPECT_EQ(arena->retained_count(), 0u);
  EXPECT_EQ(ctx.Get("y").device(), device);
}

TEST(SimpleTensorDevice, ValidatesContainerResidencyAtPublication) {
  using namespace core::runtime;
  using core::symbolic::Device;
  for (auto store : kDeviceValueStores) {
    SCOPED_TRACE(static_cast<int>(store));
    RuntimeContext ctx(RuntimeContextOptions{.device = Device::kGPU0,
                                             .device_arena = std::make_shared<TestDeviceArena>()});
    for (auto device : {Device::kCPU, core::symbolic::MakeGPUDevice(1)}) {
      SCOPED_TRACE(core::symbolic::DeviceName(device));
      EXPECT_THROW(PublishTestContainer(ctx, store, device, false), std::invalid_argument);
      EXPECT_FALSE(ctx.HasValue("out"));
    }
    EXPECT_NO_THROW(PublishTestContainer(ctx, store, Device::kGPU0, false));
    EXPECT_TRUE(ctx.HasValue("out"));
  }
}

TEST(SimpleTensorDevice, SessionChecksAllOutputLeavesEvenWithExternalAllocators) {
  using namespace core::runtime;
  using core::symbolic::Device;
  GraphProto graph;
  graph.add_output()->set_name("out");
  graph.add_node("Pack", {}, {"out"}, "test.device");
  for (bool external_allocators : {false, true}) {
    SCOPED_TRACE(external_allocators);
    for (auto store : kDeviceValueStores) {
      SCOPED_TRACE(static_cast<int>(store));
      for (auto device : {Device::kCPU, Device::kGPU0, core::symbolic::MakeGPUDevice(1)}) {
        SCOPED_TRACE(core::symbolic::DeviceName(device));
        RuntimeContext ctx(
            KernelContext(DefaultOpset(18)),
            RuntimeContextOptions{.device = Device::kGPU0,
                                  .device_arena = std::make_shared<TestDeviceArena>()});
        ctx.RegisterCustomKernel("test.device", "Pack",
                                 [store, device](const NodeProto &, RuntimeContext &rt) {
                                   PublishTestContainer(rt, store, device, true);
                                 });
        RuntimeSession session(
            ctx.GetExecutionPlan(graph),
            RuntimeSessionOptions{.allow_external_output_allocators = external_allocators});
        if (device == Device::kGPU0) {
          EXPECT_NO_THROW(session.Run(ctx));
          EXPECT_TRUE(ctx.HasValue("out"));
        } else {
          EXPECT_THROW(session.Run(ctx), std::invalid_argument);
        }
      }
    }
  }
}

TEST(SimpleTensorDevice, SessionChecksPassThroughOutputsWithoutANode) {
  using namespace core::runtime;
  using core::symbolic::Device;
  GraphProto graph;
  graph.add_input()->set_name("out");
  graph.add_output()->set_name("out");
  RuntimeContext ctx(RuntimeContextOptions{.device = Device::kGPU0,
                                           .device_arena = std::make_shared<TestDeviceArena>()});
  PublishTestContainer(ctx, DeviceValueStore::kRetainedSequence, Device::kCPU, true);
  RuntimeSession session(ctx.GetExecutionPlan(graph),
                         RuntimeSessionOptions{.allow_external_output_allocators = true});
  EXPECT_THROW(session.Run(ctx), std::invalid_argument);
}

TEST(SimpleTensorDevice, HostContextsRejectDeviceLeavesInContainers) {
  using namespace core::runtime;
  using core::symbolic::Device;
  for (auto store : kDeviceValueStores) {
    SCOPED_TRACE(static_cast<int>(store));
    RuntimeContext ctx(KernelContext(DefaultOpset(18)));
    EXPECT_THROW(PublishTestContainer(ctx, store, Device::kGPU0, false, Device::kCPU),
                 std::invalid_argument);
    EXPECT_FALSE(ctx.HasValue("out"));
    EXPECT_NO_THROW(PublishTestContainer(ctx, store, Device::kCPU, false, Device::kCPU));

    RuntimeContext pass_through(KernelContext(DefaultOpset(18)));
    PublishTestContainer(pass_through, store, Device::kGPU0, true, Device::kCPU);
    GraphProto graph;
    graph.add_input()->set_name("out");
    graph.add_output()->set_name("out");
    RuntimeSession session(pass_through.GetExecutionPlan(graph));
    EXPECT_THROW(session.Run(pass_through), std::invalid_argument);

    RuntimeContext produced(KernelContext(DefaultOpset(18)));
    produced.RegisterCustomKernel(
        "test.device", "Pack", [store](const NodeProto &, RuntimeContext &rt) {
          PublishTestContainer(rt, store, Device::kGPU0, true, Device::kCPU);
        });
    GraphProto node_graph;
    node_graph.add_output()->set_name("out");
    const NodeProto &node = node_graph.add_node("Pack", {}, {"out"}, "test.device");
    EXPECT_THROW(RuntimeSession(produced.GetExecutionPlan(node_graph)).Run(produced),
                 std::invalid_argument);
    EXPECT_THROW(RunNode(node, produced), std::invalid_argument);
  }
}

TEST(SimpleTensorDevice, RunNodeChecksContainerOutputsWrittenThroughMutableStores) {
  using namespace core::runtime;
  using core::symbolic::Device;
  RuntimeContext ctx(KernelContext(DefaultOpset(18)),
                     RuntimeContextOptions{.device = Device::kGPU0,
                                           .device_arena = std::make_shared<TestDeviceArena>()});
  ctx.RegisterCustomKernel("test.device", "Pack", [](const NodeProto &, RuntimeContext &rt) {
    PublishTestContainer(rt, DeviceValueStore::kMapValues, Device::kCPU, true);
  });
  GraphProto graph;
  const NodeProto &node = graph.add_node("Pack", {}, {"out"}, "test.device");
  EXPECT_THROW(RunNode(node, ctx), std::invalid_argument);
}

} // namespace Test
