// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/compute/inplace_reuse.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_core/shapes/shapes_context.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include <algorithm>
#include <cstring>
#include <gtest/gtest.h>
#include <limits>

using namespace ONNX_LIGHT_NAMESPACE;
using namespace ONNX_LIGHT_NAMESPACE::core::runtime;

namespace {
Tensor Temporal(int type, Shape shape, std::vector<int64_t> values) {
  Tensor t = Tensor::FromInt64("", shape, values);
  t.data_type = type;
  return t;
}

NodeProto Node(const char *op, bool binary = true) {
  NodeProto node;
  node.set_domain("ai.time");
  node.set_op_type(op);
  node.add_input("a");
  if (binary)
    node.add_input("b");
  node.add_output("out");
  return node;
}

RuntimeContext Context() {
  onnx_kernels::RegisterKernelFunctions();
  return RuntimeContext(KernelContext(DefaultOpset(18)));
}

class ReuseAllocator : public RawBufferAllocator {
public:
  explicit ReuseAllocator(const std::vector<int64_t> &values)
      : buffer_(values.size() * sizeof(int64_t)) {
    std::memcpy(buffer_.data(), values.data(), buffer_.size());
  }
  RawBuffer *Allocate(size_t size) override {
    EXPECT_LE(size, buffer_.size());
    return &buffer_;
  }
  void Free(RawBuffer *buffer) override { EXPECT_EQ(buffer, &buffer_); }
  size_t TotalAllocatedSize() const override { return buffer_.size(); }
  size_t PeakAllocatedSize() const override { return buffer_.size(); }
  void ResetPeak() override {}
  RawBuffer buffer_;
};

core::symbolic::SymShape SymbolicShape(const Shape &shape) {
  core::symbolic::SymShape result;
  for (int64_t dim : shape)
    result.PushBack(core::symbolic::SymDim(dim));
  return result;
}

void RunAliasedGraph(const char *op, const Shape &a_shape, const Shape &b_shape, size_t a_offset,
                     size_t b_offset, bool binary, bool noop, const std::vector<int64_t> &values,
                     const std::vector<int64_t> &expected) {
  using core::symbolic::SymTensor;
  using core::symbolic::TensorType;
  ReuseAllocator allocator(values);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    RuntimeContextOptions{.allocator = &allocator});
  onnx_kernels::RegisterKernelFunctions();
  const bool integer_b = std::string(op) == "Mul" || std::string(op) == "Div";
  rt.RegisterCustomKernel("test", "Produce", [&](const NodeProto &, RuntimeContext &ctx) {
    ctx.Set("a", Tensor::Borrow("", DataType::DURATION, a_shape,
                                allocator.buffer_.data() + a_offset * sizeof(int64_t),
                                static_cast<size_t>(a_shape.product()) * sizeof(int64_t)));
    if (binary)
      ctx.Set("b", Tensor::Borrow("", integer_b ? DataType::INT64 : DataType::DURATION, b_shape,
                                  allocator.buffer_.data() + b_offset * sizeof(int64_t),
                                  static_cast<size_t>(b_shape.product()) * sizeof(int64_t)));
  });
  GraphProto graph;
  graph.add_output()->set_name("out");
  auto *producer = graph.add_node();
  producer->set_domain("test");
  producer->set_op_type("Produce");
  producer->add_output("a");
  if (binary)
    producer->add_output("b");
  NodeProto operation = Node(op, binary);
  if (std::string(op) == "Cast" || noop) {
    auto *attribute = operation.add_attribute();
    attribute->set_type(AttributeProto::INT);
    attribute->set_name(noop ? "noop_with_empty_axes" : "to");
    attribute->set_i(noop ? 1 : DataType::TIMESTAMP);
  }
  *graph.add_node() = operation;

  core::shapes::ShapesContext shapes;
  shapes.Set("a", SymTensor(nullptr, TensorType::kDuration, SymbolicShape(a_shape)));
  if (binary)
    shapes.Set("b", SymTensor(nullptr, integer_b ? TensorType::kInt64 : TensorType::kDuration,
                              SymbolicShape(b_shape)));
  Shape out_shape = expected.size() == 1 && !noop && !binary && std::string(op) != "Cast"
                        ? Shape({1})
                        : (a_shape.product() >= b_shape.product() || !binary ? a_shape : b_shape);
  shapes.Set("out",
             SymTensor(nullptr,
                       std::string(op) == "Cast" ? TensorType::kTimestamp : TensorType::kDuration,
                       SymbolicShape(out_shape)));
  const auto reuse = core::compute::ComputeInPlaceReuse(graph, shapes);
  ASSERT_EQ(reuse.size(), 2u);
  ASSERT_EQ(reuse[1].size(), 1u);
  const bool equal = a_shape.product() == static_cast<int64_t>(expected.size()) ||
                     (binary && b_shape.product() == static_cast<int64_t>(expected.size()));
  EXPECT_EQ(reuse[1][0].kind, equal ? core::compute::InPlaceReuseKind::kEqual
                                    : core::compute::InPlaceReuseKind::kGreater);
  core::compute::WriteInPlaceReuseToMetadata(graph, shapes);
  // The current session records reuse actions but does not execute them. The
  // allocator and producer simulate the planned overlap explicitly.
  const ExecutionPlan plan(graph);
  RuntimeSession session(plan, RuntimeSessionOptions{.allow_external_output_allocators = true});
  session.Run(rt);
  const Tensor &out = rt.Get("out");
  ASSERT_EQ(out.bytes(), allocator.buffer_.data());
  ASSERT_EQ(out.element_count(), static_cast<int64_t>(expected.size()));
  const auto *actual = reinterpret_cast<const int64_t *>(out.bytes());
  for (size_t i = 0; i < expected.size(); ++i)
    EXPECT_EQ(actual[i], expected[i]) << op << " element " << i;
}
} // namespace

TEST(TimeKernel, GraphReuseWithOverlappingInputs) {
  RunAliasedGraph("Add", {3}, {}, 0, 1, true, false, {10, 3, 7}, {13, 6, 10});
  RunAliasedGraph("Sub", {3}, {}, 0, 1, true, false, {10, 3, 7}, {7, 0, 4});
  RunAliasedGraph("Mul", {3}, {}, 0, 1, true, false, {10, 3, 7}, {30, 9, 21});
  RunAliasedGraph("Div", {3}, {}, 0, 1, true, false, {10, 3, 7}, {3, 1, 2});
  RunAliasedGraph("Sub", {}, {3}, 1, 0, true, false, {10, 3, 7}, {-7, 0, -4});
  RunAliasedGraph("Cast", {3}, {}, 0, 0, false, false, {10, 3, 7}, {10, 3, 7});
  RunAliasedGraph("Cast", {2}, {}, 1, 0, false, false, {10, 3, 7}, {3, 7});
  for (const auto *op : {"ReduceMin", "ReduceMax", "ReduceSum", "ReduceMean"}) {
    RunAliasedGraph(op, {1}, {}, 0, 0, false, false, {10}, {10});
    RunAliasedGraph(op, {3}, {}, 0, 0, false, true, {10, 3, 7}, {10, 3, 7});
  }
  RunAliasedGraph("ReduceMin", {3}, {}, 0, 0, false, false, {10, 3, 7}, {3});
  RunAliasedGraph("ReduceMax", {3}, {}, 0, 0, false, false, {10, 3, 7}, {10});
  RunAliasedGraph("ReduceSum", {3}, {}, 0, 0, false, false, {10, 3, 7}, {20});
  RunAliasedGraph("ReduceMean", {3}, {}, 0, 0, false, false, {10, 3, 7}, {6});
}

TEST(TimeKernel, RegisteredBackendCases) {
  onnx_kernels::RegisterKernelFunctions();
  for (const char *op :
       {"Add", "Sub", "Mul", "Div", "Cast", "ReduceMin", "ReduceMax", "ReduceSum", "ReduceMean"}) {
    const auto cases = core::backend_test::CollectTestCases(op);
    const std::string name = std::string("test_ai_time_") + op;
    const auto found = std::find_if(cases.begin(), cases.end(),
                                    [&](const auto &test_case) { return test_case.name == name; });
    ASSERT_NE(found, cases.end()) << name;
    ASSERT_FALSE(found->data_sets().empty()) << name;
    for (const auto &data : found->data_sets()) {
      SCOPED_TRACE(name);
      RuntimeContext rt;
      for (const auto &input : data.inputs)
        rt.Set(input.name, input);
      RuntimeSession session(found->model());
      session.Run(rt);
      ASSERT_EQ(data.outputs.size(), 1u);
      const auto &expected = data.outputs[0];
      const auto &actual = rt.Get(expected.name);
      EXPECT_EQ(actual.data_type, expected.data_type);
      EXPECT_EQ(actual.shape, expected.shape);
      ASSERT_EQ(actual.size_bytes(), expected.size_bytes());
      if (expected.size_bytes()) {
        EXPECT_EQ(std::memcmp(actual.bytes(), expected.bytes(), expected.size_bytes()), 0);
      }
    }
  }
}

TEST(TimeKernel, ArithmeticAndBoundaries) {
  auto rt = Context();
  rt.tensors()["a"] = Temporal(DataType::TIMESTAMP, {2}, {10, -5});
  rt.tensors()["b"] = Temporal(DataType::DURATION, {}, {3});
  auto add = Node("Add");
  RunNode(add, rt);
  const auto &out = rt.tensors().at("out");
  EXPECT_EQ(out.data_type, DataType::TIMESTAMP);
  EXPECT_EQ(reinterpret_cast<const int64_t *>(out.bytes())[0], 13);
  EXPECT_EQ(reinterpret_cast<const int64_t *>(out.bytes())[1], -2);
  rt.tensors()["a"] = Temporal(DataType::DURATION, {}, {std::numeric_limits<int64_t>::min()});
  rt.tensors()["b"] = Tensor::FromInt64("", {}, {-1});
  EXPECT_THROW(RunNode(Node("Div"), rt), std::invalid_argument);
  EXPECT_THROW(RunNode(Node("Mul"), rt), std::invalid_argument);
  rt.tensors()["b"] = Tensor::FromInt64("", {}, {0});
  EXPECT_THROW(RunNode(Node("Div"), rt), std::invalid_argument);
}

TEST(TimeKernel, ReductionsAndCast) {
  auto rt = Context();
  const auto high = std::numeric_limits<int64_t>::max();
  rt.tensors()["a"] = Temporal(DataType::DURATION, {2}, {high, high});
  auto mean = Node("ReduceMean", false);
  RunNode(mean, rt);
  EXPECT_EQ(*reinterpret_cast<const int64_t *>(rt.tensors().at("out").bytes()), high);
  EXPECT_THROW(RunNode(Node("ReduceSum", false), rt), std::invalid_argument);
  auto cast = Node("Cast", false);
  auto *to = cast.add_attribute();
  to->set_name("to");
  to->set_type(AttributeProto::INT);
  to->set_i(DataType::INT64);
  RunNode(cast, rt);
  EXPECT_EQ(rt.tensors().at("out").data_type, DataType::INT64);
  to->set_i(DataType::TIMESTAMP);
  RunNode(cast, rt);
  EXPECT_EQ(rt.tensors().at("out").data_type, DataType::TIMESTAMP);
  EXPECT_EQ(*reinterpret_cast<const int64_t *>(rt.tensors().at("out").bytes()), high);
  rt.tensors()["a"] = Temporal(DataType::TIMESTAMP, {}, {-42});
  to->set_i(DataType::DURATION);
  RunNode(cast, rt);
  EXPECT_EQ(rt.tensors().at("out").data_type, DataType::DURATION);
  EXPECT_EQ(*reinterpret_cast<const int64_t *>(rt.tensors().at("out").bytes()), -42);
}

TEST(TimeKernel, CastRejectsOutOfRangeAttribute) {
  auto rt = Context();
  rt.tensors()["a"] = Temporal(DataType::DURATION, {}, {42});
  auto cast = Node("Cast", false);
  auto *to = cast.add_attribute();
  to->set_name("to");
  to->set_type(AttributeProto::INT);
  for (const int64_t invalid :
       {std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max(),
        (int64_t{1} << 32) + DataType::INT64, (int64_t{1} << 32) + DataType::TIMESTAMP,
        (int64_t{1} << 32) + DataType::DURATION, -(int64_t{1} << 32) + DataType::INT64,
        -(int64_t{1} << 32) + DataType::TIMESTAMP, -(int64_t{1} << 32) + DataType::DURATION}) {
    to->set_i(invalid);
    EXPECT_THROW(RunNode(cast, rt), std::invalid_argument) << invalid;
  }
}

TEST(TimeKernel, AllOperatorsAndAxes) {
  auto rt = Context();
  rt.tensors()["a"] = Temporal(DataType::DURATION, {2, 2}, {8, -4, 6, 2});
  rt.tensors()["b"] = Temporal(DataType::DURATION, {}, {2});
  RunNode(Node("Sub"), rt);
  EXPECT_EQ(reinterpret_cast<const int64_t *>(rt.tensors().at("out").bytes())[0], 6);
  rt.tensors()["b"] = Tensor::FromInt64("", {}, {2});
  RunNode(Node("Mul"), rt);
  EXPECT_EQ(reinterpret_cast<const int64_t *>(rt.tensors().at("out").bytes())[1], -8);
  RunNode(Node("Div"), rt);
  EXPECT_EQ(reinterpret_cast<const int64_t *>(rt.tensors().at("out").bytes())[1], -2);
  rt.tensors()["b"] = Tensor::FromInt64("", {1}, {-1});
  for (const auto *op : {"ReduceMin", "ReduceMax", "ReduceSum", "ReduceMean"}) {
    auto node = Node(op);
    auto *keep = node.add_attribute();
    keep->set_name("keepdims");
    keep->set_type(AttributeProto::INT);
    keep->set_i(0);
    RunNode(node, rt);
    const auto &out = rt.tensors().at("out");
    EXPECT_EQ(out.shape, Shape({2}));
    const int64_t expected = std::string(op) == "ReduceMin"   ? -4
                             : std::string(op) == "ReduceMax" ? 8
                             : std::string(op) == "ReduceSum" ? 4
                                                              : 2;
    EXPECT_EQ(reinterpret_cast<const int64_t *>(out.bytes())[0], expected);
  }
  rt.tensors()["b"] = Tensor::FromInt64("", {2}, {0, 0});
  EXPECT_THROW(RunNode(Node("ReduceSum"), rt), std::invalid_argument);
  rt.tensors()["b"] = Tensor::FromInt64("", {1}, {2});
  EXPECT_THROW(RunNode(Node("ReduceSum"), rt), std::invalid_argument);
}

TEST(TimeKernel, MeanKeepsNanosecondPrecision) {
  auto rt = Context();
  constexpr int64_t epoch = 1700000000000000000LL;
  rt.tensors()["a"] = Temporal(DataType::TIMESTAMP, {3}, {epoch, epoch + 1, epoch + 2});
  RunNode(Node("ReduceMean", false), rt);
  EXPECT_EQ(*reinterpret_cast<const int64_t *>(rt.tensors().at("out").bytes()), epoch + 1);
  rt.tensors()["a"] = Temporal(DataType::DURATION, {2}, {-3, 0});
  RunNode(Node("ReduceMean", false), rt);
  EXPECT_EQ(*reinterpret_cast<const int64_t *>(rt.tensors().at("out").bytes()), -1);
  rt.tensors()["a"] = Temporal(DataType::DURATION, {2}, {3, -2});
  RunNode(Node("ReduceMean", false), rt);
  EXPECT_EQ(*reinterpret_cast<const int64_t *>(rt.tensors().at("out").bytes()), 0);
}

TEST(TimeKernel, EmptyAndInvalidInputs) {
  auto rt = Context();
  rt.tensors()["a"] = Temporal(DataType::DURATION, {0}, {});
  rt.tensors()["b"] = Temporal(DataType::DURATION, {}, {1});
  RunNode(Node("Add"), rt);
  EXPECT_EQ(rt.tensors().at("out").element_count(), 0);
  rt.tensors()["b"] = Tensor::FromInt64("", {}, {1});
  EXPECT_THROW(RunNode(Node("Add"), rt), std::invalid_argument);
  EXPECT_THROW(RunNode(Node("ReduceMean", false), rt), std::invalid_argument);
  RunNode(Node("ReduceSum", false), rt);
  EXPECT_EQ(*reinterpret_cast<const int64_t *>(rt.tensors().at("out").bytes()), 0);
  rt.tensors()["a"] = Temporal(DataType::TIMESTAMP, {0}, {});
  EXPECT_THROW(RunNode(Node("ReduceSum", false), rt), std::invalid_argument);
  rt.tensors()["a"] = Temporal(DataType::DURATION, {2}, {1, 2});
  rt.tensors()["b"] = Temporal(DataType::DURATION, {1}, {0});
  EXPECT_THROW(RunNode(Node("ReduceMin"), rt), std::invalid_argument);
  rt.tensors()["b"] = Tensor::FromInt64("", {1, 1}, {0});
  EXPECT_THROW(RunNode(Node("ReduceMin"), rt), std::invalid_argument);
  rt.tensors()["a"] = Temporal(DataType::DURATION, {0, 2}, {});
  rt.tensors()["b"] = Tensor::FromInt64("", {1}, {1});
  RunNode(Node("ReduceMean"), rt);
  EXPECT_EQ(rt.tensors().at("out").element_count(), 0);
  rt.tensors()["a"] = Temporal(DataType::DURATION, {2}, {7, -3});
  rt.tensors()["b"] = Tensor::FromInt64("", {0}, {});
  auto noop = Node("ReduceSum");
  auto *attribute = noop.add_attribute();
  attribute->set_name("noop_with_empty_axes");
  attribute->set_type(AttributeProto::INT);
  attribute->set_i(1);
  RunNode(noop, rt);
  const auto &out = rt.tensors().at("out");
  ASSERT_EQ(out.element_count(), 2);
  EXPECT_EQ(reinterpret_cast<const int64_t *>(out.bytes())[0], 7);
  EXPECT_EQ(reinterpret_cast<const int64_t *>(out.bytes())[1], -3);
}

TEST(TimeKernel, RejectsOverflow) {
  auto rt = Context();
  const auto low = std::numeric_limits<int64_t>::min();
  const auto high = std::numeric_limits<int64_t>::max();
  rt.tensors()["a"] = Temporal(DataType::DURATION, {}, {high});
  rt.tensors()["b"] = Temporal(DataType::DURATION, {}, {1});
  EXPECT_THROW(RunNode(Node("Add"), rt), std::invalid_argument);
  rt.tensors()["a"] = Temporal(DataType::DURATION, {}, {low});
  EXPECT_THROW(RunNode(Node("Sub"), rt), std::invalid_argument);
  rt.tensors()["a"] = Temporal(DataType::DURATION, {}, {high});
  rt.tensors()["b"] = Tensor::FromInt64("", {}, {2});
  EXPECT_THROW(RunNode(Node("Mul"), rt), std::invalid_argument);
}

TEST(TimeKernel, InitializerStorageTypes) {
  for (const auto type : {TensorProto::TIMESTAMP, TensorProto::DURATION}) {
    TensorProto proto;
    proto.set_data_type(type);
    proto.add_dims(2);
    proto.add_int64_data(-1);
    proto.add_int64_data(17);
    for (const auto &tensor : {Tensor::BorrowInitializer(proto), TensorFromProto(proto)}) {
      EXPECT_EQ(tensor.data_type, type);
      ASSERT_EQ(tensor.size_bytes(), 2 * sizeof(int64_t));
      const auto *values = reinterpret_cast<const int64_t *>(tensor.bytes());
      EXPECT_EQ(values[0], -1);
      EXPECT_EQ(values[1], 17);
    }
    proto.clear_int64_data();
    const std::string raw(16, '\xff');
    proto.set_raw_data(raw);
    for (const auto &tensor : {Tensor::BorrowInitializer(proto), TensorFromProto(proto)}) {
      EXPECT_EQ(tensor.data_type, type);
      ASSERT_EQ(tensor.size_bytes(), raw.size());
      EXPECT_EQ(std::memcmp(tensor.bytes(), raw.data(), raw.size()), 0);
    }
  }
}
