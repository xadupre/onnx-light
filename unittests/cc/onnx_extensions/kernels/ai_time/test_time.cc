// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/compute/inplace_reuse.h"
#include "onnx_core/expressions/expressions.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_core/shapes/shapes_context.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_extensions/shapes/shapes/ai_time/shape_time.h"
#include "onnx_op/operator_sets_time.h"
#include <algorithm>
#include <array>
#include <cmath>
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
      : buffer_(values.size() * sizeof(int64_t)), extra_(4) {
    std::memcpy(buffer_.data(), values.data(), buffer_.size());
  }
  RawBuffer *Allocate(size_t size) override {
    if (!used_) {
      EXPECT_LE(size, buffer_.size());
      used_ = true;
      return &buffer_;
    }
    return extra_.Allocate(size);
  }
  void Free(RawBuffer *buffer) override {
    if (buffer == &buffer_) {
      EXPECT_TRUE(used_);
      used_ = false;
    } else {
      extra_.Free(buffer);
    }
  }
  size_t TotalAllocatedSize() const override {
    return (used_ ? buffer_.size() : 0) + extra_.TotalAllocatedSize();
  }
  size_t PeakAllocatedSize() const override { return buffer_.size() + extra_.PeakAllocatedSize(); }
  void ResetPeak() override { extra_.ResetPeak(); }
  RawBuffer buffer_;
  SimpleRawBufferAllocator extra_;
  bool used_ = false;
};

core::symbolic::SymShape SymbolicShape(const Shape &shape) {
  core::symbolic::SymShape result;
  for (int64_t dim : shape)
    result.PushBack(core::symbolic::SymDim(dim));
  return result;
}

void RunAliasedGraph(const char *op, const Shape &a_shape, const Shape &b_shape, size_t a_offset,
                     size_t b_offset, bool binary, bool noop, const std::vector<int64_t> &values,
                     const std::vector<int64_t> &expected, bool ratio = false) {
  using core::symbolic::SymTensor;
  using core::symbolic::TensorType;
  ReuseAllocator allocator(values);
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    RuntimeContextOptions{.allocator = &allocator});
  onnx_kernels::RegisterKernelFunctions();
  const bool integer_b = std::string(op) == "Mul" || (std::string(op) == "Div" && !ratio);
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
  shapes.Set("out", SymTensor(nullptr,
                              ratio                       ? TensorType::kFloat
                              : std::string(op) == "Cast" ? TensorType::kTimestamp
                                                          : TensorType::kDuration,
                              SymbolicShape(out_shape)));
  const auto reuse = core::compute::ComputeInPlaceReuse(graph, shapes);
  ASSERT_EQ(reuse.size(), 2u);
  ASSERT_EQ(reuse[1].size(), 1u);
  const bool equal = a_shape.product() == static_cast<int64_t>(expected.size()) ||
                     (binary && b_shape.product() == static_cast<int64_t>(expected.size()));
  EXPECT_EQ(reuse[1][0].kind, equal && !ratio ? core::compute::InPlaceReuseKind::kEqual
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
  for (size_t i = 0; i < expected.size(); ++i) {
    if (ratio) {
      EXPECT_EQ(reinterpret_cast<const float *>(out.bytes())[i], expected[i]) << i;
    } else {
      EXPECT_EQ(reinterpret_cast<const int64_t *>(out.bytes())[i], expected[i]) << i;
    }
  }
}
} // namespace

TEST(TimeKernel, GraphReuseWithOverlappingInputs) {
  RunAliasedGraph("Add", {3}, {}, 0, 1, true, false, {10, 3, 7}, {13, 6, 10});
  RunAliasedGraph("Sub", {3}, {}, 0, 1, true, false, {10, 3, 7}, {7, 0, 4});
  RunAliasedGraph("Mul", {3}, {}, 0, 1, true, false, {10, 3, 7}, {30, 9, 21});
  RunAliasedGraph("Div", {3}, {}, 0, 1, true, false, {10, 3, 7}, {3, 1, 2});
  RunAliasedGraph("Div", {3}, {}, 0, 1, true, false, {12, 3, -9}, {4, 1, -3}, true);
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
    size_t count = 0;
    for (const auto &test_case : cases) {
      if (test_case.name != name && test_case.name.find(name + "_") != 0)
        continue;
      ++count;
      EXPECT_EQ(test_case.tag, core::backend_test::TestCaseTag::AI_TIME);
      ASSERT_FALSE(test_case.data_sets().empty()) << test_case.name;
      for (const auto &data : test_case.data_sets()) {
        SCOPED_TRACE(test_case.name);
        RuntimeContext rt;
        for (const auto &input : data.inputs)
          rt.Set(input.name, input);
        RuntimeSession session(test_case.model());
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
    EXPECT_GT(count, 0u) << name;
  }
}

TEST(TimeKernel, CompleteBinaryTypeMatrix) {
  using core::schema::SchemaError;
  using core::schema::SchemaInputValue;
  using core::symbolic::DataTypeToTensorType;
  using core::symbolic::SymTensor;
  using onnx_shapes::shapes::ai_time::ComputeShapeTime;
  constexpr int T = DataType::TIMESTAMP;
  constexpr int D = DataType::DURATION;
  constexpr int I = DataType::INT64;
  constexpr int F = DataType::FLOAT;
  constexpr int B = DataType::DOUBLE;
  constexpr int X = DataType::UNDEFINED;
  constexpr std::array<int, 5> types{T, D, I, F, B};
  struct Operation {
    const char *name;
    std::array<std::array<int, 5>, 5> results;
  };
  const std::array<Operation, 4> operations{{
      {"Add",
       {{{X, T, X, X, X}, {T, D, X, X, X}, {X, X, X, X, X}, {X, X, X, X, X}, {X, X, X, X, X}}}},
      {"Sub",
       {{{D, T, X, X, X}, {X, D, X, X, X}, {X, X, X, X, X}, {X, X, X, X, X}, {X, X, X, X, X}}}},
      {"Mul",
       {{{X, X, X, X, X}, {X, X, D, D, D}, {X, D, X, X, X}, {X, D, X, X, X}, {X, D, X, X, X}}}},
      {"Div",
       {{{X, X, X, X, X}, {X, F, D, D, D}, {X, X, X, X, X}, {X, X, X, X, X}, {X, X, X, X, X}}}},
  }};
  for (const auto &operation : operations) {
    for (size_t left = 0; left < types.size(); ++left) {
      for (size_t right = 0; right < types.size(); ++right) {
        SCOPED_TRACE(::testing::Message()
                     << operation.name << " " << types[left] << " " << types[right]);
        const auto expected = operation.results[left][right];
        const auto a_type = DataTypeToTensorType(static_cast<TensorProto::DataType>(types[left]));
        const auto b_type = DataTypeToTensorType(static_cast<TensorProto::DataType>(types[right]));
        auto rt = Context();
        rt.Set("a", types[left] == F                  ? Tensor::FromFloat("", {2, 1}, {9, -9})
                    : types[left] == DataType::DOUBLE ? Tensor::FromDouble("", {2, 1}, {9, -9})
                                                      : Temporal(types[left], {2, 1}, {9, -9}));
        rt.Set("b", types[right] == F                  ? Tensor::FromFloat("", {2}, {2, -2})
                    : types[right] == DataType::DOUBLE ? Tensor::FromDouble("", {2}, {2, -2})
                                                       : Temporal(types[right], {2}, {2, -2}));
        const SymTensor a(nullptr, a_type, SymbolicShape({2, 1}));
        const SymTensor b(nullptr, b_type, SymbolicShape({2}));
        const std::vector<std::optional<SchemaInputValue>> inputs{a, b};
        for (bool init_doc : {false, true}) {
          const auto schema =
              onnx_op::time::GetAllOnnxOpTimeSchemasWithHistory(operation.name, init_doc).front();
          if (expected == X) {
            EXPECT_THROW(schema.Verify(Node(operation.name), &inputs), SchemaError);
          } else {
            EXPECT_NO_THROW(schema.Verify(Node(operation.name), &inputs));
          }
        }
        core::shapes::ShapesContext shapes;
        shapes.Set("a", SymTensor(a));
        shapes.Set("b", SymTensor(b));
        auto node = Node(operation.name);
        if (expected == X) {
          EXPECT_THROW(ComputeShapeTime(shapes, node), std::invalid_argument);
          EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
          // An explicit result type must not legalize an invalid combination.
          auto *to = node.add_attribute();
          to->set_name("to");
          to->set_type(AttributeProto::INT);
          to->set_i(D);
          EXPECT_THROW(ComputeShapeTime(shapes, node), std::invalid_argument);
          EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
          continue;
        }
        for (bool explicit_to : {false, true}) {
          if (explicit_to) {
            auto *to = node.add_attribute();
            to->set_name("to");
            to->set_type(AttributeProto::INT);
            to->set_i(expected);
          }
          ComputeShapeTime(shapes, node);
          RunNode(node, rt);
          const auto &out = rt.Get("out");
          EXPECT_EQ(out.data_type, expected);
          EXPECT_EQ(out.shape, Shape({2, 2}));
          EXPECT_EQ(shapes.Get("out").Dtype(),
                    DataTypeToTensorType(static_cast<TensorProto::DataType>(expected)));
          EXPECT_EQ(shapes.Get("out").Shape(), SymbolicShape(out.shape));
          for (int i = 0; i < 4; ++i) {
            const int64_t av = i < 2 ? 9 : -9;
            const int64_t bv = i % 2 == 0 ? 2 : -2;
            if (expected == F) {
              EXPECT_EQ(reinterpret_cast<const float *>(out.bytes())[i],
                        static_cast<float>(av) / static_cast<float>(bv));
            } else {
              const int64_t value = std::string(operation.name) == "Add"   ? av + bv
                                    : std::string(operation.name) == "Sub" ? av - bv
                                    : std::string(operation.name) == "Mul" ? av * bv
                                                                           : av / bv;
              EXPECT_EQ(reinterpret_cast<const int64_t *>(out.bytes())[i], value);
            }
          }
        }
        for (const int64_t target :
             {int64_t{T}, int64_t{D}, int64_t{I}, int64_t{F}, int64_t{DataType::DOUBLE}, int64_t{X},
              (int64_t{1} << 32) + expected}) {
          node.mutable_attribute(0)->set_i(target);
          const bool valid_target = expected == F
                                        ? target == F || target == I || target == DataType::DOUBLE
                                        : target == expected;
          for (bool init_doc : {false, true}) {
            const auto schema =
                onnx_op::time::GetAllOnnxOpTimeSchemasWithHistory(operation.name, init_doc).front();
            if (valid_target) {
              EXPECT_NO_THROW(schema.Verify(node, &inputs));
            } else {
              EXPECT_THROW(schema.Verify(node, &inputs), SchemaError);
            }
          }
          if (valid_target) {
            EXPECT_NO_THROW(ComputeShapeTime(shapes, node));
            EXPECT_NO_THROW(RunNode(node, rt));
          } else {
            EXPECT_THROW(ComputeShapeTime(shapes, node), std::invalid_argument);
            EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
          }
        }
      }
    }
  }
}

TEST(TimeKernel, FloatingScaleBroadcastAndTruncation) {
  for (const int type : {DataType::FLOAT, DataType::DOUBLE}) {
    SCOPED_TRACE(type);
    auto rt = Context();
    const auto factor = [type](const Shape &shape, const std::vector<double> &values) {
      if (type == DataType::DOUBLE)
        return Tensor::FromDouble("", shape, values);
      std::vector<float> converted;
      converted.reserve(values.size());
      for (double value : values)
        converted.push_back(static_cast<float>(value));
      return Tensor::FromFloat("", shape, converted);
    };
    const auto check = [&](const std::vector<int64_t> &expected) {
      const auto &out = rt.Get("out");
      ASSERT_EQ(out.data_type, DataType::DURATION);
      ASSERT_EQ(out.shape, Shape({2, 2}));
      const auto *values = reinterpret_cast<const int64_t *>(out.bytes());
      for (size_t i = 0; i < expected.size(); ++i)
        EXPECT_EQ(values[i], expected[i]) << i;
    };
    rt.Set("a", Temporal(DataType::DURATION, {2, 1}, {9, -9}));
    rt.Set("b", factor({2}, {0.5, -1.5}));
    RunNode(Node("Mul"), rt);
    check({4, -13, -4, 13});
    RunNode(Node("Div"), rt);
    check({18, -6, -18, 6});
    rt.tensors().at("a") = factor({2}, {0.5, -1.5});
    rt.tensors().at("b") = Temporal(DataType::DURATION, {2, 1}, {9, -9});
    RunNode(Node("Mul"), rt);
    check({4, -13, -4, 13});

    rt.tensors().at("a") = Temporal(DataType::DURATION, {}, {10});
    rt.tensors().at("b") = factor({}, {0.3});
    RunNode(Node("Mul"), rt);
    EXPECT_EQ(*reinterpret_cast<const int64_t *>(rt.Get("out").bytes()), 3);
    rt.tensors().at("a") = Temporal(DataType::DURATION, {0}, {});
    RunNode(Node("Mul"), rt);
    EXPECT_EQ(rt.Get("out").element_count(), 0);
    rt.tensors().at("b") = factor({}, {std::numeric_limits<double>::quiet_NaN()});
    EXPECT_THROW(RunNode(Node("Mul"), rt), std::invalid_argument);
    rt.tensors().at("b") = factor({}, {0});
    EXPECT_THROW(RunNode(Node("Div"), rt), std::invalid_argument);
  }
}

TEST(TimeKernel, FloatingScaleRejectsInvalidValuesAndPreservesUnitFactors) {
  for (const int type : {DataType::FLOAT, DataType::DOUBLE}) {
    SCOPED_TRACE(type);
    auto rt = Context();
    const auto factor = [type](double value) {
      return type == DataType::FLOAT ? Tensor::FromFloat("", {}, {static_cast<float>(value)})
                                     : Tensor::FromDouble("", {}, {value});
    };
    const int64_t low = std::numeric_limits<int64_t>::min();
    const int64_t high = std::numeric_limits<int64_t>::max();
    rt.Set("a", Temporal(DataType::DURATION, {2}, {high, low}));
    rt.Set("b", factor(1));
    for (const char *op : {"Mul", "Div"}) {
      RunNode(Node(op), rt);
      const auto *values = reinterpret_cast<const int64_t *>(rt.Get("out").bytes());
      EXPECT_EQ(values[0], high);
      EXPECT_EQ(values[1], low);
      rt.tensors().at("b") = factor(-1);
      EXPECT_THROW(RunNode(Node(op), rt), std::invalid_argument);
      rt.tensors().at("b") = factor(1);
    }
    rt.tensors().at("a") = Temporal(DataType::DURATION, {2}, {high, -high});
    rt.tensors().at("b") = factor(-1);
    for (const char *op : {"Mul", "Div"}) {
      RunNode(Node(op), rt);
      const auto *values = reinterpret_cast<const int64_t *>(rt.Get("out").bytes());
      EXPECT_EQ(values[0], -high);
      EXPECT_EQ(values[1], high);
    }

    rt.tensors().at("a") = Temporal(DataType::DURATION, {}, {1});
    for (double invalid :
         {std::numeric_limits<double>::quiet_NaN(), std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity()}) {
      rt.tensors().at("b") = factor(invalid);
      EXPECT_THROW(RunNode(Node("Mul"), rt), std::invalid_argument);
      EXPECT_THROW(RunNode(Node("Div"), rt), std::invalid_argument);
    }
    for (double zero : {0.0, -0.0}) {
      rt.tensors().at("b") = factor(zero);
      EXPECT_THROW(RunNode(Node("Div"), rt), std::invalid_argument);
      RunNode(Node("Mul"), rt);
      EXPECT_EQ(*reinterpret_cast<const int64_t *>(rt.Get("out").bytes()), 0);
    }
    rt.tensors().at("b") = factor(std::ldexp(1.0, -63));
    EXPECT_THROW(RunNode(Node("Div"), rt), std::invalid_argument);
    rt.tensors().at("a") = Temporal(DataType::DURATION, {}, {-1});
    RunNode(Node("Div"), rt);
    EXPECT_EQ(*reinterpret_cast<const int64_t *>(rt.Get("out").bytes()), low);
    rt.tensors().at("a") = Temporal(DataType::DURATION, {}, {1});
    const double smallest = type == DataType::FLOAT ? std::numeric_limits<float>::denorm_min()
                                                    : std::numeric_limits<double>::denorm_min();
    rt.tensors().at("b") = factor(smallest);
    RunNode(Node("Mul"), rt);
    EXPECT_EQ(*reinterpret_cast<const int64_t *>(rt.Get("out").bytes()), 0);
    EXPECT_THROW(RunNode(Node("Div"), rt), std::invalid_argument);
    rt.tensors().at("a") = Temporal(DataType::DURATION, {}, {high});
    rt.tensors().at("b") = factor(2);
    EXPECT_THROW(RunNode(Node("Mul"), rt), std::invalid_argument);

    std::array<uint8_t, sizeof(double)> raw{};
    rt.tensors().at("a") = Temporal(DataType::DURATION, {2}, {1, 2});
    rt.tensors().at("b") = Tensor::Borrow("", type, {2}, raw.data(),
                                          type == DataType::FLOAT ? sizeof(float) : sizeof(double));
    EXPECT_THROW(RunNode(Node("Mul"), rt), std::invalid_argument);
  }
}

TEST(TimeKernel, FloatingScaleHandlesOverlappingBuffers) {
  for (const int type : {DataType::FLOAT, DataType::DOUBLE}) {
    for (const char *op : {"Mul", "Div"}) {
      for (const bool overlap_factor : {false, true}) {
        SCOPED_TRACE(::testing::Message() << type << " " << op << " " << overlap_factor);
        ReuseAllocator allocator(overlap_factor ? std::vector<int64_t>{0, 0}
                                                : std::vector<int64_t>{9, -9});
        const double factor = 0.5;
        const float float_factor = static_cast<float>(factor);
        RuntimeContext rt(KernelContext(DefaultOpset(18)),
                          RuntimeContextOptions{.allocator = &allocator});
        onnx_kernels::RegisterKernelFunctions();
        if (overlap_factor) {
          if (type == DataType::FLOAT)
            std::memcpy(allocator.buffer_.data(), &float_factor, sizeof(float_factor));
          else
            std::memcpy(allocator.buffer_.data(), &factor, sizeof(factor));
          rt.tensors()["a"] = Temporal(DataType::DURATION, {2}, {9, -9});
          rt.tensors()["b"] =
              Tensor::Borrow("", type, {}, allocator.buffer_.data(),
                             type == DataType::FLOAT ? sizeof(float) : sizeof(double));
        } else {
          rt.tensors()["a"] = Tensor::Borrow("", DataType::DURATION, {2}, allocator.buffer_.data(),
                                             2 * sizeof(int64_t));
          rt.tensors()["b"] = type == DataType::FLOAT ? Tensor::FromFloat("", {}, {float_factor})
                                                      : Tensor::FromDouble("", {}, {factor});
        }
        RunNode(Node(op), rt);
        const auto &out = rt.Get("out");
        ASSERT_EQ(out.bytes(), allocator.buffer_.data());
        const auto *values = reinterpret_cast<const int64_t *>(out.bytes());
        EXPECT_EQ(values[0], std::string(op) == "Mul" ? 4 : 18);
        EXPECT_EQ(values[1], std::string(op) == "Mul" ? -4 : -18);
      }
    }
  }
}

TEST(TimeKernel, RatioTargetsAndBoundaries) {
  using core::symbolic::SymTensor;
  using core::symbolic::TensorType;
  using onnx_shapes::shapes::ai_time::ComputeShapeTime;
  auto rt = Context();
  rt.Set("a", Temporal(DataType::DURATION, {2}, {9, -9}));
  rt.Set("b", Temporal(DataType::DURATION, {}, {2}));
  core::shapes::ShapesContext shapes;
  shapes.Set("a", SymTensor(nullptr, TensorType::kDuration, SymbolicShape({2})));
  shapes.Set("b", SymTensor(nullptr, TensorType::kDuration, {}));
  auto node = Node("Div");
  auto *to = node.add_attribute();
  to->set_name("to");
  to->set_type(AttributeProto::INT);
  for (int type : {DataType::FLOAT, DataType::DOUBLE, DataType::INT64}) {
    SCOPED_TRACE(type);
    to->set_i(type);
    ComputeShapeTime(shapes, node);
    RunNode(node, rt);
    const auto &out = rt.Get("out");
    EXPECT_EQ(out.data_type, type);
    EXPECT_EQ(shapes.Get("out").Dtype(),
              core::symbolic::DataTypeToTensorType(static_cast<TensorProto::DataType>(type)));
    if (type == DataType::FLOAT) {
      EXPECT_EQ(reinterpret_cast<const float *>(out.bytes())[0], 4.5f);
      EXPECT_EQ(reinterpret_cast<const float *>(out.bytes())[1], -4.5f);
    } else if (type == DataType::DOUBLE) {
      EXPECT_EQ(reinterpret_cast<const double *>(out.bytes())[0], 4.5);
      EXPECT_EQ(reinterpret_cast<const double *>(out.bytes())[1], -4.5);
    } else {
      EXPECT_EQ(reinterpret_cast<const int64_t *>(out.bytes())[0], 4);
      EXPECT_EQ(reinterpret_cast<const int64_t *>(out.bytes())[1], -4);
    }
    rt.tensors().at("b") = Temporal(DataType::DURATION, {}, {0});
    EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
    rt.tensors().at("b") = Temporal(DataType::DURATION, {}, {-1});
    rt.tensors().at("a") =
        Temporal(DataType::DURATION, {2}, {std::numeric_limits<int64_t>::min(), 0});
    if (type == DataType::INT64) {
      EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
    } else {
      EXPECT_NO_THROW(RunNode(node, rt));
    }
    rt.tensors().at("a") = Temporal(DataType::DURATION, {2}, {9, -9});
    rt.tensors().at("b") = Temporal(DataType::DURATION, {}, {2});
  }
  for (const int64_t invalid :
       {int64_t{DataType::DURATION}, int64_t{DataType::TIMESTAMP}, int64_t{DataType::FLOAT16},
        (int64_t{1} << 32) + DataType::FLOAT, std::numeric_limits<int64_t>::min(),
        std::numeric_limits<int64_t>::max()}) {
    to->set_i(invalid);
    EXPECT_THROW(ComputeShapeTime(shapes, node), std::invalid_argument);
    EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
  }
  to->set_i(DataType::FLOAT);
  to->set_type(AttributeProto::STRING);
  EXPECT_THROW(ComputeShapeTime(shapes, node), std::invalid_argument);
  EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
}

TEST(TimeKernel, CompleteUnaryTypeMatrix) {
  using core::schema::SchemaError;
  using core::schema::SchemaInputValue;
  using core::symbolic::DataTypeToTensorType;
  using core::symbolic::SymTensor;
  using onnx_shapes::shapes::ai_time::ComputeShapeTime;
  for (const int input : {DataType::TIMESTAMP, DataType::DURATION, DataType::INT64, DataType::FLOAT,
                          DataType::DOUBLE}) {
    for (const char *op : {"Cast", "ReduceMin", "ReduceMax", "ReduceSum", "ReduceMean"}) {
      const bool cast = std::string(op) == "Cast";
      for (const int target : {DataType::TIMESTAMP, DataType::DURATION, DataType::INT64,
                               DataType::FLOAT, DataType::DOUBLE}) {
        if (!cast && target != input)
          continue;
        SCOPED_TRACE(::testing::Message() << op << " " << input << " -> " << target);
        const bool valid = cast ? input != DataType::FLOAT && input != DataType::DOUBLE &&
                                      target != DataType::FLOAT && target != DataType::DOUBLE
                                : input == DataType::DURATION || (input == DataType::TIMESTAMP &&
                                                                  std::string(op) != "ReduceSum");
        auto node = Node(op, false);
        if (cast) {
          auto *to = node.add_attribute();
          to->set_name("to");
          to->set_type(AttributeProto::INT);
          to->set_i(target);
        }
        auto rt = Context();
        rt.Set("a", input == DataType::FLOAT    ? Tensor::FromFloat("", {2}, {8, -4})
                    : input == DataType::DOUBLE ? Tensor::FromDouble("", {2}, {8, -4})
                                                : Temporal(input, {2}, {8, -4}));
        const SymTensor a(nullptr, DataTypeToTensorType(static_cast<TensorProto::DataType>(input)),
                          SymbolicShape({2}));
        const std::vector<std::optional<SchemaInputValue>> inputs{a};
        for (bool init_doc : {false, true}) {
          const auto schema =
              onnx_op::time::GetAllOnnxOpTimeSchemasWithHistory(op, init_doc).front();
          if (valid) {
            EXPECT_NO_THROW(schema.Verify(node, &inputs));
          } else {
            EXPECT_THROW(schema.Verify(node, &inputs), SchemaError);
          }
        }
        core::shapes::ShapesContext shapes;
        shapes.Set("a", SymTensor(a));
        if (!valid) {
          EXPECT_THROW(ComputeShapeTime(shapes, node), std::invalid_argument);
          EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
          continue;
        }
        ComputeShapeTime(shapes, node);
        RunNode(node, rt);
        const auto &out = rt.Get("out");
        EXPECT_EQ(out.data_type, target);
        EXPECT_EQ(out.shape, cast ? Shape({2}) : Shape({1}));
        EXPECT_EQ(shapes.Get("out").Dtype(),
                  DataTypeToTensorType(static_cast<TensorProto::DataType>(target)));
        const auto *values = reinterpret_cast<const int64_t *>(out.bytes());
        const int64_t expected = cast || std::string(op) == "ReduceMax" ? 8
                                 : std::string(op) == "ReduceMin"       ? -4
                                 : std::string(op) == "ReduceSum"       ? 4
                                                                        : 2;
        EXPECT_EQ(values[0], expected);
        if (cast) {
          EXPECT_EQ(values[1], -4);
        }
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

TEST(TimeKernel, EmptyDivisionChecksIntegerDivisors) {
  for (int type : {DataType::INT64, DataType::DURATION}) {
    for (int result : {DataType::FLOAT, DataType::DOUBLE, DataType::INT64}) {
      if (type == DataType::INT64 && result != DataType::INT64)
        continue;
      SCOPED_TRACE(::testing::Message() << type << " " << result);
      auto rt = Context();
      rt.Set("a", Temporal(DataType::DURATION, {0}, {}));
      rt.Set("b", Temporal(type, {}, {0}));
      auto node = Node("Div");
      if (type == DataType::DURATION) {
        auto *to = node.add_attribute();
        to->set_name("to");
        to->set_type(AttributeProto::INT);
        to->set_i(result);
      }
      EXPECT_THROW(RunNode(node, rt), std::invalid_argument);
      rt.tensors().at("b") = Temporal(type, {}, {2});
      EXPECT_NO_THROW(RunNode(node, rt));
      EXPECT_EQ(rt.Get("out").element_count(), 0);
    }
  }
}

TEST(TimeKernel, WorkspaceEstimatesAndAllocatorTracking) {
  onnx_kernels::RegisterKernelFunctions();
  using core::shapes::ComputePeakMemory;
  using core::symbolic::Device;
  for (const char *op : {"Add", "Sub", "Mul", "Div"}) {
    auto node = Node(op);
    EXPECT_EQ(ComputePeakMemory(Device::kCPU, node, {{2, 1}, {1, 3}}).worst_case.AsInt(), 48);
  }
  for (const char *op : {"ReduceMin", "ReduceMax", "ReduceSum", "ReduceMean"}) {
    auto node = Node(op, false);
    EXPECT_EQ(ComputePeakMemory(Device::kCPU, node, {{3}}).worst_case.AsInt(),
              std::string(op) == "ReduceMean" ? 48 : 24);
  }
  const auto unknown = ComputePeakMemory(Device::kCPU, Node("Mul"), {});
  EXPECT_TRUE(unknown.worst_case.IsExpr());
  const auto symbolic =
      ComputePeakMemory(Device::kCPU, Node("Mul"), {{core::symbolic::SymDim("N"), 1}, {1, 3}});
  EXPECT_EQ(core::expressions::evaluate_expression(symbolic.worst_case.AsExpr(), {{"N", 4}}), 96);
  EXPECT_EQ(ComputePeakMemory(Device::kCPU, Node("ReduceMean", false),
                              {{core::symbolic::SymDim(int64_t{0}), 2}})
                .worst_case.AsInt(),
            0);
  EXPECT_THROW(ComputePeakMemory(Device::kCPU, Node("Add"), {{2}, {3}}), std::invalid_argument);

  for (const bool floating : {false, true}) {
    ReuseAllocator binary_allocator({2, 3, 4});
    RuntimeContext binary_rt(KernelContext(DefaultOpset(18)),
                             RuntimeContextOptions{.allocator = &binary_allocator});
    binary_rt.Set("a", Tensor::Borrow("", DataType::DURATION, {3}, binary_allocator.buffer_.data(),
                                      3 * sizeof(int64_t)));
    binary_rt.tensors()["b"] =
        floating ? Tensor::FromFloat("", {}, {2}) : Tensor::FromInt64("", {}, {2});
    RunNode(Node("Mul"), binary_rt);
    EXPECT_EQ(binary_allocator.extra_.PeakAllocatedSize(), 24u);
    EXPECT_EQ(binary_allocator.extra_.TotalAllocatedSize(), 0u);
    const auto *values = reinterpret_cast<const int64_t *>(binary_rt.Get("out").bytes());
    EXPECT_EQ(values[0], 4);
    EXPECT_EQ(values[1], 6);
    EXPECT_EQ(values[2], 8);
  }

  ReuseAllocator allocator({1, 2, 3});
  RuntimeContext rt(KernelContext(DefaultOpset(18)),
                    RuntimeContextOptions{.allocator = &allocator});
  rt.Set("a", Tensor::Borrow("", DataType::DURATION, {3}, allocator.buffer_.data(),
                             3 * sizeof(int64_t)));
  auto node = Node("ReduceMean", false);
  auto *noop = node.add_attribute();
  noop->set_name("noop_with_empty_axes");
  noop->set_type(AttributeProto::INT);
  noop->set_i(1);
  RunNode(node, rt);
  EXPECT_EQ(allocator.PeakAllocatedSize(), 72u);
  EXPECT_EQ(allocator.extra_.TotalAllocatedSize(), 0u);
  const auto *out = reinterpret_cast<const int64_t *>(rt.Get("out").bytes());
  EXPECT_EQ(out[0], 1);
  EXPECT_EQ(out[1], 2);
  EXPECT_EQ(out[2], 3);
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
