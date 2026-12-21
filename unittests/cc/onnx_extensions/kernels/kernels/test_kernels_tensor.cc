// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/compute/raw_buffer_allocator.h"
#include "onnx_core/runtime/kernels/cast_float8.h"
#include "onnx_core/runtime/kernels/cast_helper.h"
#include "onnx_core/runtime/kernels/kernel_context.h"
#include "onnx_core/runtime/kernels/parallel_for.h"
#include "onnx_core/runtime/memory/device_arena.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_core/runtime/tuning/parallel_region_collector.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_extensions/kernels/kernels/nn/include_nn_kernels.h"
#include "onnx_extensions/kernels/kernels/optional/include_optional_kernels.h"
#include "onnx_extensions/kernels/kernels/sequence/include_sequence_kernels.h"
#include "onnx_extensions/kernels/kernels/tensor/include_tensor_kernels.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;
using core::backend_test::DefaultOpset;
using core::runtime::RuntimeContext;
using core::runtime::Tensor;
using onnx_kernels::SimpleRawBufferAllocator;
using onnx_kernels::kernel::Cast;
using onnx_kernels::kernel::CastLike;
using onnx_kernels::kernel::Concat;
using onnx_kernels::kernel::Expand;
using onnx_kernels::kernel::KernelContext;
using onnx_kernels::kernel::Pad;
using onnx_kernels::kernel::Reshape;
using onnx_kernels::kernel::Slice;
using onnx_kernels::kernel::Squeeze;
using onnx_kernels::kernel::Transpose;
using onnx_kernels::kernel::Unique;
using onnx_kernels::kernel::Unsqueeze;

namespace Test {

TEST(KernelClass, ExpandBroadcastsSingletonAndZeroDimensionsToZero) {
  const KernelContext ctx{DefaultOpset(13)};
  const Expand kernel{ctx};
  for (bool empty_input : {false, true}) {
    const Tensor input = empty_input ? Tensor::FromFloat("", {2, 0, 3}, {})
                                     : Tensor::FromFloat("", {2, 1, 3}, {1, 2, 3, 4, 5, 6});
    const Tensor shape = Tensor::FromInt64("", {3}, {2, empty_input ? 1 : 0, 3});
    const Tensor output = kernel(input, shape);
    EXPECT_EQ(output.shape, core::runtime::Shape({2, 0, 3}));
    EXPECT_EQ(output.size_bytes(), 0u);
  }
  EXPECT_THROW(kernel(Tensor::FromFloat("", {1}, {1}), Tensor::FromInt64("", {1}, {-1})),
               std::invalid_argument);
}

namespace {

void CheckStructuredIdentityLifetime(bool retained) {
  using namespace core::runtime;
  std::vector<RuntimeValueMap> results;
  {
    ModelProto model;
    model.set_ir_version(10);
    model.add_opset_import()->set_version(18);
    auto *custom_opset = model.add_opset_import();
    custom_opset->set_domain("test.feedback");
    custom_opset->set_version(1);
    auto *graph = model.mutable_graph();
    for (const char *name : {"first", "second"}) {
      auto *output = graph->add_output();
      output->set_name(name);
      auto *structure = output->mutable_type()->mutable_struct_type()->mutable_structure();
      for (const char *field_name : {"inline", "shared"}) {
        auto *field = structure->add_field();
        field->set_name(field_name);
        auto *tensor_type = field->mutable_type()->mutable_tensor_type();
        tensor_type->set_elem_type(TensorProto::FLOAT);
        tensor_type->mutable_shape()->add_dim()->set_dim_value(1);
      }
    }
    auto *producer = graph->add_node();
    producer->set_domain("test.feedback");
    producer->set_op_type("Produce");
    producer->add_output("mid");
    auto *identity = graph->add_node();
    identity->set_op_type("Identity");
    identity->add_input("mid");
    identity->add_output("first");
    auto *consumer = graph->add_node();
    consumer->set_domain("test.feedback");
    consumer->set_op_type("Consume");
    consumer->add_input("mid");
    consumer->add_input("first");
    consumer->add_output("checked");
    identity = graph->add_node();
    identity->set_op_type("Identity");
    identity->add_input("checked");
    identity->add_output("second");

    RuntimeSession session(model);
    RuntimeContext context(KernelContext(DefaultOpset(18)),
                           RuntimeContextOptions{.release_intermediates = true});
    if (retained)
      context.set_retained_outputs({"first", "second"});
    float iteration = 0;
    context.RegisterCustomKernel(
        "test.feedback", "Produce", [&](const NodeProto &node, RuntimeContext &rt) {
          ++iteration;
          rt.values()[node.output(0)] = RuntimeValue(RuntimeValueMap{
              {"inline", RuntimeValue(Tensor::FromFloat("", {1}, {iteration}))},
              {"shared", RuntimeValue(Tensor::FromFloat("", {1}, {iteration + 10})).Retain()}});
        });
    context.RegisterCustomKernel(
        "test.feedback", "Consume", [](const NodeProto &node, RuntimeContext &rt) {
          const auto &source = rt.values().at(node.input(0));
          const auto &forwarded = rt.values().at(node.input(1));
          const Tensor &inline_source = source.fields.at("inline").tensor;
          const Tensor &inline_result = forwarded.fields.at("inline").tensor;
          EXPECT_EQ(inline_source.bytes(), inline_result.bytes());
          EXPECT_EQ(inline_source.AsFloat()[0], inline_result.AsFloat()[0]);
          EXPECT_EQ(source.fields.at("shared").tensor.bytes(),
                    forwarded.fields.at("shared").tensor.bytes());
          rt.values()[node.output(0)] = source;
        });
    for (int run = 0; run < 3; ++run) {
      session.Run(context);
      EXPECT_EQ(context.values().count("mid"), 0u);
      EXPECT_EQ(context.values().count("checked"), 0u);
      RuntimeValueMap outputs;
      for (const char *name : {"first", "second"}) {
        auto &value = context.values().at(name);
        outputs.emplace(name, retained ? std::move(value).Retain() : std::move(value));
      }
      results.push_back(std::move(outputs));
      context.values().clear();
    }
  }
  for (size_t run = 0; run < results.size(); ++run) {
    for (const char *name : {"first", "second"}) {
      const auto &value = results[run].at(name);
      EXPECT_EQ(value.fields.at("inline").tensor.AsFloat()[0], static_cast<float>(run + 1));
      EXPECT_EQ(value.fields.at("shared").tensor.AsFloat()[0], static_cast<float>(run + 11));
    }
  }
}

} // namespace

TEST(PersistentValueState, OrdinaryStructuredIdentitySurvivesReleasedInlineIntermediates) {
  CheckStructuredIdentityLifetime(false);
}

TEST(PersistentValueState, SelectedStructuredIdentitySurvivesReleasedInlineIntermediates) {
  CheckStructuredIdentityLifetime(true);
}

TEST(KernelClass, IdentityPreallocatedReadsOrdinaryStrings) {
  const KernelContext ctx{DefaultOpset(18)};
  const onnx_kernels::kernel::Identity identity{ctx};
  const Tensor owned = Tensor::FromStrings("", {3}, {"été", "", "東京"});
  Tensor output = Tensor::FromStrings("", {3}, {"", "", ""});
  identity(owned, output);
  EXPECT_EQ(output.AsStrings(), owned.AsStrings());
  output.string_data.clear();
  EXPECT_THROW(identity(owned, output), std::invalid_argument);
  const Tensor empty = Tensor::FromStrings("", {0}, {});
  output = Tensor::FromStrings("", {0}, {});
  identity(empty, output);
  EXPECT_TRUE(output.AsStrings().empty());
}

TEST(KernelClass, IdentityAliasesStringsAndSequencesAfterInputRelease) {
  const KernelContext ctx{DefaultOpset(18)};
  RuntimeContext rt(ctx);
  NodeProto node;
  node.set_op_type("Identity");
  node.add_input("input");
  node.add_output("output");
  core::runtime::Tensors elements;
  elements.push_back(Tensor::FromStrings("", {1}, {"東京"}));
  const auto *strings = elements.front().AsStrings().data();
  rt.PutSequence("input",
                 core::runtime::Sequence("input", TensorProto::STRING, std::move(elements)));

  onnx_kernels::kernel::Identity identity(ctx);
  identity.set_node(node);
  identity.Run(rt);
  rt.Remove("input");
  const auto &result = std::as_const(rt).GetSequence("output").values.front();
  EXPECT_EQ(result.AsStrings().data(), strings);
  EXPECT_EQ(result.AsStrings().front(), "東京");
}

TEST(KernelClass, IdentityAliasesStructuredSequenceElementsAfterInputRelease) {
  using core::runtime::RuntimeValue;
  const KernelContext ctx{DefaultOpset(18)};
  RuntimeContext rt(ctx);
  NodeProto node;
  node.set_op_type("Identity");
  node.add_input("input");
  node.add_output("output");
  std::vector<RuntimeValue> elements;
  elements.emplace_back(Tensor::FromFloat("", {1}, {2.0f}));
  const auto *bytes = elements.front().tensor.bytes();
  rt.PutValue("input", RuntimeValue(std::move(elements)));

  onnx_kernels::kernel::Identity identity(ctx);
  identity.set_node(node);
  identity.Run(rt);
  rt.Remove("input");
  const auto &result = rt.values().at("output").elements.front().tensor;
  EXPECT_EQ(result.bytes(), bytes);
  EXPECT_FLOAT_EQ(result.AsFloat()[0], 2.0f);
}

TEST(KernelClass, UnsqueezePreallocatedReadsOrdinaryStrings) {
  const KernelContext ctx{DefaultOpset(18)};
  const Unsqueeze unsqueeze{ctx};
  const Tensor owned = Tensor::FromStrings("", {3}, {"été", "", "東京"});
  Tensor output = Tensor::FromStrings("", {1, 3, 1}, {"", "", ""});
  unsqueeze(owned, {0, -1}, output);
  EXPECT_EQ(output.AsStrings(), owned.AsStrings());
  const Tensor empty = Tensor::FromStrings("", {0}, {});
  output = Tensor::FromStrings("", {1, 0}, {});
  unsqueeze(empty, {0}, output);
  EXPECT_TRUE(output.AsStrings().empty());
}

TEST(KernelClass, NativeCompressStringBorrowedAndPreallocated) {
  const KernelContext ctx{DefaultOpset(18)};
  const Tensor owned = Tensor::FromStrings("", {2, 2}, {"été", "", "東京", "D"});
  const Tensor data = owned.BorrowView();
  const Tensor condition = Tensor::FromBool("", {2}, {0, 1});
  onnx_kernels::kernel::Compress compress{ctx};
  Tensor output = Tensor::FromStrings("", {2, 1}, {"", ""});
  compress(data, condition, -1, output);
  EXPECT_EQ(output.AsStrings(), (std::vector<std::string>{"", "D"}));
  const Tensor flattened = compress(data, Tensor::FromBool("", {4}, {1, 0, 1, 0}), std::nullopt);
  EXPECT_EQ(flattened.AsStrings(), (std::vector<std::string>{"été", "東京"}));
  output = Tensor::FromStrings("", {0, 2}, {});
  compress(data, Tensor::FromBool("", {2}, {0, 0}), 0, output);
  EXPECT_TRUE(output.AsStrings().empty());
}

TEST(KernelClass, ConcatClassConcatenatesAxis0) {
  const KernelContext ctx{DefaultOpset(13)};
  Concat concat_kernel{ctx};
  Tensor x0 = Tensor::FromFloat("", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor x1 = Tensor::FromFloat("", {2, 2}, {5.0f, 6.0f, 7.0f, 8.0f});
  Tensor y = concat_kernel({x0, x1}, /*axis=*/0);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{4, 2}));
  ASSERT_EQ(y.element_count(), 8);
  const float *py = y.AsFloat();
  for (int i = 0; i < 8; ++i) {
    EXPECT_FLOAT_EQ(py[i], static_cast<float>(i + 1));
  }
}

TEST(KernelClass, ConcatClassConcatenatesNegativeAxis) {
  const KernelContext ctx{DefaultOpset(13)};
  Concat concat_kernel{ctx};
  Tensor x0 = Tensor::FromFloat("", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor x1 = Tensor::FromFloat("", {2, 3}, {5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f});
  Tensor y = concat_kernel({x0, x1}, /*axis=*/-1);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 5}));
  ASSERT_EQ(y.element_count(), 10);
  const float *py = y.AsFloat();
  const std::vector<float> expected{1.0f, 2.0f, 5.0f, 6.0f, 7.0f, 3.0f, 4.0f, 8.0f, 9.0f, 10.0f};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]);
  }
}

TEST(KernelClass, ConcatClassConcatenatesStringDecisionPaths) {
  const KernelContext ctx{DefaultOpset(13)};
  Concat concat_kernel{ctx};
  const Tensor x0 = Tensor::FromStrings("", {2, 1}, {"010", "001"});
  const Tensor x1 = Tensor::FromStrings("", {2, 1}, {"11", "10"});
  const Tensor x2 = Tensor::FromStrings("", {2, 1}, {"é", ""});
  const std::vector<std::string> expected{"010", "11", "é", "001", "10", ""};

  Tensor result = concat_kernel({x0, x1, x2}, 1);
  EXPECT_EQ(result.data_type, static_cast<int32_t>(core::runtime::DataType::STRING));
  EXPECT_EQ(result.shape, (std::vector<int64_t>{2, 3}));
  EXPECT_EQ(result.AsStrings(), expected);

  Tensor preallocated = Tensor::FromStrings("", {2, 3}, {"", "", "", "", "", ""});
  concat_kernel({x0, x1, x2}, 1, preallocated);
  EXPECT_EQ(preallocated.AsStrings(), expected);
}

TEST(KernelClass, ConcatStringGraphOutputWithoutDeclaredElementType) {
  onnx_kernels::RegisterKernelFunctions();
  ModelProto model;
  model.set_ir_version(10);
  model.add_opset_import()->set_version(18);
  auto *graph = model.mutable_graph();
  for (const char *name : {"path0", "path1"}) {
    auto *input = graph->add_input();
    input->set_name(name);
    input->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::STRING);
  }
  auto *node = graph->add_node();
  node->set_op_type("Concat");
  node->add_input("path0");
  node->add_input("path1");
  node->add_output("decision_path");
  auto *axis = node->add_attribute();
  axis->set_name("axis");
  axis->set_type(AttributeProto::INT);
  axis->set_i(1);
  graph->add_output()->set_name("decision_path");

  core::runtime::RuntimeSession session(model);
  RuntimeContext context(KernelContext(DefaultOpset(18)));
  context.Set("path0", Tensor::FromStrings("path0", {2, 1}, {"010", "001"}));
  context.Set("path1", Tensor::FromStrings("path1", {2, 1}, {"11", "10"}));
  session.Run(context);

  const Tensor &result = context.Get("decision_path");
  EXPECT_EQ(result.data_type, static_cast<int32_t>(core::runtime::DataType::STRING));
  EXPECT_EQ(result.shape, (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(result.AsStrings(), (std::vector<std::string>{"010", "11", "001", "10"}));
}

TEST(KernelClass, ConcatClassRejectsMismatchedShape) {
  const KernelContext ctx{DefaultOpset(13)};
  Concat concat_kernel{ctx};
  Tensor x0 = Tensor::FromFloat("", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor x1 = Tensor::FromFloat("", {3, 2}, {5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f});
  EXPECT_THROW((void)concat_kernel({x0, x1}, /*axis=*/1), std::invalid_argument);
}

TEST(KernelClass, ConcatClassRejectsScalar) {
  const KernelContext ctx{DefaultOpset(13)};
  Concat concat_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {}, {1.0f});
  EXPECT_THROW((void)concat_kernel({x}, /*axis=*/0), std::invalid_argument);
}

TEST(KernelClass, PadCropsBeforeApplyingConstantPadding) {
  const KernelContext ctx{DefaultOpset(21)};
  const Pad pad{ctx};
  const Tensor x = Tensor::FromFloat(
      "", {4, 5}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19});
  const Tensor value = Tensor::FromFloat("", {}, {-5});

  const Tensor crop_pads = Tensor::FromInt64("", {4}, {-1, -1, -1, -2});
  const Tensor cropped = pad(x, crop_pads, &value);
  EXPECT_EQ(cropped.shape, (std::vector<int64_t>{2, 2}));
  ASSERT_EQ(cropped.element_count(), 4);
  EXPECT_FLOAT_EQ(cropped.AsFloat()[0], 6);
  EXPECT_FLOAT_EQ(cropped.AsFloat()[1], 7);
  EXPECT_FLOAT_EQ(cropped.AsFloat()[2], 11);
  EXPECT_FLOAT_EQ(cropped.AsFloat()[3], 12);

  const Tensor pads = Tensor::FromInt64("", {4}, {-2, 1, 1, -1});
  const Tensor y = pad(x, pads, &value);
  EXPECT_EQ(y.shape, (std::vector<int64_t>{3, 5}));
  const std::vector<float> expected{-5, 10, 11, 12, 13, -5, 15, 16, 17, 18, -5, -5, -5, -5, -5};
  ASSERT_EQ(y.element_count(), static_cast<int64_t>(expected.size()));
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(y.AsFloat()[i], expected[i]);
  }
}

TEST(KernelClass, PadRejectsReflectPaddingBeyondCroppedAxis) {
  const KernelContext ctx{DefaultOpset(21)};
  const Pad pad{ctx};
  const Tensor x = Tensor::FromFloat("", {4}, {0, 1, 2, 3});
  const Tensor pads = Tensor::FromInt64("", {2}, {-2, 2});

  EXPECT_THROW((void)pad(x, pads, nullptr, nullptr, "reflect"), std::invalid_argument);
}

TEST(KernelClass, PadRejectsNegativeOutputDimension) {
  const KernelContext ctx{DefaultOpset(21)};
  const Pad pad{ctx};
  const Tensor x = Tensor::FromFloat("", {3}, {0, 1, 2});
  const Tensor pads = Tensor::FromInt64("", {2}, {-4, 0});

  EXPECT_THROW((void)pad(x, pads), std::invalid_argument);
}

TEST(KernelClass, PadRejectsNonConstantOvercrop) {
  const KernelContext ctx{DefaultOpset(21)};
  const Pad pad{ctx};
  const Tensor x = Tensor::FromFloat("", {3}, {0, 1, 2});
  const Tensor pads = Tensor::FromInt64("", {2}, {-4, 2});

  EXPECT_THROW((void)pad(x, pads, nullptr, nullptr, "edge"), std::invalid_argument);
}

TEST(KernelClass, PadAcceptsCancellingExtremePads) {
  const KernelContext ctx{DefaultOpset(21)};
  const Pad pad{ctx};
  const Tensor x = Tensor::FromFloat("", {3}, {0, 1, 2});
  const Tensor pads = Tensor::FromInt64(
      "", {2}, {std::numeric_limits<int64_t>::max(), -std::numeric_limits<int64_t>::max()});
  const Tensor value = Tensor::FromFloat("", {}, {-5});

  const Tensor y = pad(x, pads, &value);

  EXPECT_EQ(y.shape, (std::vector<int64_t>{3}));
  EXPECT_FLOAT_EQ(y.AsFloat()[0], -5);
  EXPECT_FLOAT_EQ(y.AsFloat()[1], -5);
  EXPECT_FLOAT_EQ(y.AsFloat()[2], -5);
}

TEST(KernelClass, ConcatInPlaceWritesToPreallocatedOutput) {
  const KernelContext ctx{DefaultOpset(13)};
  Concat concat_kernel{ctx};
  Tensor x0 = Tensor::FromFloat("", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor x1 = Tensor::FromFloat("", {2, 3}, {5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f});
  Tensor y("out", core::runtime::DataType::FLOAT, {2, 5}, std::vector<uint8_t>(10 * sizeof(float)));
  concat_kernel({x0, x1}, /*axis=*/-1, y);
  EXPECT_EQ(y.name, "out");
  ASSERT_EQ(y.element_count(), 10);
  const float *py = y.AsFloat();
  const std::vector<float> expected{1.0f, 2.0f, 5.0f, 6.0f, 7.0f, 3.0f, 4.0f, 8.0f, 9.0f, 10.0f};
  for (size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]);
  }
}

TEST(KernelClass, ConcatInPlaceRejectsMismatchedShape) {
  const KernelContext ctx{DefaultOpset(13)};
  Concat concat_kernel{ctx};
  Tensor x0 = Tensor::FromFloat("", {2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  Tensor x1 = Tensor::FromFloat("", {2, 2}, {5.0f, 6.0f, 7.0f, 8.0f});
  Tensor bad_shape("", core::runtime::DataType::FLOAT, {3, 2},
                   std::vector<uint8_t>(6 * sizeof(float)));
  EXPECT_THROW(concat_kernel({x0, x1}, /*axis=*/0, bad_shape), std::invalid_argument);
}

TEST(KernelClass, ReshapeClassReordersDimensions) {
  const KernelContext ctx{DefaultOpset(13)};
  Reshape reshape_kernel{ctx};
  Tensor data = Tensor::FromFloat("", {2, 3}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
  Tensor shape = Tensor::FromInt64("", {2}, {3, 2});
  Tensor y = reshape_kernel(data, shape);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3, 2}));
  ASSERT_EQ(y.element_count(), data.element_count());
  const float *py = y.AsFloat();
  for (int i = 0; i < 6; ++i) {
    EXPECT_FLOAT_EQ(py[i], static_cast<float>(i + 1));
  }
}

TEST(KernelClass, ReshapeClassAllowZeroHonoursLiteralZero) {
  const KernelContext ctx{DefaultOpset(14)};
  Reshape reshape_kernel{ctx};
  Tensor data = Tensor::FromFloat("", {0, 2}, {});
  Tensor shape = Tensor::FromInt64("", {2}, {0, 2});
  Tensor y = reshape_kernel(data, shape, /*allowzero=*/1);
  EXPECT_EQ(y.shape, (std::vector<int64_t>{0, 2}));
}

TEST(KernelClass, ReshapeClassPreservesStringValues) {
  const KernelContext ctx{DefaultOpset(21)};
  Reshape reshape_kernel{ctx};
  Tensor data = Tensor::FromStrings("", {2}, {"left", "right"});
  Tensor shape = Tensor::FromInt64("", {2}, {2, 1});
  Tensor output = reshape_kernel(data, shape, /*allowzero=*/0);
  EXPECT_EQ(output.data_type, static_cast<int32_t>(core::runtime::DataType::STRING));
  EXPECT_EQ(output.shape, (std::vector<int64_t>{2, 1}));
  EXPECT_EQ(output.AsStrings(), (std::vector<std::string>{"left", "right"}));
}

TEST(KernelClass, SliceClassSlicesWithAxesAndSteps) {
  const KernelContext ctx{DefaultOpset(13)};
  Slice slice_kernel{ctx};
  Tensor data = Tensor::FromFloat("", {2, 4}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
  Tensor starts = Tensor::FromInt64("", {2}, {1, 0});
  Tensor ends = Tensor::FromInt64("", {2}, {2, 3});
  Tensor axes = Tensor::FromInt64("", {2}, {0, 1});
  Tensor steps = Tensor::FromInt64("", {2}, {1, 2});
  Tensor y = slice_kernel(data, starts, ends, &axes, &steps);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 2}));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 5.f);
  EXPECT_FLOAT_EQ(py[1], 7.f);
}

TEST(KernelClass, SliceClassUsesDefaultAxesAndSteps) {
  const KernelContext ctx{DefaultOpset(13)};
  Slice slice_kernel{ctx};
  Tensor data = Tensor::FromFloat("", {2, 4}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
  Tensor starts = Tensor::FromInt64("", {2}, {0, 1});
  Tensor ends = Tensor::FromInt64("", {2}, {-1, 1000});
  Tensor y = slice_kernel(data, starts, ends);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 3}));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 2.f);
  EXPECT_FLOAT_EQ(py[1], 3.f);
  EXPECT_FLOAT_EQ(py[2], 4.f);
}

TEST(KernelClass, SqueezeClassRemovesSpecifiedAxes) {
  const KernelContext ctx{DefaultOpset(13)};
  Squeeze squeeze_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {2, 1, 3, 1}, {0.f, 1.f, 2.f, 3.f, 4.f, 5.f});
  Tensor y = squeeze_kernel(x, {1, 3});
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 3}));
  const float *py = y.AsFloat();
  for (int i = 0; i < 6; ++i) {
    EXPECT_FLOAT_EQ(py[i], static_cast<float>(i));
  }
}

TEST(KernelClass, SqueezeClassWithEmptyAxesRemovesAllSingletonDims) {
  const KernelContext ctx{DefaultOpset(13)};
  Squeeze squeeze_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {1, 2, 1, 3}, {0.f, 1.f, 2.f, 3.f, 4.f, 5.f});
  Tensor y = squeeze_kernel(x, {});
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 3}));
}

TEST(KernelClass, UnsqueezeClassInsertsSpecifiedAxes) {
  const KernelContext ctx{DefaultOpset(13)};
  Unsqueeze unsqueeze_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {2, 3}, {0.f, 1.f, 2.f, 3.f, 4.f, 5.f});
  Tensor y = unsqueeze_kernel(x, {0, 2});
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 2, 1, 3}));
  const float *py = y.AsFloat();
  for (int i = 0; i < 6; ++i) {
    EXPECT_FLOAT_EQ(py[i], static_cast<float>(i));
  }
}

TEST(KernelClass, UnsqueezePreservesDeviceStorageWithCpuAxes) {
  using core::runtime::DataType;
  using core::symbolic::Device;
  class SyntheticDeviceStorage : public core::runtime::DeviceStorage {
  public:
    Device device() const noexcept override { return Device::kGPU8191; }
    void *data() const noexcept override { return buffer_; }
    size_t size_bytes() const noexcept override { return sizeof(buffer_); }

  private:
    mutable float buffer_[6]{};
  };

  const KernelContext ctx{DefaultOpset(13)};
  Unsqueeze kernel{ctx};
  NodeProto node;
  node.set_op_type("Unsqueeze");
  node.add_input("x");
  node.add_input("axes");
  node.add_output("y");
  kernel.set_node(node);

  const auto storage = std::make_shared<SyntheticDeviceStorage>();
  RuntimeContext rt(ctx, core::runtime::RuntimeContextOptions{.device = storage->device()});
  rt.Set("x", Tensor::FromDeviceStorage("x", DataType::FLOAT, {2, 3}, storage));
  rt.Set("axes", Tensor::FromInt64("axes", {2}, {0, -2}));

  kernel.Run(rt);

  const Tensor &output = rt.Get("y");
  EXPECT_EQ(output.shape, (core::runtime::Shape{1, 2, 1, 3}));
  EXPECT_EQ(output.data_type, DataType::FLOAT);
  EXPECT_EQ(output.device(), storage->device());
  ASSERT_EQ(output.device_storage().get(), storage.get());
  EXPECT_EQ(output.device_data(), storage->data());
  EXPECT_EQ(rt.Get("x").shape, (core::runtime::Shape{2, 3}));
}

TEST(KernelClass, ContentPreservingDeviceOperatorsShareStorage) {
  using core::runtime::DataType;
  using core::symbolic::Device;
  class SyntheticDeviceStorage : public core::runtime::DeviceStorage {
  public:
    Device device() const noexcept override { return Device::kGPU8191; }
    void *data() const noexcept override { return buffer_; }
    size_t size_bytes() const noexcept override { return sizeof(buffer_); }

  private:
    mutable float buffer_[6]{};
  };

  const KernelContext ctx{DefaultOpset(18)};
  const auto storage = std::make_shared<SyntheticDeviceStorage>();
  const Tensor input = Tensor::FromDeviceStorage("x", DataType::FLOAT, {1, 2, 1, 3}, storage);
  const Tensor target = Tensor::FromInt64("", {2}, {3, 2});
  const Tensor expanded = Tensor::FromInt64("", {5}, {1, 1, 2, 1, 3});
  const auto check = [&](const Tensor &output, const core::runtime::Shape &shape, int32_t dtype) {
    EXPECT_EQ(output.shape, shape);
    EXPECT_EQ(output.data_type, dtype);
    EXPECT_EQ(output.device(), storage->device());
    EXPECT_EQ(output.device_storage().get(), storage.get());
    EXPECT_EQ(output.device_data(), storage->data());
  };

  check(Reshape{ctx}(input, target), {3, 2}, DataType::FLOAT);
  check(Squeeze{ctx}(input, {0, 2}), {2, 3}, DataType::FLOAT);
  check(onnx_kernels::kernel::Flatten{ctx}(input, 2), {2, 3}, DataType::FLOAT);
  check(onnx_kernels::kernel::Identity{ctx}(input), {1, 2, 1, 3}, DataType::FLOAT);
  check(onnx_kernels::kernel::BitCast{ctx}(input, DataType::INT32), {1, 2, 1, 3}, DataType::INT32);
  check(Cast{ctx}(input, DataType::FLOAT), {1, 2, 1, 3}, DataType::FLOAT);
  check(CastLike{ctx}(input, Tensor::FromFloat("", {1}, {0.f})), {1, 2, 1, 3}, DataType::FLOAT);
  check(Transpose{ctx}(input, {1, 0, 2, 3}), {2, 1, 1, 3}, DataType::FLOAT);
  check(Expand{ctx}(input, expanded), {1, 1, 2, 1, 3}, DataType::FLOAT);
  const Tensor shape_output = onnx_kernels::kernel::Shape{ctx}(input);
  EXPECT_EQ(shape_output.shape, (core::runtime::Shape{4}));
  EXPECT_EQ(shape_output.AsInt64()[1], 2);
  EXPECT_EQ(onnx_kernels::kernel::Size{ctx}(input).AsInt64()[0], 6);

  EXPECT_THROW(Reshape{ctx}(input, Tensor::FromInt64("", {1}, {5})), std::invalid_argument);
  EXPECT_THROW(
      Reshape{ctx}(input, Tensor::FromInt64("", {2}, {std::numeric_limits<int64_t>::max(), 2})),
      std::invalid_argument);
  EXPECT_THROW(Squeeze{ctx}(input, {1}), std::invalid_argument);
  EXPECT_THROW(onnx_kernels::kernel::Flatten{ctx}(input, 5), std::invalid_argument);
  EXPECT_THROW(onnx_kernels::kernel::BitCast{ctx}(input, DataType::INT64), std::invalid_argument);
  EXPECT_THROW(Transpose{ctx}(input, {1, 1, 2, 3}), std::invalid_argument);
  EXPECT_THROW(Transpose{ctx}(input, {3, 1, 0, 2}), std::invalid_argument);
  EXPECT_THROW(Expand{ctx}(input, Tensor::FromInt64("", {4}, {1, 2, 1, 4})), std::invalid_argument);
  EXPECT_THROW(Expand{ctx}(input, Tensor::FromInt64("", {4}, {2, 2, 1, 3})), std::invalid_argument);
}

TEST(KernelClass, DeviceViewOperatorsRunWithCpuControls) {
  using core::runtime::DataType;
  using core::symbolic::Device;
  class SyntheticDeviceStorage : public core::runtime::DeviceStorage {
  public:
    Device device() const noexcept override { return Device::kGPU8191; }
    void *data() const noexcept override { return buffer_; }
    size_t size_bytes() const noexcept override { return sizeof(buffer_); }

  private:
    mutable float buffer_[6]{};
  };

  const KernelContext ctx{DefaultOpset(18)};
  auto storage = std::make_shared<SyntheticDeviceStorage>();
  RuntimeContext rt(ctx, core::runtime::RuntimeContextOptions{.device = storage->device()});
  rt.Set("x", Tensor::FromDeviceStorage("x", DataType::FLOAT, {1, 2, 3}, storage));
  rt.Set("shape", Tensor::FromInt64("shape", {2}, {3, 2}));
  rt.Set("axes", Tensor::FromInt64("axes", {1}, {0}));
  const auto run = [&](auto &kernel, const char *op, const char *input, const char *control,
                       const char *output) {
    NodeProto node;
    node.set_op_type(op);
    node.add_input(input);
    if (control != nullptr) {
      node.add_input(control);
    }
    node.add_output(output);
    kernel.set_node(node);
    kernel.Run(rt);
    EXPECT_EQ(rt.Get(output).device_storage().get(), storage.get());
  };
  Squeeze squeeze{ctx};
  Reshape reshape{ctx};
  onnx_kernels::kernel::Flatten flatten{ctx};
  onnx_kernels::kernel::Identity identity{ctx};
  run(squeeze, "Squeeze", "x", "axes", "squeezed");
  run(reshape, "Reshape", "squeezed", "shape", "reshaped");
  run(flatten, "Flatten", "reshaped", nullptr, "flattened");
  run(identity, "Identity", "flattened", nullptr, "y");
  EXPECT_EQ(rt.Get("y").shape, (core::runtime::Shape{3, 2}));
  Tensor retained = rt.Get("y").BorrowView();
  rt.Clear();
  storage.reset();
  EXPECT_EQ(retained.shape, (core::runtime::Shape{3, 2}));
  EXPECT_NE(retained.device_data(), nullptr);
}

TEST(KernelClass, DeviceDropoutInferenceSharesStorage) {
  using core::runtime::DataType;
  using core::symbolic::Device;
  class SyntheticDeviceStorage : public core::runtime::DeviceStorage {
  public:
    Device device() const noexcept override { return Device::kGPU8191; }
    void *data() const noexcept override { return buffer_; }
    size_t size_bytes() const noexcept override { return sizeof(buffer_); }

  private:
    mutable float buffer_[6]{};
  };
  const KernelContext ctx{DefaultOpset(18)};
  const auto storage = std::make_shared<SyntheticDeviceStorage>();
  RuntimeContext rt(ctx, core::runtime::RuntimeContextOptions{.device = storage->device()});
  rt.Set("x", Tensor::FromDeviceStorage("x", DataType::FLOAT, {2, 3}, storage));
  NodeProto node;
  node.set_op_type("Dropout");
  node.add_input("x");
  node.add_output("y");
  onnx_kernels::kernel::Dropout dropout{ctx};
  dropout.set_node(node);
  dropout.Run(rt);
  EXPECT_EQ(rt.Get("y").device_storage().get(), storage.get());
  auto outputs = dropout(rt.Get("x"), 0.5f, false);
  EXPECT_EQ(outputs.first.device_storage().get(), storage.get());
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(outputs.second.AsBool()[i], 1);
  }
  EXPECT_THROW(dropout(rt.Get("x"), 1.0f, false), std::invalid_argument);
  EXPECT_THROW(dropout(rt.Get("x"), 0.5f, true), std::invalid_argument);
}

namespace {

class SyntheticDeviceArena : public core::runtime::DeviceArena {
public:
  explicit SyntheticDeviceArena(core::symbolic::Device device) : DeviceArena(device) {}

  size_t fill_calls = 0;

protected:
  class Block : public core::runtime::DeviceBlock {
  public:
    explicit Block(size_t bytes) : values(bytes) {}
    void *data() const noexcept override { return const_cast<uint8_t *>(values.data()); }
    size_t size_bytes() const noexcept override { return values.size(); }
    std::vector<uint8_t> values;
  };

  std::unique_ptr<core::runtime::DeviceBlock> AllocateBlock(size_t bytes) override {
    return std::make_unique<Block>(bytes);
  }

  void FillBlock(core::runtime::DeviceBlock &destination, uint8_t value, size_t bytes) override {
    auto *block = static_cast<Block *>(&destination);
    std::fill_n(block->values.begin(), bytes, value);
    ++fill_calls;
  }
};

} // namespace

TEST(KernelClass, IdentityAliasesGraphValuesAndPreventsArenaReuse) {
  using namespace core::runtime;
  using core::symbolic::Device;
  for (const auto device : {Device::kCPU, Device::kGPU8191}) {
    for (const bool device_storage : {false, true}) {
      if (device == Device::kCPU && device_storage)
        continue;
      SCOPED_TRACE(device_storage);
      auto arena = device_storage ? std::make_shared<SyntheticDeviceArena>(device) : nullptr;
      const auto address = [](const Tensor &tensor) -> const void * {
        return tensor.is_device_resident() ? tensor.device_data() : tensor.bytes();
      };
      const auto read = [&](const Tensor &tensor) {
        float result;
        std::memcpy(&result, address(tensor), sizeof(result));
        return result;
      };
      Tensor result;
      Tensor initializer_result;
      const void *mid_address = nullptr;
      {
        ModelProto model;
        model.set_ir_version(10);
        model.add_opset_import()->set_version(18);
        auto *custom_opset = model.add_opset_import();
        custom_opset->set_domain("test.alias");
        custom_opset->set_version(1);
        auto &graph = *model.mutable_graph();
        const auto typed = [](ValueInfoProto &value, const char *name) {
          value.set_name(name);
          auto *type = value.mutable_type()->mutable_tensor_type();
          type->set_elem_type(TensorProto::FLOAT);
          type->mutable_shape()->add_dim()->set_dim_value(1);
        };
        typed(*graph.add_input(), "x");
        auto *weight = graph.add_initializer();
        weight->set_name("weight");
        weight->set_data_type(TensorProto::FLOAT);
        weight->add_dims(1);
        const float initial_weight = 2.0f;
        weight->set_raw_data(&initial_weight, sizeof(initial_weight));
        const auto add_node = [&](const char *op, const char *input, const char *output,
                                  const char *domain = "") {
          auto *node = graph.add_node();
          node->set_domain(domain);
          node->set_op_type(op);
          node->add_input(input);
          node->add_output(output);
        };
        add_node("Identity", "x", "x_view");
        add_node("Identity", "weight", "weight_view");
        add_node("Write", "x", "mid", "test.alias");
        add_node("Identity", "mid", "mid_view");
        add_node("Write", "mid", "updated", "test.alias");
        add_node("Write", "mid_view", "later", "test.alias");
        for (const char *name : {"x_view", "weight_view", "mid_view", "updated", "later"})
          typed(*graph.add_output(), name);

        RuntimeContext rt(KernelContext(DefaultOpset(18)),
                          RuntimeContextOptions{.release_intermediates = true,
                                                .device = device,
                                                .device_arena = arena,
                                                .allow_host_tensors = true});
        Tensor input = device_storage ? rt.MakeOutputTensor(0, DataType::FLOAT, {1}, sizeof(float))
                                      : Tensor::FromFloat("x", {1}, {1.0f});
        if (device_storage)
          *static_cast<float *>(input.device_data()) = 1.0f;
        rt.Set("x", std::move(input), RuntimeEventKind::kInput);
        const void *x_address = address(rt.Get("x"));
        rt.RegisterCustomKernel(
            "test.alias", "Write", [&](const NodeProto &node, RuntimeContext &r) {
              const bool first = node.output(0) == "mid";
              if (node.output(0) == "updated") {
                const auto &mid = r.Get("mid");
                EXPECT_EQ(address(mid), mid_address);
                if (device_storage) {
                  EXPECT_GT(mid.device_storage().use_count(), 1);
                } else {
                  EXPECT_FALSE(mid.has_allocation());
                }
              }
              // A same-size allocation from the same arena would recycle the released mid buffer
              // unless the live view still pins it.
              auto tensor = r.MakeTemporaryTensor(DataType::FLOAT, {1}, sizeof(float));
              if (first) {
                mid_address = address(tensor);
              } else {
                if (node.output(0) == "later") {
                  EXPECT_FALSE(r.Has("mid"));
                }
                EXPECT_EQ(address(r.Get("mid_view")), mid_address);
                EXPECT_NE(address(tensor), mid_address);
              }
              const float value = first ? 3.0f : 4.0f;
              auto *dest = device_storage ? tensor.device_data() : tensor.mutable_bytes();
              std::memcpy(dest, &value, sizeof(value));
              r.Put(node.output(0), std::move(tensor));
            });
        RuntimeSession session(model);
        session.Run(rt);
        EXPECT_EQ(address(rt.Get("x_view")), x_address);
        EXPECT_EQ(address(rt.Get("weight_view")), address(rt.Get("weight")));
        EXPECT_EQ(address(rt.Get("mid_view")), mid_address);
        EXPECT_FLOAT_EQ(read(rt.Get("x_view")), 1.0f);
        EXPECT_FLOAT_EQ(read(rt.Get("weight_view")), 2.0f);
        EXPECT_FLOAT_EQ(read(rt.Get("later")), 4.0f);
        result = std::move(rt.Get("mid_view"));
        initializer_result = std::move(rt.Get("weight_view"));
      }
      EXPECT_EQ(address(result), mid_address);
      EXPECT_FLOAT_EQ(read(result), 3.0f);
      EXPECT_FLOAT_EQ(read(initializer_result), 2.0f);
    }
  }
}

TEST(KernelClass, DeviceDropoutRunFillsRequestedMaskWithArena) {
  using core::runtime::DataType;
  using core::symbolic::Device;
  const KernelContext ctx{DefaultOpset(18)};
  const auto arena = std::make_shared<SyntheticDeviceArena>(Device::kGPU8191);
  RuntimeContext rt(
      ctx, core::runtime::RuntimeContextOptions{.device = arena->device(), .device_arena = arena});
  rt.Set("x", Tensor::FromDeviceStorage("x", DataType::FLOAT, {2, 3},
                                        arena->Allocate(6 * sizeof(float))));
  NodeProto node;
  node.set_op_type("Dropout");
  node.add_input("x");
  node.add_output("y");
  node.add_output("mask");
  onnx_kernels::kernel::Dropout dropout{ctx};
  dropout.set_node(node);
  dropout.Run(rt);

  EXPECT_EQ(rt.Get("y").device_storage().get(), rt.Get("x").device_storage().get());
  ASSERT_TRUE(rt.Get("mask").is_device_resident());
  EXPECT_EQ(arena->fill_calls, 1u);
  const auto *mask = static_cast<const uint8_t *>(rt.Get("mask").device_data());
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(mask[i], 1);
  }
}

TEST(KernelClass, DeviceSequenceAndOptionalOperatorsShareStorage) {
  using core::runtime::DataType;
  using core::symbolic::Device;
  class SyntheticDeviceStorage : public core::runtime::DeviceStorage {
  public:
    Device device() const noexcept override { return Device::kGPU8191; }
    void *data() const noexcept override { return buffer_; }
    size_t size_bytes() const noexcept override { return sizeof(buffer_); }

  private:
    mutable float buffer_[6]{};
  };
  const KernelContext ctx{DefaultOpset(18)};
  const auto storage = std::make_shared<SyntheticDeviceStorage>();
  const Tensor input = Tensor::FromDeviceStorage("x", DataType::FLOAT, {2, 3}, storage);
  core::runtime::Tensors inputs;
  inputs.push_back(input.BorrowView());
  const auto sequence = onnx_kernels::kernel::SequenceConstruct{ctx}.AsSequence(inputs);
  EXPECT_EQ(sequence.values[0].device_storage().get(), storage.get());
  const Tensor position = Tensor::FromInt64("", {}, {0});
  EXPECT_EQ(onnx_kernels::kernel::SequenceAt{ctx}(sequence, position).device_storage().get(),
            storage.get());
  const auto inserted = onnx_kernels::kernel::SequenceInsert{ctx}(sequence, input, nullptr);
  ASSERT_EQ(inserted.size(), 2u);
  EXPECT_EQ(inserted.values[0].device_storage().get(), storage.get());
  EXPECT_EQ(inserted.values[1].device_storage().get(), storage.get());
  const auto erased = onnx_kernels::kernel::SequenceErase{ctx}(inserted, &position);
  ASSERT_EQ(erased.size(), 1u);
  EXPECT_EQ(erased.values[0].device_storage().get(), storage.get());
  std::vector<core::runtime::Tensors> rows(1);
  rows[0].push_back(input.BorrowView());
  const auto mapped = onnx_kernels::kernel::SequenceMap{ctx}(sequence, rows);
  EXPECT_EQ(mapped[0].values[0].device_storage().get(), storage.get());
  EXPECT_EQ(onnx_kernels::kernel::Optional{ctx}(input).device_storage().get(), storage.get());
  EXPECT_EQ(onnx_kernels::kernel::OptionalGetElement{ctx}(input).device_storage().get(),
            storage.get());
  EXPECT_EQ(
      onnx_kernels::kernel::OptionalGetElement{ctx}(sequence).values[0].device_storage().get(),
      storage.get());
  EXPECT_THROW(onnx_kernels::kernel::SequenceAt{ctx}(sequence, Tensor::FromInt64("", {}, {1})),
               std::invalid_argument);

  RuntimeContext rt(ctx, core::runtime::RuntimeContextOptions{.device = storage->device()});
  rt.Set("x", input.BorrowView());
  NodeProto node;
  node.set_op_type("SequenceConstruct");
  node.add_input("x");
  node.add_output("seq");
  onnx_kernels::kernel::SequenceConstruct construct{ctx};
  construct.set_node(node);
  construct.Run(rt);
  EXPECT_EQ(rt.GetSequence("seq").values[0].device_storage().get(), storage.get());
  NodeProto identity_node;
  identity_node.set_op_type("Identity");
  identity_node.add_input("seq");
  identity_node.add_output("seq_out");
  onnx_kernels::kernel::Identity identity{ctx};
  identity.set_node(identity_node);
  identity.Run(rt);
  EXPECT_EQ(rt.GetSequence("seq_out").values[0].device_storage().get(), storage.get());

  core::runtime::RuntimeValue record;
  record.fields.emplace("device", core::runtime::RuntimeValue(input.BorrowView()));
  record.fields.emplace("host", core::runtime::RuntimeValue(Tensor::FromFloat("", {1}, {42.f})));
  rt.PutValue("record", std::move(record));
  NodeProto record_node;
  record_node.set_op_type("Identity");
  record_node.add_input("record");
  record_node.add_output("record_out");
  identity.set_node(record_node);
  identity.Run(rt);
  const auto &result = rt.values().at("record_out");
  EXPECT_EQ(result.fields.at("device").tensor.device_storage().get(), storage.get());
  EXPECT_FLOAT_EQ(result.fields.at("host").tensor.AsFloat()[0], 42.f);
}

TEST(KernelClass, UnsqueezeRejectsDuplicateAxes) {
  const KernelContext ctx{DefaultOpset(13)};
  Unsqueeze unsqueeze_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {2, 3}, {0.f, 1.f, 2.f, 3.f, 4.f, 5.f});
  EXPECT_THROW((void)unsqueeze_kernel(x, {1, 1}), std::invalid_argument);
}

TEST(KernelClass, CastClassFloatToDouble) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {3}, {-1.5f, 0.0f, 2.25f});
  Tensor y = cast_kernel(x, static_cast<int32_t>(core::runtime::DataType::DOUBLE));
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::DOUBLE));
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3}));
  const double *py = y.AsDouble();
  EXPECT_DOUBLE_EQ(py[0], -1.5);
  EXPECT_DOUBLE_EQ(py[1], 0.0);
  EXPECT_DOUBLE_EQ(py[2], 2.25);
}

TEST(KernelClass, BitCastRejectsSubByteBitWidthMismatch) {
  using core::runtime::DataType;
  const KernelContext ctx{DefaultOpset(26)};
  const onnx_kernels::kernel::BitCast kernel{ctx};
  for (const auto &[from, to] :
       std::vector<std::pair<DataType, DataType>>{{DataType::INT4, DataType::INT8},
                                                  {DataType::UINT4, DataType::UINT8},
                                                  {DataType::FLOAT4E2M1, DataType::FLOAT8E4M3FN},
                                                  {DataType::INT2, DataType::INT4},
                                                  {DataType::FLOAT6E2M3, DataType::UINT8},
                                                  {DataType::FLOAT6E3M2, DataType::UINT8},
                                                  {DataType::UINT8, DataType::UINT4}}) {
    SCOPED_TRACE("from=" + std::to_string(from) + ", to=" + std::to_string(to));
    for (const int64_t count : {0, 1, 2}) {
      SCOPED_TRACE(count);
      const Tensor input("", from, {count},
                         std::vector<uint8_t>(onnx_kernels::PackedByteSize(from, count)));
      Tensor output("", to, {count}, std::vector<uint8_t>(onnx_kernels::PackedByteSize(to, count)));
      EXPECT_THROW((void)kernel(input, to), std::invalid_argument);
      EXPECT_THROW(kernel(input, to, output), std::invalid_argument);
    }
  }
}

TEST(KernelClass, CastComplexOutputsAndInputs) {
  using core::runtime::DataType;
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  const Tensor input = Tensor::FromFloat("", {3}, {-1.5f, 0.0f, 2.25f});
  const Tensor complex64 = cast_kernel(input, DataType::COMPLEX64);
  ASSERT_EQ(complex64.shape, input.shape);
  ASSERT_EQ(complex64.size_bytes(), 6 * sizeof(float));
  const float expected64[] = {-1.5f, 0.0f, 0.0f, 0.0f, 2.25f, 0.0f};
  EXPECT_EQ(std::memcmp(complex64.bytes(), expected64, sizeof(expected64)), 0);

  const Tensor complex128 = cast_kernel(complex64, DataType::COMPLEX128);
  const double expected128[] = {-1.5, 0.0, 0.0, 0.0, 2.25, 0.0};
  ASSERT_EQ(complex128.size_bytes(), sizeof(expected128));
  EXPECT_EQ(std::memcmp(complex128.bytes(), expected128, sizeof(expected128)), 0);
  const Tensor from_double =
      cast_kernel(Tensor::FromDouble("", {1}, {1.234567890123}), DataType::COMPLEX128);
  const double expected_from_double[] = {1.234567890123, 0.0};
  EXPECT_EQ(std::memcmp(from_double.bytes(), expected_from_double, sizeof(expected_from_double)),
            0);

  const double with_imaginary[] = {1.5, -2.0, -3.0, 4.5};
  std::vector<uint8_t> bytes(sizeof(with_imaginary));
  std::memcpy(bytes.data(), with_imaginary, sizeof(with_imaginary));
  const Tensor source("", DataType::COMPLEX128, {2}, std::move(bytes));
  Tensor preallocated("", DataType::COMPLEX64, {2}, std::vector<uint8_t>(4 * sizeof(float)));
  cast_kernel(source, DataType::COMPLEX64, preallocated);
  const float expected_with_imaginary[] = {1.5f, -2.0f, -3.0f, 4.5f};
  EXPECT_EQ(
      std::memcmp(preallocated.bytes(), expected_with_imaginary, sizeof(expected_with_imaginary)),
      0);
  const Tensor real = cast_kernel(source, DataType::DOUBLE);
  EXPECT_DOUBLE_EQ(real.AsDouble()[0], 1.5);
  EXPECT_DOUBLE_EQ(real.AsDouble()[1], -3.0);
  const Tensor identity = cast_kernel(source, DataType::COMPLEX128);
  EXPECT_EQ(std::memcmp(identity.bytes(), source.bytes(), source.size_bytes()), 0);
  EXPECT_THROW((void)cast_kernel(source, DataType::STRING), std::invalid_argument);
  EXPECT_THROW((void)cast_kernel(source, DataType::FLOAT8E5M2), std::invalid_argument);
}

TEST(KernelClass, CastSessionProducesComplexOutput) {
  using core::runtime::DataType;
  const KernelContext ctx{DefaultOpset(13)};
  onnx_kernels::RegisterKernelFunctions();
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  NodeProto *node = graph.add_node();
  node->set_op_type("Cast");
  node->add_input("x");
  node->add_output("y");
  auto *attribute = node->add_attribute();
  attribute->set_name("to");
  attribute->set_type(AttributeProto::AttributeType::INT);
  attribute->set_i(DataType::COMPLEX64);
  RuntimeContext rt(ctx);
  rt.Set("x", Tensor::FromFloat("x", {2}, {1.25f, -2.5f}));
  core::runtime::RuntimeSession session(rt.GetExecutionPlan(graph));
  session.Run(rt);
  const Tensor &output = rt.Get("y");
  ASSERT_EQ(output.data_type, DataType::COMPLEX64);
  const float expected[] = {1.25f, 0.0f, -2.5f, 0.0f};
  ASSERT_EQ(output.size_bytes(), sizeof(expected));
  EXPECT_EQ(std::memcmp(output.bytes(), expected, sizeof(expected)), 0);
}

TEST(KernelClass, CastUsesTypedTuningAndParallelNumericConversion) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  onnx_kernels::RegisterKernelFunctions();
  const auto float_key =
      cast_kernel.TuningKey(static_cast<int32_t>(core::runtime::DataType::FLOAT));
  const auto string_key =
      cast_kernel.TuningKey(static_cast<int32_t>(core::runtime::DataType::STRING));
  const auto packed_key =
      cast_kernel.TuningKey(static_cast<int32_t>(core::runtime::DataType::INT4));
  EXPECT_NE(float_key, string_key);
  EXPECT_NE(float_key, packed_key);
  EXPECT_NE(core::runtime::GetKernelTuningRegistry().FindSchema(float_key), nullptr);
  EXPECT_NE(core::runtime::GetKernelTuningRegistry().FindSchema(string_key), nullptr);
  EXPECT_NE(core::runtime::GetKernelTuningRegistry().FindSchema(packed_key), nullptr);
  EXPECT_EQ(cast_kernel.TuningKey(static_cast<int32_t>(core::runtime::DataType::UINT64)).device,
            core::symbolic::Device::kUndefined);

  cast_kernel.Configure({float_key, {{"parallel.minimum_elements", int64_t{1}}}});
  const int64_t n = 2 * core::runtime::kParallelForGrainSize + 1;
  std::vector<float> values(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i)
    values[static_cast<size_t>(i)] = static_cast<float>(i);
  const Tensor input = Tensor::FromFloat("", {n}, values);
  core::runtime::ParallelRegionCollector collector(4);
  core::runtime::ParallelRegionCollectorScope scope(&collector);
  const Tensor output = cast_kernel(input, static_cast<int32_t>(core::runtime::DataType::INT64));
  ASSERT_EQ(collector.events().size(), 1u);
  EXPECT_EQ(collector.events()[0].label, "Cast");
  EXPECT_EQ(collector.events()[0].total_iterations, n);
  if (core::runtime::ParallelForThreadCount() > 1) {
    EXPECT_GT(collector.events()[0].admitted_threads, 1);
  }
  for (int64_t i = 0; i < n; ++i)
    ASSERT_EQ(output.AsInt64()[i], i);

  Cast default_cast{ctx};
  const Tensor small_input = Tensor::FromFloat("", {3}, {1, 2, 3});
  const Tensor small_output =
      default_cast(small_input, static_cast<int32_t>(core::runtime::DataType::INT64));
  ASSERT_EQ(collector.events().size(), 2u);
  EXPECT_EQ(collector.events()[1].admitted_threads, 1);
  EXPECT_EQ(small_output.AsInt64()[2], 3);

  const Tensor copy = cast_kernel(input, static_cast<int32_t>(core::runtime::DataType::FLOAT));
  EXPECT_EQ(collector.events().size(), 2u);
  EXPECT_EQ(std::memcmp(copy.bytes(), input.bytes(), input.size_bytes()), 0);
}

TEST(KernelClass, CastRunAndSessionUseConfiguredThreshold) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  const auto key = cast_kernel.TuningKey(static_cast<int32_t>(core::runtime::DataType::FLOAT));
  cast_kernel.Configure({key, {{"parallel.minimum_elements", int64_t{1}}}});
  NodeProto node;
  node.set_op_type("Cast");
  node.add_input("x");
  node.add_output("y");
  auto *attribute = node.add_attribute();
  attribute->set_name("to");
  attribute->set_type(AttributeProto::AttributeType::INT);
  attribute->set_i(static_cast<int64_t>(core::runtime::DataType::DOUBLE));
  cast_kernel.set_node(node);
  RuntimeContext rt(ctx);
  rt.Set("x", Tensor::FromFloat("x", {5}, {1, 2, 3, 4, 5}));
  core::runtime::ParallelRegionCollector collector(4);
  core::runtime::ParallelRegionCollectorScope scope(&collector);
  cast_kernel.Run(rt);
  ASSERT_EQ(collector.events().size(), 1u);
  if (core::runtime::ParallelForThreadCount() > 1) {
    EXPECT_GT(collector.events()[0].admitted_threads, 1);
  }
  EXPECT_DOUBLE_EQ(rt.Get("y").AsDouble()[4], 5);

  onnx_kernels::RegisterKernelFunctions();
  core::runtime::KernelTuningParameters profile{key,
                                                {{"parallel.minimum_elements", int64_t{1000}}}};
  core::runtime::GetKernelTuningRegistry().PublishProfiles(
      std::span<const core::runtime::KernelTuningParameters>(&profile, 1));
  GraphProto graph;
  graph.add_input()->set_name("x");
  graph.add_output()->set_name("y");
  *graph.add_node() = node;
  RuntimeContext session_rt(ctx);
  session_rt.Set("x", Tensor::FromFloat("x", {5}, {1, 2, 3, 4, 5}));
  core::runtime::RuntimeSession session(session_rt.GetExecutionPlan(graph));
  session.Run(session_rt);
  core::runtime::GetKernelTuningRegistry().PublishProfiles(
      {}, std::span<const core::runtime::KernelTuningKey>(&key, 1));
  ASSERT_EQ(collector.events().size(), 2u);
  EXPECT_EQ(session.tuning_resolution_statistics().resolved_profiles, 1u);
  EXPECT_EQ(collector.events()[1].admitted_threads, 1);
  EXPECT_EQ(collector.events()[1].grain_size, 5);
  EXPECT_DOUBLE_EQ(session_rt.Get("y").AsDouble()[4], 5);
}

TEST(KernelClass, CastParallelHalfFloat8StringsAndPackedOddCounts) {
  const KernelContext ctx{DefaultOpset(28)};
  Cast cast_kernel{ctx};
  cast_kernel.Configure(
      {cast_kernel.TuningKey(static_cast<int32_t>(core::runtime::DataType::FLOAT)),
       {{"parallel.minimum_elements", int64_t{1}}}});
  std::vector<float> values(257);
  for (size_t i = 0; i < values.size(); ++i)
    values[i] = static_cast<float>(i % 3);
  const Tensor input = Tensor::FromFloat("", {257}, values);
  core::runtime::ParallelRegionCollector collector(16);
  core::runtime::ParallelRegionCollectorScope scope(&collector);
  for (const auto half_type :
       {core::runtime::DataType::FLOAT16, core::runtime::DataType::BFLOAT16}) {
    const Tensor half = cast_kernel(input, static_cast<int32_t>(half_type));
    const Tensor roundtrip =
        cast_kernel(half, static_cast<int32_t>(core::runtime::DataType::FLOAT));
    for (size_t i = 0; i < values.size(); ++i)
      ASSERT_FLOAT_EQ(roundtrip.AsFloat()[i], values[i]);
  }
  const Tensor float8 =
      cast_kernel(input, static_cast<int32_t>(core::runtime::DataType::FLOAT8E5M2));
  const Tensor float8_copy =
      cast_kernel(float8, static_cast<int32_t>(core::runtime::DataType::FLOAT8E5M2));
  EXPECT_EQ(float8_copy.data, float8.data);
  const Tensor float8_roundtrip =
      cast_kernel(float8, static_cast<int32_t>(core::runtime::DataType::FLOAT));
  for (size_t i = 0; i < values.size(); ++i)
    ASSERT_FLOAT_EQ(float8_roundtrip.AsFloat()[i], values[i]);
  const Tensor strings = cast_kernel(input, static_cast<int32_t>(core::runtime::DataType::STRING));
  const Tensor parsed = cast_kernel(strings, static_cast<int32_t>(core::runtime::DataType::FLOAT));
  for (size_t i = 0; i < values.size(); ++i)
    ASSERT_FLOAT_EQ(parsed.AsFloat()[i], values[i]);
  Tensor invalid_strings = strings;
  invalid_strings.string_data.back() = "not a number";
  EXPECT_THROW(
      (void)cast_kernel(invalid_strings, static_cast<int32_t>(core::runtime::DataType::FLOAT)),
      std::invalid_argument);

  for (const auto packed_type :
       {core::runtime::DataType::UINT4, core::runtime::DataType::UINT2,
        core::runtime::DataType::FLOAT4E2M1, core::runtime::DataType::FLOAT6E2M3}) {
    const size_t before_packing = collector.events().size();
    const Tensor packed = cast_kernel(input, static_cast<int32_t>(packed_type));
    EXPECT_EQ(collector.events().size(), before_packing);
    ASSERT_EQ(packed.size_bytes(),
              onnx_kernels::PackedByteSize(static_cast<int32_t>(packed_type), 257));
    const Tensor packed_copy = cast_kernel(packed, static_cast<int32_t>(packed_type));
    EXPECT_EQ(packed_copy.data, packed.data);
    EXPECT_EQ(collector.events().size(), before_packing);
    const Tensor unpacked =
        cast_kernel(packed, static_cast<int32_t>(core::runtime::DataType::FLOAT));
    ASSERT_EQ(collector.events().size(), before_packing + 1);
    for (size_t i = 0; i < values.size(); ++i)
      ASSERT_FLOAT_EQ(unpacked.AsFloat()[i], values[i]);
  }
  Tensor preallocated("", core::runtime::DataType::UINT4, {257}, std::vector<uint8_t>(129, 0xff));
  cast_kernel(input, static_cast<int32_t>(core::runtime::DataType::UINT4), preallocated);
  EXPECT_EQ(preallocated.bytes()[128], 1u);
  const Tensor signed_input = Tensor::FromFloat("", {5}, {-2, -1, 0, 1, -2});
  for (const auto signed_type : {core::runtime::DataType::INT2, core::runtime::DataType::INT4}) {
    const Tensor packed = cast_kernel(signed_input, static_cast<int32_t>(signed_type));
    const Tensor unpacked =
        cast_kernel(packed, static_cast<int32_t>(core::runtime::DataType::FLOAT));
    for (int64_t i = 0; i < 5; ++i)
      EXPECT_FLOAT_EQ(unpacked.AsFloat()[i], signed_input.AsFloat()[i]);
  }

  const Tensor small = cast_kernel(Tensor::FromFloat("", {1}, {2}),
                                   static_cast<int32_t>(core::runtime::DataType::DOUBLE));
  EXPECT_DOUBLE_EQ(small.AsDouble()[0], 2);
}

TEST(KernelClass, CastClassFloatToInt32TruncatesTowardZero) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {4}, {-1.5f, 0.0f, 2.75f, 4.0f});
  Tensor y = cast_kernel(x, static_cast<int32_t>(core::runtime::DataType::INT32));
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::INT32));
  const int32_t *py = y.AsInt32();
  EXPECT_EQ(py[0], -1);
  EXPECT_EQ(py[1], 0);
  EXPECT_EQ(py[2], 2);
  EXPECT_EQ(py[3], 4);
}

TEST(KernelClass, CastClassFloat6RoundTripsPackedValues) {
  const KernelContext ctx{DefaultOpset(28)};
  Cast cast_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {5}, {-1.0f, -0.5f, 0.0f, 1.0f, 2.0f});

  for (const auto &[dtype, expected_bytes] :
       std::vector<std::pair<core::runtime::DataType, std::vector<uint8_t>>>{
           {core::runtime::DataType::FLOAT6E2M3, {40, 9, 32, 16}},
           {core::runtime::DataType::FLOAT6E3M2, {44, 10, 48, 16}}}) {
    Tensor packed = cast_kernel(x, static_cast<int32_t>(dtype));
    EXPECT_EQ(packed.data, expected_bytes);
    Tensor unpacked = cast_kernel(packed, static_cast<int32_t>(core::runtime::DataType::FLOAT));
    for (int64_t i = 0; i < x.element_count(); ++i)
      EXPECT_FLOAT_EQ(unpacked.AsFloat()[i], x.AsFloat()[i]);
  }
}

// FLOAT16 subnormals must decode to their true tiny magnitudes (value =
// mantissa * 2^-24), not to spurious larger values. A miscomputed
// subnormal exponent previously made FLOAT16 -> FLOAT8* casts of values in
// the subnormal-half range produce wildly wrong results (e.g. 2^-23 turning
// into 2^-9), which broke the ``test_cast_FLOAT16_to_FLOAT8*`` backend
// runtime checks.
TEST(KernelClass, Float16BitsToFloatDecodesSubnormals) {
  using onnx_kernels::Float16BitsToFloat;
  // Smallest positive subnormal half: 2^-24.
  EXPECT_FLOAT_EQ(Float16BitsToFloat(0x0001u), std::ldexp(1.0f, -24));
  // 2^-23 (the value the FLOAT16 -> FLOAT8E5M2 backend test feeds in).
  EXPECT_FLOAT_EQ(Float16BitsToFloat(0x0002u), std::ldexp(1.0f, -23));
  // 2^-16 (smallest FLOAT8E5M2 subnormal once cast).
  EXPECT_FLOAT_EQ(Float16BitsToFloat(0x0100u), std::ldexp(1.0f, -16));
  // Largest subnormal half: 1023 * 2^-24.
  EXPECT_FLOAT_EQ(Float16BitsToFloat(0x03ffu), 1023.0f * std::ldexp(1.0f, -24));
  // Sign bit is preserved.
  EXPECT_FLOAT_EQ(Float16BitsToFloat(0x8002u), -std::ldexp(1.0f, -23));
}

TEST(KernelClass, MakeFloat16TensorAcceptsShape) {
  const onnx_kernels::Shape shape{2, 1};
  Tensor t = onnx_kernels::MakeFloat16Tensor("", shape, {1.0f, -2.0f});
  EXPECT_EQ(t.shape, shape);
  EXPECT_EQ(t.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT16));
}

TEST(KernelClass, MakeFloat8TensorRejectsShapeMismatch) {
  EXPECT_THROW((void)onnx_kernels::MakeFloat8Tensor(core::runtime::DataType::FLOAT8E5M2, {3},
                                                    {0.0f, 1.0f},
                                                    &onnx_kernels::FloatToFloat8E5M2Bits),
               std::invalid_argument);
}

TEST(KernelClass, AllocatorBackedTensorBuilders) {
  onnx_kernels::SimpleRawBufferAllocator alloc(16);

  Tensor f16 = onnx_kernels::MakeFloat16Tensor("f16", {2}, {1.0f, -2.0f}, &alloc);
  ASSERT_TRUE(f16.has_allocation());
  EXPECT_EQ(f16.allocation_owner(), &alloc);
  EXPECT_TRUE(f16.data.empty());
  EXPECT_EQ(reinterpret_cast<const std::uint16_t *>(f16.bytes())[0],
            onnx_kernels::FloatToFloat16Bits(1.0f));
  EXPECT_EQ(reinterpret_cast<const std::uint16_t *>(f16.bytes())[1],
            onnx_kernels::FloatToFloat16Bits(-2.0f));

  Tensor f16_scalar = onnx_kernels::MakeFloat16Scalar("f16s", 1.5f, &alloc);
  ASSERT_TRUE(f16_scalar.has_allocation());
  EXPECT_EQ(reinterpret_cast<const std::uint16_t *>(f16_scalar.bytes())[0],
            onnx_kernels::FloatToFloat16Bits(1.5f));

  Tensor bf16 = onnx_kernels::MakeBfloat16Tensor("bf16", {2}, {1.0f, -2.0f}, &alloc);
  ASSERT_TRUE(bf16.has_allocation());
  EXPECT_EQ(reinterpret_cast<const std::uint16_t *>(bf16.bytes())[0],
            onnx_kernels::FloatToBfloat16Bits(1.0f));
  EXPECT_EQ(reinterpret_cast<const std::uint16_t *>(bf16.bytes())[1],
            onnx_kernels::FloatToBfloat16Bits(-2.0f));

  Tensor bf16_scalar = onnx_kernels::MakeBfloat16Scalar("bf16s", 1.5f, &alloc);
  ASSERT_TRUE(bf16_scalar.has_allocation());
  EXPECT_EQ(reinterpret_cast<const std::uint16_t *>(bf16_scalar.bytes())[0],
            onnx_kernels::FloatToBfloat16Bits(1.5f));

  Tensor src = Tensor::FromFloat("src", {2}, {1.0f, -2.0f});
  Tensor cast_f16 = onnx_kernels::FloatToFloat16Tensor("cast", src, &alloc);
  ASSERT_TRUE(cast_f16.has_allocation());
  EXPECT_EQ(reinterpret_cast<const std::uint16_t *>(cast_f16.bytes())[0],
            onnx_kernels::FloatToFloat16Bits(1.0f));
  EXPECT_EQ(reinterpret_cast<const std::uint16_t *>(cast_f16.bytes())[1],
            onnx_kernels::FloatToFloat16Bits(-2.0f));

  Tensor rounded = onnx_kernels::RoundToFloat16(Tensor::FromFloat("round", {1}, {1.1f}), &alloc);
  ASSERT_TRUE(rounded.has_allocation());
  EXPECT_FLOAT_EQ(reinterpret_cast<const float *>(rounded.bytes())[0],
                  onnx_kernels::Float16BitsToFloat(onnx_kernels::FloatToFloat16Bits(1.1f)));

  Tensor u16_zp = onnx_kernels::Uint16ZeroPoint(7u, &alloc);
  ASSERT_TRUE(u16_zp.has_allocation());
  EXPECT_EQ(u16_zp.AsUint16()[0], 7u);

  Tensor i16_zp = onnx_kernels::Int16ZeroPoint(-3, &alloc);
  ASSERT_TRUE(i16_zp.has_allocation());
  EXPECT_EQ(i16_zp.AsInt16()[0], -3);

  const auto encode_float8_e5m2 = &onnx_kernels::FloatToFloat8E5M2Bits;
  Tensor f8 = onnx_kernels::MakeFloat8Tensor(core::runtime::DataType::FLOAT8E5M2, {2}, {0.0f, 1.0f},
                                             encode_float8_e5m2, &alloc);
  ASSERT_TRUE(f8.has_allocation());
  EXPECT_EQ(f8.bytes()[0], onnx_kernels::FloatToFloat8E5M2Bits(0.0f));
  EXPECT_EQ(f8.bytes()[1], onnx_kernels::FloatToFloat8E5M2Bits(1.0f));

  Tensor subbyte = onnx_kernels::MakeSubByteTensor(core::runtime::DataType::UINT4, {3}, {1, 2, 3},
                                                   /*bits=*/4, &alloc);
  ASSERT_TRUE(subbyte.has_allocation());
  const std::vector<std::uint8_t> expected_packed_bytes = {0x21u, 0x03u};
  EXPECT_EQ(subbyte.size_bytes(), expected_packed_bytes.size());
  EXPECT_EQ(std::vector<std::uint8_t>(subbyte.bytes(), subbyte.bytes() + subbyte.size_bytes()),
            expected_packed_bytes);

  Tensor float4 = onnx_kernels::MakeFloat4E2M1Tensor({2}, {0.0f, 1.0f}, &alloc);
  ASSERT_TRUE(float4.has_allocation());
  EXPECT_EQ(float4.bytes()[0],
            static_cast<std::uint8_t>(onnx_kernels::FloatToFloat4E2M1Nibble(0.0f) |
                                      (onnx_kernels::FloatToFloat4E2M1Nibble(1.0f) << 4)));
}

// Regression test for the FLOAT16 -> FLOAT8E5M2 underflow path: a subnormal
// half below the smallest FLOAT8E5M2 subnormal (2^-16) rounds to zero, while
// exactly 2^-16 maps to the smallest FLOAT8E5M2 subnormal encoding (0x01).
TEST(KernelClass, CastClassFloat16SubnormalToFloat8E5M2) {
  const KernelContext ctx{DefaultOpset(21)};
  Cast cast_kernel{ctx};
  // Raw FLOAT16 bits: {2^-23, -2^-23, 2^-16}.
  const std::vector<std::uint16_t> bits = {0x0002u, 0x8002u, 0x0100u};
  std::vector<std::uint8_t> bytes(bits.size() * sizeof(std::uint16_t));
  std::memcpy(bytes.data(), bits.data(), bytes.size());
  Tensor x("", static_cast<int32_t>(core::runtime::DataType::FLOAT16), {3}, std::move(bytes));
  Tensor y = cast_kernel(x, static_cast<int32_t>(core::runtime::DataType::FLOAT8E5M2));
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT8E5M2));
  ASSERT_EQ(y.data.size(), bits.size());
  EXPECT_EQ(y.data[0], 0x00u); // 2^-23 underflows to +0.
  EXPECT_EQ(y.data[1], 0x80u); // -2^-23 underflows to -0.
  EXPECT_EQ(y.data[2], 0x01u); // 2^-16 -> smallest FLOAT8E5M2 subnormal.
}

TEST(KernelClass, CastClassInt64ToFloat) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  Tensor x = Tensor::FromInt64("", {4}, {-3, 0, 7, 42});
  Tensor y = cast_kernel(x, static_cast<int32_t>(core::runtime::DataType::FLOAT));
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::FLOAT));
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], -3.0f);
  EXPECT_FLOAT_EQ(py[1], 0.0f);
  EXPECT_FLOAT_EQ(py[2], 7.0f);
  EXPECT_FLOAT_EQ(py[3], 42.0f);
}

TEST(KernelClass, CastClassWideIntegersRoundDirectlyToFloat) {
  using core::runtime::DataType;
  const KernelContext ctx{DefaultOpset(13)};
  const Cast cast{ctx};
  const Tensor signed_input = Tensor::FromInt64("", {1}, {-2314884430767849473LL});
  const Tensor signed_output = cast(signed_input, DataType::FLOAT);
  EXPECT_EQ(signed_output.AsFloat()[0], -0x1.0100fap61f);

  constexpr uint64_t midpoint = (uint64_t{1} << 63) + (uint64_t{1} << 39);
  const Tensor unsigned_input = Tensor::FromUint64("", {3}, {midpoint - 1, midpoint, midpoint + 1});
  const Tensor unsigned_output = cast(unsigned_input, DataType::FLOAT);
  EXPECT_EQ(unsigned_output.AsFloat()[0], 0x1p63f);
  EXPECT_EQ(unsigned_output.AsFloat()[1], 0x1p63f);
  EXPECT_EQ(unsigned_output.AsFloat()[2], 0x1.000002p63f);
  EXPECT_THROW((void)cast(unsigned_input, DataType::INT64), std::invalid_argument);
  EXPECT_THROW((void)cast(unsigned_input, DataType::DOUBLE), std::invalid_argument);
  EXPECT_THROW((void)cast(unsigned_input, DataType::UINT64), std::invalid_argument);
}

TEST(KernelClass, CastClassWideIntegersRoundToBfloat16) {
  using core::runtime::DataType;
  const KernelContext ctx{DefaultOpset(13)};
  const Cast cast{ctx};
  constexpr int64_t signed_midpoint = (int64_t{1} << 32) + (int64_t{1} << 24);
  const Tensor signed_input = Tensor::FromInt64(
      "", {4}, {signed_midpoint + 1, -signed_midpoint - 1, std::numeric_limits<int64_t>::min(), 0});
  const Tensor signed_output = cast(cast(signed_input, DataType::BFLOAT16), DataType::FLOAT);
  EXPECT_EQ(signed_output.AsFloat()[0], 0x1.02p32f);
  EXPECT_EQ(signed_output.AsFloat()[1], -0x1.02p32f);
  EXPECT_EQ(signed_output.AsFloat()[2], -0x1p63f);
  EXPECT_EQ(signed_output.AsFloat()[3], 0.f);

  constexpr uint64_t midpoint = (uint64_t{1} << 63) + (uint64_t{1} << 55);
  const Tensor unsigned_input = Tensor::FromUint64(
      "", {4}, {midpoint - 1, midpoint, midpoint + 1, std::numeric_limits<uint64_t>::max()});
  const Tensor unsigned_output = cast(cast(unsigned_input, DataType::BFLOAT16), DataType::FLOAT);
  EXPECT_EQ(unsigned_output.AsFloat()[0], 0x1p63f);
  EXPECT_EQ(unsigned_output.AsFloat()[1], 0x1p63f);
  EXPECT_EQ(unsigned_output.AsFloat()[2], 0x1.02p63f);
  EXPECT_EQ(unsigned_output.AsFloat()[3], 0x1p64f);
}

TEST(KernelClass, CastClassWideIntegersRoundToFloat16) {
  using core::runtime::DataType;
  const KernelContext ctx{DefaultOpset(13)};
  const Cast cast{ctx};
  const float infinity = std::numeric_limits<float>::infinity();
  const Tensor signed_input = Tensor::FromInt64("", {2}, {-2049, -65520});
  const Tensor signed_output = cast(cast(signed_input, DataType::FLOAT16), DataType::FLOAT);
  EXPECT_EQ(signed_output.AsFloat()[0], -2048.f);
  EXPECT_EQ(signed_output.AsFloat()[1], -infinity);

  const Tensor unsigned_input =
      Tensor::FromUint64("", {3}, {2051, 65519, std::numeric_limits<uint64_t>::max()});
  const Tensor unsigned_output = cast(cast(unsigned_input, DataType::FLOAT16), DataType::FLOAT);
  EXPECT_EQ(unsigned_output.AsFloat()[0], 2052.f);
  EXPECT_EQ(unsigned_output.AsFloat()[1], 65504.f);
  EXPECT_EQ(unsigned_output.AsFloat()[2], infinity);
}

TEST(KernelClass, CastClassIntegerConversionsPreserveLowBits) {
  using core::runtime::DataType;
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  const std::vector<int64_t> values = {9007199254740993LL,
                                       -9007199254740993LL,
                                       std::numeric_limits<int64_t>::max(),
                                       std::numeric_limits<int64_t>::min(),
                                       0,
                                       -1,
                                       1,
                                       4294967295LL,
                                       4294967296LL};
  const int64_t n = 2 * core::runtime::kParallelForGrainSize + 1;
  std::vector<int64_t> input_values(static_cast<size_t>(n));
  for (int64_t i = 0; i < n; ++i)
    input_values[static_cast<size_t>(i)] = values[static_cast<size_t>(i) % values.size()];
  const Tensor input = Tensor::FromInt64("", {n}, input_values);
  for (int64_t threshold : {std::numeric_limits<int64_t>::max(), int64_t{1}}) {
    cast_kernel.Configure(
        {cast_kernel.TuningKey(DataType::INT64), {{"parallel.minimum_elements", threshold}}});
    const auto check = [&]<typename T>(int32_t to) {
      const Tensor output = cast_kernel(input, to);
      ASSERT_EQ(output.data_type, to);
      ASSERT_EQ(output.shape, input.shape);
      const Tensor widened = cast_kernel(output, DataType::INT64);
      for (int64_t i = 0; i < n; ++i) {
        const T expected = static_cast<T>(input_values[static_cast<size_t>(i)]);
        ASSERT_EQ(output.As<T>()[i], expected) << "dtype=" << to << " index=" << i;
        ASSERT_EQ(widened.AsInt64()[i], static_cast<int64_t>(expected))
            << "dtype=" << to << " index=" << i;
      }
    };
    check.operator()<int8_t>(DataType::INT8);
    check.operator()<uint8_t>(DataType::UINT8);
    check.operator()<int16_t>(DataType::INT16);
    check.operator()<uint16_t>(DataType::UINT16);
    check.operator()<int32_t>(DataType::INT32);
    check.operator()<uint32_t>(DataType::UINT32);
    check.operator()<int64_t>(DataType::INT64);
    const Tensor boolean = cast_kernel(input, DataType::BOOL);
    const Tensor widened = cast_kernel(boolean, DataType::INT64);
    for (int64_t i = 0; i < n; ++i) {
      const int64_t expected = input_values[static_cast<size_t>(i)] != 0 ? 1 : 0;
      ASSERT_EQ(boolean.AsBool()[i], expected);
      ASSERT_EQ(widened.AsInt64()[i], expected);
    }
  }
}

TEST(KernelClass, CastClassIdentityCopiesBytes) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {3}, {1.0f, 2.0f, 3.0f});
  Tensor y = cast_kernel(x, static_cast<int32_t>(core::runtime::DataType::FLOAT));
  ASSERT_EQ(y.shape, x.shape);
  const float *py = y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 1.0f);
  EXPECT_FLOAT_EQ(py[1], 2.0f);
  EXPECT_FLOAT_EQ(py[2], 3.0f);
}

TEST(KernelClass, CastClassRejectsUnsupportedTo) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {1}, {1.0f});
  // UINT64 is not in the supported set for the kernel today.
  EXPECT_THROW((void)cast_kernel(x, static_cast<int32_t>(core::runtime::DataType::UINT64)),
               std::invalid_argument);
}

TEST(KernelClass, CastInPlaceRejectsUnsupportedUint64Pairs) {
  using core::runtime::DataType;
  const KernelContext ctx{DefaultOpset(13)};
  const Cast cast{ctx};
  const Tensor float_input = Tensor::FromFloat("", {0}, {});
  const Tensor unsigned_input = Tensor::FromUint64("", {0}, {});
  Tensor signed_output = Tensor::FromInt64("", {0}, {});
  Tensor unsigned_output = Tensor::FromUint64("", {0}, {});
  EXPECT_THROW(cast(unsigned_input, DataType::INT64, signed_output), std::invalid_argument);
  EXPECT_THROW(cast(unsigned_input, DataType::UINT64, unsigned_output), std::invalid_argument);
  EXPECT_THROW(cast(float_input, DataType::UINT64, unsigned_output), std::invalid_argument);
}

TEST(KernelClass, CastInPlaceRejectsDtypeMismatch) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {2}, {1.0f, 2.0f});
  // Output dtype declared as FLOAT but the caller asks for INT32.
  Tensor wrong_out("", core::runtime::DataType::FLOAT, {2},
                   std::vector<uint8_t>(2 * sizeof(float)));
  EXPECT_THROW(cast_kernel(x, static_cast<int32_t>(core::runtime::DataType::INT32), wrong_out),
               std::invalid_argument);
}

// Cast-to-STRING uses the ``%.8g`` printf format for floating-point values
// (matching NumPy's default and onnxruntime's ``CastToString``) and the
// uppercase ``NaN`` / ``INF`` / ``-INF`` spellings for non-finite inputs.
TEST(KernelClass, CastClassFloatToStringMatchesOrtFormat) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {7},
                               {0.47892547f, 1000000.0f, 1e-7f, std::nanf(""),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity(), 0.0f});
  Tensor y = cast_kernel(x, static_cast<int32_t>(core::runtime::DataType::STRING));
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::STRING));
  const std::vector<std::string> &ys = y.AsStrings();
  ASSERT_EQ(ys.size(), 7u);
  EXPECT_EQ(ys[0], "0.47892547");
  EXPECT_EQ(ys[1], "1000000");
  EXPECT_EQ(ys[2], "1e-07");
  EXPECT_EQ(ys[3], "NaN");
  EXPECT_EQ(ys[4], "INF");
  EXPECT_EQ(ys[5], "-INF");
  EXPECT_EQ(ys[6], "0");
}

TEST(KernelClass, CastClassDoubleToStringMatchesOrtFormat) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  Tensor x = Tensor::FromDouble("", {4},
                                {0.123456789, std::nan(""), std::numeric_limits<double>::infinity(),
                                 -std::numeric_limits<double>::infinity()});
  Tensor y = cast_kernel(x, static_cast<int32_t>(core::runtime::DataType::STRING));
  const std::vector<std::string> &ys = y.AsStrings();
  EXPECT_EQ(ys[0], "0.12345679");
  EXPECT_EQ(ys[1], "NaN");
  EXPECT_EQ(ys[2], "INF");
  EXPECT_EQ(ys[3], "-INF");
}

TEST(KernelClass, CastClassStringToFloatPreservesStodAcceptedGrammar) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  Tensor x = Tensor::FromStrings("", {8},
                                 {"  -2.5tail", "12abc", "0x1.8p+2rest", "INF", "-inf", "+InFiNiTy",
                                  "nan(payload)", "  +3.5"});
  Tensor y = cast_kernel(x, static_cast<int32_t>(core::runtime::DataType::DOUBLE));
  const double *py = y.AsDouble();
  ASSERT_NE(py, nullptr);
  EXPECT_DOUBLE_EQ(py[0], -2.5);
  EXPECT_DOUBLE_EQ(py[1], 12.0);
  EXPECT_DOUBLE_EQ(py[2], 6.0);
  EXPECT_TRUE(std::isinf(py[3]));
  EXPECT_GT(py[3], 0.0);
  EXPECT_TRUE(std::isinf(py[4]));
  EXPECT_LT(py[4], 0.0);
  EXPECT_TRUE(std::isinf(py[5]));
  EXPECT_GT(py[5], 0.0);
  EXPECT_TRUE(std::isnan(py[6]));
  EXPECT_DOUBLE_EQ(py[7], 3.5);
}

TEST(KernelClass, CastClassRejectsStringsOutsideStodRange) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  Tensor x = Tensor::FromStrings("", {2}, {"1e309", "1e-99999"});
  EXPECT_THROW((void)cast_kernel(x, static_cast<int32_t>(core::runtime::DataType::DOUBLE)),
               std::invalid_argument);
}

TEST(KernelClass, CastClassToStringUsesAllocator) {
  const KernelContext ctx{DefaultOpset(13)};
  Cast cast_kernel{ctx};
  // Capacity counts buffer slots, not bytes; the STRING output uses one
  // zero-byte allocation because its elements live in ``string_data``.
  SimpleRawBufferAllocator alloc(4);
  RuntimeContext rt{ctx, core::runtime::RuntimeContextOptions{.allocator = &alloc}};

  Tensor x = Tensor::FromInt32("", {3}, {1, -2, 30});
  Tensor y = cast_kernel(x, static_cast<int32_t>(core::runtime::DataType::STRING), &rt);

  EXPECT_TRUE(y.has_allocation());
  EXPECT_EQ(y.allocation_owner(), &alloc);
  EXPECT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::STRING));
  const std::vector<std::string> &ys = y.AsStrings();
  ASSERT_EQ(ys.size(), 3u);
  EXPECT_EQ(ys[0], "1");
  EXPECT_EQ(ys[1], "-2");
  EXPECT_EQ(ys[2], "30");
}

// ---------------------------------------------------------------------------
// CastLike kernel tests.
//
// CastLike forwards to Cast using the dtype of its second input; the values
// of the second input are ignored. These tests check both the returning and
// in-place overloads, plus that the second tensor's values truly do not
// influence the result.
// ---------------------------------------------------------------------------

TEST(KernelClass, CastLikeClassFloatToDouble) {
  const KernelContext ctx{DefaultOpset(15)};
  CastLike castlike_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {3}, {-1.5f, 0.0f, 2.25f});
  // target_type carries the destination dtype only; its value is ignored.
  Tensor target = Tensor::FromDouble("", {1}, {0.0});
  Tensor y = castlike_kernel(x, target);
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::DOUBLE));
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3}));
  const double *py = y.AsDouble();
  EXPECT_DOUBLE_EQ(py[0], -1.5);
  EXPECT_DOUBLE_EQ(py[1], 0.0);
  EXPECT_DOUBLE_EQ(py[2], 2.25);
}

TEST(KernelClass, CastLikeClassIgnoresTargetValues) {
  // Different target values must produce the same output as long as their
  // dtypes match.
  const KernelContext ctx{DefaultOpset(15)};
  CastLike castlike_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {4}, {-1.5f, 0.0f, 2.75f, 4.0f});
  Tensor t1 = Tensor::FromInt32("", {1}, {0});
  Tensor t2 = Tensor::FromInt32("", {2}, {12345, -67890});
  Tensor y1 = castlike_kernel(x, t1);
  Tensor y2 = castlike_kernel(x, t2);
  ASSERT_EQ(y1.data_type, static_cast<int32_t>(core::runtime::DataType::INT32));
  ASSERT_EQ(y2.data_type, static_cast<int32_t>(core::runtime::DataType::INT32));
  ASSERT_EQ(y1.shape, x.shape);
  ASSERT_EQ(y2.shape, x.shape);
  const int32_t *p1 = y1.AsInt32();
  const int32_t *p2 = y2.AsInt32();
  for (int i = 0; i < 4; ++i) {
    EXPECT_EQ(p1[i], p2[i]);
  }
  // FLOAT->INT32 truncates toward zero.
  EXPECT_EQ(p1[0], -1);
  EXPECT_EQ(p1[1], 0);
  EXPECT_EQ(p1[2], 2);
  EXPECT_EQ(p1[3], 4);
}

TEST(KernelClass, CastLikeInPlaceWritesToPreallocatedOutput) {
  const KernelContext ctx{DefaultOpset(15)};
  CastLike castlike_kernel{ctx};
  Tensor x = Tensor::FromInt64("", {3}, {-3, 0, 42});
  Tensor target = Tensor::FromFloat("", {1}, {0.0f});
  Tensor out("", core::runtime::DataType::FLOAT, {3}, std::vector<uint8_t>(3 * sizeof(float)));
  castlike_kernel(x, target, out);
  const float *po = out.AsFloat();
  EXPECT_FLOAT_EQ(po[0], -3.0f);
  EXPECT_FLOAT_EQ(po[1], 0.0f);
  EXPECT_FLOAT_EQ(po[2], 42.0f);
}

TEST(KernelClass, CastLikeInPlaceRejectsDtypeMismatch) {
  const KernelContext ctx{DefaultOpset(15)};
  CastLike castlike_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {2}, {1.0f, 2.0f});
  Tensor target = Tensor::FromInt32("", {1}, {0});
  // Pre-allocated output dtype does not match target_type.data_type.
  Tensor wrong_out("", core::runtime::DataType::FLOAT, {2},
                   std::vector<uint8_t>(2 * sizeof(float)));
  EXPECT_THROW(castlike_kernel(x, target, wrong_out), std::invalid_argument);
}

TEST(KernelClass, CastLikeUsesAllocatorWhenRuntimeContextHasOne) {
  const KernelContext ctx{DefaultOpset(15)};
  CastLike castlike_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {3}, {-1.5f, 0.0f, 2.25f});
  Tensor target = Tensor::FromDouble("", {1}, {0.0});

  constexpr size_t kAllocatorSlotCapacity = 1;
  SimpleRawBufferAllocator alloc(kAllocatorSlotCapacity);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &alloc});

  Tensor y = castlike_kernel(x, target, &rt);

  EXPECT_TRUE(y.has_allocation());
  EXPECT_EQ(alloc.allocated_count(), 1u);
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::DOUBLE));
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3}));
  const double *py = y.AsDouble();
  EXPECT_DOUBLE_EQ(py[0], -1.5);
  EXPECT_DOUBLE_EQ(py[1], 0.0);
  EXPECT_DOUBLE_EQ(py[2], 2.25);
}

TEST(KernelClass, CastLikeWithSaturateUsesAllocatorWhenRuntimeContextHasOne) {
  const KernelContext ctx{DefaultOpset(15)};
  CastLike castlike_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {2}, {1.0f, 2.0f});
  Tensor target = Tensor::FromInt32("", {1}, {0});

  constexpr size_t kAllocatorSlotCapacity = 1;
  SimpleRawBufferAllocator alloc(kAllocatorSlotCapacity);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &alloc});

  Tensor y = castlike_kernel(x, target, /*saturate=*/true, &rt);

  EXPECT_TRUE(y.has_allocation());
  EXPECT_EQ(alloc.allocated_count(), 1u);
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::INT32));
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2}));
  const int32_t *py = y.AsInt32();
  EXPECT_EQ(py[0], 1);
  EXPECT_EQ(py[1], 2);
}

TEST(KernelClass, UniqueBfloat16NumericOrderingAndSignedZero) {
  const KernelContext ctx{DefaultOpset(28)};
  const Unique unique_kernel{ctx};
  const float inf = std::numeric_limits<float>::infinity();
  const Tensor x =
      core::runtime::MakeBfloat16Tensor("", {9}, {2, -0.0f, -2, 0.0f, -1, -2, inf, -inf, 2});
  const auto out = unique_kernel(x);
  ASSERT_EQ(out.y.data_type, core::runtime::DataType::BFLOAT16);
  ASSERT_EQ(out.y.shape, (std::vector<int64_t>{6}));
  const std::vector<uint16_t> expected{0xff80, 0xc000, 0xbf80, 0x8000, 0x4000, 0x7f80};
  const auto *y_bits = reinterpret_cast<const uint16_t *>(out.y.bytes());
  EXPECT_EQ(std::vector<uint16_t>(y_bits, y_bits + 6), expected);
  EXPECT_EQ(std::vector<int64_t>(out.indices.As<int64_t>(), out.indices.As<int64_t>() + 6),
            (std::vector<int64_t>{7, 2, 4, 1, 0, 6}));
  EXPECT_EQ(std::vector<int64_t>(out.inverse_indices.As<int64_t>(),
                                 out.inverse_indices.As<int64_t>() + 9),
            (std::vector<int64_t>{4, 3, 1, 3, 2, 1, 5, 0, 4}));
  EXPECT_EQ(std::vector<int64_t>(out.counts.As<int64_t>(), out.counts.As<int64_t>() + 6),
            (std::vector<int64_t>{1, 2, 1, 2, 2, 1}));
}

TEST(KernelClass, UniqueBfloat16AxisSortedAndUnsorted) {
  const KernelContext ctx{DefaultOpset(28)};
  const Unique unique_kernel{ctx};
  const Tensor x = core::runtime::MakeBfloat16Tensor("", {2, 4}, {2, -1, 2, -1, 0, 3, 0, -2});
  for (bool sorted : {false, true}) {
    Unique::Attributes attrs;
    attrs.axis = -1;
    attrs.sorted = sorted;
    const auto out = unique_kernel(x, attrs);
    ASSERT_EQ(out.y.shape, (std::vector<int64_t>{2, 3}));
    const Tensor expected = core::runtime::MakeBfloat16Tensor(
        "", {2, 3},
        sorted ? std::vector<float>{-1, -1, 2, -2, 3, 0} : std::vector<float>{2, -1, -1, 0, 3, -2});
    EXPECT_EQ(out.y.data, expected.data);
    EXPECT_EQ(std::vector<int64_t>(out.indices.As<int64_t>(), out.indices.As<int64_t>() + 3),
              (sorted ? std::vector<int64_t>{3, 1, 0} : std::vector<int64_t>{0, 1, 3}));
    EXPECT_EQ(std::vector<int64_t>(out.inverse_indices.As<int64_t>(),
                                   out.inverse_indices.As<int64_t>() + 4),
              (sorted ? std::vector<int64_t>{2, 1, 2, 0} : std::vector<int64_t>{0, 1, 0, 2}));
    EXPECT_EQ(std::vector<int64_t>(out.counts.As<int64_t>(), out.counts.As<int64_t>() + 3),
              (sorted ? std::vector<int64_t>{1, 1, 2} : std::vector<int64_t>{2, 1, 1}));
  }
}

TEST(KernelClass, UniqueBfloat16EmptyInput) {
  const KernelContext ctx{DefaultOpset(28)};
  const Unique unique_kernel{ctx};
  const auto out = unique_kernel(core::runtime::MakeBfloat16Tensor("", {0}, {}));
  EXPECT_EQ(out.y.data_type, core::runtime::DataType::BFLOAT16);
  for (const Tensor *tensor : {&out.y, &out.indices, &out.inverse_indices, &out.counts})
    EXPECT_EQ(tensor->shape, (std::vector<int64_t>{0}));
}

// Ensures the Unique kernel's ``ComputeUniqueGroups`` driver acquires its
// scratch and result buffers (indices/inverse_indices/counts) from the
// ``KernelContext`` allocator instead of inline ``std::vector`` storage.
TEST(KernelClass, UniqueUsesAllocatorWhenContextHasOne) {
  SimpleRawBufferAllocator alloc(16);
  const KernelContext ctx(DefaultOpset(11), &alloc);
  const Unique unique_kernel{ctx};

  Unique::Attributes attrs;
  attrs.sorted = true;
  const Tensor x = Tensor::FromFloat("", {5}, {2.0f, 1.0f, 2.0f, 3.0f, 1.0f});

  const Unique::Outputs out = unique_kernel(x, attrs);

  // indices, inverse_indices and counts must be allocator-backed; Y falls back
  // to inline storage because no RuntimeContext (allocator) is threaded in.
  EXPECT_TRUE(out.indices.has_allocation());
  EXPECT_TRUE(out.inverse_indices.has_allocation());
  EXPECT_TRUE(out.counts.has_allocation());
  EXPECT_EQ(alloc.allocated_count(), 3u);

  ASSERT_EQ(out.y.shape, (std::vector<int64_t>{3}));
  const float *py = out.y.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 1.0f);
  EXPECT_FLOAT_EQ(py[1], 2.0f);
  EXPECT_FLOAT_EQ(py[2], 3.0f);

  ASSERT_EQ(out.indices.shape, (std::vector<int64_t>{3}));
  const int64_t *pidx = out.indices.As<int64_t>();
  EXPECT_EQ(pidx[0], 1);
  EXPECT_EQ(pidx[1], 0);
  EXPECT_EQ(pidx[2], 3);

  ASSERT_EQ(out.inverse_indices.shape, (std::vector<int64_t>{5}));
  const int64_t *pinv = out.inverse_indices.As<int64_t>();
  const std::vector<int64_t> inv(pinv, pinv + 5);
  EXPECT_EQ(inv, (std::vector<int64_t>{1, 0, 1, 2, 0}));

  ASSERT_EQ(out.counts.shape, (std::vector<int64_t>{3}));
  const int64_t *pcnt = out.counts.As<int64_t>();
  const std::vector<int64_t> cnt(pcnt, pcnt + 3);
  EXPECT_EQ(cnt, (std::vector<int64_t>{2, 2, 1}));
}

// ---------------------------------------------------------------------------
// AffineGrid kernel tests.
// ---------------------------------------------------------------------------

using onnx_kernels::kernel::AffineGrid;

namespace {

// Returns the (2, 2, 3) theta batch produced by ``create_theta_2d()`` in
// ``onnx/backend/test/case/node/affinegrid.py``. Pre-computed once via the
// upstream numpy helper.
Tensor MakeUpstreamTheta2D() {
  return Tensor::FromFloat("", {2, 2, 3},
                           {1.0889444f, -3.2880466f, 5.0f, 2.0223253f, 1.0960155f, -3.3f,
                            0.83578837f, -0.55442286f, 2.5f, 0.78762794f, 0.8397114f, 1.1f});
}

// Returns the (2, 3, 4) theta batch produced by ``create_theta_3d()`` in
// ``onnx/backend/test/case/node/affinegrid.py``.
Tensor MakeUpstreamTheta3D() {
  return Tensor::FromFloat(
      "", {2, 3, 4}, {2.6830733f,   -0.7943316f, 0.21829216f, 5.0f,       0.62225395f, 3.2880466f,
                      -0.53033006f, -3.3f,       0.24721935f, 1.7241772f, 0.07809311f, -1.1f,
                      -0.35552558f, 1.0044229f,  1.3995191f,  2.5f,       0.17578839f, 0.060288567f,
                      -0.9240381f,  1.1f,        -1.1f,       -0.45f,     0.45f,       2.2f});
}

} // namespace

TEST(KernelClass, AffineGrid2DMatchesUpstreamReference) {
  const KernelContext ctx{DefaultOpset(20)};
  AffineGrid ag_kernel{ctx};
  Tensor theta = MakeUpstreamTheta2D();
  Tensor size = Tensor::FromInt64("", {4}, {2, 3, 5, 6});

  // align_corners == 0 (the default in the ONNX schema).
  AffineGrid::Attributes attrs;
  attrs.align_corners = 0;
  Tensor grid = ag_kernel(theta, size, attrs);
  ASSERT_EQ(grid.shape, (std::vector<int64_t>{2, 5, 6, 2}));
  const float *g = grid.AsFloat();
  // Sample values pre-computed via the upstream Python reference
  // (apply_affine_transform on construct_original_grid((5, 6), 0)).
  EXPECT_NEAR(g[0], 6.7229834f, 1e-4f);  // [0, 0, 0, 0]
  EXPECT_NEAR(g[1], -5.8620834f, 1e-4f); // [0, 0, 0, 1]
  EXPECT_NEAR(g[(0 * 5 * 6 + 2 * 6 + 3) * 2 + 0], 5.181491f, 1e-4f);
  EXPECT_NEAR(g[(0 * 5 * 6 + 2 * 6 + 3) * 2 + 1], -2.9629457f, 1e-4f);
  EXPECT_NEAR(g[(1 * 5 * 6 + 4 * 6 + 5) * 2 + 0], 2.752952f, 1e-4f);
  EXPECT_NEAR(g[(1 * 5 * 6 + 4 * 6 + 5) * 2 + 1], 2.4281259f, 1e-4f);

  // align_corners == 1.
  attrs.align_corners = 1;
  Tensor grid_ac = ag_kernel(theta, size, attrs);
  ASSERT_EQ(grid_ac.shape, (std::vector<int64_t>{2, 5, 6, 2}));
  const float *gac = grid_ac.AsFloat();
  EXPECT_NEAR(gac[0], 7.1991024f, 1e-4f);
  EXPECT_NEAR(gac[1], -6.4183407f, 1e-4f);
  EXPECT_NEAR(gac[(0 * 5 * 6 + 2 * 6 + 3) * 2 + 0], 5.2177887f, 1e-4f);
  EXPECT_NEAR(gac[(0 * 5 * 6 + 2 * 6 + 3) * 2 + 1], -2.895535f, 1e-4f);
  EXPECT_NEAR(gac[(1 * 5 * 6 + 4 * 6 + 5) * 2 + 0], 2.7813654f, 1e-4f);
  EXPECT_NEAR(gac[(1 * 5 * 6 + 4 * 6 + 5) * 2 + 1], 2.7273393f, 1e-4f);
}

TEST(KernelClass, AffineGrid3DMatchesUpstreamReference) {
  const KernelContext ctx{DefaultOpset(20)};
  AffineGrid ag_kernel{ctx};
  Tensor theta = MakeUpstreamTheta3D();
  Tensor size = Tensor::FromInt64("", {5}, {2, 3, 4, 5, 6});

  AffineGrid::Attributes attrs;
  attrs.align_corners = 0;
  Tensor grid = ag_kernel(theta, size, attrs);
  ASSERT_EQ(grid.shape, (std::vector<int64_t>{2, 4, 5, 6, 3}));
  const float *g = grid.AsFloat();
  EXPECT_NEAR(g[0], 3.2358518f, 1e-4f);  // [0, 0, 0, 0, 0]
  EXPECT_NEAR(g[1], -6.0512347f, 1e-4f); // [0, 0, 0, 0, 1]
  EXPECT_NEAR(g[2], -2.7439277f, 1e-4f); // [0, 0, 0, 0, 2]
  // Last sample of batch 1.
  const int64_t last_idx = (1 * 4 * 5 * 6 + 3 * 5 * 6 + 4 * 6 + 5) * 3;
  EXPECT_NEAR(g[last_idx + 0], 4.056906f, 1e-4f);
  EXPECT_NEAR(g[last_idx + 1], 0.6016926f, 1e-4f);
  EXPECT_NEAR(g[last_idx + 2], 1.2608334f, 1e-4f);

  attrs.align_corners = 1;
  Tensor grid_ac = ag_kernel(theta, size, attrs);
  ASSERT_EQ(grid_ac.shape, (std::vector<int64_t>{2, 4, 5, 6, 3}));
  const float *gac = grid_ac.AsFloat();
  EXPECT_NEAR(gac[0], 2.8929663f, 1e-4f);
  EXPECT_NEAR(gac[1], -6.6799703f, 1e-4f);
  EXPECT_NEAR(gac[2], -3.1494896f, 1e-4f);
  EXPECT_NEAR(gac[last_idx + 0], 4.5484166f, 1e-4f);
  EXPECT_NEAR(gac[last_idx + 1], 0.41203886f, 1e-4f);
  EXPECT_NEAR(gac[last_idx + 2], 1.1f, 1e-4f);
}

TEST(KernelClass, AffineGridUsesTunableParallelRows) {
  const KernelContext ctx{DefaultOpset(20)};
  AffineGrid ag_kernel{ctx};
  ag_kernel.Configure(
      {ag_kernel.TuningKey(static_cast<int32_t>(onnx_kernels::DataType::FLOAT)),
       {{std::string(onnx_kernels::tuning::kParallelMinimumElements), int64_t{1}}}});
  core::runtime::ParallelRegionCollector collector(2);
  core::runtime::ParallelRegionCollectorScope collector_scope(&collector);

  Tensor theta2d = MakeUpstreamTheta2D();
  Tensor size2d = Tensor::FromInt64("", {4}, {2, 3, 5, 6});
  (void)ag_kernel(theta2d, size2d, AffineGrid::Attributes{});
  Tensor theta3d = MakeUpstreamTheta3D();
  Tensor size3d = Tensor::FromInt64("", {5}, {2, 3, 4, 5, 6});
  (void)ag_kernel(theta3d, size3d, AffineGrid::Attributes{});

  // The tuned crossover of one element makes both loops eligible for parallel
  // execution; the grain is then derived from the admitted participants.
  const int64_t participants = core::runtime::ParallelForThreadCount();
  const auto expected_grain = [participants](int64_t total) {
    return participants <= 1 || total == 1 ? total : total / std::min(participants, total);
  };

  ASSERT_EQ(collector.events().size(), 2u);
  EXPECT_EQ(collector.events()[0].label, "AffineGrid");
  EXPECT_EQ(collector.events()[0].total_iterations, 2 * 5);
  EXPECT_EQ(collector.events()[0].grain_size, expected_grain(2 * 5));
  EXPECT_EQ(collector.events()[1].label, "AffineGrid");
  EXPECT_EQ(collector.events()[1].total_iterations, 2 * 4 * 5);
  EXPECT_EQ(collector.events()[1].grain_size, expected_grain(2 * 4 * 5));
}

TEST(KernelClass, AffineGridRejectsBadShapes) {
  const KernelContext ctx{DefaultOpset(20)};
  AffineGrid ag_kernel{ctx};
  // theta of rank 2 instead of 3.
  Tensor theta_bad = Tensor::FromFloat("", {2, 3}, {0, 0, 0, 0, 0, 0});
  Tensor size = Tensor::FromInt64("", {4}, {1, 1, 2, 2});
  EXPECT_THROW((void)ag_kernel(theta_bad, size, AffineGrid::Attributes{}), std::invalid_argument);

  // size of length 3 (neither 4 nor 5).
  Tensor theta = Tensor::FromFloat("", {1, 2, 3}, {1, 0, 0, 0, 1, 0});
  Tensor size_bad = Tensor::FromInt64("", {3}, {1, 2, 2});
  EXPECT_THROW((void)ag_kernel(theta, size_bad, AffineGrid::Attributes{}), std::invalid_argument);

  // size[0] != theta[0] (batch mismatch).
  Tensor size_mismatch = Tensor::FromInt64("", {4}, {2, 1, 2, 2});
  EXPECT_THROW((void)ag_kernel(theta, size_mismatch, AffineGrid::Attributes{}),
               std::invalid_argument);

  // theta inner dims (2,3) vs 3-D size of length 5.
  Tensor size3d = Tensor::FromInt64("", {5}, {1, 1, 2, 2, 2});
  EXPECT_THROW((void)ag_kernel(theta, size3d, AffineGrid::Attributes{}), std::invalid_argument);
}

namespace {

void ExpectAffineGridRejectsSize(const Tensor &theta, const std::vector<int64_t> &size_values) {
  const KernelContext ctx{DefaultOpset(20)};
  AffineGrid ag_kernel{ctx};
  Tensor size = Tensor::FromInt64("", {static_cast<int64_t>(size_values.size())}, size_values);
  Tensor output = Tensor::FromFloat("", {0}, {});
  output.shape = {size_values[0]};
  output.shape.insert(output.shape.end(), size_values.begin() + 2, size_values.end());
  output.shape.push_back(static_cast<int64_t>(size_values.size()) - 2);
  EXPECT_THROW((void)ag_kernel(theta, size, AffineGrid::Attributes{}), std::invalid_argument);
  EXPECT_THROW(ag_kernel(theta, size, AffineGrid::Attributes{}, output), std::invalid_argument);
}

} // namespace

TEST(KernelClass, AffineGridRejectsNegativeDimensions) {
  for (int64_t spatial_rank : {2, 3}) {
    Tensor theta = Tensor::FromFloat("", {1, spatial_rank, spatial_rank + 1},
                                     std::vector<float>(spatial_rank * (spatial_rank + 1), 0));
    for (int64_t axis = 0; axis < spatial_rank + 2; ++axis) {
      SCOPED_TRACE(axis);
      std::vector<int64_t> size_values(spatial_rank + 2, 1);
      size_values[axis] = -1;
      theta.shape[0] = size_values[0];
      ExpectAffineGridRejectsSize(theta, size_values);
    }
    theta.shape[0] = 1;
    std::vector<int64_t> size_values(spatial_rank + 2, 1);
    size_values[2] = 0;
    size_values[3] = -1;
    ExpectAffineGridRejectsSize(theta, size_values);
  }
}

TEST(KernelClass, AffineGridRejectsElementCountOverflow) {
  const int64_t max_dim = std::numeric_limits<int64_t>::max();
  for (int64_t spatial_rank : {2, 3}) {
    Tensor theta = Tensor::FromFloat("", {1, spatial_rank, spatial_rank + 1},
                                     std::vector<float>(spatial_rank * (spatial_rank + 1), 0));
    std::vector<int64_t> size_values(spatial_rank + 2, 1);
    size_values[2] = max_dim / 2 + 1;
    size_values[3] = 2;
    ExpectAffineGridRejectsSize(theta, size_values);
    // The spatial product fits, but the final coordinate dimension overflows.
    size_values[2] = max_dim / spatial_rank + 1;
    size_values[3] = 1;
    ExpectAffineGridRejectsSize(theta, size_values);
  }
}

TEST(KernelClass, AffineGridRejectsByteCountOverflow) {
  for (int64_t spatial_rank : {2, 3}) {
    Tensor theta = Tensor::FromFloat("", {1, spatial_rank, spatial_rank + 1},
                                     std::vector<float>(spatial_rank * (spatial_rank + 1), 0));
    std::vector<int64_t> size_values(spatial_rank + 2, 1);
    size_values[2] = static_cast<int64_t>(std::numeric_limits<size_t>::max() / sizeof(float) /
                                          static_cast<size_t>(spatial_rank)) +
                     1;
    ExpectAffineGridRejectsSize(theta, size_values);
  }
}

TEST(KernelClass, AffineGridEmptyOutputSkipsCoordinateAllocation) {
  const KernelContext ctx{DefaultOpset(20)};
  AffineGrid ag_kernel{ctx};
  for (int64_t spatial_rank : {2, 3}) {
    for (int64_t axis = 0; axis < spatial_rank + 2; ++axis) {
      if (axis == 1) {
        continue; // C is not an output dimension.
      }
      SCOPED_TRACE(axis);
      std::vector<int64_t> size_values(spatial_rank + 2, std::numeric_limits<int64_t>::max());
      size_values[0] = 1;
      size_values[1] = 1;
      size_values[axis] = 0;
      Tensor theta =
          Tensor::FromFloat("", {size_values[0], spatial_rank, spatial_rank + 1},
                            std::vector<float>(size_values[0] * spatial_rank * (spatial_rank + 1)));
      Tensor size = Tensor::FromInt64("", {spatial_rank + 2}, size_values);
      std::vector<int64_t> expected_shape{size_values[0]};
      expected_shape.insert(expected_shape.end(), size_values.begin() + 2, size_values.end());
      expected_shape.push_back(spatial_rank);
      Tensor output = ag_kernel(theta, size, AffineGrid::Attributes{});
      EXPECT_EQ(output.shape, expected_shape);
      EXPECT_EQ(output.size_bytes(), 0u);
      EXPECT_NO_THROW(ag_kernel(theta, size, AffineGrid::Attributes{}, output));
    }
  }
}

// ---------------------------------------------------------------------------
// GridSample kernel tests.
// ---------------------------------------------------------------------------

using onnx_kernels::kernel::GridSample;

TEST(KernelClass, GridSampleNearestAndAlignCorners) {
  // Matches ``test_gridsample_nearest`` and ``_aligncorners_true``.
  const KernelContext ctx{DefaultOpset(20)};
  GridSample gs{ctx};
  Tensor X = Tensor::FromFloat("", {1, 1, 3, 2}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
  Tensor Grid = Tensor::FromFloat("", {1, 2, 4, 2},
                                  {-1.0f, -1.0f, -0.5f, -0.5f, -0.2f, -0.2f, 0.0f, 0.0f, 0.0f, 0.0f,
                                   -0.2f, -0.2f, 0.5f, 0.5f, 1.0f, 1.0f});

  GridSample::Attributes nearest_attrs;
  nearest_attrs.mode = "nearest";
  Tensor Y_nearest = gs(X, Grid, nearest_attrs);
  const float exp_nearest[8] = {0.0f, 0.0f, 2.0f, 2.0f, 2.0f, 2.0f, 5.0f, 0.0f};
  const float *yn = Y_nearest.AsFloat();
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_NEAR(yn[i], exp_nearest[i], 1e-5f) << "nearest idx " << i;
  }

  GridSample::Attributes ac_attrs;
  ac_attrs.mode = "linear";
  ac_attrs.align_corners = 1;
  Tensor Y_ac = gs(X, Grid, ac_attrs);
  const float exp_ac[8] = {0.0f, 1.25f, 2.0f, 2.5f, 2.5f, 2.0f, 3.75f, 5.0f};
  const float *yac = Y_ac.AsFloat();
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_NEAR(yac[i], exp_ac[i], 1e-4f) << "aligncorners idx " << i;
  }
}

TEST(KernelClass, GridSamplePaddingModes) {
  const KernelContext ctx{DefaultOpset(20)};
  GridSample gs{ctx};
  Tensor X = Tensor::FromFloat("", {1, 1, 3, 2}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
  Tensor Grid = Tensor::FromFloat("", {1, 2, 4, 2},
                                  {-10.0f, -10.0f, -5.0f, -5.0f, -0.2f, -0.2f, 10.0f, 10.0f, 10.0f,
                                   10.0f, -0.2f, -0.2f, 5.0f, 5.0f, 10.0f, 10.0f});

  GridSample::Attributes attrs;
  attrs.mode = "linear";
  attrs.padding_mode = "zeros";
  Tensor Y_zeros = gs(X, Grid, attrs);
  const float exp_zeros[8] = {0.0f, 0.0f, 1.7f, 0.0f, 0.0f, 1.7f, 0.0f, 0.0f};
  const float *y0 = Y_zeros.AsFloat();
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_NEAR(y0[i], exp_zeros[i], 1e-4f) << "zeros idx " << i;
  }

  attrs.padding_mode = "border";
  Tensor Y_border = gs(X, Grid, attrs);
  const float exp_border[8] = {0.0f, 0.0f, 1.7f, 5.0f, 5.0f, 1.7f, 5.0f, 5.0f};
  const float *yb = Y_border.AsFloat();
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_NEAR(yb[i], exp_border[i], 1e-4f) << "border idx " << i;
  }

  attrs.padding_mode = "reflection";
  Tensor Y_reflect = gs(X, Grid, attrs);
  const float exp_reflect[8] = {2.5f, 0.0f, 1.7f, 2.5f, 2.5f, 1.7f, 5.0f, 2.5f};
  const float *yr = Y_reflect.AsFloat();
  for (size_t i = 0; i < 8; ++i) {
    EXPECT_NEAR(yr[i], exp_reflect[i], 1e-4f) << "reflect idx " << i;
  }
}

TEST(KernelClass, GridSampleOpsetDefaults) {
  const Tensor X = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  const Tensor grid = Tensor::FromFloat("", {1, 1, 1, 2}, {0.0f, 0.0f});
  for (int64_t version : {16, 19, 20, 22}) {
    SCOPED_TRACE(version);
    const KernelContext ctx{DefaultOpset(version)};
    const GridSample gs{ctx};
    const GridSample::Attributes attrs;
    const Tensor output = gs(X, grid, attrs);
    ASSERT_EQ(output.shape, (std::vector<int64_t>{1, 1, 1, 1}));
    EXPECT_FLOAT_EQ(output.AsFloat()[0], 2.5f);
    Tensor preallocated = Tensor::FromFloat("", {1, 1, 1, 1}, {0.0f});
    gs(X, grid, attrs, preallocated);
    EXPECT_FLOAT_EQ(preallocated.AsFloat()[0], 2.5f);
  }
}

TEST(KernelClass, GridSampleRejectsWrongOpsetModeNames) {
  const Tensor X = Tensor::FromFloat("", {1, 1, 2, 2}, {1.0f, 2.0f, 3.0f, 4.0f});
  const Tensor grid = Tensor::FromFloat("", {1, 1, 1, 2}, {0.0f, 0.0f});
  for (int64_t version : {16, 19, 20, 22}) {
    SCOPED_TRACE(version);
    const KernelContext ctx{DefaultOpset(version)};
    const GridSample gs{ctx};
    for (const char *mode : {version < 20 ? "linear" : "bilinear",
                             version < 20 ? "cubic" : "bicubic", "", "quintic"}) {
      SCOPED_TRACE(mode);
      GridSample::Attributes attrs;
      attrs.mode = mode;
      EXPECT_THROW((void)gs(X, grid, attrs), std::invalid_argument);
      Tensor output = Tensor::FromFloat("", {1, 1, 1, 1}, {0.0f});
      EXPECT_THROW(gs(X, grid, attrs, output), std::invalid_argument);
    }
  }
}

TEST(KernelClass, GridSampleRejectsBadInputs) {
  const KernelContext ctx{DefaultOpset(20)};
  GridSample gs{ctx};
  Tensor X = Tensor::FromFloat("", {1, 1, 3, 2}, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
  // grid last-dim != rank - 2 (must be 2 for 2D, but here we pass 3).
  Tensor Grid_bad = Tensor::FromFloat("", {1, 2, 4, 3}, std::vector<float>(24, 0.0f));
  EXPECT_THROW((void)gs(X, Grid_bad, GridSample::Attributes{}), std::invalid_argument);
  // rank mismatch.
  Tensor Grid_rank = Tensor::FromFloat("", {1, 2, 2}, {0, 0, 0, 0});
  EXPECT_THROW((void)gs(X, Grid_rank, GridSample::Attributes{}), std::invalid_argument);
  // Unknown mode.
  Tensor Grid_ok = Tensor::FromFloat("", {1, 2, 4, 2}, std::vector<float>(16, 0.0f));
  GridSample::Attributes bad_attrs;
  bad_attrs.mode = "quintic";
  EXPECT_THROW((void)gs(X, Grid_ok, bad_attrs), std::invalid_argument);
}

using onnx_kernels::kernel::NonZero;

TEST(KernelClass, NonZeroFloat2DReturnsRowMajorIndices) {
  const KernelContext ctx{DefaultOpset(13)};
  NonZero nonzero_kernel{ctx};
  // X = [[1, 0], [1, 1]]; non-zero in row-major order at (0,0),(1,0),(1,1).
  // Output is (rank=2, nnz=3) = [[0,1,1],[0,0,1]].
  Tensor x = Tensor::FromFloat("", {2, 2}, {1.0f, 0.0f, 1.0f, 1.0f});
  Tensor y = nonzero_kernel(x);
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::INT64));
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 3}));
  const int64_t *py = y.AsInt64();
  EXPECT_EQ(py[0], 0);
  EXPECT_EQ(py[1], 1);
  EXPECT_EQ(py[2], 1);
  EXPECT_EQ(py[3], 0);
  EXPECT_EQ(py[4], 0);
  EXPECT_EQ(py[5], 1);
}

TEST(KernelClass, NonZero1DReturnsSingleRow) {
  const KernelContext ctx{DefaultOpset(13)};
  NonZero nonzero_kernel{ctx};
  Tensor x = Tensor::FromInt64("", {5}, {0, 1, 0, -1, 2});
  Tensor y = nonzero_kernel(x);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 3}));
  const int64_t *py = y.AsInt64();
  EXPECT_EQ(py[0], 1);
  EXPECT_EQ(py[1], 3);
  EXPECT_EQ(py[2], 4);
}

TEST(KernelClass, NonZeroBoolRespectsTruthiness) {
  const KernelContext ctx{DefaultOpset(13)};
  NonZero nonzero_kernel{ctx};
  Tensor x = Tensor::FromBool("", {2, 3}, {1, 0, 1, 0, 1, 0});
  Tensor y = nonzero_kernel(x);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 3}));
  const int64_t *py = y.AsInt64();
  // Non-zero positions: (0,0),(0,2),(1,1) -> rows [0,0,1],[0,2,1].
  EXPECT_EQ(py[0], 0);
  EXPECT_EQ(py[1], 0);
  EXPECT_EQ(py[2], 1);
  EXPECT_EQ(py[3], 0);
  EXPECT_EQ(py[4], 2);
  EXPECT_EQ(py[5], 1);
}

using onnx_kernels::kernel::Shape;

TEST(KernelClass, ShapeDefaultReturnsFullShape) {
  const KernelContext ctx{DefaultOpset(15)};
  Shape shape_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {2, 3, 4}, std::vector<float>(24, 0.0f));
  Tensor y = shape_kernel(x);
  ASSERT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::INT64));
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3}));
  const int64_t *py = y.AsInt64();
  EXPECT_EQ(py[0], 2);
  EXPECT_EQ(py[1], 3);
  EXPECT_EQ(py[2], 4);
}

TEST(KernelClass, ShapeStartEndAndNegativesAreClamped) {
  const KernelContext ctx{DefaultOpset(15)};
  Shape shape_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {2, 3, 4, 5}, std::vector<float>(120, 0.0f));

  Shape::Attributes a;
  a.start = 1;
  a.end = 3;
  Tensor y = shape_kernel(x, a);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2}));
  EXPECT_EQ(y.AsInt64()[0], 3);
  EXPECT_EQ(y.AsInt64()[1], 4);

  Shape::Attributes neg;
  neg.start = -2;
  Tensor y2 = shape_kernel(x, neg);
  ASSERT_EQ(y2.shape, (std::vector<int64_t>{2}));
  EXPECT_EQ(y2.AsInt64()[0], 4);
  EXPECT_EQ(y2.AsInt64()[1], 5);

  // start > end yields empty 1-D output.
  Shape::Attributes inv;
  inv.start = 3;
  inv.end = 1;
  Tensor y3 = shape_kernel(x, inv);
  EXPECT_EQ(y3.shape, (std::vector<int64_t>{0}));
}

TEST(KernelClass, NonZeroScalarProducesShapeZeroByNnz) {
  const KernelContext ctx{DefaultOpset(13)};
  NonZero nonzero_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {}, {1.0f});
  Tensor y = nonzero_kernel(x);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{0, 1}));
}

TEST(KernelClass, NonZeroAllZeroesProducesEmptyOutput) {
  const KernelContext ctx{DefaultOpset(13)};
  NonZero nonzero_kernel{ctx};
  Tensor x = Tensor::FromFloat("", {2, 2}, {0.0f, 0.0f, 0.0f, 0.0f});
  Tensor y = nonzero_kernel(x);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 0}));
  EXPECT_EQ(y.element_count(), 0);
}

TEST(KernelClass, NonZeroRejectsUnsupportedDtype) {
  const KernelContext ctx{DefaultOpset(13)};
  NonZero nonzero_kernel{ctx};
  Tensor x = Tensor::FromStrings("", {2}, {"foo", "bar"});
  EXPECT_THROW((void)nonzero_kernel(x), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// DepthToSpace kernel tests
// ---------------------------------------------------------------------------

TEST(KernelClass, DepthToSpaceDCRMatchesNumpyReference) {
  // Cross-checks the DCR computation against the NumPy equivalent given in
  // the ONNX spec:
  //   tmp = reshape(x, [b, blocksize, blocksize, c/(b*b), h, w])
  //   tmp = transpose(tmp, [0, 3, 4, 1, 5, 2])
  //   y   = reshape(tmp, [b, c/(b*b), h*blocksize, w*blocksize])
  const KernelContext ctx{DefaultOpset(13)};
  onnx_kernels::kernel::DepthToSpace d2s{ctx};
  std::vector<float> values(8);
  for (int i = 0; i < 8; ++i)
    values[i] = static_cast<float>(i);
  // Input shape (1, 8, 1, 1): C=8, blocksize=2 -> C_out=2, H_out=2, W_out=2.
  Tensor x = Tensor::FromFloat("", {1, 8, 1, 1}, values);
  onnx_kernels::kernel::DepthToSpace::Attributes a;
  a.blocksize = 2;
  a.mode = "DCR";
  Tensor y = d2s(x, a);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 2, 2, 2}));
  // Reference computed by hand following the DCR rule:
  //   c_in = bh * blocksize * C_out + bw * C_out + c_out
  const std::vector<float> expected{0.f, 2.f, 4.f, 6.f, 1.f, 3.f, 5.f, 7.f};
  const float *py = y.AsFloat();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]);
  }
}

TEST(KernelClass, DepthToSpaceCRDMatchesNumpyReference) {
  const KernelContext ctx{DefaultOpset(13)};
  onnx_kernels::kernel::DepthToSpace d2s{ctx};
  std::vector<float> values(8);
  for (int i = 0; i < 8; ++i)
    values[i] = static_cast<float>(i);
  Tensor x = Tensor::FromFloat("", {1, 8, 1, 1}, values);
  onnx_kernels::kernel::DepthToSpace::Attributes a;
  a.blocksize = 2;
  a.mode = "CRD";
  Tensor y = d2s(x, a);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 2, 2, 2}));
  // Reference computed by hand following the CRD rule:
  //   c_in = c_out * blocksize^2 + bh * blocksize + bw
  const std::vector<float> expected{0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f};
  const float *py = y.AsFloat();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]);
  }
}

TEST(KernelClass, DepthToSpaceRejectsNonRank4Input) {
  const KernelContext ctx{DefaultOpset(13)};
  onnx_kernels::kernel::DepthToSpace d2s{ctx};
  Tensor x = Tensor::FromFloat("", {1, 4}, {0.f, 1.f, 2.f, 3.f});
  onnx_kernels::kernel::DepthToSpace::Attributes a;
  a.blocksize = 2;
  EXPECT_THROW((void)d2s(x, a), std::invalid_argument);
}

TEST(KernelClass, DepthToSpaceRejectsChannelNotDivisible) {
  const KernelContext ctx{DefaultOpset(13)};
  onnx_kernels::kernel::DepthToSpace d2s{ctx};
  Tensor x = Tensor::FromFloat("", {1, 5, 2, 2},
                               {0.f,  1.f,  2.f,  3.f,  4.f,  5.f,  6.f,  7.f,  8.f,  9.f,
                                10.f, 11.f, 12.f, 13.f, 14.f, 15.f, 16.f, 17.f, 18.f, 19.f});
  onnx_kernels::kernel::DepthToSpace::Attributes a;
  a.blocksize = 2;
  EXPECT_THROW((void)d2s(x, a), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// SpaceToDepth kernel tests
// ---------------------------------------------------------------------------

TEST(KernelClass, SpaceToDepthMatchesNumpyReference) {
  // Cross-checks the SpaceToDepth computation against the NumPy equivalent
  // given in the ONNX spec:
  //   tmp = reshape(x, [N, C, H/bs, bs, W/bs, bs])
  //   tmp = transpose(tmp, [0, 3, 5, 1, 2, 4])
  //   y   = reshape(tmp, [N, C*bs*bs, H/bs, W/bs])
  const KernelContext ctx{DefaultOpset(13)};
  onnx_kernels::kernel::SpaceToDepth s2d{ctx};
  std::vector<float> values(8);
  for (int i = 0; i < 8; ++i)
    values[i] = static_cast<float>(i);
  // Input shape (1, 2, 2, 2): blocksize=2 -> output shape (1, 8, 1, 1).
  Tensor x = Tensor::FromFloat("", {1, 2, 2, 2}, values);
  onnx_kernels::kernel::SpaceToDepth::Attributes a;
  a.blocksize = 2;
  Tensor y = s2d(x, a);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 8, 1, 1}));
  // Reference computed by hand from the spec.
  // c_out: bh,bw,c -> (bh*bs*C + bw*C + c)
  //   c_out=0: bh=0,bw=0,c=0 -> x[0,0,0,0]=0
  //   c_out=1: bh=0,bw=0,c=1 -> x[0,1,0,0]=4
  //   c_out=2: bh=0,bw=1,c=0 -> x[0,0,0,1]=1
  //   c_out=3: bh=0,bw=1,c=1 -> x[0,1,0,1]=5
  //   c_out=4: bh=1,bw=0,c=0 -> x[0,0,1,0]=2
  //   c_out=5: bh=1,bw=0,c=1 -> x[0,1,1,0]=6
  //   c_out=6: bh=1,bw=1,c=0 -> x[0,0,1,1]=3
  //   c_out=7: bh=1,bw=1,c=1 -> x[0,1,1,1]=7
  const std::vector<float> expected{0.f, 4.f, 1.f, 5.f, 2.f, 6.f, 3.f, 7.f};
  const float *py = y.AsFloat();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]);
  }
}

TEST(KernelClass, SpaceToDepthIsInverseOfDepthToSpaceDCR) {
  // Round-trip x -> SpaceToDepth -> DepthToSpace(DCR) should be identity.
  const KernelContext ctx{DefaultOpset(13)};
  onnx_kernels::kernel::SpaceToDepth s2d{ctx};
  onnx_kernels::kernel::DepthToSpace d2s{ctx};
  std::vector<float> values(2 * 3 * 4 * 6);
  for (std::size_t i = 0; i < values.size(); ++i)
    values[i] = static_cast<float>(i);
  Tensor x = Tensor::FromFloat("", {2, 3, 4, 6}, values);
  onnx_kernels::kernel::SpaceToDepth::Attributes a;
  a.blocksize = 2;
  Tensor y = s2d(x, a);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 12, 2, 3}));
  onnx_kernels::kernel::DepthToSpace::Attributes ad;
  ad.blocksize = 2;
  ad.mode = "DCR";
  Tensor z = d2s(y, ad);
  ASSERT_EQ(z.shape, x.shape);
  const float *pz = z.AsFloat();
  for (std::size_t i = 0; i < values.size(); ++i) {
    EXPECT_FLOAT_EQ(pz[i], values[i]);
  }
}

TEST(KernelClass, SpaceToDepthRejectsNonRank4Input) {
  const KernelContext ctx{DefaultOpset(13)};
  onnx_kernels::kernel::SpaceToDepth s2d{ctx};
  Tensor x = Tensor::FromFloat("", {1, 4}, {0.f, 1.f, 2.f, 3.f});
  onnx_kernels::kernel::SpaceToDepth::Attributes a;
  a.blocksize = 2;
  EXPECT_THROW((void)s2d(x, a), std::invalid_argument);
}

TEST(KernelClass, SpaceToDepthRejectsSpatialDimNotDivisible) {
  const KernelContext ctx{DefaultOpset(13)};
  onnx_kernels::kernel::SpaceToDepth s2d{ctx};
  // H=3 is not divisible by blocksize=2.
  Tensor x = Tensor::FromFloat("", {1, 1, 3, 2}, {0.f, 1.f, 2.f, 3.f, 4.f, 5.f});
  onnx_kernels::kernel::SpaceToDepth::Attributes a;
  a.blocksize = 2;
  EXPECT_THROW((void)s2d(x, a), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Upsample kernel tests
// ---------------------------------------------------------------------------

namespace {

Tensor MakeUpsampleScales(const std::vector<float> &scales) {
  return Tensor::FromFloat("", {static_cast<int64_t>(scales.size())}, scales);
}

} // namespace

TEST(KernelClass, UpsampleNearestMatchesUpstreamNCHWReference) {
  // Mirrors the upstream ``test_upsample_nearest`` node test exactly.
  const KernelContext ctx{DefaultOpset(9)};
  onnx_kernels::kernel::Upsample upsample{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 2, 2}, {1.f, 2.f, 3.f, 4.f});
  Tensor scales = MakeUpsampleScales({1.f, 1.f, 2.f, 3.f});
  onnx_kernels::kernel::Upsample::Attributes a;
  a.mode = "nearest";
  Tensor y = upsample(x, scales, a);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 1, 4, 6}));
  const std::vector<float> expected{
      1.f, 1.f, 1.f, 2.f, 2.f, 2.f, 1.f, 1.f, 1.f, 2.f, 2.f, 2.f,
      3.f, 3.f, 3.f, 4.f, 4.f, 4.f, 3.f, 3.f, 3.f, 4.f, 4.f, 4.f,
  };
  const float *py = y.AsFloat();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "at index " << i;
  }
}

TEST(KernelClass, UpsampleNearest1DDoublesEachElement) {
  const KernelContext ctx{DefaultOpset(9)};
  onnx_kernels::kernel::Upsample upsample{ctx};
  Tensor x = Tensor::FromFloat("", {3}, {10.f, 20.f, 30.f});
  Tensor scales = MakeUpsampleScales({2.f});
  onnx_kernels::kernel::Upsample::Attributes a;
  a.mode = "nearest";
  Tensor y = upsample(x, scales, a);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{6}));
  const std::vector<float> expected{10.f, 10.f, 20.f, 20.f, 30.f, 30.f};
  const float *py = y.AsFloat();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]);
  }
}

TEST(KernelClass, UpsampleLinear4DBilinearReference) {
  // Bilinear upsampling of [[1, 2], [3, 4]] by 2x in both spatial axes
  // using the "asymmetric" coordinate transformation (in_coord =
  // out_coord / scale, clamped to [0, in_dim - 1]) matches the upstream
  // Upsample v7 semantics.
  const KernelContext ctx{DefaultOpset(9)};
  onnx_kernels::kernel::Upsample upsample{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 2, 2}, {1.f, 2.f, 3.f, 4.f});
  Tensor scales = MakeUpsampleScales({1.f, 1.f, 2.f, 2.f});
  onnx_kernels::kernel::Upsample::Attributes a;
  a.mode = "linear";
  Tensor y = upsample(x, scales, a);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{1, 1, 4, 4}));
  // Reference computed by hand from the bilinear formula on a 2x2 grid
  // with in_coord = out_coord / 2 (clamped).
  const std::vector<float> expected{
      1.0f, 1.5f, 2.0f, 2.0f, 2.0f, 2.5f, 3.0f, 3.0f,
      3.0f, 3.5f, 4.0f, 4.0f, 3.0f, 3.5f, 4.0f, 4.0f,
  };
  const float *py = y.AsFloat();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "at index " << i;
  }
}

TEST(KernelClass, UpsampleRejectsUnknownMode) {
  const KernelContext ctx{DefaultOpset(9)};
  onnx_kernels::kernel::Upsample upsample{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 2, 2}, {1.f, 2.f, 3.f, 4.f});
  Tensor scales = MakeUpsampleScales({1.f, 1.f, 2.f, 2.f});
  onnx_kernels::kernel::Upsample::Attributes a;
  a.mode = "cubic";
  EXPECT_THROW((void)upsample(x, scales, a), std::invalid_argument);
}

TEST(KernelClass, UpsampleRejectsScalesLengthMismatch) {
  const KernelContext ctx{DefaultOpset(9)};
  onnx_kernels::kernel::Upsample upsample{ctx};
  Tensor x = Tensor::FromFloat("", {1, 1, 2, 2}, {1.f, 2.f, 3.f, 4.f});
  // 3 scales for a rank-4 input.
  Tensor scales = MakeUpsampleScales({1.f, 2.f, 2.f});
  onnx_kernels::kernel::Upsample::Attributes a;
  EXPECT_THROW((void)upsample(x, scales, a), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// Trilu kernel tests
// ---------------------------------------------------------------------------

TEST(KernelClass, TriluUpperDefaultKeepsUpperTriangle) {
  const KernelContext ctx{DefaultOpset(14)};
  onnx_kernels::kernel::Trilu trilu{ctx};
  Tensor x = Tensor::FromFloat("", {3, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f});
  onnx_kernels::kernel::Trilu::Attributes attrs;
  Tensor y = trilu(x, /*k=*/nullptr, attrs);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3, 3}));
  const float *py = y.AsFloat();
  const std::vector<float> expected{1.0f, 2.0f, 3.0f, 0.0f, 5.0f, 6.0f, 0.0f, 0.0f, 9.0f};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "i=" << i;
  }
}

TEST(KernelClass, TriluLowerKeepsLowerTriangle) {
  const KernelContext ctx{DefaultOpset(14)};
  onnx_kernels::kernel::Trilu trilu{ctx};
  Tensor x = Tensor::FromFloat("", {3, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f});
  onnx_kernels::kernel::Trilu::Attributes attrs;
  attrs.upper = 0;
  Tensor y = trilu(x, /*k=*/nullptr, attrs);
  const float *py = y.AsFloat();
  const std::vector<float> expected{1.0f, 0.0f, 0.0f, 4.0f, 5.0f, 0.0f, 7.0f, 8.0f, 9.0f};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "i=" << i;
  }
}

TEST(KernelClass, TriluUpperWithPositiveK) {
  const KernelContext ctx{DefaultOpset(14)};
  onnx_kernels::kernel::Trilu trilu{ctx};
  // 3x4 matrix; upper, k=1 -> keep elements with j >= i + 1.
  Tensor x = Tensor::FromInt64("", {3, 4}, {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12});
  Tensor k = Tensor::FromInt64("", {}, {1});
  onnx_kernels::kernel::Trilu::Attributes attrs;
  Tensor y = trilu(x, &k, attrs);
  const std::vector<int64_t> expected{0, 2, 3, 4, 0, 0, 7, 8, 0, 0, 0, 12};
  const int64_t *py = y.AsInt64();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_EQ(py[i], expected[i]) << "i=" << i;
  }
}

TEST(KernelClass, TriluLowerWithNegativeK) {
  const KernelContext ctx{DefaultOpset(14)};
  onnx_kernels::kernel::Trilu trilu{ctx};
  // 3x3 matrix; lower, k=-1 -> keep elements with j <= i - 1 (strict lower).
  Tensor x = Tensor::FromFloat("", {3, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f});
  Tensor k = Tensor::FromInt64("", {}, {-1});
  onnx_kernels::kernel::Trilu::Attributes attrs;
  attrs.upper = 0;
  Tensor y = trilu(x, &k, attrs);
  const std::vector<float> expected{0.0f, 0.0f, 0.0f, 4.0f, 0.0f, 0.0f, 7.0f, 8.0f, 0.0f};
  const float *py = y.AsFloat();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "i=" << i;
  }
}

TEST(KernelClass, TriluExtremeDiagonalOffsets) {
  const KernelContext ctx{DefaultOpset(14)};
  onnx_kernels::kernel::Trilu trilu{ctx};
  const Tensor x = Tensor::FromInt64("", {2, 3}, {1, 2, 3, 4, 5, 6});
  const std::vector<int64_t> all{1, 2, 3, 4, 5, 6};
  const std::vector<int64_t> zeros(6, 0);
  const auto check = [&](int64_t offset, int64_t upper, const std::vector<int64_t> &expected) {
    SCOPED_TRACE(::testing::Message() << "k=" << offset << ", upper=" << upper);
    const Tensor k = Tensor::FromInt64("", {}, {offset});
    onnx_kernels::kernel::Trilu::Attributes attrs;
    attrs.upper = upper;
    const Tensor y = trilu(x, &k, attrs);
    ASSERT_EQ(y.shape, x.shape);
    ASSERT_EQ(y.data_type, x.data_type);
    const int64_t *values = y.AsInt64();
    EXPECT_EQ(std::vector<int64_t>(values, values + expected.size()), expected);
  };
  check(std::numeric_limits<int64_t>::min(), 1, all);
  check(std::numeric_limits<int64_t>::min(), 0, zeros);
  check(std::numeric_limits<int64_t>::max(), 1, zeros);
  check(std::numeric_limits<int64_t>::max(), 0, all);
  check(1, 1, {0, 2, 3, 0, 0, 6});
  check(1, 0, {1, 2, 0, 4, 5, 6});
}

TEST(KernelClass, TriluBatchedAppliesPerMatrix) {
  const KernelContext ctx{DefaultOpset(14)};
  onnx_kernels::kernel::Trilu trilu{ctx};
  // Two 2x2 matrices stacked along a leading batch dim.
  Tensor x = Tensor::FromFloat("", {2, 2, 2}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
  onnx_kernels::kernel::Trilu::Attributes attrs;
  Tensor y = trilu(x, /*k=*/nullptr, attrs);
  const std::vector<float> expected{1.f, 2.f, 0.f, 4.f, 5.f, 6.f, 0.f, 8.f};
  const float *py = y.AsFloat();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "i=" << i;
  }
}

TEST(KernelClass, TriluRejectsRankLessThanTwo) {
  const KernelContext ctx{DefaultOpset(14)};
  onnx_kernels::kernel::Trilu trilu{ctx};
  Tensor x = Tensor::FromFloat("", {3}, {1.f, 2.f, 3.f});
  onnx_kernels::kernel::Trilu::Attributes attrs;
  EXPECT_THROW((void)trilu(x, /*k=*/nullptr, attrs), std::invalid_argument);
}

TEST(KernelClass, TriluRejectsNonInt64K) {
  const KernelContext ctx{DefaultOpset(14)};
  onnx_kernels::kernel::Trilu trilu{ctx};
  Tensor x = Tensor::FromFloat("", {2, 2}, {1.f, 2.f, 3.f, 4.f});
  Tensor k = Tensor::FromInt32("", {}, {1});
  onnx_kernels::kernel::Trilu::Attributes attrs;
  EXPECT_THROW((void)trilu(x, &k, attrs), std::invalid_argument);
}

// ---------------------------------------------------------------------------
// TensorScatter (opset 24).
// ---------------------------------------------------------------------------

TEST(KernelClass, TensorScatterLinearWritesUpdateSlices) {
  const KernelContext ctx{DefaultOpset(24)};
  onnx_kernels::kernel::TensorScatter ts{ctx};
  // past_cache shape (2,1,4,5); update (2,1,1,5); write_indices=[1,2].
  Tensor past = Tensor::FromFloat("", {2, 1, 4, 5},
                                  {1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 8, 7, 6, 5, 4, 4, 3, 2, 1, 0,
                                   1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 8, 7, 6, 5, 4, 4, 3, 2, 1, 0});
  Tensor update = Tensor::FromFloat("", {2, 1, 1, 5}, {5, 5, 5, 5, 5, 1, 1, 1, 1, 1});
  Tensor write = Tensor::FromInt64("", {2}, {1, 2});
  onnx_kernels::kernel::TensorScatter::Attributes attrs;
  Tensor y = ts(past, update, &write, attrs);
  ASSERT_EQ(y.shape, past.shape);
  const float *py = y.AsFloat();
  // Batch 0: row 1 -> [5,5,5,5,5]. Batch 1: row 2 -> [1,1,1,1,1].
  const std::vector<float> expected{1, 2, 3, 4, 5, 5, 5, 5, 5, 5, 8, 7, 6, 5, 4, 4, 3, 2, 1, 0,
                                    1, 2, 3, 4, 5, 5, 6, 7, 8, 9, 1, 1, 1, 1, 1, 4, 3, 2, 1, 0};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "i=" << i;
  }
}

TEST(KernelClass, TensorScatterCircularWrapsWriteIndex) {
  const KernelContext ctx{DefaultOpset(24)};
  onnx_kernels::kernel::TensorScatter ts{ctx};
  // Single-batch (1,4) where update length 2 starts at index 3 and wraps to 0.
  Tensor past = Tensor::FromFloat("", {1, 4}, {0, 0, 0, 0});
  Tensor update = Tensor::FromFloat("", {1, 2}, {1, 2});
  Tensor write = Tensor::FromInt64("", {1}, {3});
  onnx_kernels::kernel::TensorScatter::Attributes attrs;
  attrs.axis = 1;
  attrs.mode = "circular";
  Tensor y = ts(past, update, &write, attrs);
  const float *py = y.AsFloat();
  // index 3 := 1 then (3+1) % 4 == 0 := 2.
  const std::vector<float> expected{2, 0, 0, 1};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "i=" << i;
  }
}

TEST(KernelClass, TensorScatterCircularPreservesPrefixCoordinates) {
  const KernelContext ctx{DefaultOpset(24)};
  onnx_kernels::kernel::TensorScatter ts{ctx};
  Tensor past = Tensor::FromFloat("", {5, 4, 1}, std::vector<float>(20, -1.0f));
  Tensor update = Tensor::FromFloat("", {5, 1, 1}, {1, 2, 3, 4, 5});
  Tensor write = Tensor::FromInt64("", {5}, {0, 0, 0, 0, 0});
  onnx_kernels::kernel::TensorScatter::Attributes attrs;
  attrs.axis = 1;
  attrs.mode = "circular";

  Tensor y = ts(past, update, &write, attrs);

  const float *py = y.AsFloat();
  for (int64_t batch = 0; batch < 5; ++batch) {
    EXPECT_FLOAT_EQ(py[batch * 4], static_cast<float>(batch + 1));
  }
}

TEST(KernelClass, TensorScatterDefaultsWriteIndicesToZero) {
  const KernelContext ctx{DefaultOpset(24)};
  onnx_kernels::kernel::TensorScatter ts{ctx};
  Tensor past = Tensor::FromFloat("", {2, 3}, {0, 0, 0, 0, 0, 0});
  Tensor update = Tensor::FromFloat("", {2, 1}, {7, 9});
  onnx_kernels::kernel::TensorScatter::Attributes attrs;
  attrs.axis = 1;
  Tensor y = ts(past, update, /*write_indices=*/nullptr, attrs);
  const float *py = y.AsFloat();
  // write_indices defaults to all zeros, so update goes into column 0.
  const std::vector<float> expected{7, 0, 0, 9, 0, 0};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "i=" << i;
  }
}

TEST(KernelClass, TensorScatterRejectsOutOfRangeLinearIndex) {
  const KernelContext ctx{DefaultOpset(24)};
  onnx_kernels::kernel::TensorScatter ts{ctx};
  Tensor past = Tensor::FromFloat("", {1, 4}, {0, 0, 0, 0});
  Tensor update = Tensor::FromFloat("", {1, 2}, {1, 2});
  Tensor write = Tensor::FromInt64("", {1}, {3}); // 3+2 > 4 in linear mode.
  onnx_kernels::kernel::TensorScatter::Attributes attrs;
  attrs.axis = 1;
  EXPECT_THROW((void)ts(past, update, &write, attrs), std::invalid_argument);
}

TEST(KernelClass, TensorScatterRejectsAxisOnBatchDim) {
  const KernelContext ctx{DefaultOpset(24)};
  onnx_kernels::kernel::TensorScatter ts{ctx};
  Tensor past = Tensor::FromFloat("", {2, 3}, {0, 0, 0, 0, 0, 0});
  Tensor update = Tensor::FromFloat("", {1, 3}, {1, 2, 3});
  onnx_kernels::kernel::TensorScatter::Attributes attrs;
  attrs.axis = 0; // batch axis is forbidden.
  EXPECT_THROW((void)ts(past, update, /*write_indices=*/nullptr, attrs), std::invalid_argument);
}

// Exercises the ``write_indices`` scratch buffer through the ``KernelContext``
// allocator (instead of inline ``std::vector`` storage), covering both the
// provided-indices and the defaulted-to-zero code paths.
TEST(KernelClass, TensorScatterUsesAllocatorWhenContextHasOne) {
  SimpleRawBufferAllocator alloc(16);
  const KernelContext ctx(DefaultOpset(24), &alloc);
  onnx_kernels::kernel::TensorScatter ts{ctx};

  // With explicit write_indices: values are read into the allocator buffer.
  Tensor past = Tensor::FromFloat("", {2, 3}, {0, 0, 0, 0, 0, 0});
  Tensor update = Tensor::FromFloat("", {2, 1}, {7, 9});
  Tensor write = Tensor::FromInt64("", {2}, {1, 2});
  onnx_kernels::kernel::TensorScatter::Attributes attrs;
  attrs.axis = 1;
  Tensor y = ts(past, update, &write, attrs);
  const float *py = y.AsFloat();
  const std::vector<float> expected{0, 7, 0, 0, 0, 9};
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "i=" << i;
  }
  // The scratch buffer is released before returning, so nothing leaks.
  EXPECT_EQ(alloc.allocated_count(), 0u);

  // Without write_indices: the allocator buffer must be zero-filled so updates
  // land in column 0.
  Tensor y0 = ts(past, update, /*write_indices=*/nullptr, attrs);
  const float *py0 = y0.AsFloat();
  const std::vector<float> expected0{7, 0, 0, 9, 0, 0};
  for (std::size_t i = 0; i < expected0.size(); ++i) {
    EXPECT_FLOAT_EQ(py0[i], expected0[i]) << "i=" << i;
  }
  EXPECT_EQ(alloc.allocated_count(), 0u);
}

// ---------------------------------------------------------------------------
// ReverseSequence kernel tests
// ---------------------------------------------------------------------------

TEST(KernelClass, ReverseSequenceTimeAxisMatchesSpecExample1) {
  const KernelContext ctx{DefaultOpset(10)};
  onnx_kernels::kernel::ReverseSequence rs{ctx};
  // Spec example 1: 4x4 with time_axis=0, batch_axis=1.
  Tensor x = Tensor::FromFloat("", {4, 4},
                               {0.0f, 4.0f, 8.0f, 12.0f, 1.0f, 5.0f, 9.0f, 13.0f, 2.0f, 6.0f, 10.0f,
                                14.0f, 3.0f, 7.0f, 11.0f, 15.0f});
  Tensor seq = Tensor::FromInt64("", {4}, {4, 3, 2, 1});
  onnx_kernels::kernel::ReverseSequence::Attributes attrs;
  attrs.time_axis = 0;
  attrs.batch_axis = 1;
  Tensor y = rs(x, seq, attrs);
  const std::vector<float> expected{3.0f, 6.0f, 9.0f,  12.0f, 2.0f, 5.0f, 8.0f,  13.0f,
                                    1.0f, 4.0f, 10.0f, 14.0f, 0.0f, 7.0f, 11.0f, 15.0f};
  const float *py = y.AsFloat();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "i=" << i;
  }
}

TEST(KernelClass, ReverseSequenceBatchAxisMatchesSpecExample2) {
  const KernelContext ctx{DefaultOpset(10)};
  onnx_kernels::kernel::ReverseSequence rs{ctx};
  // Spec example 2: 4x4 with time_axis=1, batch_axis=0.
  Tensor x = Tensor::FromFloat("", {4, 4},
                               {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f,
                                11.0f, 12.0f, 13.0f, 14.0f, 15.0f});
  Tensor seq = Tensor::FromInt64("", {4}, {1, 2, 3, 4});
  onnx_kernels::kernel::ReverseSequence::Attributes attrs;
  attrs.time_axis = 1;
  attrs.batch_axis = 0;
  Tensor y = rs(x, seq, attrs);
  const std::vector<float> expected{0.0f,  1.0f, 2.0f, 3.0f,  5.0f,  4.0f,  6.0f,  7.0f,
                                    10.0f, 9.0f, 8.0f, 11.0f, 15.0f, 14.0f, 13.0f, 12.0f};
  const float *py = y.AsFloat();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "i=" << i;
  }
}

TEST(KernelClass, ReverseSequenceRank3CopiesInnerDimension) {
  const KernelContext ctx{DefaultOpset(10)};
  onnx_kernels::kernel::ReverseSequence rs{ctx};
  // shape [3 (time), 2 (batch), 2 (inner)] with sequence_lens=[3,1].
  Tensor x = Tensor::FromFloat("", {3, 2, 2},
                               {0.f, 1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f});
  Tensor seq = Tensor::FromInt64("", {2}, {3, 1});
  onnx_kernels::kernel::ReverseSequence::Attributes attrs;
  attrs.time_axis = 0;
  attrs.batch_axis = 1;
  Tensor y = rs(x, seq, attrs);
  // batch 0: full reverse along time -> (t=0:{8,9}, t=1:{4,5}, t=2:{0,1})
  // batch 1: only first 1 element reversed (identity) -> (t=0:{2,3}, t=1:{6,7}, t=2:{10,11})
  const std::vector<float> expected{8.f, 9.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 0.f, 1.f, 10.f, 11.f};
  const float *py = y.AsFloat();
  for (std::size_t i = 0; i < expected.size(); ++i) {
    EXPECT_FLOAT_EQ(py[i], expected[i]) << "i=" << i;
  }
}

TEST(KernelClass, ReverseSequenceRejectsRankLessThanTwo) {
  const KernelContext ctx{DefaultOpset(10)};
  onnx_kernels::kernel::ReverseSequence rs{ctx};
  Tensor x = Tensor::FromFloat("", {3}, {1.f, 2.f, 3.f});
  Tensor seq = Tensor::FromInt64("", {3}, {1, 1, 1});
  onnx_kernels::kernel::ReverseSequence::Attributes attrs;
  EXPECT_THROW((void)rs(x, seq, attrs), std::invalid_argument);
}

TEST(KernelClass, ReverseSequenceRejectsNonInt64SequenceLens) {
  const KernelContext ctx{DefaultOpset(10)};
  onnx_kernels::kernel::ReverseSequence rs{ctx};
  Tensor x = Tensor::FromFloat("", {2, 2}, {1.f, 2.f, 3.f, 4.f});
  Tensor seq = Tensor::FromInt32("", {2}, {2, 1});
  onnx_kernels::kernel::ReverseSequence::Attributes attrs;
  EXPECT_THROW((void)rs(x, seq, attrs), std::invalid_argument);
}

TEST(KernelClass, ReverseSequenceRejectsAxesEqual) {
  const KernelContext ctx{DefaultOpset(10)};
  onnx_kernels::kernel::ReverseSequence rs{ctx};
  Tensor x = Tensor::FromFloat("", {2, 2}, {1.f, 2.f, 3.f, 4.f});
  Tensor seq = Tensor::FromInt64("", {2}, {2, 1});
  onnx_kernels::kernel::ReverseSequence::Attributes attrs;
  attrs.time_axis = 0;
  attrs.batch_axis = 0;
  EXPECT_THROW((void)rs(x, seq, attrs), std::invalid_argument);
}

TEST(KernelClass, SplitClassEqualPartsByNumOutputs) {
  const KernelContext ctx{DefaultOpset(18)};
  onnx_kernels::kernel::Split split{ctx};
  Tensor x = Tensor::FromFloat("", {6}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f});
  std::vector<Tensor> outs = split(x, /*axis=*/0, /*split=*/{}, /*num_outputs=*/3);
  ASSERT_EQ(outs.size(), 3u);
  EXPECT_EQ(outs[0].shape, (std::vector<int64_t>{2}));
  EXPECT_FLOAT_EQ(outs[0].AsFloat()[0], 1.f);
  EXPECT_FLOAT_EQ(outs[1].AsFloat()[1], 4.f);
  EXPECT_FLOAT_EQ(outs[2].AsFloat()[1], 6.f);
}

TEST(KernelClass, SplitClassVariablePartsBySplitSizes) {
  const KernelContext ctx{DefaultOpset(18)};
  onnx_kernels::kernel::Split split{ctx};
  Tensor x = Tensor::FromFloat("", {2, 6},
                               {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f, 9.f, 10.f, 11.f, 12.f});
  std::vector<Tensor> outs = split(x, /*axis=*/1, /*split=*/{2, 4}, /*num_outputs=*/0);
  ASSERT_EQ(outs.size(), 2u);
  EXPECT_EQ(outs[0].shape, (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(outs[1].shape, (std::vector<int64_t>{2, 4}));
  // First output row 1: {1,2}; row 2: {7,8}.
  EXPECT_FLOAT_EQ(outs[0].AsFloat()[0], 1.f);
  EXPECT_FLOAT_EQ(outs[0].AsFloat()[3], 8.f);
  // Second output row 1: {3,4,5,6}; row 2: {9,10,11,12}.
  EXPECT_FLOAT_EQ(outs[1].AsFloat()[0], 3.f);
  EXPECT_FLOAT_EQ(outs[1].AsFloat()[7], 12.f);
}

TEST(KernelClass, SplitClassUnevenLastChunkSmaller) {
  const KernelContext ctx{DefaultOpset(18)};
  onnx_kernels::kernel::Split split{ctx};
  Tensor x = Tensor::FromFloat("", {7}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f});
  std::vector<Tensor> outs = split(x, /*axis=*/0, /*split=*/{}, /*num_outputs=*/4);
  ASSERT_EQ(outs.size(), 4u);
  EXPECT_EQ(outs[0].shape, (std::vector<int64_t>{2}));
  EXPECT_EQ(outs[1].shape, (std::vector<int64_t>{2}));
  EXPECT_EQ(outs[2].shape, (std::vector<int64_t>{2}));
  EXPECT_EQ(outs[3].shape, (std::vector<int64_t>{1}));
  EXPECT_FLOAT_EQ(outs[3].AsFloat()[0], 7.f);
}

TEST(KernelClass, SplitClassNegativeAxis) {
  const KernelContext ctx{DefaultOpset(18)};
  onnx_kernels::kernel::Split split{ctx};
  Tensor x = Tensor::FromFloat("", {2, 4}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f, 7.f, 8.f});
  std::vector<Tensor> outs = split(x, /*axis=*/-1, /*split=*/{}, /*num_outputs=*/2);
  ASSERT_EQ(outs.size(), 2u);
  EXPECT_EQ(outs[0].shape, (std::vector<int64_t>{2, 2}));
  EXPECT_EQ(outs[1].shape, (std::vector<int64_t>{2, 2}));
  EXPECT_FLOAT_EQ(outs[1].AsFloat()[3], 8.f);
}

TEST(KernelClass, SplitClassRejectsNegativeFinalChunk) {
  const KernelContext ctx{DefaultOpset(18)};
  onnx_kernels::kernel::Split split{ctx};
  // Use zero rows to check split-size validation independently of data copying.
  const Tensor x = Tensor::FromFloat("", {0, 5}, {});
  EXPECT_THROW((void)split(x, /*axis=*/1, /*split=*/{}, /*num_outputs=*/4), std::invalid_argument);
}

TEST(KernelClass, SplitClassAllowsZeroFinalChunk) {
  const KernelContext ctx{DefaultOpset(18)};
  onnx_kernels::kernel::Split split{ctx};
  const Tensor x = Tensor::FromFloat("", {0, 6}, {});
  const auto outs = split(x, /*axis=*/1, /*split=*/{}, /*num_outputs=*/4);
  ASSERT_EQ(outs.size(), 4u);
  EXPECT_EQ(outs[2].shape, (std::vector<int64_t>{0, 2}));
  EXPECT_EQ(outs[3].shape, (std::vector<int64_t>{0, 0}));
}

TEST(KernelClass, SplitClassRejectsBadAxis) {
  const KernelContext ctx{DefaultOpset(18)};
  onnx_kernels::kernel::Split split{ctx};
  Tensor x = Tensor::FromFloat("", {4}, {1.f, 2.f, 3.f, 4.f});
  EXPECT_THROW((void)split(x, /*axis=*/2, /*split=*/{}, /*num_outputs=*/2), std::invalid_argument);
}

TEST(KernelClass, SplitClassRejectsSplitMismatch) {
  const KernelContext ctx{DefaultOpset(18)};
  onnx_kernels::kernel::Split split{ctx};
  Tensor x = Tensor::FromFloat("", {4}, {1.f, 2.f, 3.f, 4.f});
  EXPECT_THROW((void)split(x, /*axis=*/0, /*split=*/{1, 1}, /*num_outputs=*/0),
               std::invalid_argument);
}

// ---------------------------------------------------------------------------
// OneHot kernel tests
// ---------------------------------------------------------------------------

TEST(KernelClass, OneHotDefaultAxisMatchesReference) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::OneHot one_hot{ctx};
  Tensor indices = Tensor::FromInt64("", {3}, {0, 7, 8});
  Tensor depth = Tensor::FromFloat("", {}, {12.0f});
  Tensor values = Tensor::FromInt32("", {2}, {2, 5});
  onnx_kernels::kernel::OneHot::Attributes attrs; // axis = -1
  Tensor y = one_hot(indices, depth, values, attrs);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3, 12}));
  EXPECT_EQ(y.data_type, static_cast<int32_t>(core::runtime::DataType::INT32));
  const int32_t *py = y.AsInt32();
  // Expected rows: position 0, 7, 8 are 5 (on_value); rest 2 (off_value).
  for (int64_t i = 0; i < 3; ++i) {
    const std::vector<int64_t> on_positions{0, 7, 8};
    for (int64_t k = 0; k < 12; ++k) {
      const int32_t expected = (k == on_positions[i]) ? 5 : 2;
      EXPECT_EQ(py[i * 12 + k], expected) << "i=" << i << " k=" << k;
    }
  }
}

TEST(KernelClass, OneHotSelectsExtremeFloatValuesExactly) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::OneHot one_hot{ctx};
  Tensor indices = Tensor::FromInt64("", {2}, {0, 1});
  Tensor depth = Tensor::FromInt64("", {}, {2});
  Tensor values = Tensor::FromFloat("", {2}, {-3e38f, 3e38f});
  Tensor y = one_hot(indices, depth, values, {});
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 2}));
  EXPECT_EQ((std::vector<float>{y.AsFloat(), y.AsFloat() + 4}),
            (std::vector<float>{3e38f, -3e38f, -3e38f, 3e38f}));
}

TEST(KernelClass, OneHotSelectsBooleanValues) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::OneHot one_hot{ctx};
  Tensor indices = Tensor::FromInt64("", {2}, {0, 1});
  Tensor depth = Tensor::FromInt64("", {}, {2});
  Tensor values = Tensor::FromBool("", {2}, {0, 1});
  Tensor y = one_hot(indices, depth, values, {});
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 2}));
  EXPECT_EQ((std::vector<uint8_t>{y.AsBool(), y.AsBool() + 4}), (std::vector<uint8_t>{1, 0, 0, 1}));
}

TEST(KernelClass, OneHotSelectsStringValues) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::OneHot one_hot{ctx};
  Tensor indices = Tensor::FromInt64("", {3}, {0, 1, 2});
  Tensor depth = Tensor::FromInt64("", {}, {2});
  Tensor values = Tensor::FromStrings("", {2}, {"off", "on"});
  Tensor y = one_hot(indices, depth, values, {});
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3, 2}));
  EXPECT_EQ(y.AsStrings(), (std::vector<std::string>{"on", "off", "off", "on", "off", "off"}));

  Tensor preallocated = Tensor::FromStrings("", {3, 2}, {"", "", "", "", "", ""});
  one_hot(indices, depth, values, {}, preallocated);
  EXPECT_EQ(preallocated.AsStrings(), y.AsStrings());
}

TEST(KernelClass, OneHotWithAxisInsertsDimensionAtPosition) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::OneHot one_hot{ctx};
  // indices shape (2, 2), axis = 1 -> output shape (2, 10, 2).
  Tensor indices = Tensor::FromFloat("", {2, 2}, {1.0f, 9.0f, 2.0f, 4.0f});
  Tensor depth = Tensor::FromFloat("", {}, {10.0f});
  Tensor values = Tensor::FromFloat("", {2}, {1.0f, 3.0f});
  onnx_kernels::kernel::OneHot::Attributes attrs;
  attrs.axis = 1;
  Tensor y = one_hot(indices, depth, values, attrs);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 10, 2}));
  const float *py = y.AsFloat();
  // For each (outer, inner) the entry is 3 at the slot corresponding to
  // the (outer, inner) value of ``indices``, otherwise 1.
  const std::vector<std::vector<int64_t>> idx_values{{1, 9}, {2, 4}};
  for (int64_t outer = 0; outer < 2; ++outer) {
    for (int64_t k = 0; k < 10; ++k) {
      for (int64_t inner = 0; inner < 2; ++inner) {
        const float expected = (k == idx_values[outer][inner]) ? 3.0f : 1.0f;
        EXPECT_FLOAT_EQ(py[(outer * 10 + k) * 2 + inner], expected)
            << "outer=" << outer << " k=" << k << " inner=" << inner;
      }
    }
  }
}

TEST(KernelClass, OneHotNegativeIndicesWrapAroundDepth) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::OneHot one_hot{ctx};
  // axis = 1, depth = 10, indices = [0, -7, -8] -> selected slots 0, 3, 2.
  Tensor indices = Tensor::FromInt64("", {3}, {0, -7, -8});
  Tensor depth = Tensor::FromFloat("", {}, {10.0f});
  Tensor values = Tensor::FromFloat("", {2}, {1.0f, 3.0f});
  onnx_kernels::kernel::OneHot::Attributes attrs;
  attrs.axis = 1;
  Tensor y = one_hot(indices, depth, values, attrs);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3, 10}));
  const float *py = y.AsFloat();
  const std::vector<int64_t> selected{0, 3, 2};
  for (int64_t i = 0; i < 3; ++i) {
    for (int64_t k = 0; k < 10; ++k) {
      const float expected = (k == selected[i]) ? 3.0f : 1.0f;
      EXPECT_FLOAT_EQ(py[i * 10 + k], expected) << "i=" << i << " k=" << k;
    }
  }
}

TEST(KernelClass, OneHotOutOfRangeIndicesLeaveOffValue) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::OneHot one_hot{ctx};
  Tensor indices = Tensor::FromInt64("", {2}, {5, 100});
  Tensor depth = Tensor::FromInt64("", {}, {3});
  Tensor values = Tensor::FromFloat("", {2}, {0.0f, 1.0f});
  onnx_kernels::kernel::OneHot::Attributes attrs;
  Tensor y = one_hot(indices, depth, values, attrs);
  ASSERT_EQ(y.shape, (std::vector<int64_t>{2, 3}));
  const float *py = y.AsFloat();
  for (int64_t i = 0; i < 6; ++i) {
    EXPECT_FLOAT_EQ(py[i], 0.0f);
  }
}

// Regression test for onnx/onnx#8113: indices outside [-depth, depth-1]
// must produce an all-off_value row. The previously incorrect behavior
// (np.mod wrapping) would have set on_value at position (index % depth)
// for out-of-range indices such as 5 and -6 with depth=5.
TEST(KernelClass, OneHotOutOfRangeIndicesIncludingNegativeLeaveOffValue) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::OneHot one_hot{ctx};
  // indices 5 (>= depth=5) and -6 (-6+5=-1, still < 0) are out of range;
  // index -1 (-1+5=4) is a valid negative index that maps to position 4.
  Tensor indices = Tensor::FromInt64("", {3}, {5, -6, -1});
  Tensor depth = Tensor::FromFloat("", {}, {5.0f});
  Tensor values = Tensor::FromFloat("", {2}, {1.0f, 3.0f});
  onnx_kernels::kernel::OneHot::Attributes attrs;
  attrs.axis = 1;
  Tensor y = one_hot(indices, depth, values, attrs);
  // Output shape: (3 indices, depth=5) with axis=1 -> (3, 5).
  ASSERT_EQ(y.shape, (std::vector<int64_t>{3, 5}));
  const float *py = y.AsFloat();
  // Row 0 (index 5): all off_value.
  for (int64_t k = 0; k < 5; ++k) {
    EXPECT_FLOAT_EQ(py[0 * 5 + k], 1.0f) << "row=0 k=" << k;
  }
  // Row 1 (index -6): all off_value.
  for (int64_t k = 0; k < 5; ++k) {
    EXPECT_FLOAT_EQ(py[1 * 5 + k], 1.0f) << "row=1 k=" << k;
  }
  // Row 2 (index -1 -> position 4): on_value at k=4, off_value elsewhere.
  for (int64_t k = 0; k < 5; ++k) {
    const float expected = (k == 4) ? 3.0f : 1.0f;
    EXPECT_FLOAT_EQ(py[2 * 5 + k], expected) << "row=2 k=" << k;
  }
}

TEST(KernelClass, OneHotRejectsValuesNotRankOneOfTwo) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::OneHot one_hot{ctx};
  Tensor indices = Tensor::FromInt64("", {2}, {0, 1});
  Tensor depth = Tensor::FromInt64("", {}, {3});
  Tensor bad_values = Tensor::FromFloat("", {3}, {0.0f, 1.0f, 2.0f});
  onnx_kernels::kernel::OneHot::Attributes attrs;
  EXPECT_THROW((void)one_hot(indices, depth, bad_values, attrs), std::invalid_argument);
}

TEST(KernelClass, OneHotRejectsZeroDepth) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::OneHot one_hot{ctx};
  Tensor indices = Tensor::FromInt64("", {2}, {0, 1});
  Tensor depth = Tensor::FromInt64("", {}, {0});
  Tensor values = Tensor::FromFloat("", {2}, {0.0f, 1.0f});
  onnx_kernels::kernel::OneHot::Attributes attrs;
  EXPECT_THROW((void)one_hot(indices, depth, values, attrs), std::invalid_argument);
}

TEST(KernelClass, OneHotRejectsAxisOutOfRange) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::OneHot one_hot{ctx};
  Tensor indices = Tensor::FromInt64("", {2}, {0, 1});
  Tensor depth = Tensor::FromInt64("", {}, {3});
  Tensor values = Tensor::FromFloat("", {2}, {0.0f, 1.0f});
  onnx_kernels::kernel::OneHot::Attributes attrs;
  attrs.axis = 5;
  EXPECT_THROW((void)one_hot(indices, depth, values, attrs), std::invalid_argument);
}

TEST(KernelClass, TransposeParallelPathCopiesContiguousSuffixes) {
  const KernelContext ctx{DefaultOpset(13)};
  Transpose transpose{ctx};
  transpose.Configure(
      {transpose.TuningKey(static_cast<int32_t>(onnx_kernels::DataType::FLOAT)),
       {{std::string(onnx_kernels::tuning::kParallelMinimumElements), int64_t{1}}}});
  core::runtime::ParallelRegionCollector collector(2);
  core::runtime::ParallelRegionCollectorScope collector_scope(&collector);

  std::vector<float> values(2 * 3 * 4);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(i);
  }
  Tensor input = Tensor::FromFloat("", {2, 3, 4}, values);
  Tensor output = transpose(input, {1, 0, 2});

  ASSERT_EQ(output.shape, (std::vector<int64_t>{3, 2, 4}));
  const float *actual = output.AsFloat();
  for (int64_t j = 0; j < 3; ++j) {
    for (int64_t i = 0; i < 2; ++i) {
      for (int64_t k = 0; k < 4; ++k) {
        EXPECT_FLOAT_EQ(actual[(j * 2 + i) * 4 + k], values[(i * 3 + j) * 4 + k]);
      }
    }
  }
  ASSERT_EQ(collector.events().size(), 1u);
  EXPECT_EQ(collector.events()[0].label, "Transpose");
  EXPECT_EQ(collector.events()[0].total_iterations, 6);
}

TEST(KernelClass, TransposeRunUsesConfiguredKernelInstance) {
  const KernelContext ctx{DefaultOpset(13)};
  Transpose transpose{ctx};
  transpose.Configure(
      {transpose.TuningKey(static_cast<int32_t>(onnx_kernels::DataType::FLOAT)),
       {{std::string(onnx_kernels::tuning::kParallelMinimumElements), int64_t{1}}}});
  NodeProto node;
  node.set_op_type("Transpose");
  node.add_input("x");
  node.add_output("y");
  transpose.set_node(node);

  RuntimeContext rt(ctx);
  std::vector<float> values(2 * 3 * 4);
  for (std::size_t i = 0; i < values.size(); ++i) {
    values[i] = static_cast<float>(i);
  }
  rt.Set("x", Tensor::FromFloat("x", {2, 3, 4}, values));
  core::runtime::ParallelRegionCollector collector(2);
  core::runtime::ParallelRegionCollectorScope collector_scope(&collector);

  transpose.Run(rt);

  ASSERT_EQ(rt.Get("y").shape, (std::vector<int64_t>{4, 3, 2}));
  ASSERT_EQ(collector.events().size(), 1u);
  EXPECT_EQ(collector.events()[0].label, "Transpose");
  EXPECT_EQ(collector.events()[0].total_iterations, 24);
}

TEST(KernelClass, TransposeIdentityUsesSingleMemcpyWithoutParallelRegion) {
  const KernelContext ctx{DefaultOpset(13)};
  Transpose transpose{ctx};
  transpose.Configure(
      {transpose.TuningKey(static_cast<int32_t>(onnx_kernels::DataType::FLOAT)),
       {{std::string(onnx_kernels::tuning::kParallelMinimumElements), int64_t{1}}}});
  core::runtime::ParallelRegionCollector collector(2);
  core::runtime::ParallelRegionCollectorScope collector_scope(&collector);

  Tensor input = Tensor::FromFloat("", {2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor output = transpose(input, {0, 1});

  ASSERT_EQ(output.shape, input.shape);
  EXPECT_EQ(std::memcmp(output.bytes(), input.bytes(), input.size_bytes()), 0);
  EXPECT_TRUE(collector.events().empty());
}

// ---------------------------------------------------------------------------
// Compress kernel tests
// ---------------------------------------------------------------------------

TEST(KernelClass, CompressFlattenSelectsElements) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::Compress compress{ctx};
  Tensor input = Tensor::FromFloat("", {2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor condition = Tensor::FromBool("", {5}, {0, 1, 0, 0, 1});
  Tensor output = compress(input, condition, std::nullopt);
  ASSERT_EQ(output.shape, (std::vector<int64_t>{2}));
  const float *py = output.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 2.0f);
  EXPECT_FLOAT_EQ(py[1], 5.0f);
}

TEST(KernelClass, CompressAlongAxisSelectsSlices) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::Compress compress{ctx};
  Tensor input = Tensor::FromFloat("", {3, 2}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor condition = Tensor::FromBool("", {3}, {0, 1, 1});
  Tensor output = compress(input, condition, /*axis=*/0);
  ASSERT_EQ(output.shape, (std::vector<int64_t>{2, 2}));
  const float *py = output.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 3.0f);
  EXPECT_FLOAT_EQ(py[1], 4.0f);
  EXPECT_FLOAT_EQ(py[2], 5.0f);
  EXPECT_FLOAT_EQ(py[3], 6.0f);
}

// Ensures the allocating overload draws its single output buffer from the
// runtime allocator and does not allocate any additional scratch storage
// outside it (the selection is computed without a std::vector temporary).
TEST(KernelClass, CompressUsesAllocatorWithoutScratch) {
  const KernelContext ctx{DefaultOpset(11)};
  onnx_kernels::kernel::Compress compress{ctx};
  Tensor input = Tensor::FromFloat("", {2, 3}, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});
  Tensor condition = Tensor::FromBool("", {2}, {1, 0});

  SimpleRawBufferAllocator alloc(1);
  RuntimeContext rt(core::runtime::RuntimeContextOptions{.allocator = &alloc});

  Tensor output = compress(input, condition, /*axis=*/0, &rt);
  EXPECT_TRUE(output.has_allocation());
  // Only the output buffer is drawn from the allocator; no scratch buffers.
  EXPECT_EQ(alloc.allocated_count(), 1u);
  ASSERT_EQ(output.shape, (std::vector<int64_t>{1, 3}));
  const float *py = output.AsFloat();
  EXPECT_FLOAT_EQ(py[0], 1.0f);
  EXPECT_FLOAT_EQ(py[1], 2.0f);
  EXPECT_FLOAT_EQ(py[2], 3.0f);
}

} // namespace Test
