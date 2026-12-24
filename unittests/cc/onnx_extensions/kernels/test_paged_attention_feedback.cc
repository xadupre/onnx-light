// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/persistent_value_state.h"
#include "onnx_extensions/kernels/kernels/nn/include_nn_kernels.h"
#include <gtest/gtest.h>

using namespace ONNX_LIGHT_NAMESPACE;
using namespace ONNX_LIGHT_NAMESPACE::core::runtime;
using ONNX_LIGHT_NAMESPACE::onnx_kernels::kernel::PagedAttention;

namespace {

TypeProto FeedType() {
  TypeProto type;
  type.mutable_tensor_type()->set_elem_type(DataType::FLOAT);
  for (int64_t dimension : {1, 1, 1, 2})
    type.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(dimension);
  return type;
}

ModelProto PagedModel(bool gate = false, int64_t max_tokens = 8) {
  ModelProto model;
  model.set_ir_version(10);
  auto *opset = model.add_opset_import();
  opset->set_domain("ai.rt");
  opset->set_version(1);
  if (gate) {
    opset = model.add_opset_import();
    opset->set_domain("onnx_light");
    opset->set_version(1);
  }
  auto *graph = model.mutable_graph();
  graph->set_name("paged_feedback");
  for (const auto &name : {"Q", "K", "V", "past"}) {
    auto *input = graph->add_input();
    input->set_name(name);
    if (std::string(name) == "past")
      input->mutable_type()->mutable_struct_type();
    else
      *input->mutable_type() = FeedType();
  }
  for (const auto &name : {"Y", "present"}) {
    auto *output = graph->add_output();
    output->set_name(name);
    if (std::string(name) == "present")
      output->mutable_type()->mutable_struct_type();
    else
      *output->mutable_type() = FeedType();
  }
  auto *node = graph->add_node();
  node->set_domain("ai.rt");
  node->set_op_type("PagedAttention");
  for (const auto &name : {"Q", "K", "V", "past"})
    node->add_input(name);
  for (const auto &name : {"Y", "present"})
    node->add_output(name);
  for (const auto &[name, value] : std::vector<std::pair<std::string, int64_t>>{
           {"block_size", 2}, {"max_tokens", max_tokens}}) {
    auto *attribute = node->add_attribute();
    attribute->set_name(name);
    attribute->set_type(AttributeProto::INT);
    attribute->set_i(value);
  }
  auto *binding = graph->add_persistent_bindings();
  binding->set_input_name("past");
  binding->set_output_name("present");
  if (gate) {
    auto *check = graph->add_node();
    check->set_domain("onnx_light");
    check->set_op_type("Gate");
    check->add_input("present");
    check->add_output("gate");
    auto *output = graph->add_output();
    output->set_name("gate");
    *output->mutable_type() = FeedType();
  }
  return model;
}

void RegisterPaged(RuntimeContext &context, PagedAttention::FormatSelector format_selector = {}) {
  if (!format_selector)
    format_selector = [](const Tensor &, const Tensor &, int64_t) {
      return PagedAttention::Formats{{DataType::INT4, 0.25f, 0}, {DataType::INT8, 0.25f, 0}};
    };
  context.RegisterKernelFn("ai.rt", "PagedAttention", core::symbolic::Device::kCPU,
                           [format_selector = std::move(format_selector)](
                               const NodeProto &node, RuntimeContext &,
                               const KernelContext &kernel_context) -> std::unique_ptr<KernelBase> {
                             auto kernel =
                                 std::make_unique<PagedAttention>(kernel_context, format_selector);
                             kernel->set_node(node);
                             return kernel;
                           });
}

RuntimeValueMap Feeds(float token) {
  RuntimeValueMap feeds;
  for (const auto &name : {"Q", "K", "V"})
    feeds.emplace(name, RuntimeValue(Tensor::FromFloat({1, 1, 1, 2}, {token, -token})));
  return feeds;
}

const RuntimeSequence &Blocks(const RuntimeValue &cache) {
  return cache.fields.at("blocks").elements;
}

const EncodedValueProto *Key(const RuntimeValue &cache, size_t index = 0) {
  return Blocks(cache).at(index).fields.at("key").encoded.get();
}

std::string Payload(const EncodedValueProto &value) {
  return {reinterpret_cast<const char *>(value.raw_data().data()), value.raw_data().size()};
}

TensorProto::DataType StorageType(const EncodedValueProto &value) {
  return StructTypeCatalogue().ValidateEncodedValue(value).storage_type;
}

} // namespace

TEST(PagedAttentionFeedback, SerializedCacheInitializerResumesAttention) {
  auto model = PagedModel();
  RuntimeContext original_context;
  RegisterPaged(original_context);
  RuntimeSession original_session(model, {{"past", PagedAttention::EmptyCache()}});
  PersistentValueState &original = original_session.persistent_state();
  original_session.Run(original_context, Feeds(1));
  auto initial = original.Values().at("past").ToPagedCache("past");
  ASSERT_EQ(initial.blocks_size(), 1);
  EXPECT_TRUE(initial.blocks(0).has_encoded_key());
  EXPECT_TRUE(initial.blocks(0).has_encoded_value());
  auto restored_model = model;
  *restored_model.mutable_graph()->add_extended_initializer()->mutable_paged_cache() = initial;
  ModelProto parsed;
  ASSERT_TRUE(parsed.ParseFromString(restored_model.SerializeAsString()));
  EXPECT_NO_THROW(VerifyModel(parsed));
  RuntimeContext restored_context;
  RegisterPaged(restored_context);
  auto restored_session = std::make_unique<RuntimeSession>(parsed, RuntimeValueMap{});
  PersistentValueState &restored = restored_session->persistent_state();
  auto expected = original_session.Run(original_context, Feeds(2));
  auto actual = restored_session->Run(restored_context, Feeds(2));
  ASSERT_EQ(actual.at("Y").tensor.size_bytes(), expected.at("Y").tensor.size_bytes());
  for (size_t i = 0; i < actual.at("Y").tensor.size_bytes() / sizeof(float); ++i)
    EXPECT_FLOAT_EQ(actual.at("Y").tensor.AsFloat()[i], expected.at("Y").tensor.AsFloat()[i]);
  EXPECT_TRUE(actual.at("present").ToPagedCache().Equals(expected.at("present").ToPagedCache()));
  restored.Reset({});
  EXPECT_EQ(restored.Values().at("past").ToPagedCache().blocks_size(), 1);
  auto snapshot = actual.at("present").ToPagedCache();
  restored_session.reset();
  auto value = RuntimeValue::FromPagedCache(std::move(snapshot));
  EXPECT_EQ(Blocks(value).size(), 2u);
}

TEST(PagedAttentionFeedback, PublishesOwnersWithoutChangingModelOrPriorPartialBlocks) {
  ModelProto model = PagedModel();
  VerifyModel(model);
  const auto original = model.SerializeAsString();
  RuntimeContext context(KernelContext(DefaultOpset(23)),
                         RuntimeContextOptions{.events_enabled = true});
  RegisterPaged(context);
  RuntimeSession state_session(model, {{"past", PagedAttention::EmptyCache()}});
  PersistentValueState &state = state_session.persistent_state();
  auto first = state_session.Run(context, Feeds(1));
  ASSERT_EQ(Blocks(first.at("present")).size(), 1u);
  const auto *key = Key(first.at("present"));
  const auto payload = Payload(*key);
  EXPECT_EQ(StorageType(*key), DataType::INT4);
  EXPECT_EQ(StorageType(Blocks(first.at("present"))[0].fields.at("value").Encoded()),
            DataType::INT8);
  EXPECT_EQ(Key(state.Values().at("past")), key);
  auto second = state_session.Run(context, Feeds(2));
  EXPECT_EQ(Blocks(second.at("present")).size(), 2u);
  EXPECT_EQ(Key(second.at("present")), key);
  EXPECT_EQ(Payload(*Key(first.at("present"))), payload);
  EXPECT_EQ(Blocks(first.at("present")).size(), 1u);
  EXPECT_EQ(Blocks(second.at("present"))[1].fields.at("start").tensor.AsInt64()[0], 1);
  EXPECT_EQ(Blocks(second.at("present"))[0].fields.at("length").tensor.AsInt64()[0], 1);
  for (const auto &event : context.events())
    EXPECT_EQ(event.storage_prefix_copied_bytes, 0u);
  EXPECT_EQ(model.SerializeAsString(), original);
}

TEST(PagedAttentionFeedback, NativePublicationReplacesOtherValueKinds) {
  const auto model = PagedModel();
  RuntimeContext context;
  for (auto &[name, value] : Feeds(1))
    context.PutValue(name, std::move(value));
  context.PutValue("past", PagedAttention::EmptyCache());
  context.Put("present", Tensor::FromFloat({1}, {0}));
  PagedAttention kernel(context.kernel_ctx());
  kernel.set_node(model.graph().node(0));
  kernel.Run(context);
  EXPECT_FALSE(context.Has("present"));
  ASSERT_EQ(context.HasStructuredValue("present"), 1u);
  EXPECT_EQ(Blocks(context.GetValue("present")).size(), 1u);
}

TEST(PagedAttentionFeedback, KernelSelectsFormatsForEachExecution) {
  const auto model = PagedModel();
  RuntimeContext context;
  RegisterPaged(context, [](const Tensor &, const Tensor &, int64_t past_length) {
    if (past_length == 0)
      return PagedAttention::Formats{{DataType::INT4, 0.25f, 0}, {DataType::INT8, 0.25f, 0}};
    return PagedAttention::Formats{{DataType::INT8, 0.25f, 0}, {DataType::UINT4, 0.25f, 8}};
  });
  RuntimeSession state_session(model, {{"past", PagedAttention::EmptyCache()}});
  const auto first = state_session.Run(context, Feeds(1));
  ASSERT_EQ(Blocks(first.at("present")).size(), 1u);
  EXPECT_EQ(StorageType(Blocks(first.at("present"))[0].fields.at("key").Encoded()), DataType::INT4);
  EXPECT_EQ(StorageType(Blocks(first.at("present"))[0].fields.at("value").Encoded()),
            DataType::INT8);
  const auto second = state_session.Run(context, Feeds(2));
  ASSERT_EQ(Blocks(second.at("present")).size(), 2u);
  EXPECT_EQ(StorageType(Blocks(second.at("present"))[0].fields.at("key").Encoded()),
            DataType::INT4);
  EXPECT_EQ(StorageType(Blocks(second.at("present"))[1].fields.at("key").Encoded()),
            DataType::INT8);
  EXPECT_EQ(StorageType(Blocks(second.at("present"))[1].fields.at("value").Encoded()),
            DataType::UINT4);
}

TEST(PagedAttentionFeedback, QuantizedFormatsMatchUnquantizedReferenceWithinFixtureTolerance) {
  for (int32_t storage : {DataType::INT8, DataType::UINT8, DataType::INT4, DataType::UINT4}) {
    SCOPED_TRACE(storage);
    const bool four_bit = storage == DataType::INT4 || storage == DataType::UINT4;
    const float scale = four_bit ? 0.25f : 0.01f;
    const int64_t zero = storage == DataType::UINT4 ? 8 : storage == DataType::UINT8 ? 128 : 0;
    ModelProto model = PagedModel();
    RuntimeContext context(KernelContext(DefaultOpset(23)));
    RegisterPaged(context, [storage, scale, zero](const Tensor &, const Tensor &, int64_t) {
      return PagedAttention::Formats{{storage, scale, static_cast<int32_t>(zero)},
                                     {storage, scale, static_cast<int32_t>(zero)}};
    });
    RuntimeSession state_session(model, {{"past", PagedAttention::EmptyCache()}});
    onnx_kernels::kernel::Attention reference(context.kernel_ctx());
    onnx_kernels::kernel::Attention::Attributes attributes;
    attributes.is_causal = true;
    Tensor key = Tensor::FromFloat({1, 1, 0, 2}, {});
    Tensor value = Tensor::FromFloat({1, 1, 0, 2}, {});
    for (int step = 1; step <= 4; ++step) {
      auto feeds = Feeds(0.173f * step);
      auto expected = reference(feeds.at("Q").tensor, feeds.at("K").tensor, feeds.at("V").tensor,
                                attributes, nullptr, &key, &value);
      const auto actual = state_session.Run(context, feeds);
      for (size_t i = 0; i < 2; ++i)
        EXPECT_NEAR(actual.at("Y").tensor.AsFloat()[i], expected.Y.AsFloat()[i],
                    four_bit ? 0.15f : 0.01f);
      key = std::move(expected.present_key);
      value = std::move(expected.present_value);
    }
  }
}

TEST(PagedAttentionFeedback, CancellationAndFailureNeverPublishAppendedBlocks) {
  for (bool cancel : {false, true}) {
    SCOPED_TRACE(cancel);
    ModelProto model = PagedModel(true);
    RuntimeContext context(KernelContext(DefaultOpset(23)));
    RegisterPaged(context);
    TaskCompletion completion(TaskId{1});
    bool fail = false;
    RuntimeValue leaked;
    context.RegisterCustomKernel("onnx_light", "Gate",
                                 [&](const NodeProto &node, RuntimeContext &rt) {
                                   if (fail) {
                                     leaked = rt.GetValue("present").BorrowView();
                                     if (cancel)
                                       completion.Cancel();
                                     else
                                       throw std::invalid_argument("failure after paged append");
                                   }
                                   rt.Put(node.output(0), Tensor::FromFloat({1, 1, 1, 2}, {0, 0}));
                                 });
    RuntimeSession state_session(model, {{"past", PagedAttention::EmptyCache()}});
    PersistentValueState &state = state_session.persistent_state();
    const auto first = state_session.Run(context, Feeds(1));
    const auto *key = Key(first.at("present"));
    fail = true;
    EXPECT_THROW(state_session.Run(context, Feeds(2), cancel ? &completion : nullptr),
                 std::invalid_argument);
    EXPECT_EQ(Blocks(state.Values().at("past")).size(), 1u);
    EXPECT_EQ(Key(state.Values().at("past")), key);
    ASSERT_EQ(Blocks(leaked).size(), 2u);
    const auto *abandoned = Key(leaked, 1);
    fail = false;
    const auto retry = state_session.Run(context, Feeds(3));
    EXPECT_EQ(Key(retry.at("present")), key);
    EXPECT_NE(Key(retry.at("present"), 1), abandoned);
    EXPECT_EQ(Key(leaked, 1), abandoned);
    EXPECT_EQ(Blocks(retry.at("present")).size(), 2u);
  }
}

TEST(PagedAttentionFeedback, CapacityAndIncompatibleConsumerLeaveStateUnchanged) {
  ModelProto model = PagedModel(false, 1);
  RuntimeContext context(KernelContext(DefaultOpset(23)));
  RegisterPaged(context);
  RuntimeSession state_session(model, {{"past", PagedAttention::EmptyCache()}});
  PersistentValueState &state = state_session.persistent_state();
  const auto first = state_session.Run(context, Feeds(1));
  EXPECT_THROW(state_session.Run(context, Feeds(2)), std::invalid_argument);
  EXPECT_EQ(Key(state.Values().at("past")), Key(first.at("present")));
  EXPECT_EQ(Blocks(state.Values().at("past")).size(), 1u);

  ModelProto unsupported = PagedModel();
  unsupported.mutable_graph()->mutable_node(0)->set_op_type("UnregisteredConsumer");
  RuntimeSession other_session(unsupported, {{"past", first.at("present").BorrowView()}});
  PersistentValueState &other = other_session.persistent_state();
  EXPECT_THROW(other_session.Run(context, Feeds(2)), std::invalid_argument);
  EXPECT_EQ(Key(other.Values().at("past")), Key(first.at("present")));

  context.RegisterKernelFn("onnx_light", "UnregisteredConsumer", core::symbolic::Device::kCPU,
                           [](const NodeProto &node, RuntimeContext &,
                              const KernelContext &kernel_context) -> std::unique_ptr<KernelBase> {
                             auto kernel =
                                 std::make_unique<onnx_kernels::kernel::Attention>(kernel_context);
                             kernel->set_node(node);
                             return kernel;
                           });
  RuntimeSession dense_consumer_session(unsupported, {{"past", first.at("present").BorrowView()}});
  PersistentValueState &dense_consumer = dense_consumer_session.persistent_state();
  EXPECT_THROW(dense_consumer_session.Run(context, Feeds(2)), std::invalid_argument);
  EXPECT_EQ(Key(dense_consumer.Values().at("past")), Key(first.at("present")));
}

TEST(PagedAttentionFeedback, ResetDestructionAndRequestIsolationRetainLastLiveOwners) {
  ModelProto model = PagedModel();
  auto arena = IOArena::Create(32);
  SimpleRawBufferAllocator execution(8);
  RuntimeContext context(
      KernelContext(DefaultOpset(23)),
      RuntimeContextOptions{.allocator = &execution, .io_allocator = arena.get()});
  RegisterPaged(context);
  auto first_session = std::make_unique<RuntimeSession>(
      model, RuntimeValueMap{{"past", PagedAttention::EmptyCache()}});
  PersistentValueState &first = first_session->persistent_state();
  auto output = first_session->Run(context, Feeds(1));
  auto shared = first.Values();
  std::weak_ptr<const EncodedValueProto> lifetime =
      Blocks(shared.at("past"))[0].fields.at("key").encoded;
  const auto *original = Key(shared.at("past"));
  auto second_session = std::make_unique<RuntimeSession>(model, shared);
  PersistentValueState &second = second_session->persistent_state();
  output.clear();
  shared.clear();
  auto branch = first_session->Run(context, Feeds(2));
  EXPECT_EQ(Blocks(second.Values().at("past")).size(), 1u);
  EXPECT_EQ(Key(second.Values().at("past")), original);
  auto other = second_session->Run(context, Feeds(3));
  EXPECT_EQ(Key(branch.at("present")), Key(other.at("present")));
  EXPECT_NE(Key(branch.at("present"), 1), Key(other.at("present"), 1));
  first.Reset({{"past", PagedAttention::EmptyCache()}});
  second_session.reset();
  EXPECT_FALSE(lifetime.expired());
  const auto bytes = Payload(*original);
  for (int i = 0; i < 8; ++i) {
    first.Reset({{"past", PagedAttention::EmptyCache()}});
    first_session->Run(context, Feeds(static_cast<float>(i)));
  }
  EXPECT_EQ(Payload(*original), bytes);
  first_session.reset();
  branch.clear();
  EXPECT_FALSE(lifetime.expired());
  other.clear();
  EXPECT_TRUE(lifetime.expired());
}

TEST(PagedAttentionFeedback, GrowableOutputArenaPublishesCompleteCache) {
  ModelProto model = PagedModel();
  auto arena = IOArena::Create(2);
  SimpleRawBufferAllocator execution(8);
  RuntimeContext context(
      KernelContext(DefaultOpset(23)),
      RuntimeContextOptions{.allocator = &execution, .io_allocator = arena.get()});
  RegisterPaged(context);
  RuntimeSession state_session(model, {{"past", PagedAttention::EmptyCache()}});
  PersistentValueState &state = state_session.persistent_state();
  auto first = state_session.Run(context, Feeds(1));
  EXPECT_EQ(Blocks(first.at("present")).size(), 1u);
  EXPECT_EQ(Blocks(state.Values().at("past")).size(), 1u);
  auto second = state_session.Run(context, Feeds(2));
  EXPECT_EQ(Blocks(second.at("present")).size(), 2u);
  EXPECT_EQ(Blocks(state.Values().at("past")).size(), 2u);
  EXPECT_GT(arena->capacity(), 2u);
}

TEST(PagedAttentionFeedback, IntermediateCachesKeepOwnersAcrossArenaRouting) {
  for (int storage :
       {DataType::FLOAT, DataType::INT8, DataType::UINT8, DataType::INT4, DataType::UINT4}) {
    SCOPED_TRACE(storage);
    auto model = PagedModel();
    model.mutable_graph()->mutable_output(1)->set_name("cache_out");
    model.mutable_graph()->mutable_persistent_bindings(0)->set_output_name("cache_out");
    auto *forward = model.mutable_graph()->add_node();
    forward->set_domain("onnx_light");
    forward->set_op_type("Forward");
    forward->add_input("present");
    forward->add_output("cache_out");
    auto *opset = model.add_opset_import();
    opset->set_domain("onnx_light");
    opset->set_version(1);
    VerifyModel(model);
    SimpleRawBufferAllocator execution(8);
    auto arena = IOArena::Create(32);
    RuntimeContext context(
        KernelContext(DefaultOpset(23)),
        RuntimeContextOptions{.allocator = &execution, .io_allocator = arena.get()});
    RegisterPaged(context, [storage](const Tensor &, const Tensor &, int64_t) {
      const bool four_bit = storage == DataType::INT4 || storage == DataType::UINT4;
      const bool is_unsigned = storage == DataType::UINT4 || storage == DataType::UINT8;
      const float scale = storage == DataType::FLOAT ? 1.0f : (four_bit ? 0.25f : 0.01f);
      const int32_t zero = is_unsigned ? (four_bit ? 8 : 128) : 0;
      return PagedAttention::Formats{{storage, scale, zero}, {storage, scale, zero}};
    });
    context.RegisterCustomKernel(
        "onnx_light", "Forward", [](const NodeProto &node, RuntimeContext &rt) {
          rt.PutValue(node.output(0), rt.GetValue(node.input(0)).BorrowView());
        });
    auto state_session = std::make_unique<RuntimeSession>(
        model, RuntimeValueMap{{"past", PagedAttention::EmptyCache()}});
    auto first = state_session->Run(context, Feeds(1));
    auto second = state_session->Run(context, Feeds(2));
    EXPECT_EQ(Blocks(first.at("cache_out")).size(), 1u);
    EXPECT_EQ(Blocks(second.at("cache_out")).size(), 2u);
    EXPECT_EQ(&Blocks(first.at("cache_out"))[0], &Blocks(second.at("cache_out"))[0]);
    auto saved = first.at("cache_out").ToPagedCache().SerializeAsString();
    state_session.reset();
    EXPECT_EQ(first.at("cache_out").ToPagedCache().SerializeAsString(), saved);
  }
}
