// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/runtime/generation.h"
#include "onnx_core/runtime/kernels/float16_promote.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/kernels/value_store.h"
#include "onnx_core/runtime/runtime_session_loader.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_lib/common/scoped_resource.h"
#include "onnx_proto/onnx_helper.h"

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <limits>
#include <random>
#include <set>

using namespace ONNX_LIGHT_NAMESPACE;
using namespace ONNX_LIGHT_NAMESPACE::core::runtime;

namespace {

void PreparationInfo(ValueInfoProto &value, const std::string &name, int32_t type,
                     const std::vector<int64_t> &dimensions) {
  value.set_name(name);
  auto *tensor = value.mutable_type()->mutable_tensor_type();
  tensor->set_elem_type(type);
  for (size_t index = 0; index < dimensions.size(); ++index) {
    auto *dimension = tensor->mutable_shape()->add_dim();
    if (dimensions[index] >= 0)
      dimension->set_dim_value(dimensions[index]);
    else
      dimension->set_dim_param(index == 0          ? "batch"
                               : name == "past"    ? "past_sequence"
                               : name == "present" ? "present_sequence"
                                                   : "sequence");
  }
}

NodeProto &PreparationNode(GraphProto &graph, const std::string &op,
                           const std::vector<std::string> &inputs, const std::string &output) {
  auto &node = *graph.add_node();
  node.set_op_type(op);
  for (const auto &name : inputs)
    node.add_input(name);
  node.add_output(output);
  return node;
}

void PreparationInteger(NodeProto &node, const std::string &name, int64_t value) {
  auto *attribute = node.add_attribute();
  attribute->set_name(name);
  attribute->set_type(AttributeProto::INT);
  attribute->set_i(value);
}

ModelProto PreparationModel(bool persistent = false, int32_t type = TensorProto::FLOAT,
                            bool trailing = false, bool embedded = false) {
  ModelProto model;
  model.set_ir_version(10);
  model.add_opset_import()->set_version(23);
  GraphProto &graph = *model.mutable_graph();
  PreparationInfo(*graph.add_input(), embedded ? "inputs_embeds" : "input_ids",
                  embedded ? TensorProto::FLOAT : TensorProto::INT64,
                  embedded ? std::vector<int64_t>{-1, -1, 4} : std::vector<int64_t>{-1, -1});
  PreparationInfo(*graph.add_input(), "attention_mask", TensorProto::INT64, {-1, -1});
  if (persistent) {
    graph.mutable_input(1)
        ->mutable_type()
        ->mutable_tensor_type()
        ->mutable_shape()
        ->mutable_dim(1)
        ->set_dim_param("total_sequence");
  }
  PreparationInfo(*graph.add_output(), "logits", trailing ? TensorProto::FLOAT : type, {-1, -1, 4});
  std::vector<float> embedding(16, 0), projection(16, 0);
  for (size_t index = 0; index < 4; ++index) {
    embedding[index * 4 + index] = 1;
    projection[index * 4 + (index + 1) % 4] = 2;
  }
  const auto weight = [&](const std::string &name, const std::vector<float> &values) {
    TensorProto &tensor = *graph.add_initializer();
    tensor.set_name(name);
    tensor.set_data_type(TensorProto::FLOAT);
    tensor.add_dims(4);
    tensor.add_dims(4);
    tensor.set_raw_data(
        std::string(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(float)));
  };
  if (!embedded) {
    weight("token_embedding", embedding);
    PreparationNode(graph, "Gather", {"token_embedding", "input_ids"}, "inputs_embeds");
  }
  weight("projection", projection);
  PreparationInfo(*graph.add_output(), "current_shape", TensorProto::INT64, {3});
  PreparationNode(graph, "Shape", {"inputs_embeds"}, "current_shape");
  if (persistent) {
    PreparationInfo(*graph.add_input(), "past", TensorProto::FLOAT, {-1, -1, 4});
    PreparationInfo(*graph.add_output(), "present", TensorProto::FLOAT, {-1, -1, 4});
    PreparationInteger(PreparationNode(graph, "Concat", {"past", "inputs_embeds"}, "present"),
                       "axis", 1);
    PreparationInfo(*graph.add_output(), "cache_shape", TensorProto::INT64, {3});
    PreparationNode(graph, "Shape", {"present"}, "cache_shape");
    auto *binding = graph.add_persistent_bindings();
    binding->set_input_name("past");
    binding->set_output_name("present");
  }
  std::string hidden = "inputs_embeds", rhs = "projection";
  if (type != TensorProto::FLOAT) {
    hidden = "typed_hidden";
    rhs = "typed_projection";
    PreparationInteger(PreparationNode(graph, "Cast", {"inputs_embeds"}, hidden), "to", type);
    PreparationInteger(PreparationNode(graph, "Cast", {"projection"}, rhs), "to", type);
    PreparationInfo(*graph.add_value_info(), rhs, type, {4, 4});
  }
  const std::string head_output = trailing ? "head_logits" : "logits";
  PreparationNode(graph, "MatMul", {hidden, rhs}, head_output);
  if (trailing) {
    PreparationInfo(*graph.add_value_info(), head_output, type, {-1, -1, 4});
    PreparationInteger(PreparationNode(graph, "Cast", {head_output}, "float_logits"), "to",
                       TensorProto::FLOAT);
    PreparationInfo(*graph.add_value_info(), "float_logits", TensorProto::FLOAT, {-1, -1, 4});
    PreparationNode(graph, "Identity", {"float_logits"}, "logits");
  }
  return model;
}

ModelProto PreparationEmbedding() {
  ModelProto model;
  model.set_ir_version(10);
  model.add_opset_import()->set_version(23);
  auto &graph = *model.mutable_graph();
  PreparationInfo(*graph.add_input(), "input_ids", TensorProto::INT64, {-1, -1});
  PreparationInfo(*graph.add_output(), "inputs_embeds", TensorProto::FLOAT, {-1, -1, 4});
  TensorProto &weight = *graph.add_initializer();
  weight.set_name("external_embedding");
  weight.set_data_type(TensorProto::FLOAT);
  weight.add_dims(4);
  weight.add_dims(4);
  for (int index = 0; index < 16; ++index)
    weight.add_float_data(index % 5 == 0 ? 1 : 0);
  PreparationNode(graph, "Gather", {"external_embedding", "input_ids"}, "inputs_embeds");
  return model;
}

std::vector<int64_t> Tokens(const Tensor &tensor) {
  return {tensor.AsInt64(), tensor.AsInt64() + tensor.element_count()};
}

uint64_t StorageTotal(const RuntimeEventLog &events, uint64_t RuntimeEvent::*field) {
  uint64_t total = 0;
  for (const auto &event : events)
    if (event.action == RuntimeEventAction::kPersistentStorage)
      total += event.*field;
  return total;
}

ModelProto PipelineModel(const std::string &operation,
                         const std::vector<std::pair<std::string, int32_t>> &inputs,
                         const std::string &output) {
  ModelProto model;
  model.set_ir_version(10);
  auto *opset = model.add_opset_import();
  opset->set_domain("test.pipeline");
  opset->set_version(1);
  auto *graph = model.mutable_graph();
  auto *node = graph->add_node();
  node->set_domain("test.pipeline");
  node->set_op_type(operation);
  for (const auto &[name, type] : inputs) {
    auto *input = graph->add_input();
    input->set_name(name);
    input->mutable_type()->mutable_tensor_type()->set_elem_type(type);
    node->add_input(name);
  }
  auto *result = graph->add_output();
  result->set_name(output);
  result->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  node->add_output(output);
  return model;
}

PipelineProto MakeGenerationPipeline(ModelProto &&prefill) {
  PipelineProto pipeline;
  *pipeline.mutable_prefill() = std::move(prefill);
  return pipeline;
}

PipelineProto MakeGenerationPipeline(ModelProto &&prefill, ModelProto &&embedding) {
  PipelineProto pipeline = MakeGenerationPipeline(std::move(prefill));
  *pipeline.mutable_embedding() = std::move(embedding);
  return pipeline;
}

ModelProto SamplingModel(const Tensor &scores) {
  ModelProto model;
  model.set_ir_version(10);
  model.add_opset_import()->set_version(23);
  auto *graph = model.mutable_graph();
  auto *input = graph->add_input();
  input->set_name("input_ids");
  input->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::INT64);
  auto *output = graph->add_output();
  output->set_name("logits");
  output->mutable_type()->mutable_tensor_type()->set_elem_type(scores.data_type);
  auto *initializer = graph->add_initializer();
  initializer->set_name("scores");
  initializer->set_data_type(scores.data_type);
  for (int64_t dim : scores.shape)
    initializer->add_dims(dim);
  initializer->set_raw_data(
      std::string(reinterpret_cast<const char *>(scores.bytes()), scores.size_bytes()));
  auto *node = graph->add_node();
  node->set_op_type("Identity");
  node->add_input("scores");
  node->add_output("logits");
  return model;
}

void AddPersistentState(ModelProto &model) {
  GraphProto *graph = model.mutable_graph();
  auto *input = graph->add_input();
  input->set_name("state");
  input->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::INT64);
  input->mutable_type()->mutable_tensor_type()->mutable_shape();
  auto *output = graph->add_output();
  output->CopyFrom(*input);
  output->set_name("next_state");
  graph->mutable_node(0)->add_input("state");
  graph->mutable_node(0)->add_output("next_state");
  auto *binding = graph->add_persistent_bindings();
  binding->set_input_name("state");
  binding->set_output_name("next_state");
}

template <class Callable> std::string InvalidArgumentMessage(Callable &&callable) {
  try {
    callable();
  } catch (const std::invalid_argument &error) {
    return error.what();
  }
  ADD_FAILURE() << "Expected std::invalid_argument.";
  return {};
}

FunctionProto FunctionWithPrivateGraphInitializer(const std::string &name) {
  FunctionProto function;
  function.set_domain("test.pipeline");
  function.set_name(name);
  function.add_input("X");
  function.add_output("Y");
  auto *opset = function.add_opset_import();
  opset->set_domain("test.pipeline");
  opset->set_version(1);
  NodeProto *nested = function.add_node();
  nested->set_domain("test.pipeline");
  nested->set_op_type("UseBody");
  nested->add_input("X");
  nested->add_output("unused");
  AttributeProto *body_attribute = nested->add_attribute();
  body_attribute->set_name("body");
  body_attribute->set_type(AttributeProto::GRAPH);
  TensorProto *weight = body_attribute->mutable_g()->add_initializer();
  weight->set_name("weight");
  weight->set_data_type(TensorProto::FLOAT);
  weight->add_dims(1);
  weight->add_float_data(1);
  NodeProto *output = function.add_node();
  output->set_domain("test.pipeline");
  output->set_op_type("Embed");
  output->add_input("X");
  output->add_output("Y");
  return function;
}

void AddSharedFunctionChain(ModelProto &model, int depth) {
  for (int index = 0; index < depth; ++index) {
    FunctionProto *function = model.add_functions();
    function->set_domain("test.pipeline");
    function->set_name("Shared" + std::to_string(index));
    function->add_input("X");
    function->add_output("Y");
    auto *opset = function->add_opset_import();
    opset->set_domain(index == 0 ? "" : "test.pipeline");
    opset->set_version(index == 0 ? 18 : 1);
    if (index == 0) {
      NodeProto *identity = function->add_node();
      identity->set_op_type("Identity");
      identity->add_input("X");
      identity->add_output("Y");
      continue;
    }
    for (int call = 0; call < 2; ++call) {
      NodeProto *nested = function->add_node();
      nested->set_domain("test.pipeline");
      nested->set_op_type("Shared" + std::to_string(index - 1));
      nested->add_input("X");
      nested->add_output(call == 0 ? "temporary" : "Y");
    }
  }
}

enum class PrivateValueKind {
  kInitializer,
  kEncodedInitializer,
  kPagedCacheInitializer,
  kIntermediate,
  kNestedIntermediate,
};

void AddPrivateValue(GraphProto &graph, PrivateValueKind kind, int variant) {
  constexpr const char *name = "private_collision";
  switch (kind) {
  case PrivateValueKind::kInitializer: {
    TensorProto *initializer = graph.add_initializer();
    initializer->set_name(name);
    initializer->set_data_type(TensorProto::FLOAT);
    initializer->add_dims(variant + 1);
    for (int index = 0; index <= variant; ++index)
      initializer->add_float_data(static_cast<float>(variant + index));
    break;
  }
  case PrivateValueKind::kEncodedInitializer: {
    EncodedValueProto *initializer = graph.add_extended_initializer()->mutable_encoded_value();
    initializer->set_name(name);
    auto *tensor = initializer->mutable_logical_type()->mutable_tensor_type();
    tensor->set_elem_type(TensorProto::FLOAT);
    tensor->mutable_shape()->add_dim()->set_dim_value(variant + 1);
    auto *affine = initializer->mutable_affine();
    affine->set_storage_type(TensorProto::INT8);
    affine->mutable_scale()->set_data_type(TensorProto::FLOAT);
    affine->mutable_scale()->add_float_data(0.5f);
    affine->mutable_zero_point()->set_data_type(TensorProto::INT8);
    affine->mutable_zero_point()->add_int32_data(0);
    initializer->set_raw_data(std::string(static_cast<size_t>(variant + 1), char(variant + 1)));
    break;
  }
  case PrivateValueKind::kPagedCacheInitializer: {
    PagedCacheProto *initializer = graph.add_extended_initializer()->mutable_paged_cache();
    initializer->set_name(name);
    auto *block = initializer->add_blocks();
    block->set_start(0);
    block->set_length(variant + 1);
    for (TensorProto *tensor : {block->mutable_key(), block->mutable_value()}) {
      tensor->set_data_type(TensorProto::FLOAT);
      for (int64_t dimension : {1, 1, variant + 1, 1})
        tensor->add_dims(dimension);
      for (int index = 0; index <= variant; ++index)
        tensor->add_float_data(static_cast<float>(variant + index));
    }
    break;
  }
  case PrivateValueKind::kIntermediate: {
    NodeProto *node = graph.add_node();
    node->set_domain("test.pipeline");
    node->set_op_type("Private");
    node->add_input(graph.input()[0].name());
    node->add_output(name);
    break;
  }
  case PrivateValueKind::kNestedIntermediate: {
    AttributeProto *attribute = graph.mutable_node(0)->add_attribute();
    attribute->set_name("body");
    attribute->set_type(AttributeProto::GRAPH);
    NodeProto *node = attribute->mutable_g()->add_node();
    node->set_op_type("Identity");
    node->add_input(graph.input()[0].name());
    node->add_output(name);
    break;
  }
  }
}

} // namespace

TEST(Generation, ObservesRawLastPositionLogitsWithinTheCaptureBudget) {
  using Clock = std::chrono::steady_clock;
  for (const int32_t dtype :
       {DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16, DataType::BFLOAT16}) {
    for (bool rank3 : {false, true}) {
      const auto make_logits = [dtype](const Shape &shape, const std::vector<float> &values) {
        if (dtype == DataType::DOUBLE)
          return Tensor::FromDouble(shape, {values.begin(), values.end()});
        Tensor tensor = Tensor::FromFloat(shape, values);
        return IsHalfPrecision(dtype) ? DemoteFromFloat32(tensor, dtype) : std::move(tensor);
      };
      const Tensor example = make_logits({2, 3}, {0, 1, 2, 3, 4, 5});
      const size_t frame_bytes = example.size_bytes();
      for (size_t budget : {size_t{0}, frame_bytes - 1, 2 * frame_bytes}) {
        SCOPED_TRACE(dtype);
        SCOPED_TRACE(rank3);
        SCOPED_TRACE(budget);
        std::vector<GenerationStep> observations;
        {
          auto model = PipelineModel("Step", {{"input_ids", TensorProto::INT64}}, "logits");
          model.mutable_graph()
              ->mutable_output(0)
              ->mutable_type()
              ->mutable_tensor_type()
              ->set_elem_type(dtype);
          RuntimeContext context;
          int64_t calls = 0;
          Clock::time_point kernel_started, kernel_completed, callback_completed;
          context.RegisterCustomKernel(
              "test.pipeline", "Step", [&](const NodeProto &node, RuntimeContext &rt) {
                kernel_started = Clock::now();
                const int64_t sequence = rank3 ? rt.Get("input_ids").shape[1] : 1;
                std::vector<float> values(static_cast<size_t>(2 * sequence * 3), -100);
                for (int64_t row = 0; row < 2; ++row)
                  for (int64_t token = 0; token < 3; ++token)
                    values[(row + 1) * sequence * 3 - 3 + token] =
                        static_cast<float>(calls * 10 + row * 3 + token - 2);
                ++calls;
                rt.Put(node.output(0),
                       make_logits(rank3 ? Shape{2, sequence, 3} : Shape{2, 3}, values));
                kernel_completed = Clock::now();
              });
          GenerationOptions options;
          options.max_new_tokens = 3;
          options.temperature = 2.;
          options.seed = 7;
          options.max_logit_bytes = budget;
          options.on_step = [&](const GenerationStep &step) {
            EXPECT_EQ(step.index, static_cast<int64_t>(observations.size()));
            EXPECT_EQ(step.phase,
                      step.index == 0 ? GenerationPhase::kPrefill : GenerationPhase::kDecode);
            if (!observations.empty()) {
              EXPECT_LE(callback_completed, step.started_at);
            }
            EXPECT_LE(step.started_at, kernel_started);
            EXPECT_LE(kernel_completed, step.completed_at);
            EXPECT_LE(step.completed_at, Clock::now());
            observations.push_back(step);
            callback_completed = Clock::now();
            return true;
          };
          RuntimeValueMap feeds{
              {"input_ids", RuntimeValue(Tensor::FromInt64({2, 2}, {0, 1, 1, 0}))}};
          const Tensor result = Generate(model, context, feeds, options);
          ASSERT_EQ(result.shape, (Shape{2, 5}));
          EXPECT_EQ(calls, 3);
          ASSERT_EQ(observations.size(), 3u);
          for (int64_t step = 0; step < 3; ++step) {
            EXPECT_EQ(
                observations[step].token_ids,
                (std::vector<int64_t>{result.AsInt64()[2 + step], result.AsInt64()[5 + 2 + step]}));
          }
          context.Clear();
        }
        size_t captured_bytes = 0;
        for (size_t index = 0; index < observations.size(); ++index) {
          const auto &raw = observations[index].raw_logits;
          ASSERT_EQ(raw.has_value(), frame_bytes * (index + 1) <= budget);
          if (!raw)
            continue;
          EXPECT_EQ(raw->data_type, dtype);
          EXPECT_EQ(raw->shape, (Shape{2, 3}));
          EXPECT_FALSE(raw->is_borrowed());
          const float base = static_cast<float>(index * 10);
          const Tensor expected =
              make_logits({2, 3}, {base - 2, base - 1, base, base + 1, base + 2, base + 3});
          ASSERT_EQ(raw->size_bytes(), expected.size_bytes());
          EXPECT_EQ(std::memcmp(raw->bytes(), expected.bytes(), expected.size_bytes()), 0);
          captured_bytes += raw->size_bytes();
        }
        EXPECT_LE(captured_bytes, budget);
      }
    }
  }
}

TEST(Generation, ObserverCancelsModelAndPipelineOverloadsBetweenSteps) {
  using Clock = std::chrono::steady_clock;
  for (int variant : {0, 1, 2, 3}) {
    SCOPED_TRACE(variant);
    const bool embedded = variant >= 2;
    auto prefill = PipelineModel("Step",
                                 {{embedded ? "inputs_embeds" : "input_ids",
                                   embedded ? TensorProto::FLOAT : TensorProto::INT64}},
                                 "logits");
    auto embedding = PipelineModel("Embed", {{"input_ids", TensorProto::INT64}}, "inputs_embeds");
    RuntimeSession source(prefill);
    RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
    Clock::time_point iteration_started, model_completed;
    std::vector<std::string> calls;
    context.RegisterCustomKernel("test.pipeline", "Embed",
                                 [&](const NodeProto &node, RuntimeContext &rt) {
                                   iteration_started = Clock::now();
                                   calls.push_back("Embed");
                                   rt.Put(node.output(0), Tensor::FromFloat({1, 1, 3}, {0, 4, 0}));
                                 });
    context.RegisterCustomKernel("test.pipeline", "Step",
                                 [&](const NodeProto &node, RuntimeContext &rt) {
                                   if (!embedded)
                                     iteration_started = Clock::now();
                                   calls.push_back("Step");
                                   rt.Put(node.output(0), Tensor::FromFloat({1, 1, 3}, {0, 4, 0}));
                                   model_completed = Clock::now();
                                 });
    GenerationOptions options;
    options.max_new_tokens = 5;
    int observations = 0;
    options.on_step = [&](const GenerationStep &step) {
      EXPECT_EQ(step.index, observations++);
      EXPECT_LE(step.started_at, iteration_started);
      EXPECT_LE(model_completed, step.completed_at);
      EXPECT_EQ(step.token_ids, (std::vector<int64_t>{1}));
      EXPECT_FALSE(step.raw_logits);
      return step.index < 1;
    };
    RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
    Tensor result;
    if (variant == 0) {
      result = Generate(prefill, context, feeds, options);
    } else if (variant == 3) {
      result = Generate(prefill, &embedding, context, feeds, options);
    } else {
      auto pipeline = embedded ? MakeGenerationPipeline(std::move(prefill), std::move(embedding))
                               : MakeGenerationPipeline(std::move(prefill));
      result = Generate(pipeline, context, feeds, options);
    }
    EXPECT_EQ(Tokens(result), (std::vector<int64_t>{0, 1, 1}));
    EXPECT_EQ(observations, 2);
    EXPECT_EQ(calls, embedded ? (std::vector<std::string>{"Embed", "Step", "Embed", "Step"})
                              : (std::vector<std::string>{"Step", "Step"}));
  }
}

TEST(Generation, ObserverReportsEosAndPaddingAndPreservesFailurePaths) {
  auto model = PipelineModel("Step", {{"input_ids", TensorProto::INT64}}, "logits");
  RuntimeContext context;
  int calls = 0, observations = 0;
  bool invalid_logits = false;
  context.RegisterCustomKernel(
      "test.pipeline", "Step", [&](const NodeProto &node, RuntimeContext &rt) {
        const float maximum = invalid_logits ? std::numeric_limits<float>::quiet_NaN() : 4;
        rt.Put(node.output(0),
               Tensor::FromFloat(
                   {2, 3}, {0, 0, maximum, 0, calls == 0 ? maximum : 0, calls == 0 ? 0 : maximum}));
        ++calls;
      });
  GenerationOptions options;
  options.max_new_tokens = 5;
  options.eos_token_ids = {2};
  options.pad_token_id = 0;
  options.on_step = [&](const GenerationStep &step) {
    EXPECT_EQ(step.token_ids,
              observations == 0 ? (std::vector<int64_t>{2, 1}) : (std::vector<int64_t>{0, 2}));
    ++observations;
    return true;
  };
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({2, 1}, {0, 1}))}};
  EXPECT_EQ(Tokens(Generate(model, context, feeds, options)),
            (std::vector<int64_t>{0, 2, 0, 1, 1, 2}));
  EXPECT_EQ(calls, 2);
  EXPECT_EQ(observations, 2);
  calls = observations = 0;
  options.max_new_tokens = 0;
  EXPECT_EQ(Tokens(Generate(model, context, feeds, options)), (std::vector<int64_t>{0, 1}));
  EXPECT_EQ(calls, 0);
  EXPECT_EQ(observations, 0);
  options.max_logit_bytes = 24;
  options.on_step = {};
  EXPECT_THROW(Generate(model, context, feeds, options), std::invalid_argument);
  EXPECT_EQ(calls, 0);
  options.max_new_tokens = 3;
  options.on_step = [&](const GenerationStep &) -> bool {
    ++observations;
    throw std::runtime_error("observer failure");
  };
  EXPECT_THROW(Generate(model, context, feeds, options), std::runtime_error);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(observations, 1);
  calls = observations = 0;
  invalid_logits = true;
  options.on_step = [&](const GenerationStep &) {
    ++observations;
    return true;
  };
  EXPECT_THROW(Generate(model, context, feeds, options), std::invalid_argument);
  EXPECT_EQ(calls, 1);
  EXPECT_EQ(observations, 0);
}

TEST(GenerationPreparation, PreservesLastLogitsAndInitializerOwnership) {
  onnx_kernels::RegisterKernelFunctions();
  for (int32_t type :
       {TensorProto::FLOAT, TensorProto::DOUBLE, TensorProto::FLOAT16, TensorProto::BFLOAT16}) {
    for (bool trailing : {false, true}) {
      for (int64_t batch : {1, 2}) {
        SCOPED_TRACE(type);
        SCOPED_TRACE(trailing);
        SCOPED_TRACE(batch);
        auto model = PreparationModel(false, type, trailing);
        if (trailing && batch == 2) {
          for (auto &value : *model.mutable_graph()->mutable_value_info())
            if (value.name() == "head_logits") {
              auto *tensor = value.mutable_type()->mutable_tensor_type();
              tensor->clear_shape();
              tensor->set_elem_type(TensorProto::UNDEFINED);
            }
        }
        const auto original = model.SerializeAsString();
        const TensorProto *weight = &model.graph().initializer(1);
        const auto *payload = weight->raw_data().data();
        RuntimeValueMap feeds{
            {"input_ids", RuntimeValue(Tensor::FromInt64(
                              {batch, 3}, batch == 1 ? std::vector<int64_t>{0, 1, 2}
                                                     : std::vector<int64_t>{0, 1, 2, 0, 0, 3}))},
            {"attention_mask",
             RuntimeValue(Tensor::FromInt64({batch, 3},
                                            batch == 1 ? std::vector<int64_t>{0, 1, 1}
                                                       : std::vector<int64_t>{0, 1, 1, 0, 0, 1}))}};
        const auto evaluate = [&](const ModelProto &source) {
          RuntimeContext context;
          RuntimeSessionOptions settings;
          settings.check_shapes = true;
          RuntimeSession session(source, settings);
          for (const auto &[name, value] : feeds)
            context.PutValue(name, value.BorrowView());
          session.Run(context);
          return context.Get("logits").ToOwned();
        };
        const Tensor full = evaluate(model);
        EXPECT_EQ(model.SerializeAsString(), original);
        EXPECT_EQ(full.shape, (Shape{batch, 3, 4}));
        PrepareGenerationModel(model);
        EXPECT_EQ(&model.graph().initializer(1), weight);
        EXPECT_EQ(model.graph().initializer(1).raw_data().data(), payload);
        EXPECT_EQ(model.graph().output(0).type().tensor_type().shape().dim(1).dim_value(), 1);
        EXPECT_FALSE(model.graph().output(0).type().tensor_type().shape().dim(1).has_dim_param());
        const Tensor reduced = evaluate(model);
        ASSERT_EQ(reduced.shape, (Shape{batch, 1, 4}));
        ASSERT_EQ(reduced.data_type, full.data_type);
        const size_t row_bytes = reduced.size_bytes() / batch;
        for (int64_t row = 0; row < batch; ++row)
          EXPECT_EQ(std::memcmp(reduced.bytes() + row * row_bytes,
                                full.bytes() + (row * 3 + 2) * row_bytes, row_bytes),
                    0);
        const auto prepared = model.SerializeAsString();
        EXPECT_THROW(PrepareGenerationModel(model), std::invalid_argument);
        EXPECT_EQ(model.SerializeAsString(), prepared);
      }
    }
  }
}

TEST(GenerationPreparation, GenerationParityAndCacheAppendRemainUnchanged) {
  onnx_kernels::RegisterKernelFunctions();
  for (bool persistent : {false, true}) {
    for (int64_t batch : {1, 2}) {
      for (size_t capacity : {size_t{0}, size_t{32}}) {
        SCOPED_TRACE(persistent);
        SCOPED_TRACE(batch);
        SCOPED_TRACE(capacity);
        auto full = PreparationModel(persistent);
        const auto full_original = full.SerializeAsString();
        auto reduced = PreparationModel(persistent);
        PrepareGenerationModel(reduced);
        const auto prepared = reduced.SerializeAsString();
        RuntimeValueMap feeds{
            {"input_ids", RuntimeValue(Tensor::FromInt64(
                              {batch, 3}, batch == 1 ? std::vector<int64_t>{0, 1, 2}
                                                     : std::vector<int64_t>{0, 1, 2, 0, 0, 3}))},
            {"attention_mask",
             RuntimeValue(Tensor::FromInt64({batch, 3},
                                            batch == 1 ? std::vector<int64_t>{0, 1, 1}
                                                       : std::vector<int64_t>{0, 1, 1, 0, 0, 1}))}};
        if (persistent)
          feeds.emplace("past", RuntimeValue(Tensor::FromFloat({batch, 0, 4}, {})));
        RuntimeSessionOptions settings;
        settings.check_shapes = true;
        settings.persistent_tensor_initial_capacity = capacity;
        std::vector<std::vector<int64_t>> token_results;
        std::vector<std::vector<Tensor>> snapshots;
        std::vector<std::vector<int64_t>> widths, lengths;
        std::vector<uint64_t> reuse;
        for (const ModelProto *model : {&full, &reduced, &reduced}) {
          RuntimeContext context(RuntimeContextOptions{.events_enabled = true});
          snapshots.emplace_back();
          GenerationOptions options;
          options.max_new_tokens = 3;
          options.max_logit_bytes = 4096;
          options.on_step = [&](const GenerationStep &step) {
            EXPECT_TRUE(step.raw_logits.has_value());
            if (step.raw_logits)
              snapshots.back().push_back(step.raw_logits->ToOwned());
            return true;
          };
          token_results.push_back(Tokens(Generate(*model, context, feeds, options, settings)));
          widths.emplace_back();
          lengths.emplace_back();
          for (const auto &event : context.events()) {
            if (event.kind != RuntimeEventKind::kIntermediate || event.value_count != 3)
              continue;
            if (event.name == "current_shape")
              widths.back().push_back(static_cast<int64_t>(event.values[1]));
            if (event.name == "cache_shape")
              lengths.back().push_back(static_cast<int64_t>(event.values[1]));
          }
          reuse.push_back(StorageTotal(context.events(), &RuntimeEvent::storage_reuse_count));
        }
        EXPECT_EQ(token_results[0], token_results[1]);
        EXPECT_EQ(token_results[0], token_results[2]);
        EXPECT_EQ(token_results[0],
                  (batch == 1 ? std::vector<int64_t>{0, 1, 2, 3, 0, 1}
                              : std::vector<int64_t>{0, 1, 2, 3, 0, 1, 0, 0, 3, 0, 1, 2}));
        for (size_t run = 0; run < 3; ++run) {
          EXPECT_EQ(widths[run],
                    (persistent ? std::vector<int64_t>{3, 1, 1} : std::vector<int64_t>{3, 4, 5}));
          EXPECT_EQ(lengths[run],
                    (persistent ? std::vector<int64_t>{3, 4, 5} : std::vector<int64_t>{}));
          ASSERT_EQ(snapshots[run].size(), 3u);
          for (size_t step = 0; step < 3; ++step) {
            EXPECT_EQ(snapshots[run][step].shape, (Shape{batch, 4}));
            EXPECT_EQ(std::memcmp(snapshots[run][step].bytes(), snapshots[0][step].bytes(),
                                  snapshots[0][step].size_bytes()),
                      0);
          }
          EXPECT_EQ(reuse[run], reuse[0]);
        }
        EXPECT_EQ(reduced.SerializeAsString(), prepared);
        EXPECT_EQ(full.SerializeAsString(), full_original);
        if (persistent) {
          EXPECT_EQ(feeds.at("past").tensor.shape, (Shape{batch, 0, 4}));
        }
      }
    }
  }
}

TEST(GenerationPreparation, PipelineBorrowedEmbeddingAndOwningLoader) {
  onnx_kernels::RegisterKernelFunctions();
  for (bool persistent : {false, true}) {
    auto full = PreparationModel(persistent, TensorProto::BFLOAT16, true, true);
    auto reduced = PreparationModel(persistent, TensorProto::BFLOAT16, true, true);
    auto embedding = PreparationEmbedding();
    PrepareGenerationModel(reduced);
    RuntimeValueMap feeds{
        {"input_ids", RuntimeValue(Tensor::FromInt64({2, 3}, {0, 1, 2, 0, 0, 3}))},
        {"attention_mask", RuntimeValue(Tensor::FromInt64({2, 3}, {0, 1, 1, 0, 0, 1}))}};
    if (persistent)
      feeds.emplace("past", RuntimeValue(Tensor::FromFloat({2, 0, 4}, {})));
    GenerationOptions options;
    options.max_new_tokens = 3;
    RuntimeSession source(full);
    auto executor = source.cpu_executor();
    RuntimeContext context(RuntimeContextOptions{.cpu_executor = executor.get()});
    const auto expected = Tokens(Generate(full, &embedding, context, feeds, options));
    EXPECT_EQ(Tokens(Generate(reduced, &embedding, context, feeds, options)), expected);
    PipelineProto pipeline;
    *pipeline.mutable_prefill() = std::move(reduced);
    *pipeline.mutable_embedding() = std::move(embedding);
    EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options)), expected);
    const std::string path =
        "generation-prepared-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".onnx";
    ScopeExit cleanup([&]() noexcept {
      std::error_code error;
      std::filesystem::remove(path, error);
    });
    {
      std::ofstream output(path, std::ios::binary);
      ASSERT_TRUE(output.good());
      const auto bytes = pipeline.SerializeAsString();
      output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
      ASSERT_TRUE(output.good());
    }
    LoadedRuntimePipeline loaded(path, context);
    EXPECT_EQ(Tokens(Generate(loaded, context, feeds, options)), expected);
    EXPECT_EQ(Tokens(Generate(loaded, context, feeds, options)), expected);
  }
}

TEST(GenerationPreparation, NativeAttentionPrefillAndDecodeParity) {
  onnx_kernels::RegisterKernelFunctions();
  auto cases = core::backend_test::CollectTestCasesByName("^test_cc_generation_attention_");
  ASSERT_EQ(cases.size(), 2u);
  for (auto &test : cases) {
    SCOPED_TRACE(test.name);
    auto &model = test.model();
    auto &graph = *model.mutable_graph();
    *graph.mutable_node(graph.node().size() - 1)->mutable_output(0) = "attention_hidden";
    TensorProto &projection = *graph.add_initializer();
    projection.set_name("attention_projection");
    projection.set_data_type(TensorProto::FLOAT);
    projection.add_dims(2);
    projection.add_dims(2);
    for (float value : {1.f, 0.f, 0.f, 1.f})
      projection.add_float_data(value);
    PreparationNode(graph, "MatMul", {"attention_hidden", "attention_projection"}, "logits");
    RuntimeValueMap feeds;
    const auto &feed_data = test.data_sets()[0];
    for (size_t i = 0; i < feed_data.inputs.size(); ++i)
      feeds.emplace(feed_data.input_names[i], RuntimeValue(feed_data.inputs[i].ToOwned()));
    GenerationOptions options;
    options.max_new_tokens = 4;
    RuntimeContext context;
    const auto expected = Tokens(Generate(model, context, feeds, options));
    std::vector<std::string> cache_outputs;
    for (size_t index = 1; index < graph.output().size(); ++index)
      cache_outputs.push_back(graph.output(index).SerializeAsString());
    PrepareGenerationModel(model);
    EXPECT_EQ(Tokens(Generate(model, context, feeds, options)), expected);
    EXPECT_EQ(Tokens(Generate(model, context, feeds, options)), expected);
    for (size_t index = 1; index < graph.output().size(); ++index)
      EXPECT_EQ(graph.output(index).SerializeAsString(), cache_outputs[index - 1]);
  }
}

TEST(Generation, EncoderDecoderWithDynamicFrames) {
  onnx_kernels::RegisterKernelFunctions();
  auto encoders =
      core::backend_test::CollectTestCasesByName("^test_cc_generation_encoder_decoder_encoder$");
  auto decoders =
      core::backend_test::CollectTestCasesByName("^test_cc_generation_encoder_decoder$");
  ASSERT_EQ(encoders.size(), 1u);
  ASSERT_EQ(decoders.size(), 1u);
  const auto &encoder = encoders[0].model();
  const auto &decoder = decoders[0].model();
  PipelineProto source = MakePipeline(decoder, &decoder, nullptr, &encoder);
  PipelineProto pipeline;
  ASSERT_TRUE(pipeline.ParseFromString(source.SerializeAsString()));
  ASSERT_TRUE(pipeline.has_encoder());
  EXPECT_EQ(pipeline.encoder().SerializeAsString(), encoder.SerializeAsString());
  const std::string path =
      "generation-encoder-" +
      std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".onnx";
  ScopeExit cleanup([&]() noexcept {
    std::error_code error;
    std::filesystem::remove(path, error);
  });
  {
    std::ofstream output(path, std::ios::binary);
    ASSERT_TRUE(output.good());
    const auto bytes = pipeline.SerializeAsString();
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(output.good());
  }
  GenerationOptions options;
  options.max_new_tokens = 3;
  RuntimeSessionOptions settings;
  settings.check_shapes = true;
  RuntimeContext context(RuntimeContextOptions{.events_enabled = true});
  LoadedRuntimePipeline loaded(path, context, settings);

  const auto make_feeds = [](const auto &data) {
    RuntimeValueMap feeds;
    for (size_t i = 0; i < data.inputs.size(); ++i)
      feeds.emplace(data.input_names[i], RuntimeValue(data.inputs[i].ToOwned()));
    return feeds;
  };
  const auto check_tensor = [](const std::string &name, const Tensor &actual,
                               const Tensor &expected) {
    SCOPED_TRACE(name);
    ASSERT_EQ(actual.shape, expected.shape);
    ASSERT_EQ(actual.data_type, expected.data_type);
    for (int64_t i = 0; i < expected.element_count(); ++i)
      EXPECT_NEAR(actual.AsFloat()[i], expected.AsFloat()[i], 1e-6);
  };
  for (const auto &data : decoders[0].data_sets()) {
    auto feeds = make_feeds(data);
    RuntimeValueMap initial;
    initial.insert(feeds.extract("past_key"));
    initial.insert(feeds.extract("past_value"));
    RuntimeSession session(decoder, std::move(initial), settings);
    const auto outputs = session.Run(context, feeds);
    for (size_t i = 0; i < data.outputs.size(); ++i)
      check_tensor(data.output_names[i], outputs.at(data.output_names[i]).tensor, data.outputs[i]);
    context.ResetInvocation();
  }

  RuntimeSession encoder_session(encoder, settings);
  for (const auto &data : encoders[0].data_sets()) {
    auto feeds = make_feeds(data);
    const auto &features = feeds.at("features").tensor;
    SCOPED_TRACE(features.shape[2]);
    context.Put("features", features.BorrowView(), RuntimeEventKind::kInput);
    encoder_session.Run(context);
    for (size_t i = 0; i < data.outputs.size(); ++i)
      check_tensor(data.output_names[i], context.Get(data.output_names[i]), data.outputs[i]);
    feeds.emplace("input_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1})));
    for (const auto *name : {"past_key", "past_value"})
      feeds.emplace(name, RuntimeValue(Tensor::FromFloat({1, 1, 0, 2}, {})));
    auto explicit_feeds = feeds;
    explicit_feeds.erase("features");
    for (const auto *name : {"cross_key", "cross_value"})
      explicit_feeds.emplace(name, RuntimeValue(context.Get(name).ToOwned()));
    const auto expected = Tokens(Generate(decoder, context, explicit_feeds, options, settings));
    const int64_t next = features.shape[2] == 1 ? 1 : 0;
    EXPECT_EQ(expected, (std::vector<int64_t>{0, 1, next, next, next}));
    EXPECT_EQ(Tokens(Generate(decoder, nullptr, context, feeds, options, settings, &encoder)),
              expected);
    EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options, settings)), expected);
    EXPECT_EQ(Tokens(Generate(loaded, context, feeds, options)), expected);
    GenerationState loaded_state(loaded, context, feeds, options);
    loaded_state.Prepare();
    EXPECT_EQ(Tokens(loaded_state.Generate(3)), expected);
    context.ClearEvents();
    GenerationState state(pipeline, context, feeds, options, settings);
    state.Prepare();
    state.Generate(1);
    EXPECT_EQ(Tokens(state.Generate(2)), expected);
    state.Reset();
    state.Prepare();
    EXPECT_EQ(Tokens(state.Generate(3)), expected);
    EXPECT_EQ(std::count_if(context.events().begin(), context.events().end(),
                            [](const auto &event) { return event.op_type == "Transpose"; }),
              1);
  }

  auto feeds = make_feeds(encoders[0].data_sets().front());
  feeds.emplace("input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0})));
  options.max_new_tokens = 0;
  for (const auto issue : {"dtype", "rank", "private name"}) {
    SCOPED_TRACE(issue);
    auto invalid = pipeline;
    auto &graph = *invalid.mutable_encoder()->mutable_graph();
    auto *type = graph.mutable_output(1)->mutable_type()->mutable_tensor_type();
    if (std::string_view(issue) == "dtype")
      type->set_elem_type(TensorProto::INT64);
    else if (std::string_view(issue) == "rank")
      type->mutable_shape()->add_dim()->set_dim_value(1);
    else
      graph.mutable_initializer(0)->set_name("embedding");
    EXPECT_THROW(Generate(invalid, context, feeds, options, settings), std::invalid_argument);
  }
}

TEST(Generation, SeparateDecodeMatchesSingleModelWithRealGraphs) {
  onnx_kernels::RegisterKernelFunctions();
  for (bool embedded : {false, true}) {
    for (double temperature : {0., 0.7}) {
      for (int64_t count : {0, 1, 5}) {
        SCOPED_TRACE(embedded);
        SCOPED_TRACE(temperature);
        SCOPED_TRACE(count);
        PipelineProto pipeline;
        *pipeline.mutable_prefill() = PreparationModel(true, TensorProto::FLOAT, false, embedded);
        *pipeline.mutable_decode() = PreparationModel(true, TensorProto::FLOAT, false, embedded);
        auto *sequence = pipeline.mutable_decode()
                             ->mutable_graph()
                             ->mutable_input(0)
                             ->mutable_type()
                             ->mutable_tensor_type()
                             ->mutable_shape()
                             ->mutable_dim(1);
        sequence->clear_dim_param();
        sequence->set_dim_value(1);
        if (embedded)
          *pipeline.mutable_embedding() = PreparationEmbedding();
        RuntimeValueMap feeds{
            {"input_ids", RuntimeValue(Tensor::FromInt64({2, 3}, {0, 1, 2, 0, 0, 3}))},
            {"attention_mask", RuntimeValue(Tensor::FromInt64({2, 3}, {0, 1, 1, 0, 0, 1}))},
            {"past", RuntimeValue(Tensor::FromFloat({2, 0, 4}, {}))}};
        RuntimeSession source(pipeline.prefill());
        RuntimeContext context(RuntimeContextOptions{.events_enabled = true,
                                                     .cpu_executor = source.cpu_executor().get()});
        RuntimeSessionOptions settings;
        settings.check_shapes = true;
        settings.persistent_tensor_initial_capacity = 32;
        GenerationOptions options;
        options.max_new_tokens = count;
        options.temperature = temperature;
        options.seed = 17;
        const auto expected =
            Tokens(Generate(pipeline.prefill(), embedded ? &pipeline.embedding() : nullptr, context,
                            feeds, options, settings));
        const auto expected_reuse =
            StorageTotal(context.events(), &RuntimeEvent::storage_reuse_count);
        const auto expected_copies =
            StorageTotal(context.events(), &RuntimeEvent::storage_prefix_copied_bytes);
        context.ClearEvents();
        std::vector<GenerationPhase> phases;
        options.on_step = [&](const GenerationStep &step) {
          phases.push_back(step.phase);
          return true;
        };
        EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options, settings)), expected);
        EXPECT_EQ(StorageTotal(context.events(), &RuntimeEvent::storage_reuse_count),
                  expected_reuse);
        EXPECT_EQ(StorageTotal(context.events(), &RuntimeEvent::storage_prefix_copied_bytes),
                  expected_copies);
        ASSERT_EQ(phases.size(), static_cast<size_t>(count));
        for (size_t step = 0; step < phases.size(); ++step)
          EXPECT_EQ(phases[step], step == 0 ? GenerationPhase::kPrefill : GenerationPhase::kDecode);
        std::vector<int64_t> widths, lengths;
        for (const auto &event : context.events()) {
          if (event.kind != RuntimeEventKind::kIntermediate || event.value_count != 3)
            continue;
          if (event.name == "current_shape")
            widths.push_back(static_cast<int64_t>(event.values[1]));
          if (event.name == "cache_shape")
            lengths.push_back(static_cast<int64_t>(event.values[1]));
        }
        ASSERT_EQ(widths.size(), static_cast<size_t>(count));
        ASSERT_EQ(lengths.size(), static_cast<size_t>(count));
        for (int64_t step = 0; step < count; ++step) {
          EXPECT_EQ(widths[step], step == 0 ? 3 : 1);
          EXPECT_EQ(lengths[step], 3 + step);
        }
        EXPECT_EQ(feeds.at("past").tensor.shape, (Shape{2, 0, 4}));
      }
    }
  }
}

TEST(Generation, SeparateDecodePreservesEosPaddingAndCancellation) {
  onnx_kernels::RegisterKernelFunctions();
  PipelineProto pipeline;
  *pipeline.mutable_prefill() = PreparationModel(true);
  *pipeline.mutable_decode() = PreparationModel(true);
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({2, 2}, {0, 1, 1, 2}))},
                        {"past", RuntimeValue(Tensor::FromFloat({2, 0, 4}, {}))}};
  GenerationOptions options;
  options.max_new_tokens = 8;
  options.eos_token_ids = {3};
  options.pad_token_id = 0;
  RuntimeContext context;
  EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options)),
            (std::vector<int64_t>{0, 1, 2, 3, 1, 2, 3, 0}));
  size_t calls = 0;
  options.eos_token_ids.clear();
  options.on_step = [&](const GenerationStep &step) {
    ++calls;
    return step.index < 1;
  };
  EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options)),
            (std::vector<int64_t>{0, 1, 2, 3, 1, 2, 3, 0}));
  EXPECT_EQ(calls, 2u);
}

TEST(Generation, SeparateDecodeTransfersAppendCapacityWithoutCopyingCaches) {
  onnx_kernels::RegisterKernelFunctions();
  auto cases = core::backend_test::CollectTestCasesByName("^test_cc_generation_attention_");
  ASSERT_EQ(cases.size(), 2u);
  size_t cached = 0;
  for (auto &test : cases) {
    if (test.model().graph().persistent_bindings().empty())
      continue;
    ++cached;
    PipelineProto pipeline;
    *pipeline.mutable_prefill() = test.model();
    *pipeline.mutable_decode() = test.model();
    RuntimeValueMap feeds;
    const auto &feed_data = test.data_sets()[0];
    for (size_t i = 0; i < feed_data.inputs.size(); ++i)
      feeds.emplace(feed_data.input_names[i], RuntimeValue(feed_data.inputs[i].ToOwned()));
    GenerationOptions options;
    options.max_new_tokens = 5;
    RuntimeSessionOptions settings;
    settings.check_shapes = true;
    settings.persistent_tensor_initial_capacity = 32;
    RuntimeContext single(RuntimeContextOptions{.events_enabled = true});
    RuntimeContext split(RuntimeContextOptions{.events_enabled = true});
    EXPECT_EQ(Tokens(Generate(pipeline, split, feeds, options, settings)),
              Tokens(Generate(pipeline.prefill(), single, feeds, options, settings)));
    const auto reused = StorageTotal(single.events(), &RuntimeEvent::storage_reuse_count);
    ASSERT_GT(reused, 0u);
    EXPECT_EQ(StorageTotal(split.events(), &RuntimeEvent::storage_reuse_count), reused);
    EXPECT_EQ(StorageTotal(split.events(), &RuntimeEvent::storage_prefix_copied_bytes),
              StorageTotal(single.events(), &RuntimeEvent::storage_prefix_copied_bytes));
  }
  ASSERT_EQ(cached, 1u);
}

TEST(Generation, SeparateDecodeExecutesTheSpecializedStage) {
  onnx_kernels::RegisterKernelFunctions();
  PipelineProto pipeline;
  *pipeline.mutable_prefill() = PreparationModel(true);
  *pipeline.mutable_decode() = PreparationModel(true);
  for (auto *stage : {pipeline.mutable_prefill(), pipeline.mutable_decode()}) {
    auto *sequence = stage->mutable_graph()
                         ->mutable_input(0)
                         ->mutable_type()
                         ->mutable_tensor_type()
                         ->mutable_shape()
                         ->mutable_dim(1);
    sequence->clear_dim_param();
    sequence->set_dim_value(stage == pipeline.mutable_prefill() ? 3 : 1);
  }
  auto *projection = pipeline.mutable_decode()->mutable_graph()->mutable_initializer(1);
  projection->clear_raw_data();
  for (size_t index = 0; index < 16; ++index)
    projection->add_float_data(index % 5 == 0 ? 2 : 0);
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 3}, {0, 1, 2}))},
                        {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
  RuntimeContext context;
  RuntimeSessionOptions settings;
  settings.check_shapes = true;
  GenerationOptions options;
  options.max_new_tokens = 3;
  EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options, settings)),
            (std::vector<int64_t>{0, 1, 2, 3, 3, 3}));
}

TEST(Generation, SeparateDecodePreservesAttentionCacheContents) {
  onnx_kernels::RegisterKernelFunctions();
  auto cases = core::backend_test::CollectTestCasesByName("^test_cc_generation_attention_");
  ASSERT_EQ(cases.size(), 2u);
  for (auto &test : cases) {
    SCOPED_TRACE(test.name);
    auto &model = test.model();
    if (model.graph().persistent_bindings().empty())
      continue;
    RuntimeValueMap feeds;
    const auto &feed_data = test.data_sets()[0];
    for (size_t i = 0; i < feed_data.inputs.size(); ++i)
      feeds.emplace(feed_data.input_names[i], RuntimeValue(feed_data.inputs[i].ToOwned()));
    PipelineProto pipeline;
    *pipeline.mutable_prefill() = model;
    *pipeline.mutable_decode() = model;
    GenerationOptions options;
    options.max_new_tokens = 5;
    options.seed = 13;
    for (double temperature : {0., 0.8}) {
      options.temperature = temperature;
      RuntimeContext reference, split;
      EXPECT_EQ(Tokens(Generate(pipeline, split, feeds, options)),
                Tokens(Generate(model, reference, feeds, options)));
    }
  }
}

TEST(Generation, SeparateDecodeKeepsEmbeddingPrefillOnlyInputsEmptyAfterPrompt) {
  onnx_kernels::RegisterKernelFunctions();
  PipelineProto pipeline;
  *pipeline.mutable_prefill() = PreparationModel(true, TensorProto::FLOAT, false, true);
  *pipeline.mutable_decode() = PreparationModel(true, TensorProto::FLOAT, false, true);
  *pipeline.mutable_embedding() = PreparationEmbedding();
  auto &embedding = *pipeline.mutable_embedding()->mutable_graph();
  PreparationInfo(*embedding.add_input(), "auxiliary", TensorProto::FLOAT, {-1, 4});
  embedding.mutable_input(1)
      ->mutable_type()
      ->mutable_tensor_type()
      ->mutable_shape()
      ->mutable_dim(0)
      ->set_dim_param("auxiliary_count");
  *embedding.mutable_node(0)->mutable_output(0) = "raw_embeds";
  PreparationNode(embedding, "Size", {"auxiliary"}, "aux_size");
  PreparationInteger(PreparationNode(embedding, "Cast", {"aux_size"}, "aux_float"), "to",
                     TensorProto::FLOAT);
  auto &zero = *embedding.add_initializer();
  zero.set_name("aux_zero");
  zero.set_data_type(TensorProto::FLOAT);
  zero.add_float_data(0);
  PreparationNode(embedding, "Mul", {"aux_float", "aux_zero"}, "aux_offset");
  PreparationNode(embedding, "Add", {"raw_embeds", "aux_offset"}, "inputs_embeds");
  RuntimeSession source(pipeline.prefill());
  RuntimeContext context(
      RuntimeContextOptions{.events_enabled = true, .cpu_executor = source.cpu_executor().get()});
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1}))},
                        {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))},
                        {"auxiliary", RuntimeValue(Tensor::FromFloat({1, 4}, {1, 2, 3, 4}))}};
  GenerationOptions options;
  options.max_new_tokens = 3;
  options.prefill_only_inputs = {"auxiliary"};
  EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options)),
            (std::vector<int64_t>{0, 1, 2, 3, 0}));
  std::vector<int64_t> sizes;
  for (const auto &event : context.events())
    if (event.kind == RuntimeEventKind::kIntermediate && event.name == "aux_size" &&
        event.value_count == 1)
      sizes.push_back(static_cast<int64_t>(event.values[0]));
  EXPECT_EQ(sizes, (std::vector<int64_t>{4, 0, 0}));
  EXPECT_EQ(feeds.at("auxiliary").tensor.shape, (Shape{1, 4}));
}

TEST(Generation, SeparateDecodeRejectsIncompatibleGraphsBeforeExecution) {
  onnx_kernels::RegisterKernelFunctions();
  for (int variant = 0; variant < 9; ++variant) {
    for (int64_t count : {0, 3}) {
      SCOPED_TRACE(variant);
      SCOPED_TRACE(count);
      PipelineProto pipeline;
      *pipeline.mutable_prefill() = PreparationModel(true);
      *pipeline.mutable_decode() = PreparationModel(true);
      auto &graph = *pipeline.mutable_decode()->mutable_graph();
      switch (variant) {
      case 0:
        graph.clear_persistent_bindings();
        break;
      case 1:
        graph.mutable_persistent_bindings(0)->set_input_name("renamed");
        break;
      case 2:
        graph.mutable_input(2)->mutable_type()->mutable_tensor_type()->set_elem_type(
            TensorProto::DOUBLE);
        break;
      case 3:
        graph.mutable_output(0)->set_name("missing_logits");
        break;
      case 4:
        graph.mutable_input(0)->mutable_type()->mutable_tensor_type()->set_elem_type(
            TensorProto::INT32);
        break;
      case 5:
        graph.mutable_input(1)->set_name("renamed_mask");
        break;
      case 6:
        graph.mutable_input(2)
            ->mutable_type()
            ->mutable_tensor_type()
            ->mutable_shape()
            ->mutable_dim(2)
            ->set_dim_value(5);
        break;
      case 7:
        graph.mutable_output(0)->mutable_type()->mutable_tensor_type()->set_elem_type(
            TensorProto::DOUBLE);
        break;
      case 8:
        graph.mutable_persistent_bindings(0)->set_output_name("renamed");
        break;
      }
      RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1}))},
                            {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
      RuntimeContext context(RuntimeContextOptions{.events_enabled = true});
      GenerationOptions options;
      options.max_new_tokens = count;
      EXPECT_THROW(Generate(pipeline, context, feeds, options), std::invalid_argument);
      EXPECT_TRUE(context.events().empty());
    }
  }
}

TEST(Generation, LoadedSeparateDecodeReusesBothStagePreparations) {
  onnx_kernels::RegisterKernelFunctions();
  PipelineProto pipeline;
  *pipeline.mutable_prefill() = PreparationModel(true, TensorProto::FLOAT, false, true);
  *pipeline.mutable_decode() = PreparationModel(true, TensorProto::FLOAT, false, true);
  *pipeline.mutable_embedding() = PreparationEmbedding();
  pipeline.set_max_new_tokens(4);
  const std::string path =
      (std::filesystem::temp_directory_path() /
       ("generation-split-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()) + ".onnx"))
          .string();
  ScopeExit cleanup([&]() noexcept {
    std::error_code error;
    std::filesystem::remove(path, error);
  });
  {
    std::ofstream output(path, std::ios::binary);
    const auto bytes = pipeline.SerializeAsString();
    output.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(output.good());
  }
  RuntimeContext context;
  size_t completed = 0, declarations = 0;
  RuntimeLoadOptions loading;
  loading.trace = [&](const RuntimeLoadEvent &event) {
    if (event.phase == RuntimeLoadPhase::kComplete)
      ++completed;
    if (event.phase == RuntimeLoadPhase::kDeclared)
      ++declarations;
  };
  LoadedRuntimePipeline loaded(path, context, {}, loading);
  ASSERT_NE(loaded.embedding_session(), nullptr);
  ASSERT_NE(loaded.decode_session(), nullptr);
  EXPECT_EQ(completed, 1u);
  EXPECT_EQ(declarations, 3u);
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1}))},
                        {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
  const auto prepared = loaded.session_options().value_store->prepared_bytes();
  for (int call = 0; call < 2; ++call) {
    EXPECT_EQ(Tokens(Generate(loaded, context, feeds)), (std::vector<int64_t>{0, 1, 2, 3, 0, 1}));
    EXPECT_EQ(loaded.session_options().value_store->prepared_bytes(), prepared);
  }
  GenerationState state(loaded, context, feeds);
  state.Prepare();
  state.Generate(1);
  EXPECT_EQ(Tokens(state.Generate(3)), (std::vector<int64_t>{0, 1, 2, 3, 0, 1}));
  EXPECT_EQ(loaded.session_options().value_store->prepared_bytes(), prepared);
  state.Reset();
  EXPECT_EQ(Tokens(state.Generate(4)), (std::vector<int64_t>{0, 1, 2, 3, 0, 1}));
  EXPECT_EQ(completed, 1u);
  EXPECT_EQ(declarations, 3u);
}

TEST(GenerationPreparation, RejectsUnsupportedAndSharedHeadsBeforeMutation) {
  const auto reject = [](ModelProto &model, const std::string &name = "logits") {
    const auto original = model.SerializeAsString();
    EXPECT_THROW(PrepareGenerationModel(model, name), std::invalid_argument);
    EXPECT_EQ(model.SerializeAsString(), original);
  };
  for (int variant = 0; variant < 18; ++variant) {
    SCOPED_TRACE(variant);
    auto model = PreparationModel(false, TensorProto::FLOAT, true);
    auto &graph = *model.mutable_graph();
    switch (variant) {
    case 0:
      PreparationNode(graph, "Identity", {"head_logits"}, "other");
      break;
    case 1:
      PreparationInfo(*graph.add_output(), "head_logits", TensorProto::FLOAT, {-1, -1, 4});
      break;
    case 2:
    case 3: {
      auto *attribute = graph.mutable_node(0)->add_attribute();
      attribute->set_name("body");
      attribute->set_type(variant == 2 ? AttributeProto::GRAPH : AttributeProto::GRAPHS);
      auto *nested = variant == 2 ? attribute->mutable_g() : attribute->add_graphs();
      PreparationNode(*nested, "Identity", {"float_logits"}, "captured");
      break;
    }
    case 4:
    case 5: {
      auto *binding = graph.add_persistent_bindings();
      binding->set_input_name(variant == 4 ? "head_logits" : "state");
      binding->set_output_name(variant == 4 ? "next_state" : "logits");
      break;
    }
    case 6:
      graph.mutable_output(0)->mutable_type()->mutable_tensor_type()->set_elem_type(
          TensorProto::INT64);
      break;
    case 7:
      graph.mutable_node(2)->set_op_type("Add");
      break;
    case 8:
      graph.mutable_node(2)->set_domain("custom");
      break;
    case 9:
      graph.mutable_initializer(1)->add_dims(1);
      break;
    case 10:
      PreparationInfo(*graph.add_value_info(), "inputs_embeds", TensorProto::FLOAT, {-1, 4});
      break;
    case 11:
      graph.mutable_output(0)->mutable_type()->mutable_tensor_type()->mutable_shape()->clear_dim();
      break;
    case 12:
      PreparationNode(graph, "Identity", {"logits"}, "other");
      break;
    case 13:
      PreparationInfo(*graph.add_input(), "head_logits", TensorProto::FLOAT, {-1, -1, 4});
      break;
    case 14:
      graph.mutable_node(3)->mutable_attribute(0)->set_i(TensorProto::INT64);
      break;
    case 15:
      graph.mutable_node(3)->mutable_attribute(0)->set_i((int64_t{1} << 32) + TensorProto::FLOAT);
      break;
    case 16:
      graph.mutable_initializer(0)->set_name("head_logits");
      break;
    case 17:
      model.add_functions()->set_name("Gather");
      break;
    }
    reject(model);
  }
  auto model = PreparationModel();
  reject(model, "missing");
  reject(model, "");
  model.mutable_graph()->mutable_output(0)->set_name("scores");
  *model.mutable_graph()->mutable_node(2)->mutable_output(0) = "scores";
  PrepareGenerationModel(model, "scores");
  EXPECT_EQ(model.graph().output(0).type().tensor_type().shape().dim(1).dim_value(), 1);
}

TEST(GenerationPreparation, ReservesNestedNamesAndInvalidatesExecutionAnnotations) {
  auto model = PreparationModel();
  auto &graph = *model.mutable_graph();
  auto *attribute = graph.mutable_node(0)->add_attribute();
  attribute->set_name("body");
  attribute->set_type(AttributeProto::GRAPH);
  PreparationNode(*attribute->mutable_g(), "Identity", {"logits_last_indices"},
                  "logits_last_hidden");
  const auto metadata = [](auto &proto, const std::string &key) {
    auto *entry = proto.add_metadata_props();
    entry->set_key(key);
    entry->set_value("stale");
  };
  for (auto &node : *graph.mutable_node()) {
    metadata(node, "onnx_light.release_after");
    metadata(node, "onnx_light.inplace_reuse");
    metadata(node, "onnx_light.peak_memory_max");
    metadata(node, "user.annotation");
  }
  metadata(graph, "onnx_light.peak_memory");
  (*model.mutable_rewritings())["stale"] = RewritingProto{};
  PrepareGenerationModel(model);
  EXPECT_TRUE(model.rewritings().empty());
  EXPECT_TRUE(graph.metadata_props().empty());
  ASSERT_EQ(graph.node(2).op_type(), "Gather");
  EXPECT_NE(graph.node(2).input(1), "logits_last_indices");
  EXPECT_NE(graph.node(2).output(0), "logits_last_hidden");
  EXPECT_EQ(graph.node(3).input(0), graph.node(2).output(0));
  EXPECT_EQ(graph.initializer(2).data_type(), TensorProto::INT64);
  ASSERT_EQ(graph.initializer(2).dims_size(), 1);
  EXPECT_EQ(graph.initializer(2).dims(0), 1);
  EXPECT_EQ(graph.initializer(2).int64_data(0), -1);
  for (const auto &node : graph.node())
    for (const auto &entry : node.metadata_props())
      EXPECT_EQ(entry.key(), "user.annotation");
}

TEST(GenerationPreparation, RejectsEmptySequenceAndInvalidGenerationMasks) {
  onnx_kernels::RegisterKernelFunctions();
  auto model = PreparationModel();
  PrepareGenerationModel(model);
  RuntimeContext context;
  RuntimeSession session(model);
  context.Put("input_ids", Tensor::FromInt64({1, 0}, {}));
  context.Put("attention_mask", Tensor::FromInt64({1, 0}, {}));
  EXPECT_THROW(session.Run(context), std::exception);
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 0}, {}))}};
  EXPECT_THROW(Generate(model, context, feeds), std::invalid_argument);
  feeds.insert_or_assign("input_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1})));
  feeds.emplace("attention_mask", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 0})));
  EXPECT_THROW(Generate(model, context, feeds), std::invalid_argument);
  feeds.insert_or_assign("attention_mask", RuntimeValue(Tensor::FromInt64({1, 2}, {1, 0})));
  EXPECT_THROW(Generate(model, context, feeds), std::invalid_argument);
}

TEST(Generation, BackendAttentionModels) {
  onnx_kernels::RegisterKernelFunctions();
  auto cases = core::backend_test::CollectTestCasesByName("^test_cc_generation_attention_");
  ASSERT_EQ(cases.size(), 2u);
  for (auto &test : cases) {
    SCOPED_TRACE(test.name);
    PipelineProto pipeline = MakeGenerationPipeline(std::move(test.model()));
    const ModelProto &model = pipeline.prefill();
    const auto original = model.SerializeAsString();
    RuntimeValueMap feeds;
    const auto &feed_data = test.data_sets()[0];
    for (size_t i = 0; i < feed_data.inputs.size(); ++i)
      feeds.emplace(feed_data.input_names[i], RuntimeValue(feed_data.inputs[i].ToOwned()));
    const bool persistent = !model.graph().persistent_bindings().empty();
    for (size_t capacity : {size_t{0}, size_t{32}}) {
      SCOPED_TRACE(capacity);
      RuntimeContext context(RuntimeContextOptions{.events_enabled = true});
      RuntimeSession session(model);
      for (const auto &[name, value] : feeds)
        context.PutValue(name, value.BorrowView());
      session.Run(context);
      for (size_t i = 0; i < feed_data.outputs.size(); ++i) {
        const Tensor &expected = feed_data.outputs[i];
        const Tensor &actual = context.Get(feed_data.output_names[i]);
        ASSERT_EQ(actual.shape, expected.shape);
        ASSERT_EQ(actual.size_bytes(), expected.size_bytes());
        EXPECT_EQ(std::memcmp(actual.bytes(), expected.bytes(), actual.size_bytes()), 0);
      }
      context.ClearEvents();
      GenerationOptions options;
      options.max_new_tokens = 4;
      RuntimeSessionOptions session_options;
      session_options.check_shapes = true;
      session_options.persistent_tensor_initial_capacity = capacity;
      auto output = Generate(model, context, feeds, options, session_options);
      EXPECT_EQ(output.shape, (Shape{1, 6}));
      EXPECT_EQ(Tokens(output), (std::vector<int64_t>{0, 1, 1, 1, 1, 1}));
      const auto events = context.events();
      std::vector<int64_t> input_lengths;
      for (const auto &event : events)
        if (event.kind == RuntimeEventKind::kInput && event.name == "input_ids")
          input_lengths.push_back(event.shape[1]);
      EXPECT_EQ(input_lengths,
                (persistent ? std::vector<int64_t>{2, 1, 1, 1} : std::vector<int64_t>{2, 3, 4, 5}));
      EXPECT_EQ(StorageTotal(events, &RuntimeEvent::storage_reuse_count),
                persistent && capacity ? 6u : 0u);
      EXPECT_EQ(StorageTotal(events, &RuntimeEvent::storage_prefix_copied_bytes),
                persistent && !capacity ? 144u : 0u);
      if (!persistent) {
        EXPECT_EQ(StorageTotal(events, &RuntimeEvent::storage_allocations), 0u);
      }
      EXPECT_EQ(feeds.at("input_ids").tensor.shape, (Shape{1, 2}));
      if (persistent) {
        EXPECT_FALSE(context.Has("input_ids"));
        EXPECT_EQ(feeds.at("past_key").tensor.shape, (Shape{1, 1, 0, 2}));
      } else {
        EXPECT_EQ(context.Get("input_ids").shape, (Shape{1, 5}));
      }
      EXPECT_EQ(model.SerializeAsString(), original);
      options.eos_token_ids = {1};
      EXPECT_EQ(Tokens(Generate(model, context, feeds, options, session_options)),
                (std::vector<int64_t>{0, 1, 1}));
      EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options, session_options)),
                (std::vector<int64_t>{0, 1, 1}));
    }
  }
}

TEST(Generation, MultiAxisPositions) {
  for (int64_t axes : {2, 3}) {
    for (bool persistent : {false, true}) {
      auto model = PipelineModel("Mrope",
                                 {{"input_ids", TensorProto::INT64},
                                  {"attention_mask", TensorProto::INT64},
                                  {"position_ids", TensorProto::INT64}},
                                 "logits");
      auto *shape = model.mutable_graph()
                        ->mutable_input(2)
                        ->mutable_type()
                        ->mutable_tensor_type()
                        ->mutable_shape();
      shape->add_dim()->set_dim_value(axes);
      shape->add_dim()->set_dim_param("B");
      shape->add_dim()->set_dim_param("S");
      if (persistent)
        AddPersistentState(model);
      RuntimeContext context;
      std::vector<Shape> seen_shapes;
      std::vector<std::vector<int64_t>> seen_positions;
      context.RegisterCustomKernel(
          "test.pipeline", "Mrope", [&](const NodeProto &node, RuntimeContext &rt) {
            const Tensor &ids = rt.Get("input_ids");
            const Tensor &positions = rt.Get("position_ids");
            seen_shapes.push_back(positions.shape);
            seen_positions.push_back(Tokens(positions));
            std::vector<float> logits(ids.element_count() * 3, 0);
            for (int64_t i = 0; i < ids.element_count(); ++i)
              logits[i * 3 + (ids.AsInt64()[i] + 1) % 3] = 4;
            rt.Put(node.output(0), Tensor::FromFloat({2, ids.shape[1], 3}, logits));
            if (persistent)
              rt.Put(node.output(1), rt.Get("state").BorrowView());
          });
      RuntimeValueMap feeds{
          {"input_ids", RuntimeValue(Tensor::FromInt64({2, 3}, {0, 0, 1, 0, 0, 2}))},
          {"attention_mask", RuntimeValue(Tensor::FromInt64({2, 3}, {0, 1, 1, 0, 0, 1}))}};
      if (persistent)
        feeds.emplace("state", RuntimeValue(Tensor::FromInt64({}, {0})));
      GenerationOptions options;
      options.max_new_tokens = 3;
      for (bool supplied : {false, true}) {
        seen_shapes.clear();
        seen_positions.clear();
        std::vector<int64_t> prefill;
        for (int64_t axis = 0; axis < axes; ++axis) {
          const std::vector<int64_t> row0 = supplied ? (axis == 0   ? std::vector<int64_t>{50, 3, 5}
                                                        : axis == 1 ? std::vector<int64_t>{0, 9, 2}
                                                                    : std::vector<int64_t>{0, 4, 6})
                                                     : std::vector<int64_t>{0, 0, 1};
          prefill.insert(prefill.end(), row0.begin(), row0.end());
          const std::vector<int64_t> row1 = supplied ? (axis == 0 ? std::vector<int64_t>{99, 99, 7}
                                                        : axis == 1 ? std::vector<int64_t>{0, 0, 4}
                                                                    : std::vector<int64_t>{0, 0, 8})
                                                     : std::vector<int64_t>{0, 0, 0};
          prefill.insert(prefill.end(), row1.begin(), row1.end());
        }
        if (supplied)
          feeds.insert_or_assign("position_ids",
                                 RuntimeValue(Tensor::FromInt64({axes, 2, 3}, prefill)));
        const auto output = Generate(model, context, feeds, options);
        EXPECT_EQ(output.shape, (Shape{2, 6}));
        EXPECT_EQ(Tokens(output), (std::vector<int64_t>{0, 0, 1, 2, 0, 1, 0, 0, 2, 0, 1, 2}));
        ASSERT_EQ(seen_shapes.size(), 3u);
        for (int64_t step = 0; step < 3; ++step) {
          EXPECT_EQ(seen_shapes[step], (Shape{axes, 2, persistent && step > 0 ? 1 : 3 + step}));
          std::vector<int64_t> expected;
          for (int64_t axis = 0; axis < axes; ++axis)
            for (int64_t row = 0; row < 2; ++row) {
              if (!persistent || step == 0)
                expected.insert(expected.end(), prefill.begin() + (axis * 2 + row) * 3,
                                prefill.begin() + (axis * 2 + row + 1) * 3);
              const int64_t base = supplied ? (row == 0    ? 9
                                               : axes == 2 ? 7
                                                           : 8)
                                            : (row == 0 ? 1 : 0);
              for (int64_t generated = persistent && step > 0 ? step : 1; generated <= step;
                   ++generated)
                expected.push_back(base + generated);
            }
          EXPECT_EQ(seen_positions[step], expected);
        }
        feeds.erase("position_ids");
      }
      options.position_axes = axes + 1;
      EXPECT_NE(InvalidArgumentMessage([&]() {
                  Generate(model, context, feeds, options);
                }).find("axis count mismatch"),
                std::string::npos);
      options.position_axes = 0;
      for (const auto &values :
           {std::vector<int64_t>{-1}, std::vector<int64_t>{std::numeric_limits<int64_t>::max()}}) {
        std::vector<int64_t> bad(axes * 2 * 3, 0);
        bad[0] = values[0];
        feeds.emplace("position_ids", RuntimeValue(Tensor::FromInt64({axes, 2, 3}, bad)));
        EXPECT_NE(InvalidArgumentMessage([&]() {
                    Generate(model, context, feeds, options);
                  }).find("invalid or overflowing position"),
                  std::string::npos);
        feeds.erase("position_ids");
      }
      feeds.emplace("position_ids", RuntimeValue(Tensor::FromInt64({2, 3}, {0, 0, 1, 0, 0, 0})));
      EXPECT_NE(InvalidArgumentMessage([&]() {
                  Generate(model, context, feeds, options);
                }).find("shape or type mismatch"),
                std::string::npos);
      feeds.erase("position_ids");
      feeds.emplace("position_ids", RuntimeValue(Tensor::FromFloat(
                                        {axes, 2, 3}, std::vector<float>(axes * 2 * 3, 0))));
      EXPECT_NE(InvalidArgumentMessage([&]() {
                  Generate(model, context, feeds, options);
                }).find("shape or type mismatch"),
                std::string::npos);
      feeds.erase("position_ids");
      shape->mutable_dim(0)->clear_dim_value();
      EXPECT_NE(InvalidArgumentMessage([&]() {
                  Generate(model, context, feeds, options);
                }).find("requires position_axes"),
                std::string::npos);
      options.position_axes = axes;
      EXPECT_EQ(Generate(model, context, feeds, options).shape, (Shape{2, 6}));
      options.position_axes = 0;
      shape->clear_dim();
      shape->add_dim()->set_dim_param("B");
      shape->add_dim()->set_dim_param("S");
      options.position_axes = axes;
      EXPECT_NE(InvalidArgumentMessage([&]() {
                  Generate(model, context, feeds, options);
                }).find("require rank-3"),
                std::string::npos);
      options.position_axes = 0;
      shape->add_dim()->set_dim_param("invalid");
      EXPECT_NE(InvalidArgumentMessage([&]() {
                  Generate(model, context, feeds, options);
                }).find("requires position_axes"),
                std::string::npos);
      shape->add_dim()->set_dim_param("invalid");
      EXPECT_NE(InvalidArgumentMessage([&]() {
                  Generate(model, context, feeds, options);
                }).find("rank 2 or 3"),
                std::string::npos);
    }
  }
}

TEST(Generation, PipelineUsesOneContextAndDeclaredGraphNames) {
  auto embedding = PipelineModel("Embed",
                                 {{"input_ids", TensorProto::INT64},
                                  {"attention_mask", TensorProto::INT64},
                                  {"position_ids", TensorProto::INT64}},
                                 "inputs_embeds");
  auto prefill = PipelineModel("Prefill",
                               {{"input_ids", TensorProto::INT64},
                                {"inputs_embeds", TensorProto::FLOAT},
                                {"vision", TensorProto::FLOAT}},
                               "logits");
  RuntimeSession prefill_session(prefill);
  auto executor = prefill_session.cpu_executor();
  RuntimeContext context(RuntimeContextOptions{.cpu_executor = executor.get()});
  RawBufferAllocator *allocator = nullptr;
  std::vector<std::string> calls;
  const auto check_context = [&](const NodeProto &node, RuntimeContext &rt) {
    EXPECT_EQ(&rt, &context);
    EXPECT_EQ(rt.cpu_executor(), executor.get());
    if (allocator == nullptr)
      allocator = rt.execution_allocator();
    EXPECT_EQ(rt.execution_allocator(), allocator);
    calls.push_back(node.op_type());
  };
  context.RegisterCustomKernel(
      "test.pipeline", "Embed", [&](const NodeProto &node, RuntimeContext &rt) {
        check_context(node, rt);
        const Tensor &ids = rt.Get("input_ids");
        EXPECT_EQ(rt.Get("attention_mask").shape, ids.shape);
        EXPECT_EQ(rt.Get("position_ids").shape, ids.shape);
        EXPECT_EQ(rt.Get("position_ids").AsInt64()[ids.element_count() - 1], ids.shape[1] - 1);
        std::vector<float> logits(static_cast<size_t>(ids.element_count()) * 3, 0);
        for (int64_t i = 0; i < ids.element_count(); ++i)
          logits[static_cast<size_t>(i) * 3 + (ids.AsInt64()[i] + 1) % 3] = 4;
        rt.Put(node.output(0), Tensor::FromFloat({1, ids.shape[1], 3}, logits));
      });
  context.RegisterCustomKernel(
      "test.pipeline", "Prefill", [&](const NodeProto &node, RuntimeContext &rt) {
        check_context(node, rt);
        const Tensor &ids = rt.Get("input_ids");
        EXPECT_EQ(ids.shape[1], rt.Get("inputs_embeds").shape[1]);
        EXPECT_EQ(ids.AsInt64()[ids.element_count() - 1], (ids.shape[1] - 1) % 3);
        EXPECT_FLOAT_EQ(rt.Get("vision").AsFloat()[0], 0);
        rt.Put(node.output(0), rt.Get("inputs_embeds").BorrowView());
      });
  PipelineProto pipeline = MakeGenerationPipeline(std::move(prefill), std::move(embedding));
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))},
                        {"vision", RuntimeValue(Tensor::FromFloat({1, 1, 3}, {0, 0, 0}))}};
  GenerationOptions options;
  options.max_new_tokens = 3;
  for (int repeat = 0; repeat < 2; ++repeat) {
    calls.clear();
    EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options)),
              (std::vector<int64_t>{0, 1, 2, 0}));
    EXPECT_EQ(calls, (std::vector<std::string>{"Embed", "Prefill", "Embed", "Prefill", "Embed",
                                               "Prefill"}));
  }
}

TEST(Generation, PipelineRejectsPrivateValueNameCollisionsBeforeExecution) {
  for (bool persistent : {false, true}) {
    for (PrivateValueKind kind :
         {PrivateValueKind::kInitializer, PrivateValueKind::kEncodedInitializer,
          PrivateValueKind::kPagedCacheInitializer, PrivateValueKind::kIntermediate,
          PrivateValueKind::kNestedIntermediate}) {
      SCOPED_TRACE(persistent);
      SCOPED_TRACE(static_cast<int>(kind));
      auto embedding = PipelineModel("Embed", {{"input_ids", TensorProto::INT64}}, "inputs_embeds");
      auto language = PipelineModel("Prefill", {{"inputs_embeds", TensorProto::FLOAT}}, "logits");
      AddPrivateValue(*embedding.mutable_graph(), kind, 0);
      AddPrivateValue(*language.mutable_graph(), kind, 1);
      if (persistent)
        AddPersistentState(language);
      RuntimeSession source(language);
      RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
      int calls = 0;
      context.RegisterCustomKernel("test.pipeline", "Embed",
                                   [&](const NodeProto &, RuntimeContext &) { ++calls; });
      context.RegisterCustomKernel("test.pipeline", "Prefill",
                                   [&](const NodeProto &, RuntimeContext &) { ++calls; });
      RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
      if (persistent)
        feeds.emplace("state", RuntimeValue(Tensor::FromInt64({}, {0})));
      PipelineProto pipeline = MakeGenerationPipeline(std::move(language), std::move(embedding));
      GenerationOptions options;
      options.max_new_tokens = 1;
      for (int repeat = 0; repeat < 2; ++repeat) {
        const std::string message =
            InvalidArgumentMessage([&]() { Generate(pipeline, context, feeds, options); });
        EXPECT_NE(message.find("private value name 'private_collision' is shared"),
                  std::string::npos)
            << message;
      }
      EXPECT_EQ(calls, 0);
    }
  }
}

TEST(Generation, PipelineAllowsInitializerBackedEmbeddingConnection) {
  for (bool persistent : {false, true}) {
    SCOPED_TRACE(persistent);
    auto embedding = PipelineModel("Unused", {{"input_ids", TensorProto::INT64}}, "inputs_embeds");
    embedding.mutable_graph()->clear_node();
    TensorProto *initializer = embedding.mutable_graph()->add_initializer();
    initializer->set_name("inputs_embeds");
    initializer->set_data_type(TensorProto::FLOAT);
    for (int64_t dimension : {1, 1, 3})
      initializer->add_dims(dimension);
    for (float value : {0.0f, 4.0f, 0.0f})
      initializer->add_float_data(value);
    auto language = PipelineModel("Prefill", {{"inputs_embeds", TensorProto::FLOAT}}, "logits");
    if (persistent)
      AddPersistentState(language);
    RuntimeSession source(language);
    RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
    int calls = 0;
    context.RegisterCustomKernel(
        "test.pipeline", "Prefill", [&](const NodeProto &node, RuntimeContext &runtime) {
          ++calls;
          runtime.Put(node.output(0), runtime.Get("inputs_embeds").BorrowView());
          if (persistent)
            runtime.Put(node.output(1),
                        Tensor::FromInt64({}, {runtime.Get("state").AsInt64()[0] + 1}));
        });
    RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
    if (persistent)
      feeds.emplace("state", RuntimeValue(Tensor::FromInt64({}, {0})));
    GenerationOptions options;
    options.max_new_tokens = 2;
    EXPECT_EQ(Tokens(Generate(MakeGenerationPipeline(std::move(language), std::move(embedding)),
                              context, feeds, options)),
              (std::vector<int64_t>{0, 1, 1}));
    EXPECT_EQ(calls, 2);
  }
}

TEST(Generation, PipelineRejectsReachableFunctionDefaultGraphInitializerCollision) {
  auto embedding =
      PipelineModel("EmbedFunction", {{"input_ids", TensorProto::INT64}}, "inputs_embeds");
  FunctionProto *function = embedding.add_functions();
  function->set_domain("test.pipeline");
  function->set_name("EmbedFunction");
  function->add_input("X");
  function->add_output("Y");
  auto *opset = function->add_opset_import();
  opset->set_domain("test.pipeline");
  opset->set_version(1);
  AttributeProto *body_default = function->add_attribute_proto();
  body_default->set_name("body");
  body_default->set_type(AttributeProto::GRAPH);
  GraphProto *body = body_default->mutable_g();
  TensorProto *embedding_weight = body->add_initializer();
  embedding_weight->set_name("weight");
  embedding_weight->set_data_type(TensorProto::FLOAT);
  embedding_weight->add_dims(1);
  embedding_weight->add_float_data(1);
  NodeProto *function_node = function->add_node();
  function_node->set_domain("test.pipeline");
  function_node->set_op_type("UseBody");
  function_node->add_input("X");
  function_node->add_output("Y");
  AttributeProto *body_reference = function_node->add_attribute();
  body_reference->set_name("body");
  body_reference->set_ref_attr_name("body");
  body_reference->set_type(AttributeProto::GRAPH);

  auto language = PipelineModel("Prefill", {{"inputs_embeds", TensorProto::FLOAT}}, "logits");
  TensorProto *language_weight = language.mutable_graph()->add_initializer();
  language_weight->set_name("weight");
  language_weight->set_data_type(TensorProto::FLOAT);
  language_weight->add_dims(2);
  language_weight->add_float_data(2);
  language_weight->add_float_data(3);
  AddPersistentState(language);
  RuntimeSession source(language);
  RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
  int calls = 0;
  context.RegisterCustomKernel("test.pipeline", "Prefill",
                               [&](const NodeProto &, RuntimeContext &) { ++calls; });
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))},
                        {"state", RuntimeValue(Tensor::FromInt64({}, {0}))}};
  GenerationOptions options;
  options.max_new_tokens = 1;

  const std::string message = InvalidArgumentMessage([&]() {
    Generate(MakeGenerationPipeline(std::move(language), std::move(embedding)), context, feeds,
             options);
  });
  EXPECT_NE(message.find("private value name 'weight' is shared"), std::string::npos) << message;
  EXPECT_EQ(calls, 0);
}

TEST(Generation, PipelineRejectsReachableFunctionIntermediateCollision) {
  auto embedding =
      PipelineModel("EmbedFunction", {{"input_ids", TensorProto::INT64}}, "inputs_embeds");
  FunctionProto *function = embedding.add_functions();
  function->set_domain("test.pipeline");
  function->set_name("EmbedFunction");
  function->add_input("X");
  function->add_output("Y");
  auto *opset = function->add_opset_import();
  opset->set_domain("");
  opset->set_version(18);
  NodeProto *constant = function->add_node();
  constant->set_op_type("Constant");
  constant->add_output("weight");
  AttributeProto *value = constant->add_attribute();
  value->set_name("value");
  value->set_type(AttributeProto::TENSOR);
  value->mutable_t()->set_data_type(TensorProto::FLOAT);
  value->mutable_t()->add_dims(1);
  value->mutable_t()->add_float_data(1);
  NodeProto *identity = function->add_node();
  identity->set_op_type("Identity");
  identity->add_input("X");
  identity->add_output("Y");

  auto language = PipelineModel("Prefill", {{"inputs_embeds", TensorProto::FLOAT}}, "logits");
  TensorProto *language_weight = language.mutable_graph()->add_initializer();
  language_weight->set_name("weight");
  language_weight->set_data_type(TensorProto::FLOAT);
  language_weight->add_dims(2);
  language_weight->add_float_data(2);
  language_weight->add_float_data(3);
  AddPersistentState(language);
  RuntimeSession source(language);
  RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
  int calls = 0;
  context.RegisterCustomKernel("test.pipeline", "Prefill",
                               [&](const NodeProto &, RuntimeContext &) { ++calls; });
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))},
                        {"state", RuntimeValue(Tensor::FromInt64({}, {0}))}};
  GenerationOptions options;
  options.max_new_tokens = 1;

  const std::string message = InvalidArgumentMessage([&]() {
    Generate(MakeGenerationPipeline(std::move(language), std::move(embedding)), context, feeds,
             options);
  });
  EXPECT_NE(message.find("private value name 'weight' is shared"), std::string::npos) << message;
  EXPECT_EQ(calls, 0);
}

TEST(Generation, PipelineIgnoresPrivateValuesOfShadowedFunctionBodies) {
  for (bool global_kernel : {false, true}) {
    for (bool model_function : {false, true}) {
      auto embedding = PipelineModel("NativeEmbeddingCollision",
                                     {{"input_ids", TensorProto::INT64}}, "inputs_embeds");
      FunctionProto ignored;
      ignored.set_name("NativeEmbeddingCollision");
      ignored.set_domain("test.pipeline");
      ignored.add_opset("", 18);
      ignored.add_input("X");
      ignored.add_output("Y");
      auto *intermediate = ignored.add_node();
      intermediate->set_op_type("Identity");
      intermediate->add_input("X");
      intermediate->add_output("weight");
      auto *output = ignored.add_node();
      output->set_op_type("Identity");
      output->add_input("weight");
      output->add_output("Y");
      if (model_function)
        embedding.add_function(ignored);
      auto language = PipelineModel("Prefill", {{"inputs_embeds", TensorProto::FLOAT}}, "logits");
      auto *weight = language.mutable_graph()->add_initializer();
      weight->set_name("weight");
      weight->set_data_type(TensorProto::FLOAT);
      weight->add_dims(1);
      weight->add_float_data(2);
      RuntimeSession source(language);
      RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
      if (!model_function)
        context.functions().emplace("test.pipeline:NativeEmbeddingCollision:", &ignored);
      int calls = 0;
      const auto embed = [&](const NodeProto &node, RuntimeContext &rt) {
        ++calls;
        rt.Put(node.output(0), Tensor::FromFloat({1, 1, 3}, {0, 4, 0}));
      };
      if (global_kernel)
        RegisterGlobalCustomKernel("test.pipeline", "NativeEmbeddingCollision", embed);
      else
        context.RegisterCustomKernel("test.pipeline", "NativeEmbeddingCollision", embed);
      ScopeExit cleanup([&]() noexcept {
        if (global_kernel)
          UnregisterGlobalCustomKernel("test.pipeline", "NativeEmbeddingCollision");
      });
      context.RegisterCustomKernel("test.pipeline", "Prefill",
                                   [](const NodeProto &node, RuntimeContext &rt) {
                                     rt.Put(node.output(0), rt.Get(node.input(0)).BorrowView());
                                   });
      RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
      GenerationOptions options;
      options.max_new_tokens = 1;
      EXPECT_EQ(Tokens(Generate(MakeGenerationPipeline(std::move(language), std::move(embedding)),
                                context, feeds, options)),
                (std::vector<int64_t>{0, 1}));
      EXPECT_EQ(calls, 1);
    }
  }
}

TEST(Generation, PipelineRejectsContextFunctionGraphInitializerCollision) {
  auto embedding =
      PipelineModel("ContextStage", {{"input_ids", TensorProto::INT64}}, "inputs_embeds");
  const FunctionProto context_function = FunctionWithPrivateGraphInitializer("ContextStage");
  auto language = PipelineModel("Prefill", {{"inputs_embeds", TensorProto::FLOAT}}, "logits");
  TensorProto *language_weight = language.mutable_graph()->add_initializer();
  language_weight->set_name("weight");
  language_weight->set_data_type(TensorProto::FLOAT);
  language_weight->add_dims(2);
  language_weight->add_float_data(2);
  language_weight->add_float_data(3);
  AddPersistentState(language);
  RuntimeSession source(language);
  RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
  context.functions().emplace("test.pipeline:ContextStage:", &context_function);
  int calls = 0;
  context.RegisterCustomKernel("test.pipeline", "Prefill",
                               [&](const NodeProto &, RuntimeContext &) { ++calls; });
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))},
                        {"state", RuntimeValue(Tensor::FromInt64({}, {0}))}};
  GenerationOptions options;
  options.max_new_tokens = 1;

  const std::string message = InvalidArgumentMessage([&]() {
    Generate(MakeGenerationPipeline(std::move(language), std::move(embedding)), context, feeds,
             options);
  });
  EXPECT_NE(message.find("private value name 'weight' is shared"), std::string::npos) << message;
  EXPECT_EQ(calls, 0);
}

TEST(Generation, PipelineCachesSharedFunctionBodyScans) {
  constexpr int depth = 19;
  auto embedding = PipelineModel("Shared18", {{"input_ids", TensorProto::INT64}}, "inputs_embeds");
  AddSharedFunctionChain(embedding, depth);
  auto language = PipelineModel("Prefill", {{"inputs_embeds", TensorProto::FLOAT}}, "logits");
  RuntimeContext context;
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
  GenerationOptions options;
  options.max_new_tokens = 0;

  const auto start = std::chrono::steady_clock::now();
  const Tensor result = Generate(MakeGenerationPipeline(std::move(language), std::move(embedding)),
                                 context, feeds, options);
  const auto duration = std::chrono::steady_clock::now() - start;

  EXPECT_EQ(Tokens(result), (std::vector<int64_t>{0}));
  EXPECT_LT(duration, std::chrono::seconds(1));
}

TEST(Generation, PipelineFunctionScanCacheIncludesGraphAttributeBindings) {
  auto embedding = PipelineModel("Wrapper", {{"input_ids", TensorProto::INT64}}, "inputs_embeds");
  FunctionProto *shared = embedding.add_functions();
  shared->set_domain("test.pipeline");
  shared->set_name("Shared");
  shared->add_input("X");
  shared->add_output("Y");
  shared->add_attribute("body");
  auto *shared_opset = shared->add_opset_import();
  shared_opset->set_domain("test.pipeline");
  shared_opset->set_version(1);
  NodeProto *use_body = shared->add_node();
  use_body->set_domain("test.pipeline");
  use_body->set_op_type("UseBody");
  use_body->add_input("X");
  use_body->add_output("Y");
  AttributeProto *body_reference = use_body->add_attribute();
  body_reference->set_name("body");
  body_reference->set_ref_attr_name("body");
  body_reference->set_type(AttributeProto::GRAPH);

  FunctionProto *wrapper = embedding.add_functions();
  wrapper->set_domain("test.pipeline");
  wrapper->set_name("Wrapper");
  wrapper->add_input("X");
  wrapper->add_output("Y");
  auto *wrapper_opset = wrapper->add_opset_import();
  wrapper_opset->set_domain("test.pipeline");
  wrapper_opset->set_version(1);
  for (int call = 0; call < 2; ++call) {
    NodeProto *nested = wrapper->add_node();
    nested->set_domain("test.pipeline");
    nested->set_op_type("Shared");
    nested->add_input("X");
    nested->add_output(call == 0 ? "unused" : "Y");
    AttributeProto *body = nested->add_attribute();
    body->set_name("body");
    body->set_type(AttributeProto::GRAPH);
    if (call != 0) {
      TensorProto *weight = body->mutable_g()->add_initializer();
      weight->set_name("weight");
      weight->set_data_type(TensorProto::FLOAT);
      weight->add_dims(1);
      weight->add_float_data(1);
    }
  }

  auto language = PipelineModel("Prefill", {{"inputs_embeds", TensorProto::FLOAT}}, "logits");
  TensorProto *language_weight = language.mutable_graph()->add_initializer();
  language_weight->set_name("weight");
  language_weight->set_data_type(TensorProto::FLOAT);
  language_weight->add_dims(2);
  language_weight->add_float_data(2);
  language_weight->add_float_data(3);
  AddPersistentState(language);
  RuntimeSession source(language);
  RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))},
                        {"state", RuntimeValue(Tensor::FromInt64({}, {0}))}};
  GenerationOptions options;
  options.max_new_tokens = 1;

  const std::string message = InvalidArgumentMessage([&]() {
    Generate(MakeGenerationPipeline(std::move(language), std::move(embedding)), context, feeds,
             options);
  });
  EXPECT_NE(message.find("private value name 'weight' is shared"), std::string::npos) << message;
}

TEST(Generation, PipelineScopesModelFunctionsWithoutChangingTheCallerRegistry) {
  auto embedding =
      PipelineModel("EmbeddingStage", {{"input_ids", TensorProto::INT64}}, "inputs_embeds");
  auto *function = embedding.add_functions();
  function->set_domain("test.pipeline");
  function->set_name("EmbeddingStage");
  function->add_input("X");
  function->add_output("Y");
  auto *opset = function->add_opset_import();
  opset->set_domain("test.pipeline");
  opset->set_version(1);
  auto *node = function->add_node();
  node->set_domain("test.pipeline");
  node->set_op_type("Inner");
  node->add_input("X");
  node->add_output("Y");
  auto *inner = embedding.add_functions();
  inner->set_domain("test.pipeline");
  inner->set_name("Inner");
  inner->add_input("A");
  inner->add_output("B");
  auto *inner_opset = inner->add_opset_import();
  inner_opset->set_domain("test.pipeline");
  inner_opset->set_version(1);
  auto *inner_node = inner->add_node();
  inner_node->set_domain("test.pipeline");
  inner_node->set_op_type("Embed");
  inner_node->add_input("A");
  inner_node->add_output("B");
  PipelineProto pipeline;
  *pipeline.mutable_embedding() = std::move(embedding);
  for (bool persistent : {false, true}) {
    SCOPED_TRACE(persistent);
    auto prefill = PipelineModel("Stage", {{"inputs_embeds", TensorProto::FLOAT}}, "logits");
    TensorProto *function_formal_name = prefill.mutable_graph()->add_initializer();
    function_formal_name->set_name("Y");
    function_formal_name->set_data_type(TensorProto::FLOAT);
    function_formal_name->add_dims(1);
    function_formal_name->add_float_data(7);
    TensorProto *shadowed_context_name = prefill.mutable_graph()->add_initializer();
    shadowed_context_name->set_name("weight");
    shadowed_context_name->set_data_type(TensorProto::FLOAT);
    shadowed_context_name->add_dims(1);
    shadowed_context_name->add_float_data(9);
    if (persistent) {
      auto *graph = prefill.mutable_graph();
      auto *input = graph->add_input();
      input->set_name("counter");
      input->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::INT64);
      input->mutable_type()->mutable_tensor_type()->mutable_shape();
      auto *output = graph->add_output();
      output->CopyFrom(*input);
      output->set_name("next_counter");
      graph->mutable_node(0)->add_input("counter");
      graph->mutable_node(0)->add_output("next_counter");
      auto *binding = graph->add_persistent_bindings();
      binding->set_input_name("counter");
      binding->set_output_name("next_counter");
    }
    RuntimeSession source(prefill);
    RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
    const FunctionProto shadowed_context_function = FunctionWithPrivateGraphInitializer("Inner");
    context.functions().emplace("test.pipeline:Inner:", &shadowed_context_function);
    context.functions().emplace("test.pipeline:Other:", &pipeline.embedding().functions()[0]);
    const FunctionMap original_functions = context.functions();
    int prefill_calls = 0;
    bool fail = false;
    context.RegisterCustomKernel(
        "test.pipeline", "Embed", [](const NodeProto &node, RuntimeContext &rt) {
          const Tensor &ids = rt.Get(node.input(0));
          std::vector<float> logits(static_cast<size_t>(ids.element_count()) * 3, 0);
          for (int64_t i = 0; i < ids.element_count(); ++i)
            logits[static_cast<size_t>(i) * 3 + (ids.AsInt64()[i] + 1) % 3] = 4;
          rt.Put(node.output(0), Tensor::FromFloat({1, ids.shape[1], 3}, logits));
        });
    context.RegisterCustomKernel(
        "test.pipeline", "Stage", [&](const NodeProto &node, RuntimeContext &rt) {
          ++prefill_calls;
          EXT_ENFORCE_INVALID(!fail, "prefill failed");
          rt.Put(node.output(0), rt.Get(node.input(0)).BorrowView());
          if (persistent)
            rt.Put(node.output(1), Tensor::FromInt64({}, {rt.Get("counter").AsInt64()[0] + 1}));
        });
    RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
    if (persistent)
      feeds.emplace("counter", RuntimeValue(Tensor::FromInt64({}, {0})));
    *pipeline.mutable_prefill() = std::move(prefill);
    GenerationOptions options;
    options.max_new_tokens = 3;
    for (int repeat = 0; repeat < 2; ++repeat) {
      EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options)),
                (std::vector<int64_t>{0, 1, 2, 0}));
      EXPECT_EQ(context.functions(), original_functions);
    }
    EXPECT_EQ(prefill_calls, 6);
    fail = true;
    EXPECT_THROW(Generate(pipeline, context, feeds, options), std::invalid_argument);
    EXPECT_EQ(prefill_calls, 7);
    EXPECT_EQ(context.functions(), original_functions);
  }
}

TEST(Generation, PipelineSeedsExtensionInitializersAndHonorsFeedOverrides) {
  auto embedding = PipelineModel("Embed",
                                 {{"input_ids", TensorProto::INT64},
                                  {"weights", TensorProto::FLOAT},
                                  {"cache", TensorProto::FLOAT}},
                                 "inputs_embeds");
  auto *graph = embedding.mutable_graph();
  auto *weights = graph->add_extended_initializer()->mutable_encoded_value();
  weights->set_name("weights");
  auto *logical = weights->mutable_logical_type()->mutable_tensor_type();
  logical->set_elem_type(TensorProto::FLOAT);
  logical->mutable_shape()->add_dim()->set_dim_value(1);
  auto *affine = weights->mutable_affine();
  affine->set_storage_type(TensorProto::INT8);
  affine->mutable_scale()->set_data_type(TensorProto::FLOAT);
  affine->mutable_scale()->add_float_data(0.5f);
  affine->mutable_zero_point()->set_data_type(TensorProto::INT8);
  affine->mutable_zero_point()->add_int32_data(0);
  weights->set_raw_data(std::string(1, '\2'));
  *graph->mutable_input(1)->mutable_type() = weights->logical_type();
  auto *cache = graph->add_extended_initializer()->mutable_paged_cache();
  cache->set_name("cache");
  auto *block = cache->add_blocks();
  block->set_start(0);
  block->set_length(1);
  for (auto *tensor : {block->mutable_key(), block->mutable_value()}) {
    tensor->set_data_type(TensorProto::FLOAT);
    for (int64_t dim : {1, 1, 1, 1})
      tensor->add_dims(dim);
    tensor->add_float_data(5);
  }
  *graph->mutable_input(2)->mutable_type() = TypeProto{};
  graph->mutable_input(2)->mutable_type()->mutable_struct_type();
  auto prefill = PipelineModel("Prefill", {{"inputs_embeds", TensorProto::FLOAT}}, "logits");
  RuntimeSession source(prefill);
  RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
  bool override_weights = false;
  int calls = 0;
  context.RegisterCustomKernel(
      "test.pipeline", "Embed", [&](const NodeProto &node, RuntimeContext &rt) {
        ++calls;
        if (override_weights) {
          EXPECT_FLOAT_EQ(rt.Get("weights").AsFloat()[0], 7);
        } else {
          const auto &value = rt.GetValue("weights");
          EXPECT_EQ(value.kind, RuntimeValue::Kind::kEncoded);
          EXPECT_EQ(value.Encoded().raw_data().size(), 1u);
        }
        const auto &value = rt.GetValue("cache");
        EXPECT_TRUE(value.HasPagedCacheStructure());
        EXPECT_FLOAT_EQ(value.fields.at("blocks").elements[0].fields.at("key").tensor.AsFloat()[0],
                        5);
        rt.Put(node.output(0), Tensor::FromFloat({1, 1, 3}, {0, 4, 0}));
      });
  context.RegisterCustomKernel("test.pipeline", "Prefill",
                               [](const NodeProto &node, RuntimeContext &rt) {
                                 rt.Put(node.output(0), rt.Get(node.input(0)).BorrowView());
                               });
  PipelineProto pipeline = MakeGenerationPipeline(std::move(prefill), std::move(embedding));
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
  GenerationOptions options;
  options.max_new_tokens = 2;
  EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options)), (std::vector<int64_t>{0, 1, 1}));
  override_weights = true;
  feeds.emplace("weights", RuntimeValue(Tensor::FromFloat({1}, {7})));
  EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options)), (std::vector<int64_t>{0, 1, 1}));
  EXPECT_EQ(calls, 4);
}

TEST(Generation, PipelinePreservesStructuredSequenceFeeds) {
  auto embedding =
      PipelineModel("Embed", {{"input_ids", TensorProto::INT64}, {"features", TensorProto::FLOAT}},
                    "inputs_embeds");
  auto *type = embedding.mutable_graph()->mutable_input(1)->mutable_type();
  *type = TypeProto{};
  auto *field = type->mutable_sequence_type()
                    ->mutable_elem_type()
                    ->mutable_struct_type()
                    ->mutable_structure()
                    ->add_field();
  field->set_name("value");
  auto *tensor_type = field->mutable_type()->mutable_tensor_type();
  tensor_type->set_elem_type(TensorProto::FLOAT);
  tensor_type->mutable_shape()->add_dim()->set_dim_value(1);
  auto prefill = PipelineModel("Prefill", {{"inputs_embeds", TensorProto::FLOAT}}, "logits");
  RuntimeSession source(prefill);
  RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
  RuntimeValueMap feeds{
      {"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))},
      {"features", RuntimeValue(std::vector<RuntimeValue>{RuntimeValue(
                       RuntimeValueMap{{"value", RuntimeValue(Tensor::FromFloat({1}, {3}))}})})}};
  const auto *payload = feeds.at("features").elements[0].fields.at("value").tensor.bytes();
  size_t count = 1;
  int calls = 0;
  context.RegisterCustomKernel(
      "test.pipeline", "Embed", [&](const NodeProto &node, RuntimeContext &rt) {
        ++calls;
        EXPECT_FALSE(rt.HasSequence("features"));
        const auto &value = rt.GetValue("features");
        EXPECT_EQ(value.kind, RuntimeValue::Kind::kSequence);
        EXPECT_EQ(value.elements.size(), count);
        if (count) {
          EXPECT_EQ(value.elements[0].kind, RuntimeValue::Kind::kStruct);
          EXPECT_EQ(value.elements[0].fields.at("value").tensor.bytes(), payload);
          EXPECT_FLOAT_EQ(value.elements[0].fields.at("value").tensor.AsFloat()[0], 3);
        }
        rt.Put(node.output(0), Tensor::FromFloat({1, 1, 3}, {0, 4, 0}));
      });
  context.RegisterCustomKernel("test.pipeline", "Prefill",
                               [](const NodeProto &node, RuntimeContext &rt) {
                                 rt.Put(node.output(0), rt.Get(node.input(0)).BorrowView());
                               });
  PipelineProto pipeline = MakeGenerationPipeline(std::move(prefill), std::move(embedding));
  GenerationOptions options;
  options.max_new_tokens = 2;
  EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options)), (std::vector<int64_t>{0, 1, 1}));
  count = 0;
  feeds.insert_or_assign("features", RuntimeValue(std::vector<RuntimeValue>{}));
  EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options)), (std::vector<int64_t>{0, 1, 1}));
  EXPECT_EQ(calls, 4);
}

TEST(Generation, PipelineRetainsPersistentSequenceFeedsAfterRebinding) {
  auto model = PipelineModel(
      "Step", {{"input_ids", TensorProto::INT64}, {"state", TensorProto::FLOAT}}, "logits");
  GraphProto *graph = model.mutable_graph();
  TypeProto *state_type = graph->mutable_input(1)->mutable_type();
  *state_type = TypeProto{};
  auto *element_type = state_type->mutable_sequence_type()->mutable_elem_type();
  element_type->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  element_type->mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(1);
  ValueInfoProto *next_state = graph->add_output();
  next_state->set_name("next_state");
  *next_state->mutable_type() = *state_type;
  graph->mutable_node(0)->add_output("next_state");
  auto *binding = graph->add_persistent_bindings();
  binding->set_input_name("state");
  binding->set_output_name("next_state");
  RuntimeSession source(model);
  RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
  int calls = 0;
  context.RegisterCustomKernel(
      "test.pipeline", "Step", [&](const NodeProto &node, RuntimeContext &rt) {
        ++calls;
        ASSERT_TRUE(rt.HasSequence("state"));
        const Sequence &state = rt.GetSequence("state");
        ASSERT_EQ(state.size(), 1u);
        EXPECT_FLOAT_EQ(state.at(0).AsFloat()[0], 3);
        rt.Put(node.output(0), Tensor::FromFloat({1, 1, 3}, {0, 4, 0}));
        rt.PutSequence(node.output(1),
                       Sequence(state.elem_type, Tensors{state.at(0).BorrowView()}));
      });
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))},
                        {"state", RuntimeValue(std::vector<RuntimeValue>{
                                      RuntimeValue(Tensor::FromFloat({1}, {3}))})}};
  GenerationOptions options;
  options.max_new_tokens = 2;
  EXPECT_EQ(Tokens(Generate(model, context, feeds, options)), (std::vector<int64_t>{0, 1, 1}));
  EXPECT_EQ(calls, 2);
  EXPECT_FLOAT_EQ(feeds.at("state").elements[0].tensor.AsFloat()[0], 3);
}

TEST(Generation, PipelineRequiresItsPrefillModel) {
  RuntimeContext context;
  EXPECT_THROW(Generate(PipelineProto{}, context, {}), std::invalid_argument);
}

TEST(Generation, MultipleEosAcrossModelsPipelinesAndPersistentDecoding) {
  struct Configuration {
    std::vector<int64_t> ids;
    std::optional<int64_t> padding;
    int64_t expected_padding;
  };
  const Configuration configurations[] = {{{2, 3}, std::nullopt, 2},
                                          {{3, 2, 3}, std::nullopt, 3},
                                          {{0, 2, 3}, std::nullopt, 0},
                                          {{2, 3}, 0, 0}};
  for (bool persistent : {false, true}) {
    for (int mode = 0; mode < 5; ++mode) {
      for (const auto &configuration : configurations) {
        SCOPED_TRACE(persistent);
        SCOPED_TRACE(mode);
        SCOPED_TRACE(configuration.expected_padding);
        const bool embedded = mode >= 3;
        const std::string input = embedded ? "inputs_embeds" : "input_ids";
        PipelineProto pipeline = MakeGenerationPipeline(PipelineModel(
            "Step", {{input, embedded ? TensorProto::FLOAT : TensorProto::INT64}}, "logits"));
        if (persistent)
          AddPersistentState(*pipeline.mutable_prefill());
        if (embedded)
          *pipeline.mutable_embedding() =
              PipelineModel("Embed", {{"input_ids", TensorProto::INT64}}, "inputs_embeds");
        GenerationOptions options;
        options.max_new_tokens = 3;
        options.eos_token_ids = configuration.ids;
        options.pad_token_id = configuration.padding;
        int observations = 0;
        options.max_logit_bytes = 64;
        options.on_step = [&](const GenerationStep &step) {
          EXPECT_EQ(step.index, observations);
          EXPECT_EQ(step.token_ids,
                    observations == 0 ? (std::vector<int64_t>{2, 1})
                                      : (std::vector<int64_t>{configuration.expected_padding, 3}));
          EXPECT_TRUE(step.raw_logits);
          if (step.raw_logits) {
            EXPECT_EQ(step.raw_logits->shape, (Shape{2, 4}));
            EXPECT_FLOAT_EQ(step.raw_logits->AsFloat()[2], 4);
          }
          ++observations;
          return true;
        };
        pipeline.set_max_new_tokens(options.max_new_tokens);
        for (int64_t id : configuration.ids)
          pipeline.add_eos_token_ids(id);
        if (configuration.padding)
          pipeline.set_pad_token_id(*configuration.padding);
        RuntimeSession source(pipeline.prefill());
        RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
        int calls = 0;
        context.RegisterCustomKernel(
            "test.pipeline", "Embed", [](const NodeProto &node, RuntimeContext &rt) {
              const int64_t length = rt.Get("input_ids").shape[1];
              rt.Put(node.output(0),
                     Tensor::FromFloat({2, length, 1}, std::vector<float>(2 * length, 0)));
            });
        context.RegisterCustomKernel(
            "test.pipeline", "Step", [&](const NodeProto &node, RuntimeContext &rt) {
              EXPECT_EQ(rt.Get(input).shape[1], persistent ? 1 : calls + 1);
              if (persistent) {
                EXPECT_EQ(rt.Get("state").AsInt64()[0], calls);
                rt.Put("next_state", Tensor::FromInt64({}, {calls + 1}));
              }
              rt.Put(node.output(0),
                     Tensor::FromFloat({2, 4}, calls == 0
                                                   ? std::vector<float>{0, 0, 4, 0, 0, 4, 0, 0}
                                                   : std::vector<float>{0, 0, 4, 0, 0, 0, 0, 4}));
              ++calls;
            });
        RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({2, 1}, {0, 1}))}};
        if (persistent)
          feeds.emplace("state", RuntimeValue(Tensor::FromInt64({}, {0})));
        Tensor result;
        if (mode == 0) {
          result = Generate(pipeline.prefill(), context, feeds, options);
        } else if (mode == 1) {
          // Explicit options override stored EOS settings as well as the token limit.
          pipeline.ref_eos_token_ids() = {0};
          pipeline.set_max_new_tokens(1);
          result = Generate(pipeline, context, feeds, options);
        } else if (mode == 3) {
          result = Generate(pipeline.prefill(), &pipeline.embedding(), context, feeds, options);
        } else {
          PipelineProto restored;
          std::string serialized;
          ASSERT_TRUE(pipeline.SerializeToString(serialized));
          ASSERT_TRUE(restored.ParseFromString(serialized));
          result = Generate(restored, context, feeds);
        }
        EXPECT_EQ(Tokens(result),
                  (std::vector<int64_t>{0, 2, configuration.expected_padding, 1, 1, 3}));
        EXPECT_EQ(calls, 2);
        EXPECT_EQ(observations, mode == 2 || mode == 4 ? 0 : 2);
        if (persistent) {
          EXPECT_EQ(feeds.at("state").tensor.AsInt64()[0], 0);
        }
      }
    }
  }
}

TEST(Generation, MultipleEosValidatesEveryIdBeforeSampling) {
  ModelProto model = PipelineModel("Step", {{"input_ids", TensorProto::INT64}}, "logits");
  RuntimeSession source(model);
  RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
  int calls = 0;
  context.RegisterCustomKernel("test.pipeline", "Step",
                               [&](const NodeProto &node, RuntimeContext &rt) {
                                 ++calls;
                                 rt.Put(node.output(0), Tensor::FromFloat({1, 4}, {0, 4, 0, 0}));
                               });
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
  for (int64_t invalid : std::vector<int64_t>{-1, 4, std::numeric_limits<int64_t>::max()}) {
    for (bool stored : {false, true}) {
      SCOPED_TRACE(invalid);
      SCOPED_TRACE(stored);
      calls = 0;
      GenerationOptions options;
      options.max_new_tokens = invalid < 0 ? 0 : 3;
      options.pad_token_id = 0;
      options.eos_token_ids = {2, invalid};
      std::string message;
      if (stored) {
        PipelineProto pipeline;
        *pipeline.mutable_prefill() = model;
        pipeline.set_max_new_tokens(options.max_new_tokens);
        pipeline.set_pad_token_id(0);
        for (int64_t id : options.eos_token_ids)
          pipeline.add_eos_token_ids(id);
        message = InvalidArgumentMessage([&]() { Generate(pipeline, context, feeds); });
      } else {
        message = InvalidArgumentMessage([&]() { Generate(model, context, feeds, options); });
      }
      EXPECT_NE(message.find("got " + std::to_string(invalid)), std::string::npos) << message;
      if (invalid >= 0) {
        EXPECT_NE(message.find("valid range is [0, 4)"), std::string::npos) << message;
      }
      EXPECT_EQ(calls, invalid < 0 ? 0 : 1);
    }
  }
}

TEST(Generation, PipelineUsesStoredOptionsAndRejectsUnsupportedSettings) {
  PipelineProto pipeline = MakeGenerationPipeline(PipelineModel("Step",
                                                                {{"tokens", TensorProto::INT64},
                                                                 {"mask", TensorProto::INT64},
                                                                 {"positions", TensorProto::INT64}},
                                                                "scores"));
  pipeline.set_max_new_tokens(8);
  pipeline.set_temperature(2);
  pipeline.set_seed(7);
  pipeline.set_input_ids_name("tokens");
  pipeline.set_logits_name("scores");
  pipeline.set_attention_mask_name("mask");
  pipeline.set_position_ids_name("positions");
  RuntimeSession source(pipeline.prefill());
  RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
  context.RegisterCustomKernel("test.pipeline", "Step",
                               [](const NodeProto &node, RuntimeContext &rt) {
                                 EXPECT_EQ(rt.Get("tokens").shape[0], 1);
                                 EXPECT_EQ(rt.Get("mask").shape[0], 1);
                                 EXPECT_EQ(rt.Get("positions").shape[0], 1);
                                 rt.Put(node.output(0), Tensor::FromFloat({1, 1, 3}, {0, 0, 0}));
                               });
  RuntimeValueMap feeds{{"tokens", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))},
                        {"mask", RuntimeValue(Tensor::FromInt64({1, 1}, {1}))},
                        {"positions", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
  const auto first = Tokens(Generate(pipeline, context, feeds));
  const auto second = Tokens(Generate(pipeline, context, feeds));
  EXPECT_EQ(first.size(), 9u);
  EXPECT_EQ(first, second);

  GenerationOptions options;
  options.max_new_tokens = 1;
  options.temperature = 0;
  options.input_ids_name = "tokens";
  options.logits_name = "scores";
  options.attention_mask_name = "mask";
  options.position_ids_name = "positions";
  EXPECT_EQ(Tokens(Generate(pipeline, context, feeds, options)).size(), 2u);

  pipeline.set_top_k(1);
  EXPECT_EQ(Tokens(Generate(pipeline, context, feeds)), (std::vector<int64_t>(9, 0)));
  pipeline.clear_top_k();
  pipeline.set_top_p(0.25f);
  EXPECT_EQ(Tokens(Generate(pipeline, context, feeds)), (std::vector<int64_t>(9, 0)));
  pipeline.clear_top_p();
  *pipeline.mutable_decode() = PipelineModel("Decode", {{"tokens", TensorProto::INT64}}, "scores");
  EXPECT_THROW(Generate(pipeline, context, feeds), std::invalid_argument);
}

TEST(Generation, FiltersCandidatesWithStableTiesAndSeededSampling) {
  onnx_kernels::RegisterKernelFunctions();
  struct Case {
    std::vector<float> logits;
    double temperature;
    int64_t k;
    std::optional<double> p;
    std::set<int64_t> allowed;
  };
  for (const auto &test : std::vector<Case>{
           {{0, 0, 0, 0}, 1., 2, {}, {0, 1}},
           {{0, 0, 0, 0}, 1., 0, .5, {0, 1}},
           {{0, 0, 0, 0}, 1., 2, .5, {0}},
           {{0, 0, 0, 0}, 1., 3, .5, {0, 1}},
           {{0, 0, 0, 0}, 1., 1, {}, {0}},
           {{0, 1, 2, 3}, 1., 0, .6, {3}},
           {{0, 1, 2, 3}, 2., 0, .6, {2, 3}},
           {{0, 1, 2, 3}, 1., 2, .7, {3}},
           {{0, 0, 0, 0}, 1., 0, std::numeric_limits<double>::denorm_min(), {0}},
           {{0, 0, 0, 0}, 1., 4, 1., {0, 1, 2, 3}},
           {{0, 0, 0, 0}, 1., std::numeric_limits<int64_t>::max(), {}, {0, 1, 2, 3}}}) {
    SCOPED_TRACE(test.k);
    SCOPED_TRACE(test.p.value_or(1.));
    auto model = SamplingModel(Tensor::FromFloat({1, 4}, test.logits));
    RuntimeContext context;
    RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
    GenerationOptions options;
    options.max_new_tokens = 96;
    options.temperature = test.temperature;
    options.top_k = test.k;
    options.top_p = test.p;
    options.seed = 7;
    const auto first = Tokens(Generate(model, context, feeds, options));
    EXPECT_EQ(first, Tokens(Generate(model, context, feeds, options)));
    EXPECT_EQ(std::set<int64_t>(first.begin() + 1, first.end()), test.allowed);
    PipelineProto pipeline;
    *pipeline.mutable_prefill() = model;
    pipeline.set_max_new_tokens(options.max_new_tokens);
    pipeline.set_temperature(static_cast<float>(options.temperature));
    pipeline.set_seed(7);
    pipeline.set_top_k(test.k);
    // Use exactly representable p for stored/explicit option comparisons.
    if (test.p)
      pipeline.set_top_p(static_cast<float>(*test.p));
    if (!test.p || static_cast<double>(static_cast<float>(*test.p)) == *test.p) {
      EXPECT_EQ(first, Tokens(Generate(pipeline, context, feeds)));
    }
    EXPECT_EQ(first, Tokens(Generate(pipeline, context, feeds, options)));
    EXPECT_EQ(first, Tokens(Generate(model, nullptr, context, feeds, options)));
    options.temperature = 0.;
    const auto greedy = Tokens(Generate(model, context, feeds, options));
    const int64_t best = test.logits[3] > test.logits[0] ? 3 : 0;
    EXPECT_EQ(std::set<int64_t>(greedy.begin() + 1, greedy.end()), (std::set<int64_t>{best}));
  }
}

TEST(Generation, DisabledFiltersPreserveTemperatureSamplingSequence) {
  onnx_kernels::RegisterKernelFunctions();
  auto model = SamplingModel(Tensor::FromDouble({1, 4}, {0, 1, 2, 3}));
  RuntimeContext context;
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
  GenerationOptions options;
  options.max_new_tokens = 32;
  options.temperature = 2.;
  options.seed = 7;
  std::mt19937_64 random(7);
  std::vector<double> weights;
  for (double value : {0., 1., 2., 3.})
    weights.push_back(std::exp((value - 3.) / options.temperature));
  std::discrete_distribution<int64_t> distribution(weights.begin(), weights.end());
  std::vector<int64_t> expected{0};
  for (int step = 0; step < 32; ++step)
    expected.push_back(distribution(random));
  EXPECT_EQ(Tokens(Generate(model, context, feeds, options)), expected);
  options.top_p = 1.;
  for (int64_t k : {int64_t{0}, int64_t{4}, std::numeric_limits<int64_t>::max()}) {
    options.top_k = k;
    EXPECT_EQ(Tokens(Generate(model, context, feeds, options)), expected);
  }
}

TEST(Generation, ValidatesFiltersEvenForGreedyAndZeroTokens) {
  onnx_kernels::RegisterKernelFunctions();
  auto model = SamplingModel(Tensor::FromFloat({1, 3}, {0, 1, 2}));
  RuntimeContext context;
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
  for (int64_t count : {0, 1}) {
    GenerationOptions options;
    options.max_new_tokens = count;
    options.top_k = -1;
    EXPECT_THROW(Generate(model, context, feeds, options), std::invalid_argument);
    options.top_k = 0;
    for (double p :
         {0., -1., 1.01, std::numeric_limits<double>::infinity(),
          -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
      options.top_p = p;
      EXPECT_THROW(Generate(model, context, feeds, options), std::invalid_argument);
      PipelineProto pipeline;
      *pipeline.mutable_prefill() = model;
      pipeline.set_max_new_tokens(count);
      pipeline.set_top_p(static_cast<float>(p));
      EXPECT_THROW(Generate(pipeline, context, feeds), std::invalid_argument);
    }
    PipelineProto pipeline;
    *pipeline.mutable_prefill() = model;
    pipeline.set_max_new_tokens(count);
    pipeline.set_top_k(-1);
    EXPECT_THROW(Generate(pipeline, context, feeds), std::invalid_argument);
  }
}

TEST(Generation, FilteringPreservesDtypesAndFinishedBatchRows) {
  onnx_kernels::RegisterKernelFunctions();
  for (int32_t dtype : {DataType::FLOAT, DataType::DOUBLE, DataType::FLOAT16, DataType::BFLOAT16}) {
    Tensor scores = Tensor::FromFloat({2, 4}, {0, 4, 0, 0, 0, 0, 4, 0});
    if (dtype == DataType::DOUBLE)
      scores = Tensor::FromDouble({2, 4}, {0, 4, 0, 0, 0, 0, 4, 0});
    else if (IsHalfPrecision(dtype))
      scores = DemoteFromFloat32(scores, dtype);
    auto model = SamplingModel(scores);
    RuntimeContext context;
    RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({2, 1}, {0, 0}))}};
    GenerationOptions options;
    options.max_new_tokens = 3;
    options.temperature = 1.;
    options.top_k = 1;
    options.top_p = .5;
    options.seed = 7;
    options.eos_token_ids = {1};
    options.pad_token_id = 3;
    EXPECT_EQ(Tokens(Generate(model, context, feeds, options)),
              (std::vector<int64_t>{0, 1, 3, 3, 0, 2, 2, 2}));
  }
}

TEST(Generation, FilteringDoesNotHideNonfiniteLogits) {
  onnx_kernels::RegisterKernelFunctions();
  RuntimeContext context;
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
  GenerationOptions options;
  options.max_new_tokens = 1;
  options.top_k = 1;
  options.top_p = .1;
  for (double temperature : {0., 1.}) {
    options.temperature = temperature;
    for (float invalid :
         {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
      auto model = SamplingModel(Tensor::FromFloat({1, 3}, {4, 0, invalid}));
      EXPECT_THROW(Generate(model, context, feeds, options), std::invalid_argument);
    }
    const float negative_infinity = -std::numeric_limits<float>::infinity();
    auto model = SamplingModel(
        Tensor::FromFloat({1, 3}, {negative_infinity, negative_infinity, negative_infinity}));
    EXPECT_THROW(Generate(model, context, feeds, options), std::invalid_argument);
    model = SamplingModel(Tensor::FromFloat({1, 3}, {negative_infinity, 0, negative_infinity}));
    EXPECT_EQ(Tokens(Generate(model, context, feeds, options)), (std::vector<int64_t>{0, 1}));
  }
}

TEST(Generation, HalfLogitsUseTheLastPositionOfEachBatchRow) {
  for (const int32_t dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    SCOPED_TRACE(dtype);
    auto model = PipelineModel("Step", {{"input_ids", TensorProto::INT64}}, "logits");
    model.mutable_graph()->mutable_output(0)->mutable_type()->mutable_tensor_type()->set_elem_type(
        dtype);
    RuntimeContext context;
    context.RegisterCustomKernel(
        "test.pipeline", "Step", [dtype](const NodeProto &node, RuntimeContext &rt) {
          const float nan = std::numeric_limits<float>::quiet_NaN();
          auto logits =
              Tensor::FromFloat({2, 2, 3}, {nan, 100, 100, 3, 3, 0, nan, 100, 100, 0, 1, 2});
          rt.Put(node.output(0), DemoteFromFloat32(logits, dtype));
        });
    RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({2, 2}, {1, 0, 0, 1}))}};
    GenerationOptions options;
    options.max_new_tokens = 1;
    EXPECT_EQ(Tokens(Generate(model, context, feeds, options)),
              (std::vector<int64_t>{1, 0, 0, 0, 1, 2}));

    options.temperature = 1.;
    for (uint64_t seed = 0; seed < 16; ++seed) {
      SCOPED_TRACE(seed);
      options.seed = seed;
      std::mt19937_64 random(seed);
      std::discrete_distribution<int64_t> first({1., 1., std::exp(-3.)});
      std::discrete_distribution<int64_t> second({std::exp(-2.), std::exp(-1.), 1.});
      const int64_t first_token = first(random);
      const int64_t second_token = second(random);
      EXPECT_EQ(Tokens(Generate(model, context, feeds, options)),
                (std::vector<int64_t>{1, 0, first_token, 0, 1, second_token}));
    }
  }
}

TEST(Generation, GeneratedMasksAndPositionsOutliveGenerationAndContextValues) {
  PipelineProto pipeline =
      MakeGenerationPipeline(PipelineModel("Step",
                                           {{"input_ids", TensorProto::INT64},
                                            {"attention_mask", TensorProto::INT64},
                                            {"position_ids", TensorProto::INT64}},
                                           "logits"));
  const ModelProto &model = pipeline.prefill();
  RuntimeSession source(model);
  for (bool use_pipeline : {false, true}) {
    SCOPED_TRACE(use_pipeline);
    RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
    context.RegisterCustomKernel("test.pipeline", "Step",
                                 [](const NodeProto &node, RuntimeContext &rt) {
                                   rt.Put(node.output(0), Tensor::FromFloat({1, 1, 3}, {0, 4, 0}));
                                 });
    RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1}))},
                          {"attention_mask", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1}))},
                          {"position_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 7}))}};
    GenerationOptions options;
    options.max_new_tokens = 2;
    const auto tokens = use_pipeline ? Generate(pipeline, context, feeds, options)
                                     : Generate(model, context, feeds, options);
    EXPECT_EQ(Tokens(tokens), (std::vector<int64_t>{0, 1, 1, 1}));
    Tensor mask = context.Get("attention_mask").BorrowView();
    Tensor positions = context.Get("position_ids").BorrowView();
    EXPECT_GT(mask.borrowed_owner().use_count(), 0);
    EXPECT_GT(positions.borrowed_owner().use_count(), 0);
    EXPECT_EQ(mask.shape, (Shape{1, 3}));
    EXPECT_EQ(positions.shape, (Shape{1, 3}));
    context.Clear();
    EXPECT_EQ(Tokens(mask), (std::vector<int64_t>{0, 1, 1}));
    EXPECT_EQ(Tokens(positions), (std::vector<int64_t>{0, 7, 8}));
  }
}

TEST(Generation, TemperatureMatchesCachedAndFullPrefixDecoding) {
  onnx_kernels::RegisterKernelFunctions();
  auto cases = core::backend_test::CollectTestCasesByName("^test_cc_generation_attention_");
  std::vector<std::vector<int64_t>> results;
  std::vector<std::vector<Tensor>> raw_logits;
  for (auto &test : cases) {
    RuntimeValueMap feeds;
    const auto &feed_data = test.data_sets()[0];
    for (size_t i = 0; i < feed_data.inputs.size(); ++i)
      feeds.emplace(feed_data.input_names[i], RuntimeValue(feed_data.inputs[i].ToOwned()));
    RuntimeContext context;
    GenerationOptions options;
    options.max_new_tokens = 12;
    options.temperature = 2.;
    options.seed = 7;
    options.max_logit_bytes = 12 * 2 * sizeof(float);
    raw_logits.emplace_back();
    options.on_step = [&](const GenerationStep &step) {
      EXPECT_EQ(step.index, static_cast<int64_t>(raw_logits.back().size()));
      EXPECT_EQ(step.phase, step.index == 0 ? GenerationPhase::kPrefill : GenerationPhase::kDecode);
      EXPECT_LE(step.started_at, step.completed_at);
      EXPECT_EQ(step.token_ids.size(), 1u);
      EXPECT_TRUE(step.raw_logits.has_value());
      if (step.raw_logits)
        raw_logits.back().push_back(*step.raw_logits);
      return true;
    };
    results.push_back(Tokens(Generate(test.model(), context, feeds, options)));
    EXPECT_EQ(raw_logits.back().size(), 12u);
  }
  ASSERT_EQ(results.size(), 2u);
  EXPECT_EQ(results[0], results[1]);
  ASSERT_EQ(raw_logits.size(), 2u);
  ASSERT_EQ(raw_logits[0].size(), raw_logits[1].size());
  for (size_t step = 0; step < raw_logits[0].size(); ++step) {
    ASSERT_EQ(raw_logits[0][step].shape, (Shape{1, 2}));
    ASSERT_EQ(raw_logits[1][step].shape, (Shape{1, 2}));
    for (int64_t token = 0; token < 2; ++token)
      EXPECT_NEAR(raw_logits[0][step].AsFloat()[token], raw_logits[1][step].AsFloat()[token], 1e-5);
  }
}

TEST(Generation, RetainsOwnedInitialCounterWithoutChangingCaller) {
  onnx_kernels::RegisterKernelFunctions();
  auto cases =
      core::backend_test::CollectTestCasesByName("^test_cc_generation_attention_persistent$");
  ASSERT_EQ(cases.size(), 1u);
  ModelProto model;
  model.CopyFrom(cases[0].model());
  auto &graph = *model.mutable_graph();
  auto *input = graph.add_input();
  input->set_name("counter");
  input->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::INT64);
  input->mutable_type()->mutable_tensor_type()->mutable_shape();
  auto *output = graph.add_output();
  output->CopyFrom(*input);
  output->set_name("next_counter");
  auto *initializer = graph.add_initializer();
  initializer->set_name("one");
  initializer->set_data_type(TensorProto::INT64);
  initializer->add_int64_data(1);
  auto *node = graph.add_node();
  node->set_op_type("Add");
  node->add_input("counter");
  node->add_input("one");
  node->add_output("next_counter");
  auto *binding = graph.add_persistent_bindings();
  binding->set_input_name("counter");
  binding->set_output_name("next_counter");
  RuntimeValueMap feeds;
  const auto &feed_data = cases[0].data_sets()[0];
  for (size_t i = 0; i < feed_data.inputs.size(); ++i)
    feeds.emplace(feed_data.input_names[i], RuntimeValue(feed_data.inputs[i].ToOwned()));
  feeds.emplace("counter", RuntimeValue(Tensor::FromInt64({}, {0})));
  RuntimeContext context;
  GenerationOptions options;
  options.max_new_tokens = 3;
  EXPECT_EQ(Tokens(Generate(model, context, feeds, options)),
            (std::vector<int64_t>{0, 1, 1, 1, 1}));
  EXPECT_EQ(feeds.at("counter").tensor.AsInt64()[0], 0);
}

TEST(GenerationState, SplitCallsPreserveCachesPendingTokensAndSampling) {
  onnx_kernels::RegisterKernelFunctions();
  for (bool persistent : {false, true}) {
    for (double temperature : {0., 2.}) {
      for (size_t capacity : {size_t{0}, size_t{32}}) {
        SCOPED_TRACE(persistent);
        SCOPED_TRACE(temperature);
        SCOPED_TRACE(capacity);
        auto model = PreparationModel(persistent);
        RuntimeValueMap feeds{
            {"input_ids", RuntimeValue(Tensor::FromInt64({2, 3}, {0, 1, 2, 0, 0, 3}))},
            {"attention_mask", RuntimeValue(Tensor::FromInt64({2, 3}, {0, 1, 1, 0, 0, 1}))}};
        if (persistent)
          feeds.emplace("past", RuntimeValue(Tensor::FromFloat({2, 0, 4}, {})));
        RuntimeSessionOptions settings;
        settings.check_shapes = true;
        settings.persistent_tensor_initial_capacity = capacity;
        GenerationOptions options;
        options.max_new_tokens = 8;
        options.temperature = temperature;
        options.seed = 7;
        options.top_k = 3;
        options.top_p = 0.9;
        RuntimeContext uninterrupted(RuntimeContextOptions{.events_enabled = true});
        const auto expected = Tokens(Generate(model, uninterrupted, feeds, options, settings));
        RuntimeContext context(RuntimeContextOptions{.events_enabled = true});
        GenerationState state(model, context, feeds, options, settings);
        EXPECT_EQ(Tokens(state.Generate(0)), Tokens(feeds.at("input_ids").tensor));
        EXPECT_TRUE(context.events().empty());
        std::vector<int64_t> observed;
        const auto observe = [&](const GenerationStep &step) {
          EXPECT_EQ(step.index, static_cast<int64_t>(observed.size()));
          EXPECT_EQ(step.phase,
                    observed.empty() ? GenerationPhase::kPrefill : GenerationPhase::kDecode);
          EXPECT_TRUE(step.raw_logits.has_value());
          observed.push_back(step.index);
          return true;
        };
        EXPECT_EQ(state.Generate(1, observe, 4096).shape, (Shape{2, 4}));
        const auto event_count = context.events().size();
        EXPECT_EQ(state.Generate(0).shape, (Shape{2, 4}));
        EXPECT_EQ(context.events().size(), event_count);
        EXPECT_EQ(state.Generate(1, observe, 4096).shape, (Shape{2, 5}));
        EXPECT_EQ(Tokens(state.Generate(6, observe, 4096)), expected);
        EXPECT_EQ(observed.size(), 8u);
        std::vector<int64_t> widths, lengths;
        for (const auto &event : context.events()) {
          if (event.kind != RuntimeEventKind::kIntermediate || event.value_count != 3)
            continue;
          if (event.name == "current_shape")
            widths.push_back(static_cast<int64_t>(event.values[1]));
          if (event.name == "cache_shape")
            lengths.push_back(static_cast<int64_t>(event.values[1]));
        }
        EXPECT_EQ(widths, (persistent ? std::vector<int64_t>{3, 1, 1, 1, 1, 1, 1, 1}
                                      : std::vector<int64_t>{3, 4, 5, 6, 7, 8, 9, 10}));
        EXPECT_EQ(lengths, (persistent ? std::vector<int64_t>{3, 4, 5, 6, 7, 8, 9, 10}
                                       : std::vector<int64_t>{}));
        EXPECT_EQ(StorageTotal(context.events(), &RuntimeEvent::storage_reuse_count),
                  StorageTotal(uninterrupted.events(), &RuntimeEvent::storage_reuse_count));
        state.Reset();
        EXPECT_EQ(Tokens(state.Generate(8)), expected);
      }
    }
  }
}

TEST(GenerationState, PrepareRetainsSessionsAcrossRequestResetsWithoutRunningTheModel) {
  onnx_kernels::RegisterKernelFunctions();
  for (bool persistent : {false, true}) {
    SCOPED_TRACE(persistent);
    auto model = PreparationModel(persistent);
    RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1}))},
                          {"attention_mask", RuntimeValue(Tensor::FromInt64({1, 2}, {1, 1}))}};
    if (persistent)
      feeds.emplace("past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {})));
    RuntimeContext full, context(RuntimeContextOptions{.events_enabled = true});
    GenerationOptions options;
    options.max_new_tokens = 4;
    const auto expected = Tokens(Generate(model, full, feeds, options));
    options.max_new_tokens = -1;
    options.max_logit_bytes = 64;
    GenerationState state(model, context, feeds, options);
    state.Prepare();
    const auto store = context.value_store_owner();
    for (int request = 0; request < 3; ++request) {
      state.Prepare();
      EXPECT_EQ(context.value_store_owner(), store);
      EXPECT_TRUE(std::none_of(context.events().begin(), context.events().end(),
                               [](const auto &event) { return event.duration_ns != 0; }));
      EXPECT_EQ(Tokens(state.Generate(0)), Tokens(feeds.at("input_ids").tensor));
      EXPECT_EQ(Tokens(state.Generate(4)), expected);
      state.Reset();
      context.ClearEvents();
    }
  }
}

TEST(GenerationState, FreshPersistentRequestsReseedTheirInitializers) {
  onnx_kernels::RegisterKernelFunctions();
  auto model = PreparationModel(true);
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1}))},
                        {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
  RuntimeContext context(RuntimeContextOptions{.events_enabled = true});
  GenerationOptions options;
  options.max_new_tokens = 3;
  for (int request = 0; request < 3; ++request) {
    context.ClearEvents();
    EXPECT_EQ(Tokens(Generate(model, context, feeds, options)),
              (std::vector<int64_t>{0, 1, 2, 3, 0}));
    EXPECT_TRUE(
        std::any_of(context.events().begin(), context.events().end(), [](const auto &event) {
          return event.kind == RuntimeEventKind::kInitializer && event.name == "projection";
        }));
  }
}

TEST(GenerationState, IndependentConversationsRetainRealAttentionCaches) {
  onnx_kernels::RegisterKernelFunctions();
  auto cases =
      core::backend_test::CollectTestCasesByName("^test_cc_generation_attention_persistent$");
  ASSERT_EQ(cases.size(), 1u);
  RuntimeValueMap feeds;
  const auto &feed_data = cases[0].data_sets()[0];
  for (size_t i = 0; i < feed_data.inputs.size(); ++i)
    feeds.emplace(feed_data.input_names[i], RuntimeValue(feed_data.inputs[i].ToOwned()));
  GenerationOptions options;
  options.max_new_tokens = 12;
  options.temperature = 2.;
  options.seed = 7;
  RuntimeContext full, first_context, second_context;
  const auto expected = Tokens(Generate(cases[0].model(), full, feeds, options));
  GenerationState first(cases[0].model(), first_context, feeds, options);
  GenerationState second(cases[0].model(), second_context, feeds, options);
  first.Generate(1);
  second.Generate(4);
  first.Generate(3);
  EXPECT_EQ(Tokens(first.Generate(8)), expected);
  EXPECT_EQ(Tokens(second.Generate(8)), expected);
  for (size_t i = 0; i < feed_data.inputs.size(); ++i)
    EXPECT_EQ(feeds.at(feed_data.input_names[i]).tensor.shape, feed_data.inputs[i].shape);
}

TEST(GenerationState, RetainsLeftPaddingAndMultiAxisPositions) {
  onnx_kernels::RegisterKernelFunctions();
  auto model = PreparationModel(true);
  auto &graph = *model.mutable_graph();
  PreparationInfo(*graph.add_input(), "position_ids", TensorProto::INT64, {2, 1, -1});
  PreparationInfo(*graph.add_output(), "seen_positions", TensorProto::INT64, {2, 1, -1});
  PreparationNode(graph, "InspectControls", {"position_ids", "attention_mask"}, "seen_positions")
      .set_domain("test.pipeline");
  auto *opset = model.add_opset_import();
  opset->set_domain("test.pipeline");
  opset->set_version(1);
  RuntimeValueMap feeds{
      {"input_ids", RuntimeValue(Tensor::FromInt64({1, 3}, {0, 1, 2}))},
      {"attention_mask", RuntimeValue(Tensor::FromInt64({1, 3}, {0, 1, 1}))},
      {"position_ids", RuntimeValue(Tensor::FromInt64({2, 1, 3}, {0, 7, 8, 0, 17, 18}))},
      {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
  RuntimeContext context;
  int64_t inspected = 0, observed = 0;
  // Persistent sessions remove control feeds before invoking the generation observer.
  context.RegisterCustomKernel(
      "test.pipeline", "InspectControls", [&](const NodeProto &node, RuntimeContext &rt) {
        const auto index = inspected++;
        const auto &positions = rt.Get("position_ids");
        const auto &mask = rt.Get("attention_mask");
        std::vector<int64_t> expected_mask{0, 1, 1};
        expected_mask.insert(expected_mask.end(), static_cast<size_t>(index), 1);
        EXPECT_EQ(Tokens(mask), expected_mask);
        if (index == 0) {
          EXPECT_EQ(Tokens(positions), (std::vector<int64_t>{0, 7, 8, 0, 17, 18}));
        } else {
          EXPECT_EQ(positions.shape, (Shape{2, 1, 1}));
          EXPECT_EQ(Tokens(positions), (std::vector<int64_t>{18 + index, 18 + index}));
        }
        rt.Put(node.output(0), positions.BorrowView());
      });
  GenerationState state(model, context, feeds);
  const auto observe = [&](const GenerationStep &step) {
    EXPECT_EQ(step.index, observed++);
    EXPECT_EQ(inspected, observed);
    return true;
  };
  state.Generate(1, observe);
  state.Generate(1, observe);
  state.Generate(2, observe);
  EXPECT_EQ(observed, 4);
}

TEST(GenerationState, ObserverStopsAndExceptionsCommitTheEmittedToken) {
  onnx_kernels::RegisterKernelFunctions();
  auto model = PreparationModel(true);
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1}))},
                        {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
  RuntimeContext context, full;
  GenerationOptions options;
  options.max_new_tokens = 5;
  const auto expected = Tokens(Generate(model, full, feeds, options));
  GenerationState state(model, context, feeds);
  const auto stop = [&](const GenerationStep &step) {
    EXPECT_EQ(step.index, 0);
    EXPECT_THROW(state.Generate(1), std::invalid_argument);
    EXPECT_THROW(state.Reset(), std::invalid_argument);
    EXPECT_THROW(state.Prepare(), std::invalid_argument);
    return false;
  };
  EXPECT_EQ(state.Generate(10, stop).shape, (Shape{1, 3}));
  EXPECT_THROW(state.Generate(10,
                              [](const GenerationStep &step) -> bool {
                                EXPECT_EQ(step.index, 1);
                                throw std::runtime_error("observer failure");
                              }),
               std::runtime_error);
  EXPECT_EQ(Tokens(state.Generate(3)), expected);
  state.Reset();
  EXPECT_EQ(Tokens(state.Generate(5)), expected);
}

TEST(GenerationState, EosFinishedRowsRemainFinishedAcrossCalls) {
  onnx_kernels::RegisterKernelFunctions();
  auto model = PreparationModel(true);
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({2, 1}, {0, 1}))},
                        {"past", RuntimeValue(Tensor::FromFloat({2, 0, 4}, {}))}};
  GenerationOptions options;
  options.eos_token_ids = {2};
  options.pad_token_id = 0;
  options.max_new_tokens = 10;
  RuntimeContext full, context(RuntimeContextOptions{.events_enabled = true});
  const auto expected = Tokens(Generate(model, full, feeds, options));
  GenerationState state(model, context, feeds, options);
  EXPECT_EQ(Tokens(state.Generate(1)), (std::vector<int64_t>{0, 1, 1, 2}));
  EXPECT_EQ(Tokens(state.Generate(10)), expected);
  const auto count = context.events().size();
  EXPECT_EQ(Tokens(state.Generate(1)), expected);
  EXPECT_EQ(Tokens(state.Generate(0)), expected);
  EXPECT_EQ(context.events().size(), count);
  state.Reset();
  EXPECT_EQ(Tokens(state.Generate(10)), expected);
}

TEST(GenerationState, AppendPromptContinuesWithoutReplayingTheCachedPrefix) {
  onnx_kernels::RegisterKernelFunctions();
  for (bool split : {false, true}) {
    for (int64_t first_budget : {int64_t{1}, int64_t{2}, int64_t{3}}) {
      SCOPED_TRACE(split);
      SCOPED_TRACE(first_budget);
      PipelineProto pipeline;
      *pipeline.mutable_prefill() = PreparationModel(true);
      if (split)
        *pipeline.mutable_decode() = pipeline.prefill();
      RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1}))},
                            {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
      GenerationOptions options;
      options.max_new_tokens = 3;
      RuntimeContext context(RuntimeContextOptions{.events_enabled = true});
      GenerationState state(pipeline, context, feeds, options);
      const auto first = Tokens(state.Generate(first_budget));
      EXPECT_EQ(first.size(), 2u + first_budget);
      state.AppendPrompt(Tensor::FromInt64({1, 1}, {3}));
      state.AppendPrompt(Tensor::FromInt64({1, 1}, {0}));
      EXPECT_EQ(Tokens(state.Generate(0)).size(), first.size() + 2);
      const auto before = context.events().size();
      const auto second = Tokens(state.Generate(3));
      std::vector<int64_t> history = first;
      history.insert(history.end(), {3, 0});
      RuntimeValueMap full_feeds{
          {"input_ids",
           RuntimeValue(Tensor::FromInt64({1, static_cast<int64_t>(history.size())}, history))},
          {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
      RuntimeContext full;
      EXPECT_EQ(second, Tokens(Generate(pipeline, full, full_feeds, options)));
      std::vector<int64_t> widths, cache_lengths;
      for (size_t index = before; index < context.events().size(); ++index) {
        const auto &event = context.events()[index];
        if (event.kind != RuntimeEventKind::kIntermediate || event.value_count != 3)
          continue;
        if (event.name == "current_shape")
          widths.push_back(static_cast<int64_t>(event.values[1]));
        if (event.name == "cache_shape")
          cache_lengths.push_back(static_cast<int64_t>(event.values[1]));
      }
      EXPECT_EQ(widths, (std::vector<int64_t>{3, 1, 1}));
      const auto cached = static_cast<int64_t>(history.size());
      EXPECT_EQ(cache_lengths, (std::vector<int64_t>{cached, cached + 1, cached + 2}));
      state.Reset();
      EXPECT_EQ(Tokens(state.Generate(3)), Tokens(Generate(pipeline, full, feeds, options)));
    }
  }
}

TEST(GenerationState, AppendPromptExtendsLeftPaddedMultiAxisControls) {
  onnx_kernels::RegisterKernelFunctions();
  auto model = PreparationModel(true);
  auto &graph = *model.mutable_graph();
  PreparationInfo(*graph.add_input(), "position_ids", TensorProto::INT64, {2, 2, -1});
  PreparationInfo(*graph.add_output(), "seen_positions", TensorProto::INT64, {2, 2, -1});
  PreparationNode(graph, "InspectControls", {"position_ids", "attention_mask"}, "seen_positions")
      .set_domain("test.pipeline");
  auto *opset = model.add_opset_import();
  opset->set_domain("test.pipeline");
  opset->set_version(1);
  // Positions are laid out as [axis, row, column]; row 0 is left padded.
  RuntimeValueMap feeds{
      {"input_ids", RuntimeValue(Tensor::FromInt64({2, 3}, {0, 1, 2, 1, 2, 0}))},
      {"attention_mask", RuntimeValue(Tensor::FromInt64({2, 3}, {0, 1, 1, 1, 1, 1}))},
      {"position_ids",
       RuntimeValue(Tensor::FromInt64({2, 2, 3}, {0, 7, 8, 3, 4, 5, 0, 17, 18, 13, 14, 15}))},
      {"past", RuntimeValue(Tensor::FromFloat({2, 0, 4}, {}))}};
  const std::vector<Shape> expected_shapes{{2, 2, 3}, {2, 2, 1}, {2, 2, 3}, {2, 2, 1}};
  const std::vector<std::vector<int64_t>> expected_positions{
      {0, 7, 8, 3, 4, 5, 0, 17, 18, 13, 14, 15},
      {19, 16, 19, 16},
      {20, 21, 22, 17, 18, 19, 20, 21, 22, 17, 18, 19},
      {23, 20, 23, 20}};
  const std::vector<std::vector<int64_t>> expected_masks{
      {0, 1, 1, 1, 1, 1},
      {0, 1, 1, 1, 1, 1, 1, 1},
      {0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
      {0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}};
  RuntimeContext context;
  size_t inspected = 0;
  context.RegisterCustomKernel("test.pipeline", "InspectControls",
                               [&](const NodeProto &node, RuntimeContext &rt) {
                                 const auto index = inspected++;
                                 SCOPED_TRACE(index);
                                 ASSERT_LT(index, expected_positions.size());
                                 const auto &positions = rt.Get("position_ids");
                                 EXPECT_EQ(positions.shape, expected_shapes[index]);
                                 EXPECT_EQ(Tokens(positions), expected_positions[index]);
                                 EXPECT_EQ(Tokens(rt.Get("attention_mask")), expected_masks[index]);
                                 rt.Put(node.output(0), positions.BorrowView());
                               });
  GenerationState state(model, context, feeds);
  state.Generate(1);
  state.Generate(1);
  state.AppendPrompt(Tensor::FromInt64({2, 2}, {3, 0, 1, 2}));
  EXPECT_EQ(inspected, 2u);
  EXPECT_EQ(Tokens(state.Generate(2)).size(), 2u * 9u);
  EXPECT_EQ(inspected, 4u);
}

TEST(GenerationState, AppendPromptMatchesFullHistoryWithRealAttentionCaches) {
  onnx_kernels::RegisterKernelFunctions();
  auto cases =
      core::backend_test::CollectTestCasesByName("^test_cc_generation_attention_persistent$");
  ASSERT_EQ(cases.size(), 1u);
  const ModelProto &model = cases[0].model();
  RuntimeValueMap feeds;
  const auto &feed_data = cases[0].data_sets()[0];
  for (size_t i = 0; i < feed_data.inputs.size(); ++i)
    feeds.emplace(feed_data.input_names[i], RuntimeValue(feed_data.inputs[i].ToOwned()));
  std::vector<Tensor> appended_logits, full_logits;
  const size_t logit_bytes = 3 * 2 * sizeof(float);
  const auto capture = [](std::vector<Tensor> &sink) {
    return [&sink](const GenerationStep &step) {
      EXPECT_TRUE(step.raw_logits.has_value());
      if (step.raw_logits)
        sink.push_back(*step.raw_logits);
      return true;
    };
  };
  GenerationOptions options;
  options.max_new_tokens = 3;
  // Uniform causal attention averages the embeddings (2, 0) and (0, 4) of tokens 0 and 1.
  // The suffix alone (with the pending token) favors token 0, the full history token 1,
  // so the expected continuation only appears when the cached prefix is attended to.
  RuntimeContext context;
  GenerationState state(model, context, feeds, options);
  const auto first = Tokens(state.Generate(3));
  ASSERT_EQ(first, (std::vector<int64_t>{0, 1, 1, 1, 1}));
  state.AppendPrompt(Tensor::FromInt64({1, 3}, {0, 0, 0}));
  const auto second = Tokens(state.Generate(3, capture(appended_logits), logit_bytes));

  std::vector<int64_t> history = first;
  history.insert(history.end(), {0, 0, 0});
  RuntimeValueMap full_feeds;
  for (size_t i = 0; i < feed_data.inputs.size(); ++i)
    if (feed_data.input_names[i] != "input_ids")
      full_feeds.emplace(feed_data.input_names[i], RuntimeValue(feed_data.inputs[i].ToOwned()));
  full_feeds.emplace("input_ids", RuntimeValue(Tensor::FromInt64(
                                      {1, static_cast<int64_t>(history.size())}, history)));
  RuntimeContext full;
  options.on_step = capture(full_logits);
  options.max_logit_bytes = logit_bytes;
  const auto expected = Tokens(Generate(model, full, full_feeds, options));
  EXPECT_EQ(second, expected);
  history.insert(history.end(), {1, 1, 1});
  EXPECT_EQ(second, history);
  ASSERT_EQ(appended_logits.size(), 3u);
  ASSERT_EQ(full_logits.size(), 3u);
  for (size_t step = 0; step < full_logits.size(); ++step) {
    ASSERT_EQ(appended_logits[step].shape, (Shape{1, 2}));
    ASSERT_EQ(full_logits[step].shape, (Shape{1, 2}));
    for (int64_t token = 0; token < 2; ++token)
      EXPECT_NEAR(appended_logits[step].AsFloat()[token], full_logits[step].AsFloat()[token], 1e-5);
  }
}

TEST(GenerationState, AppendPromptContinuesAfterEosAndObserverStops) {
  onnx_kernels::RegisterKernelFunctions();
  auto model = PreparationModel(true);
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {1}))},
                        {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
  GenerationOptions options;
  options.eos_token_ids = {2};
  options.max_new_tokens = 5;
  RuntimeContext context;
  GenerationState state(model, context, feeds, options);
  EXPECT_EQ(Tokens(state.Generate(5)), (std::vector<int64_t>{1, 2}));
  EXPECT_EQ(Tokens(state.Generate(1)), (std::vector<int64_t>{1, 2}));
  state.AppendPrompt(Tensor::FromInt64({1, 1}, {0}));
  EXPECT_EQ(Tokens(state.Generate(5, [](const GenerationStep &) { return false; })),
            (std::vector<int64_t>{1, 2, 0, 1}));
  state.AppendPrompt(Tensor::FromInt64({1, 1}, {1}));
  EXPECT_EQ(Tokens(state.Generate(5)), (std::vector<int64_t>{1, 2, 0, 1, 1, 2}));
  RuntimeValueMap full_feeds{
      {"input_ids", RuntimeValue(Tensor::FromInt64({1, 5}, {1, 2, 0, 1, 1}))},
      {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
  RuntimeContext full;
  EXPECT_EQ(Tokens(Generate(model, full, full_feeds, options)),
            (std::vector<int64_t>{1, 2, 0, 1, 1, 2}));
}

TEST(GenerationState, AppendPromptRejectsInvalidInputWithoutMutation) {
  onnx_kernels::RegisterKernelFunctions();
  auto model = PreparationModel(true);
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({2, 1}, {0, 1}))},
                        {"past", RuntimeValue(Tensor::FromFloat({2, 0, 4}, {}))}};
  GenerationOptions options;
  options.max_new_tokens = 4;
  RuntimeContext context, full;
  const auto expected = Tokens(Generate(model, full, feeds, options));
  GenerationState state(model, context, feeds, options);
  EXPECT_THROW(state.AppendPrompt(Tensor::FromInt64({2, 1}, {0, 0})), std::invalid_argument);
  EXPECT_EQ(Tokens(state.Generate(1)).size(), 4u);
  for (const auto &bad : {Tensor::FromInt64({1, 1}, {0}), Tensor::FromInt64({2, 0}, {}),
                          Tensor::FromInt64({2, 1}, {0, -1}), Tensor::FromFloat({2, 1}, {0, 0}),
                          Tensor::FromInt64({2}, {0, 0})})
    EXPECT_THROW(state.AppendPrompt(bad), std::invalid_argument);
  EXPECT_EQ(Tokens(state.Generate(3)), expected);
  state.Reset();
  EXPECT_THROW(state.AppendPrompt(Tensor::FromInt64({2, 1}, {0, 0})), std::invalid_argument);
  EXPECT_EQ(Tokens(state.Generate(4)), expected);
}

TEST(GenerationState, AppendPromptRejectsRowsPaddedAfterEos) {
  onnx_kernels::RegisterKernelFunctions();
  auto model = PreparationModel(true);
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({2, 1}, {1, 0}))},
                        {"past", RuntimeValue(Tensor::FromFloat({2, 0, 4}, {}))}};
  GenerationOptions options;
  options.eos_token_ids = {2};
  options.pad_token_id = 0;
  RuntimeContext context;
  GenerationState state(model, context, feeds, options);
  state.Generate(5);
  EXPECT_THROW(state.AppendPrompt(Tensor::FromInt64({2, 1}, {0, 0})), std::invalid_argument);
}

TEST(GenerationState, AppendPromptRejectsMissingCacheOrFixedDecodeWidth) {
  onnx_kernels::RegisterKernelFunctions();
  for (const auto *configuration : {"uncached", "decode", "embedded_decode"}) {
    SCOPED_TRACE(configuration);
    const std::string_view kind = configuration;
    const bool cached = kind != "uncached";
    const bool embedded = kind == "embedded_decode";
    PipelineProto pipeline;
    *pipeline.mutable_prefill() = PreparationModel(cached, TensorProto::FLOAT, false, embedded);
    if (embedded)
      *pipeline.mutable_embedding() = PreparationEmbedding();
    RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
    if (cached) {
      *pipeline.mutable_decode() = pipeline.prefill();
      auto *sequence = pipeline.mutable_decode()
                           ->mutable_graph()
                           ->mutable_input(0)
                           ->mutable_type()
                           ->mutable_tensor_type()
                           ->mutable_shape()
                           ->mutable_dim(1);
      sequence->clear_dim_param();
      sequence->set_dim_value(1);
      feeds.emplace("past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {})));
    }
    RuntimeSession source(pipeline.prefill());
    RuntimeContext context(RuntimeContextOptions{.cpu_executor = source.cpu_executor().get()});
    GenerationState state(pipeline, context, feeds, {});
    EXPECT_EQ(Tokens(state.Generate(1)), (std::vector<int64_t>{0, 1}));
    EXPECT_THROW(state.AppendPrompt(Tensor::FromInt64({1, 1}, {3})), std::invalid_argument);
    EXPECT_EQ(Tokens(state.Generate(2)), (std::vector<int64_t>{0, 1, 2, 3}));
  }
}

TEST(GenerationState, SplitPipelineTransfersPendingPrefillStateOnlyOnce) {
  onnx_kernels::RegisterKernelFunctions();
  PipelineProto pipeline;
  *pipeline.mutable_prefill() = PreparationModel(true);
  *pipeline.mutable_decode() = PreparationModel(true);
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 3}, {0, 1, 2}))},
                        {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
  GenerationOptions options;
  options.max_new_tokens = 5;
  RuntimeContext full, context;
  const auto expected = Tokens(Generate(pipeline, full, feeds, options));
  GenerationState state(pipeline, context, feeds, options);
  state.Generate(1);
  state.Generate(1);
  EXPECT_EQ(Tokens(state.Generate(3)), expected);
  const auto decode_store = context.value_store_owner();
  for (int request = 0; request < 2; ++request) {
    state.Reset();
    state.Prepare();
    state.Generate(1);
    EXPECT_EQ(Tokens(state.Generate(4)), expected);
    EXPECT_EQ(context.value_store_owner(), decode_store);
  }
}

TEST(GenerationState, RejectsIncompatibleSettingsAndRequiresResetAfterFailure) {
  onnx_kernels::RegisterKernelFunctions();
  auto model =
      SamplingModel(Tensor::FromFloat({1, 2}, {0, std::numeric_limits<float>::quiet_NaN()}));
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 1}, {0}))}};
  RuntimeContext context;
  RuntimeSessionOptions settings;
  settings.consume_initializers = true;
  EXPECT_THROW(GenerationState(model, context, feeds, {}, settings), std::invalid_argument);
  GenerationState state(model, context, feeds);
  EXPECT_THROW(state.Generate(-1), std::invalid_argument);
  EXPECT_EQ(Tokens(state.Generate(0)), (std::vector<int64_t>{0}));
  EXPECT_THROW(state.Generate(1), std::invalid_argument);
  EXPECT_THROW(state.Generate(0), std::invalid_argument);
  EXPECT_THROW(state.Prepare(), std::invalid_argument);
  state.Reset();
  EXPECT_EQ(Tokens(state.Generate(0)), (std::vector<int64_t>{0}));
  EXPECT_THROW(state.Generate(1), std::invalid_argument);
}

TEST(GenerationState, RejectsChangedContextAllocatorsBeforeContinuing) {
  onnx_kernels::RegisterKernelFunctions();
  auto model = PreparationModel(true);
  auto larger = PreparationModel(true);
  for (int index = 0; index < 100; ++index)
    PreparationNode(*larger.mutable_graph(), "Identity", {"input_ids"},
                    "extra_" + std::to_string(index));
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1}))},
                        {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
  for (bool reset_first : {false, true}) {
    SCOPED_TRACE(reset_first);
    RuntimeContext context;
    GenerationState state(model, context, feeds);
    state.Generate(1);
    EXPECT_THROW(state.Generate(-1), std::invalid_argument);
    EXPECT_THROW(state.Generate(std::numeric_limits<int64_t>::max()), std::invalid_argument);
    EXPECT_EQ(Tokens(state.Generate(0)), (std::vector<int64_t>{0, 1, 2}));
    if (reset_first)
      state.Reset();
    const auto *allocator = context.execution_allocator();
    context.BindExecutionPlan(context.GetExecutionPlan(larger));
    ASSERT_NE(context.execution_allocator(), allocator);
    if (!reset_first) {
      EXPECT_THROW(state.Generate(1), std::invalid_argument);
      state.Reset();
    }
    state.Prepare();
    EXPECT_EQ(Tokens(state.Generate(2)), (std::vector<int64_t>{0, 1, 2, 3}));
  }
}

TEST(GenerationState, ResumeValidatesConcreteDecodeMaskBeforeExecution) {
  onnx_kernels::RegisterKernelFunctions();
  PipelineProto pipeline;
  *pipeline.mutable_prefill() = PreparationModel(true);
  *pipeline.mutable_decode() = PreparationModel(true);
  pipeline.mutable_decode()
      ->mutable_graph()
      ->mutable_input(1)
      ->mutable_type()
      ->mutable_tensor_type()
      ->mutable_shape()
      ->mutable_dim(1)
      ->set_dim_value(3);
  RuntimeValueMap feeds{{"input_ids", RuntimeValue(Tensor::FromInt64({1, 2}, {0, 1}))},
                        {"past", RuntimeValue(Tensor::FromFloat({1, 0, 4}, {}))}};
  RuntimeContext context(RuntimeContextOptions{.events_enabled = true});
  GenerationState state(pipeline, context, feeds, {});
  const auto tokens = Tokens(state.Generate(2));
  const auto events = context.events().size();
  EXPECT_THROW(state.Generate(1), std::invalid_argument);
  EXPECT_EQ(context.events().size(), events);
  EXPECT_EQ(Tokens(state.Generate(0)), tokens);
  state.Reset();
  state.Prepare();
  EXPECT_EQ(Tokens(state.Generate(2)), tokens);
}
