#include "onnx_c_api/onnx_light_c.h"

#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"
#include "onnx_proto/onnx_helper.h"

#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

extern "C" int c_client_run_twice(const void *model, size_t model_length, const float *x1,
                                  int64_t n1, const float *x2, int64_t n2, float *y1, int64_t *i1,
                                  float *y2, int64_t *i2);

namespace {

using namespace ONNX_LIGHT_NAMESPACE;
using core::runtime::RuntimeContext;
using core::runtime::RuntimeSession;
using core::runtime::Shape;
using core::runtime::Tensor;

struct SessionDeleter {
  void operator()(OnnxLightSession *session) const { onnx_light_session_destroy(session); }
};
struct ResultDeleter {
  void operator()(OnnxLightResult *result) const { onnx_light_result_release(result); }
};
struct ErrorDeleter {
  void operator()(OnnxLightError *error) const { onnx_light_error_release(error); }
};
using SessionPtr = std::unique_ptr<OnnxLightSession, SessionDeleter>;
using ResultPtr = std::unique_ptr<OnnxLightResult, ResultDeleter>;
using ErrorPtr = std::unique_ptr<OnnxLightError, ErrorDeleter>;

/// Output copied from either the C API or the native C++ runtime.
struct Output {
  std::string name;
  int32_t dtype;
  std::vector<int64_t> dims;
  std::vector<uint8_t> data;
  bool operator==(const Output &other) const = default;
};

ValueInfoProto TensorValue(const char *name, int32_t dtype, const std::vector<std::string> &dims) {
  ValueInfoProto value;
  value.set_name(name);
  auto *tensor_type = value.mutable_type()->mutable_tensor_type();
  tensor_type->set_elem_type(dtype);
  for (const std::string &dim : dims) {
    auto *added = tensor_type->mutable_shape()->add_dim();
    if (dim[0] >= '0' && dim[0] <= '9')
      added->set_dim_value(std::stoll(dim));
    else
      added->set_dim_param(dim);
  }
  return value;
}

/// Builds ``Y = X @ W + B`` and ``I = ArgMax(Y, axis=1)`` with embedded weights.
ModelProto BuildModel() {
  ModelProto model;
  model.set_ir_version(9);
  model.add_opset_import()->set_version(18);
  GraphProto &graph = *model.mutable_graph();
  graph.set_name("c_api");
  *graph.add_input() = TensorValue("X", TensorProto::FLOAT, {"N", "3"});
  *graph.add_output() = TensorValue("Y", TensorProto::FLOAT, {"N", "2"});
  *graph.add_output() = TensorValue("I", TensorProto::INT64, {"N"});
  AddInitializer<float>(graph, "W", {3, 2}, {1.0f, -1.0f, 0.5f, 2.0f, -2.0f, 0.25f});
  AddInitializer<float>(graph, "B", {2}, {0.5f, -1.0f});
  AddNode(graph, "MatMul", {"X", "W"}, {"XW"});
  AddNode(graph, "Add", {"XW", "B"}, {"Y"});
  NodeProto &argmax = AddNode(graph, "ArgMax", {"Y"}, {"I"});
  for (const auto &[name, value] : {std::pair<const char *, int64_t>{"axis", 1}, {"keepdims", 0}}) {
    auto *attribute = argmax.add_attribute();
    attribute->set_name(name);
    attribute->set_type(AttributeProto::INT);
    attribute->set_i(value);
  }
  return model;
}

std::string Serialize(const ModelProto &model) {
  std::string bytes;
  EXPECT_TRUE(model.SerializeToString(bytes));
  return bytes;
}

std::vector<Output> RunNative(const ModelProto &model, const std::vector<float> &x, int64_t n) {
  onnx_kernels::RegisterKernelFunctions();
  RuntimeSession session(model);
  RuntimeContext context;
  const auto *begin = reinterpret_cast<const uint8_t *>(x.data());
  context.Put("X", Tensor(TensorProto::FLOAT, Shape({n, 3}),
                          std::vector<uint8_t>(begin, begin + x.size() * sizeof(float))));
  session.Run(context);
  std::vector<Output> outputs;
  for (const char *name : {"Y", "I"}) {
    const Tensor &tensor = context.Get(name);
    const uint8_t *bytes = tensor.bytes();
    outputs.push_back({name, tensor.data_type,
                       std::vector<int64_t>(tensor.shape.begin(), tensor.shape.end()),
                       std::vector<uint8_t>(bytes, bytes + tensor.size_bytes())});
  }
  return outputs;
}

std::vector<Output> Outputs(const OnnxLightResult *result) {
  std::vector<Output> outputs;
  for (size_t i = 0; i < onnx_light_result_output_count(result); ++i) {
    OnnxLightTensor view;
    EXPECT_EQ(onnx_light_result_output(result, i, &view), ONNX_LIGHT_STATUS_OK);
    const auto *data = static_cast<const uint8_t *>(view.data);
    outputs.push_back({view.name, view.dtype,
                       std::vector<int64_t>(view.dims, view.dims + view.rank),
                       std::vector<uint8_t>(data, data + view.byte_length)});
  }
  return outputs;
}

SessionPtr Create(const std::string &bytes) {
  OnnxLightSession *session = nullptr;
  OnnxLightError *error = nullptr;
  const OnnxLightStatus status =
      onnx_light_session_create(bytes.data(), bytes.size(), &session, &error);
  ErrorPtr owned_error(error);
  EXPECT_EQ(status, ONNX_LIGHT_STATUS_OK) << onnx_light_error_message(error);
  return SessionPtr(session);
}

/// Runs ``X`` through the session and returns the status, the result and the diagnostic.
struct RunOutcome {
  OnnxLightStatus status;
  ResultPtr result;
  ErrorPtr error;
};

RunOutcome RunSession(OnnxLightSession *session, const OnnxLightTensor *inputs, size_t count) {
  OnnxLightResult *result = nullptr;
  OnnxLightError *error = nullptr;
  const OnnxLightStatus status = onnx_light_session_run(session, inputs, count, &result, &error);
  return {status, ResultPtr(result), ErrorPtr(error)};
}

OnnxLightTensor Input(const std::vector<float> &x, const int64_t *dims, size_t rank = 2) {
  return {"X", ONNX_LIGHT_DTYPE_FLOAT, dims, rank, x.data(), x.size() * sizeof(float)};
}

const std::vector<float> kX1 = {1.0f, 2.0f, 3.0f, -1.0f, 0.0f, 1.0f};
const std::vector<float> kX2 = {1.0f, 0.0f, 0.0f, 2.0f, 2.0f, 2.0f, 1.0f, -1.0f, 0.5f};

TEST(CApi, ReportsItsVersion) { EXPECT_EQ(onnx_light_c_api_version(), ONNX_LIGHT_C_API_VERSION); }

TEST(CApi, TwoRunsMatchNativeExecution) {
  const ModelProto model = BuildModel();
  SessionPtr session = Create(Serialize(model));
  ASSERT_NE(session, nullptr);
  const int64_t dims1[2] = {2, 3};
  const int64_t dims2[2] = {3, 3};
  const OnnxLightTensor input1 = Input(kX1, dims1);
  const OnnxLightTensor input2 = Input(kX2, dims2);

  RunOutcome first = RunSession(session.get(), &input1, 1);
  ASSERT_EQ(first.status, ONNX_LIGHT_STATUS_OK) << onnx_light_error_message(first.error.get());
  RunOutcome second = RunSession(session.get(), &input2, 1);
  ASSERT_EQ(second.status, ONNX_LIGHT_STATUS_OK) << onnx_light_error_message(second.error.get());

  const std::vector<Output> expected1 = RunNative(model, kX1, 2);
  const std::vector<Output> expected2 = RunNative(model, kX2, 3);
  EXPECT_EQ(Outputs(first.result.get()), expected1);
  EXPECT_EQ(Outputs(second.result.get()), expected2);
  EXPECT_NE(expected1, expected2);
  ASSERT_EQ(expected1.size(), 2u);
  EXPECT_EQ(expected1[0].dtype, ONNX_LIGHT_DTYPE_FLOAT);
  EXPECT_EQ(expected1[1].dtype, ONNX_LIGHT_DTYPE_INT64);
}

TEST(CApi, CClientMatchesNativeExecution) {
  const ModelProto model = BuildModel();
  const std::string bytes = Serialize(model);
  std::vector<float> y1(4), y2(6);
  std::vector<int64_t> i1(2), i2(3);
  ASSERT_EQ(c_client_run_twice(bytes.data(), bytes.size(), kX1.data(), 2, kX2.data(), 3, y1.data(),
                               i1.data(), y2.data(), i2.data()),
            0);
  const std::vector<Output> expected1 = RunNative(model, kX1, 2);
  const std::vector<Output> expected2 = RunNative(model, kX2, 3);
  EXPECT_EQ(std::memcmp(y1.data(), expected1[0].data.data(), y1.size() * sizeof(float)), 0);
  EXPECT_EQ(std::memcmp(i1.data(), expected1[1].data.data(), i1.size() * sizeof(int64_t)), 0);
  EXPECT_EQ(std::memcmp(y2.data(), expected2[0].data.data(), y2.size() * sizeof(float)), 0);
  EXPECT_EQ(std::memcmp(i2.data(), expected2[1].data.data(), i2.size() * sizeof(int64_t)), 0);
}

TEST(CApi, ResultOutlivesLaterRunAndSession) {
  const ModelProto model = BuildModel();
  SessionPtr session = Create(Serialize(model));
  ASSERT_NE(session, nullptr);
  const int64_t dims1[2] = {2, 3};
  const int64_t dims2[2] = {3, 3};
  const OnnxLightTensor input1 = Input(kX1, dims1);
  const OnnxLightTensor input2 = Input(kX2, dims2);
  RunOutcome first = RunSession(session.get(), &input1, 1);
  ASSERT_EQ(first.status, ONNX_LIGHT_STATUS_OK);
  OnnxLightTensor before;
  ASSERT_EQ(onnx_light_result_output(first.result.get(), 0, &before), ONNX_LIGHT_STATUS_OK);

  RunOutcome second = RunSession(session.get(), &input2, 1);
  ASSERT_EQ(second.status, ONNX_LIGHT_STATUS_OK);
  session.reset();

  OnnxLightTensor after;
  ASSERT_EQ(onnx_light_result_output(first.result.get(), 0, &after), ONNX_LIGHT_STATUS_OK);
  EXPECT_EQ(after.data, before.data);
  EXPECT_EQ(Outputs(first.result.get()), RunNative(model, kX1, 2));
  EXPECT_EQ(Outputs(second.result.get()), RunNative(model, kX2, 3));
}

TEST(CApi, RunSucceedsAfterInputValidationErrors) {
  const ModelProto model = BuildModel();
  SessionPtr session = Create(Serialize(model));
  ASSERT_NE(session, nullptr);
  const int64_t dims[2] = {2, 3};
  const int64_t wrong_fixed[2] = {2, 4};
  const int64_t negative[2] = {-1, 3};
  const int64_t huge[2] = {std::numeric_limits<int64_t>::max(), 3};
  const std::vector<int64_t> x_int64(6, 1);
  const OnnxLightTensor valid = Input(kX1, dims);

  std::vector<std::vector<OnnxLightTensor>> invalid;
  invalid.push_back({});
  invalid.push_back({valid, valid});
  OnnxLightTensor unknown = valid;
  unknown.name = "Z";
  invalid.push_back({unknown});
  OnnxLightTensor no_name = valid;
  no_name.name = nullptr;
  invalid.push_back({no_name});
  invalid.push_back(
      {{"X", ONNX_LIGHT_DTYPE_INT64, dims, 2, x_int64.data(), x_int64.size() * sizeof(int64_t)}});
  invalid.push_back({Input(kX1, dims, 1)});
  invalid.push_back({Input(kX1, wrong_fixed)});
  invalid.push_back({Input(kX1, negative)});
  OnnxLightTensor short_buffer = valid;
  short_buffer.byte_length -= 1;
  invalid.push_back({short_buffer});
  OnnxLightTensor null_data = valid;
  null_data.data = nullptr;
  invalid.push_back({null_data});
  OnnxLightTensor null_dims = valid;
  null_dims.dims = nullptr;
  invalid.push_back({null_dims});
  invalid.push_back({Input(kX1, huge)});
  OnnxLightTensor too_large_rank = valid;
  too_large_rank.rank = Shape::kMaxRank + 1;
  invalid.push_back({too_large_rank});

  for (size_t i = 0; i < invalid.size(); ++i) {
    SCOPED_TRACE(i);
    RunOutcome outcome = RunSession(session.get(), invalid[i].data(), invalid[i].size());
    EXPECT_EQ(outcome.status, ONNX_LIGHT_STATUS_INVALID_ARGUMENT);
    EXPECT_EQ(outcome.result, nullptr);
    ASSERT_NE(outcome.error, nullptr);
    EXPECT_EQ(onnx_light_error_status(outcome.error.get()), ONNX_LIGHT_STATUS_INVALID_ARGUMENT);
    EXPECT_STRNE(onnx_light_error_message(outcome.error.get()), "");
  }
  RunOutcome null_inputs = RunSession(session.get(), nullptr, 1);
  EXPECT_EQ(null_inputs.status, ONNX_LIGHT_STATUS_INVALID_ARGUMENT);

  RunOutcome outcome = RunSession(session.get(), &valid, 1);
  ASSERT_EQ(outcome.status, ONNX_LIGHT_STATUS_OK) << onnx_light_error_message(outcome.error.get());
  EXPECT_EQ(Outputs(outcome.result.get()), RunNative(model, kX1, 2));
}

TEST(CApi, RejectsNullArguments) {
  OnnxLightResult *result = nullptr;
  EXPECT_EQ(onnx_light_session_run(nullptr, nullptr, 0, &result, nullptr),
            ONNX_LIGHT_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(result, nullptr);
  EXPECT_EQ(onnx_light_session_create(nullptr, 0, nullptr, nullptr),
            ONNX_LIGHT_STATUS_INVALID_ARGUMENT);
  OnnxLightTensor view;
  EXPECT_EQ(onnx_light_result_output(nullptr, 0, &view), ONNX_LIGHT_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(onnx_light_result_output_count(nullptr), 0u);
  EXPECT_EQ(onnx_light_error_status(nullptr), ONNX_LIGHT_STATUS_OK);
  EXPECT_STREQ(onnx_light_error_message(nullptr), "");
}

OnnxLightStatus CreateStatus(const std::string &bytes, std::string *message = nullptr) {
  OnnxLightSession *session = reinterpret_cast<OnnxLightSession *>(&message);
  OnnxLightError *error = nullptr;
  const OnnxLightStatus status =
      onnx_light_session_create(bytes.data(), bytes.size(), &session, &error);
  ErrorPtr owned_error(error);
  SessionPtr owned_session(session);
  if (status != ONNX_LIGHT_STATUS_OK) {
    EXPECT_EQ(session, nullptr);
    EXPECT_NE(error, nullptr);
    EXPECT_EQ(onnx_light_error_status(error), status);
  }
  if (message != nullptr)
    *message = onnx_light_error_message(error);
  return status;
}

TEST(CApi, RejectsInvalidModels) {
  EXPECT_EQ(CreateStatus(std::string("\xff\xff\xff\xff\xff", 5)), ONNX_LIGHT_STATUS_INVALID_MODEL);
  EXPECT_EQ(CreateStatus(std::string()), ONNX_LIGHT_STATUS_INVALID_MODEL);
  OnnxLightSession *session = nullptr;
  EXPECT_EQ(onnx_light_session_create(nullptr, 10, &session, nullptr),
            ONNX_LIGHT_STATUS_INVALID_ARGUMENT);
  EXPECT_EQ(session, nullptr);

  ModelProto sequence_input = BuildModel();
  TypeProto sequence;
  sequence.mutable_sequence_type()->mutable_elem_type()->mutable_tensor_type()->set_elem_type(
      TensorProto::FLOAT);
  *sequence_input.mutable_graph()->mutable_input(0)->mutable_type() = sequence;
  EXPECT_EQ(CreateStatus(Serialize(sequence_input)), ONNX_LIGHT_STATUS_UNSUPPORTED);
}

void MakeExternal(TensorProto &tensor) {
  tensor.set_data_location(TensorProto::EXTERNAL);
  auto *location = tensor.add_external_data();
  location->set_key("location");
  location->set_value("c_api_missing_weights.bin");
}

TensorProto ExternalTensor(const char *name) {
  TensorProto tensor;
  tensor.set_name(name);
  tensor.set_data_type(TensorProto::FLOAT);
  tensor.add_dims(2);
  MakeExternal(tensor);
  return tensor;
}

TEST(CApi, RejectsExternalDataWithoutOpeningFiles) {
  std::vector<ModelProto> models;

  ModelProto initializer = BuildModel();
  GraphProto &graph = *initializer.mutable_graph();
  graph.mutable_initializer(1)->clear_float_data();
  graph.mutable_initializer(1)->clear_raw_data();
  MakeExternal(*graph.mutable_initializer(1));
  models.push_back(std::move(initializer));

  ModelProto nested = BuildModel();
  GraphProto subgraph;
  subgraph.set_name("nested");
  *subgraph.add_initializer() = ExternalTensor("hidden");
  auto *graph_attribute = nested.mutable_graph()->mutable_node(0)->add_attribute();
  graph_attribute->set_name("body");
  graph_attribute->set_type(AttributeProto::GRAPH);
  *graph_attribute->mutable_g() = std::move(subgraph);
  models.push_back(std::move(nested));

  ModelProto function = BuildModel();
  FunctionProto *local = function.add_functions();
  local->set_name("F");
  local->set_domain("custom");
  NodeProto &constant = *local->add_node();
  constant.set_op_type("Constant");
  constant.add_output("c");
  auto *value = constant.add_attribute();
  value->set_name("value");
  value->set_type(AttributeProto::TENSOR);
  *value->mutable_t() = ExternalTensor("c");
  models.push_back(std::move(function));

  // A type whose structure declares an external constant.
  TypeProto external_type;
  *external_type.mutable_struct_type()->mutable_structure()->add_field()->mutable_constant() =
      ExternalTensor("constant");
  TypeProto nested_type;
  auto *map_type = nested_type.mutable_sequence_type()->mutable_elem_type()->mutable_map_type();
  map_type->set_key_type(TensorProto::INT64);
  *map_type->mutable_value_type() = external_type;

  ModelProto value_info = BuildModel();
  ValueInfoProto &declared = *value_info.mutable_graph()->add_value_info();
  declared.set_name("XW");
  *declared.mutable_type() = nested_type;
  models.push_back(std::move(value_info));

  ModelProto function_value_info = BuildModel();
  FunctionProto *typed = function_value_info.add_functions();
  typed->set_name("G");
  typed->set_domain("custom");
  ValueInfoProto &typed_value = *typed->add_value_info();
  typed_value.set_name("v");
  *typed_value.mutable_type()->mutable_optional_type()->mutable_elem_type() = external_type;
  models.push_back(std::move(function_value_info));

  ModelProto affine = BuildModel();
  EncodedValueProto &encoded =
      *affine.mutable_graph()->add_extended_initializer()->mutable_encoded_value();
  encoded.set_name("E");
  *encoded.mutable_affine()->mutable_scale() = ExternalTensor("scale");
  models.push_back(std::move(affine));

  ModelProto logical = BuildModel();
  EncodedValueProto &logical_value =
      *logical.mutable_graph()->add_extended_initializer()->mutable_encoded_value();
  logical_value.set_name("L");
  *logical_value.mutable_logical_type() = external_type;
  models.push_back(std::move(logical));

  ModelProto view = BuildModel();
  ViewProto &view_value = *view.mutable_graph()->add_extended_initializer()->mutable_view();
  view_value.set_name("V");
  *view_value.add_blocks()->mutable_type() = external_type;
  models.push_back(std::move(view));

  ModelProto view_type = BuildModel();
  ValueInfoProto &view_declared = *view_type.mutable_graph()->add_value_info();
  view_declared.set_name("XW");
  *view_declared.mutable_type()->mutable_view_type()->add_blocks()->mutable_tensor() =
      ExternalTensor("block");
  models.push_back(std::move(view_type));

  ModelProto chart_type = BuildModel();
  ValueInfoProto &chart_declared = *chart_type.mutable_graph()->add_value_info();
  chart_declared.set_name("XW");
  *chart_declared.mutable_type()
       ->mutable_chart_type()
       ->mutable_view()
       ->add_blocks()
       ->mutable_validity() = ExternalTensor("validity");
  models.push_back(std::move(chart_type));

  ModelProto rewriting = BuildModel();
  *rewriting.ref_rewritings()["plan"].add_rewrites()->add_added_initializers() =
      ExternalTensor("added");
  models.push_back(std::move(rewriting));

  ModelProto rewriting_function = BuildModel();
  FunctionProto &added = *rewriting_function.ref_rewritings()["plan"].add_added_functions();
  added.set_name("H");
  added.set_domain("custom");
  NodeProto &added_constant = *added.add_node();
  added_constant.set_op_type("Constant");
  added_constant.add_output("c");
  auto *added_value = added_constant.add_attribute();
  added_value->set_name("value");
  added_value->set_type(AttributeProto::TENSOR);
  *added_value->mutable_t() = ExternalTensor("c");
  models.push_back(std::move(rewriting_function));

  for (size_t i = 0; i < models.size(); ++i) {
    SCOPED_TRACE(i);
    std::string message;
    EXPECT_EQ(CreateStatus(Serialize(models[i]), &message), ONNX_LIGHT_STATUS_UNSUPPORTED);
    EXPECT_NE(message.find("external data"), std::string::npos) << message;
  }
}

TEST(CApi, RejectsInputsBackedBySparseInitializers) {
  ModelProto model = BuildModel();
  GraphProto &graph = *model.mutable_graph();
  *graph.add_input() = TensorValue("W", TensorProto::FLOAT, {"3", "2"});
  graph.mutable_initializer()->erase(graph.mutable_initializer()->begin());
  SparseTensorProto &sparse = *graph.add_sparse_initializer();
  sparse.add_dims(3);
  sparse.add_dims(2);
  TensorProto &values = *sparse.mutable_values();
  values.set_name("W");
  values.set_data_type(TensorProto::FLOAT);
  values.add_dims(1);
  values.add_float_data(1.0f);
  TensorProto &indices = *sparse.mutable_indices();
  indices.set_name("W_indices");
  indices.set_data_type(TensorProto::INT64);
  indices.add_dims(1);
  indices.add_int64_data(0);
  std::string message;
  EXPECT_EQ(CreateStatus(Serialize(model), &message), ONNX_LIGHT_STATUS_UNSUPPORTED);
  EXPECT_NE(message.find("'W'"), std::string::npos) << message;
}

/// Builds ``Y = X + W`` where ``X`` and ``W`` are both declared ``FLOAT[N]``.
ModelProto BuildAddWithDefault(const std::vector<float> &w) {
  ModelProto model;
  model.set_ir_version(9);
  model.add_opset_import()->set_version(18);
  GraphProto &graph = *model.mutable_graph();
  graph.set_name("default");
  *graph.add_input() = TensorValue("X", TensorProto::FLOAT, {"N"});
  *graph.add_input() = TensorValue("W", TensorProto::FLOAT, {"N"});
  *graph.add_output() = TensorValue("Y", TensorProto::FLOAT, {"N"});
  AddInitializer<float>(graph, "W", {static_cast<int64_t>(w.size())}, w);
  AddNode(graph, "Add", {"X", "W"}, {"Y"});
  return model;
}

TEST(CApi, OmittedDefaultsBindSymbolicDimensions) {
  SessionPtr session = Create(Serialize(BuildAddWithDefault({0.5f})));
  ASSERT_NE(session, nullptr);
  const std::vector<float> x = {1.0f, 2.0f};
  const int64_t two[1] = {2};
  const OnnxLightTensor conflicting = {"X",      ONNX_LIGHT_DTYPE_FLOAT,  two, 1,
                                       x.data(), x.size() * sizeof(float)};
  RunOutcome rejected = RunSession(session.get(), &conflicting, 1);
  EXPECT_EQ(rejected.status, ONNX_LIGHT_STATUS_INVALID_ARGUMENT);
  EXPECT_NE(std::string(onnx_light_error_message(rejected.error.get())).find("'N'"),
            std::string::npos);

  const int64_t one[1] = {1};
  const OnnxLightTensor matching = {"X", ONNX_LIGHT_DTYPE_FLOAT, one, 1, x.data(), sizeof(float)};
  RunOutcome accepted = RunSession(session.get(), &matching, 1);
  ASSERT_EQ(accepted.status, ONNX_LIGHT_STATUS_OK)
      << onnx_light_error_message(accepted.error.get());
  const std::vector<Output> outputs = Outputs(accepted.result.get());
  ASSERT_EQ(outputs.size(), 1u);
  float y = 0.0f;
  std::memcpy(&y, outputs[0].data.data(), sizeof(float));
  EXPECT_EQ(y, 1.5f);

  const std::vector<float> w = {3.0f, 4.0f};
  const OnnxLightTensor overrides[2] = {
      conflicting, {"W", ONNX_LIGHT_DTYPE_FLOAT, two, 1, w.data(), w.size() * sizeof(float)}};
  RunOutcome overridden = RunSession(session.get(), overrides, 2);
  EXPECT_EQ(overridden.status, ONNX_LIGHT_STATUS_OK)
      << onnx_light_error_message(overridden.error.get());
}

TEST(CApi, RejectsDefaultsContradictingTheirDeclaration) {
  ModelProto wrong_dtype = BuildAddWithDefault({0.5f});
  wrong_dtype.mutable_graph()
      ->mutable_input(1)
      ->mutable_type()
      ->mutable_tensor_type()
      ->set_elem_type(TensorProto::INT64);
  EXPECT_EQ(CreateStatus(Serialize(wrong_dtype)), ONNX_LIGHT_STATUS_INVALID_MODEL);

  ModelProto wrong_rank = BuildAddWithDefault({0.5f});
  wrong_rank.mutable_graph()->mutable_initializer(0)->add_dims(1);
  EXPECT_EQ(CreateStatus(Serialize(wrong_rank)), ONNX_LIGHT_STATUS_INVALID_MODEL);
}

TEST(CApi, AcceptsEmptyTensorsWhateverTheZeroAxis) {
  ModelProto model;
  model.set_ir_version(9);
  model.add_opset_import()->set_version(18);
  GraphProto &graph = *model.mutable_graph();
  graph.set_name("identity");
  *graph.add_input() = TensorValue("X", TensorProto::FLOAT, {"A", "B", "C"});
  *graph.add_output() = TensorValue("Y", TensorProto::FLOAT, {"A", "B", "C"});
  AddNode(graph, "Identity", {"X"}, {"Y"});
  SessionPtr session = Create(Serialize(model));
  ASSERT_NE(session, nullptr);

  constexpr int64_t kLarge = int64_t{1} << 32;
  const int64_t shapes[3][3] = {{0, kLarge, kLarge}, {kLarge, 0, kLarge}, {kLarge, kLarge, 0}};
  for (const auto &dims : shapes) {
    SCOPED_TRACE(dims[2]);
    const OnnxLightTensor input = {"X", ONNX_LIGHT_DTYPE_FLOAT, dims, 3, nullptr, 0};
    RunOutcome outcome = RunSession(session.get(), &input, 1);
    ASSERT_EQ(outcome.status, ONNX_LIGHT_STATUS_OK)
        << onnx_light_error_message(outcome.error.get());
    const std::vector<Output> outputs = Outputs(outcome.result.get());
    ASSERT_EQ(outputs.size(), 1u);
    EXPECT_EQ(outputs[0].dims, std::vector<int64_t>(dims, dims + 3));
    EXPECT_TRUE(outputs[0].data.empty());
  }
}

TEST(CApi, RejectsDimensionsOutsideDeclaredRanges) {
  ModelProto model;
  model.set_ir_version(9);
  model.add_opset_import()->set_version(18);
  GraphProto &graph = *model.mutable_graph();
  graph.set_name("ranged");
  *graph.add_input() = TensorValue("X", TensorProto::FLOAT, {"N"});
  *graph.add_output() = TensorValue("Y", TensorProto::FLOAT, {"N"});
  AddNode(graph, "Identity", {"X"}, {"Y"});
  SetDimRange(graph, "N", 1, 4);
  SessionPtr session = Create(Serialize(model));
  ASSERT_NE(session, nullptr);

  const std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
  for (const int64_t n : {int64_t{5}, int64_t{0}}) {
    SCOPED_TRACE(n);
    const int64_t dims[1] = {n};
    const OnnxLightTensor input = {
        "X", ONNX_LIGHT_DTYPE_FLOAT, dims, 1, x.data(), static_cast<size_t>(n) * sizeof(float)};
    RunOutcome outcome = RunSession(session.get(), &input, 1);
    EXPECT_EQ(outcome.status, ONNX_LIGHT_STATUS_INVALID_ARGUMENT);
    EXPECT_NE(std::string(onnx_light_error_message(outcome.error.get())).find("range"),
              std::string::npos);
  }

  const int64_t dims[1] = {4};
  const OnnxLightTensor input = {"X", ONNX_LIGHT_DTYPE_FLOAT, dims, 1, x.data(), 4 * sizeof(float)};
  RunOutcome outcome = RunSession(session.get(), &input, 1);
  ASSERT_EQ(outcome.status, ONNX_LIGHT_STATUS_OK) << onnx_light_error_message(outcome.error.get());
}

TEST(CApi, RejectsDefaultsOutsideDeclaredRanges) {
  ModelProto model = BuildAddWithDefault({1.0f, 2.0f, 3.0f});
  SetDimRange(*model.mutable_graph(), "N", 1, 2);
  EXPECT_EQ(CreateStatus(Serialize(model)), ONNX_LIGHT_STATUS_INVALID_MODEL);
}

} // namespace
