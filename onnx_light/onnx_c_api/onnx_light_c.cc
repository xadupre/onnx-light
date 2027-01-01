#include "onnx_c_api/onnx_light_c.h"

#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_core/runtime/runtime_context.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_extensions/kernels/kernel_dispatch_table.h"

#include <climits>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

using ONNX_LIGHT_NAMESPACE::AttributeProto;
using ONNX_LIGHT_NAMESPACE::EncodedValueProto;
using ONNX_LIGHT_NAMESPACE::FunctionProto;
using ONNX_LIGHT_NAMESPACE::GraphProto;
using ONNX_LIGHT_NAMESPACE::ModelProto;
using ONNX_LIGHT_NAMESPACE::SparseTensorProto;
using ONNX_LIGHT_NAMESPACE::StructTypeProto;
using ONNX_LIGHT_NAMESPACE::TensorProto;
using ONNX_LIGHT_NAMESPACE::TypeProto;
using ONNX_LIGHT_NAMESPACE::ValueInfoProto;
using ONNX_LIGHT_NAMESPACE::ViewProto;
using ONNX_LIGHT_NAMESPACE::core::runtime::BindValueSlot;
using ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeContext;
using ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeSession;
using ONNX_LIGHT_NAMESPACE::core::runtime::RuntimeSessionOptions;
using ONNX_LIGHT_NAMESPACE::core::runtime::Shape;
using ONNX_LIGHT_NAMESPACE::core::runtime::Tensor;

/// Carries a status code through the C++ implementation until it reaches the ABI boundary.
class CApiError : public std::runtime_error {
public:
  CApiError(OnnxLightStatus status, const std::string &message)
      : std::runtime_error(message), status_(status) {}
  OnnxLightStatus status() const noexcept { return status_; }

private:
  OnnxLightStatus status_;
};

/// Declared dimension of a graph input: a fixed value, a symbol, or unconstrained.
struct DeclaredDim {
  int64_t value = -1;
  std::string symbol;
};

/// Declared contract of a graph input.
struct DeclaredInput {
  std::string name;
  int32_t dtype = 0;
  bool has_shape = false;
  std::vector<DeclaredDim> dims;
  bool required = true;
};

/// Output copied out of the runtime, independent from the session.
struct OwnedOutput {
  std::string name;
  int32_t dtype = 0;
  std::vector<int64_t> dims;
  std::vector<uint8_t> data;
};

size_t ElementSize(int32_t dtype) {
  switch (dtype) {
  case ONNX_LIGHT_DTYPE_FLOAT:
    return sizeof(float);
  case ONNX_LIGHT_DTYPE_INT64:
    return sizeof(int64_t);
  default:
    return 0;
  }
}

bool IsExternal(const TensorProto &tensor) {
  return (tensor.has_data_location() &&
          tensor.data_location() == TensorProto::DataLocation::EXTERNAL) ||
         tensor.external_data().size() > 0;
}

bool IsExternal(const EncodedValueProto &value) {
  return (value.has_data_location() &&
          value.data_location() == TensorProto::DataLocation::EXTERNAL) ||
         value.external_data().size() > 0;
}

/// Finds external tensor references anywhere the runtime may read a payload from.
class ExternalDataFinder {
public:
  bool Model(const ModelProto &model) {
    if (model.has_graph() && Graph(model.graph()))
      return true;
    for (const auto &function : model.functions())
      if (Function(function))
        return true;
    for (const auto &declaration : model.struct_types())
      if (Struct(declaration))
        return true;
    return false;
  }

private:
  bool Tensor(const TensorProto &tensor) { return IsExternal(tensor); }

  bool Sparse(const SparseTensorProto &sparse) {
    return (sparse.has_values() && Tensor(sparse.values())) ||
           (sparse.has_indices() && Tensor(sparse.indices()));
  }

  bool Encoded(const EncodedValueProto &value) {
    return IsExternal(value) || (value.has_struct_type() && Struct(value.struct_type()));
  }

  bool View(const ViewProto &view) {
    for (const auto &block : view.blocks()) {
      if ((block.has_tensor() && Tensor(block.tensor())) ||
          (block.has_encoded_value() && Encoded(block.encoded_value())) ||
          (block.has_validity() && Tensor(block.validity())) ||
          (block.has_dictionary() && Tensor(block.dictionary())))
        return true;
    }
    return view.has_column_index() && View(view.column_index());
  }

  bool Type(const TypeProto &type) { return type.has_struct_type() && Struct(type.struct_type()); }

  bool Struct(const StructTypeProto &declaration) {
    if (declaration.has_structure())
      for (const auto &field : declaration.structure().field())
        if ((field.has_constant() && Tensor(field.constant())) ||
            (field.has_type() && Type(field.type())))
          return true;
    if (declaration.has_array() && declaration.array().has_element_type() &&
        Type(declaration.array().element_type()))
      return true;
    return (declaration.has_decoder() && Function(declaration.decoder())) ||
           (declaration.has_encoder() && Function(declaration.encoder()));
  }

  bool Attribute(const AttributeProto &attribute) {
    if ((attribute.has_t() && Tensor(attribute.t())) ||
        (attribute.has_sparse_tensor() && Sparse(attribute.sparse_tensor())) ||
        (attribute.has_g() && Graph(attribute.g())) || (attribute.has_tp() && Type(attribute.tp())))
      return true;
    for (const auto &tensor : attribute.tensors())
      if (Tensor(tensor))
        return true;
    for (const auto &sparse : attribute.sparse_tensors())
      if (Sparse(sparse))
        return true;
    for (const auto &graph : attribute.graphs())
      if (Graph(graph))
        return true;
    for (const auto &type : attribute.type_protos())
      if (Type(type))
        return true;
    return false;
  }

  template <typename NodeList> bool Nodes(const NodeList &nodes) {
    for (const auto &node : nodes)
      for (const auto &attribute : node.attribute())
        if (Attribute(attribute))
          return true;
    return false;
  }

  bool Function(const FunctionProto &function) {
    for (const auto &attribute : function.attribute_proto())
      if (Attribute(attribute))
        return true;
    return Nodes(function.node());
  }

  bool Graph(const GraphProto &graph) {
    for (const auto &tensor : graph.initializer())
      if (Tensor(tensor))
        return true;
    for (const auto &sparse : graph.sparse_initializer())
      if (Sparse(sparse))
        return true;
    for (const auto &extended : graph.extended_initializer()) {
      if (extended.has_encoded_value() && Encoded(extended.encoded_value()))
        return true;
      if (extended.has_paged_cache())
        for (const auto &block : extended.paged_cache().blocks())
          if ((block.has_key() && Tensor(block.key())) ||
              (block.has_encoded_key() && Encoded(block.encoded_key())) ||
              (block.has_value() && Tensor(block.value())) ||
              (block.has_encoded_value() && Encoded(block.encoded_value())))
            return true;
      if (extended.has_view() && View(extended.view()))
        return true;
      if (extended.has_chart() && extended.chart().has_view() && View(extended.chart().view()))
        return true;
    }
    return Nodes(graph.node());
  }
};

/// Returns the element type of a value declared as a tensor, or zero.
int32_t DeclaredTensorType(const ValueInfoProto &value) {
  if (!value.has_type() || !value.type().has_tensor_type() ||
      !value.type().tensor_type().has_elem_type())
    return 0;
  return static_cast<int32_t>(value.type().tensor_type().elem_type());
}

} // namespace

struct OnnxLightError {
  OnnxLightStatus status;
  std::string message;
};

struct OnnxLightResult {
  std::vector<OwnedOutput> outputs;
};

struct OnnxLightSession {
  // Declaration order matters: the context is destroyed first, then the session, then the model
  // the session reads.
  std::unique_ptr<ModelProto> model;
  std::unique_ptr<RuntimeSession> session;
  std::unique_ptr<RuntimeContext> context;
  std::vector<DeclaredInput> inputs;
  std::vector<std::string> outputs;
  bool unusable = false;
};

namespace {

void Publish(OnnxLightError **error, OnnxLightStatus status, const char *message) noexcept {
  if (error == nullptr)
    return;
  try {
    *error = new OnnxLightError{status, message};
  } catch (...) {
    *error = nullptr;
  }
}

/// Converts the exception currently handled into a status and an optional diagnostic.
OnnxLightStatus Translate(OnnxLightError **error, OnnxLightStatus fallback) noexcept {
  try {
    throw;
  } catch (const CApiError &e) {
    Publish(error, e.status(), e.what());
    return e.status();
  } catch (const std::bad_alloc &) {
    Publish(error, ONNX_LIGHT_STATUS_OUT_OF_MEMORY, "Memory allocation failed.");
    return ONNX_LIGHT_STATUS_OUT_OF_MEMORY;
  } catch (const std::exception &e) {
    Publish(error, fallback, e.what());
    return fallback;
  } catch (...) {
    Publish(error, ONNX_LIGHT_STATUS_INTERNAL, "Unknown exception.");
    return ONNX_LIGHT_STATUS_INTERNAL;
  }
}

[[noreturn]] void Fail(OnnxLightStatus status, const std::string &message) {
  throw CApiError(status, message);
}

std::vector<DeclaredInput> CollectInputs(const GraphProto &graph) {
  std::unordered_set<std::string> initializers;
  for (const auto &initializer : graph.initializer())
    initializers.insert(initializer.str_name());
  for (const auto &sparse : graph.sparse_initializer())
    if (sparse.has_values())
      initializers.insert(sparse.values().str_name());
  for (const auto &extended : graph.extended_initializer()) {
    if (extended.has_encoded_value())
      initializers.insert(extended.encoded_value().str_name());
    if (extended.has_paged_cache())
      initializers.insert(extended.paged_cache().str_name());
    if (extended.has_view())
      initializers.insert(extended.view().str_name());
    if (extended.has_chart())
      initializers.insert(extended.chart().str_name());
  }

  std::vector<DeclaredInput> inputs;
  std::unordered_set<std::string> seen;
  for (const auto &value : graph.input()) {
    DeclaredInput input;
    input.name = value.str_name();
    if (input.name.empty())
      Fail(ONNX_LIGHT_STATUS_INVALID_MODEL, "A graph input has no name.");
    if (!seen.insert(input.name).second)
      Fail(ONNX_LIGHT_STATUS_INVALID_MODEL, "Graph input '" + input.name + "' is duplicated.");
    input.dtype = DeclaredTensorType(value);
    if (ElementSize(input.dtype) == 0)
      Fail(ONNX_LIGHT_STATUS_UNSUPPORTED,
           "Graph input '" + input.name + "' is not a FLOAT or INT64 tensor.");
    const auto &tensor_type = value.type().tensor_type();
    if (tensor_type.has_shape()) {
      input.has_shape = true;
      if (static_cast<size_t>(tensor_type.shape().dim().size()) > Shape::kMaxRank)
        Fail(ONNX_LIGHT_STATUS_UNSUPPORTED, "Graph input '" + input.name +
                                                "' has a rank larger than " +
                                                std::to_string(Shape::kMaxRank) + ".");
      for (const auto &dim : tensor_type.shape().dim()) {
        DeclaredDim declared;
        if (dim.has_dim_value() && dim.dim_value() >= 0)
          declared.value = dim.dim_value();
        else if (dim.has_dim_param())
          declared.symbol = std::string(dim.dim_param());
        input.dims.push_back(std::move(declared));
      }
    }
    input.required = !initializers.contains(input.name);
    inputs.push_back(std::move(input));
  }
  return inputs;
}

std::vector<std::string> CollectOutputs(const GraphProto &graph) {
  std::vector<std::string> outputs;
  for (const auto &value : graph.output()) {
    std::string name = value.str_name();
    if (ElementSize(DeclaredTensorType(value)) == 0)
      Fail(ONNX_LIGHT_STATUS_UNSUPPORTED,
           "Graph output '" + name + "' is not declared as a FLOAT or INT64 tensor.");
    outputs.push_back(std::move(name));
  }
  return outputs;
}

/// Validates one input against its declaration and returns its dimensions.
std::vector<int64_t> ValidateInput(const OnnxLightTensor &input, const DeclaredInput &declared,
                                   std::unordered_map<std::string, int64_t> &symbols) {
  const std::string &name = declared.name;
  if (input.dtype != declared.dtype)
    Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "Input '" + name + "' has dtype " +
                                                 std::to_string(input.dtype) + " but " +
                                                 std::to_string(declared.dtype) + " is declared.");
  if (input.rank > Shape::kMaxRank)
    Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "Input '" + name + "' has rank " +
                                                 std::to_string(input.rank) + ", the maximum is " +
                                                 std::to_string(Shape::kMaxRank) + ".");
  if (input.rank > 0 && input.dims == nullptr)
    Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "Input '" + name + "' has a null dims pointer.");
  if (declared.has_shape && declared.dims.size() != input.rank)
    Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT,
         "Input '" + name + "' has rank " + std::to_string(input.rank) + " but rank " +
             std::to_string(declared.dims.size()) + " is declared.");

  std::vector<int64_t> dims(input.dims, input.dims + input.rank);
  uint64_t count = 1;
  for (size_t axis = 0; axis < dims.size(); ++axis) {
    const int64_t dim = dims[axis];
    if (dim < 0)
      Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "Input '" + name + "' has a negative dimension " +
                                                   std::to_string(dim) + " at axis " +
                                                   std::to_string(axis) + ".");
    if (declared.has_shape) {
      const DeclaredDim &expected = declared.dims[axis];
      if (expected.value >= 0 && expected.value != dim)
        Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT,
             "Input '" + name + "' has dimension " + std::to_string(dim) + " at axis " +
                 std::to_string(axis) + " but " + std::to_string(expected.value) + " is declared.");
      if (!expected.symbol.empty()) {
        const auto [found, inserted] = symbols.emplace(expected.symbol, dim);
        if (!inserted && found->second != dim)
          Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT,
               "Input '" + name + "' binds symbolic dimension '" + expected.symbol + "' to " +
                   std::to_string(dim) + " but another input binds it to " +
                   std::to_string(found->second) + ".");
      }
    }
    const auto extent = static_cast<uint64_t>(dim);
    if (extent != 0 && count > std::numeric_limits<uint64_t>::max() / extent)
      Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT,
           "The element count of input '" + name + "' overflows.");
    count *= extent;
  }
  const uint64_t element_size = ElementSize(input.dtype);
  if (count > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) / element_size ||
      count > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / element_size)
    Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "The byte size of input '" + name + "' overflows.");
  const uint64_t expected_bytes = count * element_size;
  if (static_cast<uint64_t>(input.byte_length) != expected_bytes)
    Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT,
         "Input '" + name + "' has byte_length " + std::to_string(input.byte_length) + " but " +
             std::to_string(expected_bytes) + " bytes are expected.");
  if (input.byte_length > 0 && input.data == nullptr)
    Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "Input '" + name + "' has a null data pointer.");
  return dims;
}

/// Validates every input and returns the index and dimensions of each provided feed.
std::vector<std::pair<size_t, std::vector<int64_t>>>
ValidateInputs(const OnnxLightSession &session, const OnnxLightTensor *inputs, size_t count) {
  if (count > 0 && inputs == nullptr)
    Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "inputs is null while input_count is not zero.");
  std::unordered_map<std::string, size_t> positions;
  for (size_t i = 0; i < session.inputs.size(); ++i)
    positions.emplace(session.inputs[i].name, i);

  std::vector<size_t> feed_of(session.inputs.size(), SIZE_MAX);
  for (size_t i = 0; i < count; ++i) {
    if (inputs[i].name == nullptr)
      Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "Input " + std::to_string(i) + " has no name.");
    const std::string name(inputs[i].name);
    const auto found = positions.find(name);
    if (found == positions.end())
      Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "Unknown input '" + name + "'.");
    if (feed_of[found->second] != SIZE_MAX)
      Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "Input '" + name + "' is provided twice.");
    feed_of[found->second] = i;
  }

  std::unordered_map<std::string, int64_t> symbols;
  std::vector<std::pair<size_t, std::vector<int64_t>>> feeds;
  feeds.reserve(count);
  for (size_t i = 0; i < session.inputs.size(); ++i) {
    const DeclaredInput &declared = session.inputs[i];
    if (feed_of[i] == SIZE_MAX) {
      if (declared.required)
        Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "Missing input '" + declared.name + "'.");
      continue;
    }
    feeds.emplace_back(feed_of[i], ValidateInput(inputs[feed_of[i]], declared, symbols));
  }
  return feeds;
}

std::unique_ptr<OnnxLightResult>
Execute(OnnxLightSession &state, const OnnxLightTensor *inputs,
        std::vector<std::pair<size_t, std::vector<int64_t>>> feeds) {
  RuntimeContext &rt = *state.context;
  RuntimeSession &session = *state.session;
  rt.ResetInvocation();
  rt.set_release_intermediates(true);
  for (auto &[index, dims] : feeds) {
    const OnnxLightTensor &input = inputs[index];
    const std::string name(input.name);
    uint32_t slot = session.FindInvocationSlot(rt, name);
    if (slot == RuntimeContext::kMissingSlot)
      slot = BindValueSlot(rt, name);
    const auto *begin = static_cast<const uint8_t *>(input.data);
    std::vector<uint8_t> bytes(begin, begin + input.byte_length);
    rt.Set(slot, Tensor(input.dtype, Shape(std::move(dims)), std::move(bytes)));
  }

  session.Run(rt);

  auto result = std::make_unique<OnnxLightResult>();
  result->outputs.reserve(state.outputs.size());
  for (const std::string &name : state.outputs) {
    const uint32_t slot = session.FindInvocationSlot(rt, name);
    if (slot == RuntimeContext::kMissingSlot || !rt.Has(slot))
      throw std::runtime_error("Output '" + name + "' was not produced as a tensor.");
    const Tensor &tensor = rt.GetTensor(slot);
    if (tensor.is_device_resident())
      throw std::runtime_error("Output '" + name + "' is not stored on the host.");
    const size_t element_size = ElementSize(tensor.data_type);
    if (element_size == 0)
      throw std::runtime_error("Output '" + name + "' has unsupported dtype " +
                               std::to_string(tensor.data_type) + ".");
    const int64_t element_count = tensor.element_count();
    if (element_count < 0 ||
        static_cast<uint64_t>(element_count) > std::numeric_limits<size_t>::max() / element_size ||
        tensor.size_bytes() != static_cast<size_t>(element_count) * element_size)
      throw std::runtime_error("Output '" + name + "' is not a dense contiguous tensor.");
    OwnedOutput output;
    output.name = name;
    output.dtype = tensor.data_type;
    output.dims.assign(tensor.shape.begin(), tensor.shape.end());
    if (tensor.size_bytes() > 0) {
      const uint8_t *data = tensor.bytes();
      output.data.assign(data, data + tensor.size_bytes());
    }
    result->outputs.push_back(std::move(output));
  }
  rt.ResetInvocation();
  return result;
}

} // namespace

extern "C" {

uint32_t onnx_light_c_api_version(void) { return ONNX_LIGHT_C_API_VERSION; }

OnnxLightStatus onnx_light_session_create(const void *model_bytes, size_t model_byte_length,
                                          OnnxLightSession **session, OnnxLightError **error) {
  if (error != nullptr)
    *error = nullptr;
  if (session == nullptr) {
    Publish(error, ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "session is null.");
    return ONNX_LIGHT_STATUS_INVALID_ARGUMENT;
  }
  *session = nullptr;
  try {
    if (model_bytes == nullptr && model_byte_length > 0)
      Fail(ONNX_LIGHT_STATUS_INVALID_ARGUMENT, "model_bytes is null.");
    if (model_byte_length > static_cast<size_t>(INT_MAX))
      Fail(ONNX_LIGHT_STATUS_UNSUPPORTED,
           "The model is larger than the parser limit of " + std::to_string(INT_MAX) + " bytes.");

    auto state = std::make_unique<OnnxLightSession>();
    state->model = std::make_unique<ModelProto>();
    if (!state->model->ParseFromArray(model_bytes, static_cast<int>(model_byte_length)))
      Fail(ONNX_LIGHT_STATUS_INVALID_MODEL, "The model bytes cannot be parsed.");
    if (!state->model->has_graph())
      Fail(ONNX_LIGHT_STATUS_INVALID_MODEL, "The model has no graph.");
    if (ExternalDataFinder().Model(*state->model))
      Fail(ONNX_LIGHT_STATUS_UNSUPPORTED, "The model references external data.");
    state->inputs = CollectInputs(state->model->graph());
    state->outputs = CollectOutputs(state->model->graph());

    ONNX_LIGHT_NAMESPACE::onnx_kernels::RegisterKernelFunctions();
    state->session = std::make_unique<RuntimeSession>(*state->model, RuntimeSessionOptions{});
    state->context = std::make_unique<RuntimeContext>();
    *session = state.release();
    return ONNX_LIGHT_STATUS_OK;
  } catch (...) {
    return Translate(error, ONNX_LIGHT_STATUS_INVALID_MODEL);
  }
}

void onnx_light_session_destroy(OnnxLightSession *session) { delete session; }

OnnxLightStatus onnx_light_session_run(OnnxLightSession *session, const OnnxLightTensor *inputs,
                                       size_t input_count, OnnxLightResult **result,
                                       OnnxLightError **error) {
  if (error != nullptr)
    *error = nullptr;
  if (result == nullptr || session == nullptr) {
    if (result != nullptr)
      *result = nullptr;
    Publish(error, ONNX_LIGHT_STATUS_INVALID_ARGUMENT,
            session == nullptr ? "session is null." : "result is null.");
    return ONNX_LIGHT_STATUS_INVALID_ARGUMENT;
  }
  *result = nullptr;
  if (session->unusable) {
    Publish(error, ONNX_LIGHT_STATUS_SESSION_UNUSABLE,
            "The session failed during an earlier run and cannot run again.");
    return ONNX_LIGHT_STATUS_SESSION_UNUSABLE;
  }

  std::vector<std::pair<size_t, std::vector<int64_t>>> feeds;
  try {
    feeds = ValidateInputs(*session, inputs, input_count);
  } catch (...) {
    return Translate(error, ONNX_LIGHT_STATUS_INVALID_ARGUMENT);
  }

  try {
    *result = Execute(*session, inputs, std::move(feeds)).release();
    return ONNX_LIGHT_STATUS_OK;
  } catch (...) {
    session->unusable = true;
    session->context->ResetInvocation();
    return Translate(error, ONNX_LIGHT_STATUS_EXECUTION_FAILED);
  }
}

size_t onnx_light_result_output_count(const OnnxLightResult *result) {
  return result == nullptr ? 0 : result->outputs.size();
}

OnnxLightStatus onnx_light_result_output(const OnnxLightResult *result, size_t index,
                                         OnnxLightTensor *output) {
  if (result == nullptr || output == nullptr || index >= result->outputs.size())
    return ONNX_LIGHT_STATUS_INVALID_ARGUMENT;
  const OwnedOutput &owned = result->outputs[index];
  output->name = owned.name.c_str();
  output->dtype = owned.dtype;
  output->dims = owned.dims.empty() ? nullptr : owned.dims.data();
  output->rank = owned.dims.size();
  output->data = owned.data.empty() ? nullptr : owned.data.data();
  output->byte_length = owned.data.size();
  return ONNX_LIGHT_STATUS_OK;
}

void onnx_light_result_release(OnnxLightResult *result) { delete result; }

OnnxLightStatus onnx_light_error_status(const OnnxLightError *error) {
  return error == nullptr ? ONNX_LIGHT_STATUS_OK : error->status;
}

const char *onnx_light_error_message(const OnnxLightError *error) {
  return error == nullptr ? "" : error->message.c_str();
}

void onnx_light_error_release(OnnxLightError *error) { delete error; }

} // extern "C"
