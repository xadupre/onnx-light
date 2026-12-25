// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/runtime_session.h"
#include "onnx_core/runtime/persistent_value_state.h"
#include "onnx_core/runtime/quantization.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <new>
#include <set>
#include <span>
#include <string>
#include <utility>

#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/compute/constant_info.h"
#include "onnx_core/compute/inplace_reuse.h"
#include "onnx_core/graph/graph_manipulations.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/kernels/run_nodes_internal.h"
#include "onnx_core/runtime/kernels/value_store.h"
#include "onnx_core/runtime/memory/device_arena.h"
#include "onnx_core/shapes/shapes_context.h"
#include "onnx_proto/onnx_helper.h"

namespace ONNX_LIGHT_NAMESPACE::core::runtime {
namespace {

std::shared_ptr<ValueStore> SessionValueStore(std::shared_ptr<ValueStore> store) {
  return store ? std::move(store) : std::make_shared<ValueStore>();
}

/// Derives the CPU policy a session requests when the caller supplied none.
/// The requested participant count comes from
/// :cpp:var:`RuntimeParameters::num_threads` (negative values mean "topology
/// default", as documented there) and worker placement is left to the
/// operating system, matching ONNX Runtime's default affinity.
CpuExecutionPolicy DefaultCpuExecutionPolicy(const RuntimeParameters &parameters) {
  CpuExecutionPolicy policy;
  policy.num_threads = parameters.num_threads < 0 ? 0 : parameters.num_threads;
  return policy;
}

/// Installs an executor on the calling thread and on ``rt`` for a run, and
/// detaches both when the run ends, including when a kernel throws.
class SessionExecutorScope {
public:
  SessionExecutorScope(RuntimeContext &rt, CpuExecutor *executor) noexcept
      : rt_(rt), previous_(rt.cpu_executor()), scope_(executor) {
    rt_.set_cpu_executor(executor);
  }

  SessionExecutorScope(const SessionExecutorScope &) = delete;
  SessionExecutorScope &operator=(const SessionExecutorScope &) = delete;

  ~SessionExecutorScope() { rt_.set_cpu_executor(previous_); }

private:
  RuntimeContext &rt_;
  CpuExecutor *previous_;
  CpuExecutorScope scope_;
};

class NodeDispatchScope {
public:
  explicit NodeDispatchScope(RuntimeContext &rt)
      : rt_(rt), node_index_(rt.current_node_index()), input_slots_(rt.current_input_slots()),
        output_slots_(rt.current_output_slots()), dispatch_session_(rt.dispatch_session()),
        output_slot_io_roles_(rt.prepared_output_roles()),
        inplace_inputs_(rt.current_inplace_inputs()), allocator_(rt.allocator()),
        execution_allocator_(rt.execution_allocator()) {}

  NodeDispatchScope(const NodeDispatchScope &) = delete;
  NodeDispatchScope &operator=(const NodeDispatchScope &) = delete;

  ~NodeDispatchScope() {
    rt_.set_current_node_index(node_index_);
    rt_.SetCurrentNodeValueSlots(input_slots_, output_slots_, dispatch_session_);
    rt_.SetPreparedOutputRoles(output_slot_io_roles_);
    rt_.SetCurrentInPlaceInputs(inplace_inputs_);
    RawBufferAllocator *allocator =
        rt_.execution_allocator() == execution_allocator_ ? allocator_ : rt_.execution_allocator();
    if (allocator != nullptr)
      rt_.SetActiveAllocator(allocator);
  }

private:
  RuntimeContext &rt_;
  int64_t node_index_;
  const std::vector<uint32_t> *input_slots_;
  const std::vector<uint32_t> *output_slots_;
  const RuntimeSession *dispatch_session_;
  const std::vector<bool> *output_slot_io_roles_;
  const std::vector<int32_t> *inplace_inputs_;
  RawBufferAllocator *allocator_;
  RawBufferAllocator *execution_allocator_;
};

class ExecutorDispatch final : public RuntimeDispatch {
public:
  using Launch = std::function<void(const std::function<void()> &)>;
  using Workspaces = std::vector<std::shared_ptr<const void>>;
  using Invoke = std::function<void(size_t, const Launch *, Workspaces *, bool)>;
  using Verify = std::function<void(size_t)>;

  ExecutorDispatch(const std::vector<std::vector<size_t>> &dependencies, const Invoke &invoke,
                   const Verify &verify, bool device_dependencies)
      : invoke_(invoke), verify_(verify), device_dependencies_(device_dependencies),
        dependencies_(dependencies), nodes_(dependencies.size()) {}

  bool CanDispatch(size_t index) const noexcept override {
    return !failure_ && !dispatching_ && index < nodes_.size() && !nodes_[index].submitted &&
           std::ranges::all_of(
               dependencies_[index], [&](size_t producer) { return nodes_[producer].submitted; });
  }

  void Dispatch(size_t index, const Submit &submit) override {
    try {
      RethrowFailure();
      EXT_ENFORCE_INVALID(CanDispatch(index), "RuntimeExecutor: node ", index,
                          " is not ready for dispatch.");
      dispatching_ = true;
      Node &node = nodes_[index];
      std::vector<RuntimeCompletion *> dependencies;
      for (size_t producer : dependencies_[index]) {
        if (submit && device_dependencies_) {
          if (auto *fence = nodes_[producer].completion.get())
            dependencies.push_back(fence);
        } else {
          Complete(producer);
          RethrowFailure();
        }
      }
      if (submit) {
        const Launch launch = [&](const std::function<void()> &kernel) {
          bool invoked = false;
          node.completion = submit(dependencies, [&] {
            try {
              RethrowFailure();
              EXT_ENFORCE_INVALID(!std::exchange(invoked, true),
                                  "RuntimeExecutor: submitter invoked the kernel twice.");
              kernel();
            } catch (...) {
              RememberFailure(std::current_exception());
              throw;
            }
          });
          RethrowFailure();
          EXT_ENFORCE_INVALID(invoked, "RuntimeExecutor: submitter did not invoke the kernel.");
        };
        const bool defer_verification = verify_ && !device_dependencies_;
        invoke_(index, &launch, &node.workspaces, defer_verification);
        node.verify_on_completion = defer_verification;
        if (!node.completion)
          Complete(index);
      } else {
        invoke_(index, nullptr, nullptr, false);
      }
      RethrowFailure();
      node.submitted = true;
      ++submitted_;
      dispatching_ = false;
    } catch (...) {
      RememberFailure(std::current_exception());
      RethrowFailure();
    }
  }

  void Run(const ExecutionPlan &plan, const RuntimeExecutor &executor) {
    try {
      executor(plan, *this);
      RethrowFailure();
      EXT_ENFORCE_INVALID(submitted_ == nodes_.size(),
                          "RuntimeExecutor: executor did not dispatch every node.");
    } catch (...) {
      RememberFailure(std::current_exception());
    }
    for (size_t i = 0; i < nodes_.size(); ++i)
      Complete(i);
    RethrowFailure();
  }

private:
  struct Node {
    Workspaces workspaces;
    std::unique_ptr<RuntimeCompletion> completion;
    bool submitted = false;
    bool verify_on_completion = false;
  };

  void Complete(size_t index) noexcept {
    Node &node = nodes_[index];
    if (node.completion) {
      RememberFailure(node.completion->Wait());
      node.completion.reset();
    }
    if (std::exchange(node.verify_on_completion, false) && !failure_) {
      try {
        verify_(index);
      } catch (...) {
        RememberFailure(std::current_exception());
      }
    }
    node.workspaces.clear();
  }

  void RememberFailure(std::exception_ptr error) noexcept {
    if (!failure_)
      failure_ = std::move(error);
  }

  void RethrowFailure() const {
    if (failure_)
      std::rethrow_exception(failure_);
  }

  const Invoke &invoke_;
  const Verify &verify_;
  bool device_dependencies_;
  const std::vector<std::vector<size_t>> &dependencies_;
  std::vector<Node> nodes_;
  std::exception_ptr failure_;
  size_t submitted_ = 0;
  bool dispatching_ = false;
};

OpsetImports ParseOpsetImports(const utils::RepeatedProtoField<OperatorSetIdProto> &imports) {
  OpsetImports versions;
  for (const auto &import : imports) {
    const std::string domain = NormaliseDomain(import.domain());
    // These standard-domain limits mirror the schema versions supported by
    // this build; user-defined domains have no runtime-wide maximum.
    const int64_t maximum = domain == "ai.onnx"      ? 30
                            : domain == "ai.onnx.ml" ? 5
                            : domain == "ai.onnx.training" || domain == "ai.onnx.preview" ||
                                    domain == "ai.onnx.preview.training"
                                ? 1
                                : std::numeric_limits<int64_t>::max();
    EXT_ENFORCE_INVALID(import.version() > 0 && import.version() <= maximum,
                        "RuntimeSession: unsupported opset version ", import.version(),
                        " for domain '", domain, "'.");
    EXT_ENFORCE_INVALID(versions.emplace(domain, import.version()).second,
                        "RuntimeSession: duplicate opset import for domain '", domain, "'.");
  }
  return versions;
}

void VerifyConcreteShape(const std::string &name, const core::symbolic::SymShape &declared,
                         std::span<const int64_t> shape, core::shapes::ShapesContext &bindings) {
  if (declared.FitsConcreteShape(shape.size(), shape.data(), bindings)) {
    return;
  }
  std::string concrete = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i > 0) {
      concrete.push_back(',');
    }
    concrete += std::to_string(shape[i]);
  }
  concrete.push_back(']');
  EXT_ENFORCE_INVALID(false, "RuntimeSession: tensor '", name, "' has concrete shape ", concrete,
                      " which is incompatible with its declared (possibly symbolic) shape ",
                      declared.ToString(), ".");
}

// Limit speculative allocations from untrusted metadata. The generic allocator still sizes
// live tensors from their actual runtime shape.
size_t EstimateRangeBytes(const TypeProto::Tensor &tensor, const DimRanges &ranges,
                          const std::unordered_map<std::string, int64_t> &observed_dims) {
  constexpr int64_t kMaxWarmBytes = 64 * 1024 * 1024;
  if (!tensor.has_elem_type() || tensor.elem_type() == TensorProto::STRING ||
      tensor.elem_type() == TensorProto::UNDEFINED ||
      !TensorProto::DataType_IsValid(tensor.elem_type()))
    return 0;
  int64_t count = 1;
  bool bounded = false;
  for (const auto &dim : tensor.shape().dim()) {
    int64_t extent = dim.has_dim_value() ? dim.dim_value() : -1;
    if (dim.has_dim_param()) {
      const auto &symbol = dim.dim_param().value();
      const auto observed = observed_dims.find(symbol);
      if (observed != observed_dims.end())
        extent = observed->second;
      const auto range = ranges.find(symbol);
      if (range != ranges.end()) {
        const auto &estimate = range->second.hint_max ? range->second.hint_max : range->second.max;
        if (estimate) {
          if (extent > *estimate)
            return 0;
          extent = *estimate;
          bounded = true;
        }
      }
    }
    if (extent <= 0 || count > kMaxWarmBytes / extent)
      return 0;
    count *= extent;
  }
  const size_t bytes = bounded ? PackedByteSize(tensor.elem_type(), count) : 0;
  return bytes <= kMaxWarmBytes ? bytes : 0;
}

} // namespace

RuntimeSession::~RuntimeSession() = default;

RuntimeSession::PreparedModel
RuntimeSession::PrepareModel(const ModelProto &model, const std::optional<std::string> &rewriting,
                             const builder::ModelOptimizationOptions *optimize,
                             const SchemaLookup &schema_lookup) {
  PreparedModel result;
  result.rewriting_names.reserve(model.rewritings().size());
  for (const auto &entry : model.rewritings())
    result.rewriting_names.push_back(entry.first);
  if (rewriting)
    result.model = std::make_unique<ModelProto>(
        builder::ApplyNamedModelRewriting(model, *rewriting, schema_lookup));
  if (optimize)
    result.model = std::make_unique<ModelProto>(
        builder::OptimizeModel(result.model ? *result.model : model, *optimize, schema_lookup));
  return result;
}

RuntimeSession::RuntimeSession(const ModelProto &model, int verbose)
    : RuntimeSession(model, RuntimeSessionOptions{
                                .parameters = RuntimeParameters(),
                                .verbose = verbose,
                                .check_shapes = false,
                            }) {}

RuntimeSession::RuntimeSession(const ModelProto &model, RuntimeSessionOptions options)
    : RuntimeSession(model, std::move(options), nullptr) {}

RuntimeSession::RuntimeSession(ModelProto &model, RuntimeSessionOptions options)
    : RuntimeSession(model, std::move(options),
                     model.has_graph() ? model.mutable_graph() : nullptr) {}

RuntimeSession::RuntimeSession(const ModelProto &model, const std::string &rewriting,
                               RuntimeSessionOptions options, const SchemaLookup &schema_lookup)
    : RuntimeSession(std::make_unique<ModelProto>(
                         builder::ApplyNamedModelRewriting(model, rewriting, schema_lookup)),
                     std::move(options)) {}

RuntimeSession::RuntimeSession(std::unique_ptr<ModelProto> model, RuntimeSessionOptions options)
    : RuntimeSession(*model, std::move(options)) {
  owned_model_ = std::move(model);
}

RuntimeSession::RuntimeSession(const ModelProto &model, RuntimeSessionOptions options,
                               GraphProto *consumable)
    : default_plan_(model, options.execution_planner), plan_(default_plan_),
      execution_executor_(std::move(options.execution_executor)),
      value_store_(SessionValueStore(std::move(options.value_store))),
      check_shapes_(options.check_shapes),
      allow_external_output_allocators_(options.allow_external_output_allocators),
      parameters_(std::move(options.parameters)),
      cpu_execution_(options.cpu_execution.has_value() ? *options.cpu_execution
                                                       : DefaultCpuExecutionPolicy(parameters_)),
      cpu_execution_explicit_(options.cpu_execution.has_value()),
      cpu_execution_counters_(options.cpu_execution_counters),
      parallel_region_collector_(std::move(options.parallel_region_collector)),
      verbose_(options.verbose) {
  owned_opset_imports_ = ParseOpsetImports(model.opset_import());
  model_functions_ = detail::ModelFunctions(model);
  SetDeclaredShapes(model.graph());
  SetInitializers(model.graph());
  if (options.consume_initializers) {
    EXT_ENFORCE_INVALID(
        consumable != nullptr,
        "RuntimeSession: initializer consumption requires an exclusive mutable model.");
    SetConsumableInitializers(*consumable);
  }
  struct_type_catalogue_.emplace();
  struct_type_catalogue_->Build(model);
  quantization_parameters_ = QuantizationParameterCatalogue::Build(model);
}

RuntimeSession::RuntimeSession(const GraphProto &graph, const OpsetImports *inherited_opset_imports,
                               int verbose, std::shared_ptr<ValueStore> value_store,
                               std::unordered_set<std::string> immutable_inputs,
                               const FunctionMap *model_functions, const DimRanges &outer_ranges)
    : RuntimeSession(graph,
                     RuntimeSessionOptions{.verbose = verbose,
                                           .value_store = std::move(value_store),
                                           .immutable_inputs = std::move(immutable_inputs)},
                     inherited_opset_imports, model_functions, outer_ranges) {}

RuntimeSession::RuntimeSession(const GraphProto &graph, RuntimeSessionOptions options)
    : RuntimeSession(graph, std::move(options), nullptr, nullptr) {}

RuntimeSession::RuntimeSession(const GraphProto &graph, RuntimeSessionOptions options,
                               const OpsetImports *inherited_opset_imports,
                               const FunctionMap *model_functions, const DimRanges &outer_ranges)
    : default_plan_(graph, options.execution_planner, outer_ranges), plan_(default_plan_),
      execution_executor_(std::move(options.execution_executor)),
      inherited_opset_imports_(inherited_opset_imports),
      inherited_model_functions_(model_functions),
      value_store_(SessionValueStore(std::move(options.value_store))),
      inherited_immutable_inputs_(std::move(options.immutable_inputs)),
      check_shapes_(options.check_shapes),
      allow_external_output_allocators_(options.allow_external_output_allocators),
      parameters_(std::move(options.parameters)),
      cpu_execution_(options.cpu_execution.has_value() ? *options.cpu_execution
                                                       : DefaultCpuExecutionPolicy(parameters_)),
      cpu_execution_explicit_(options.cpu_execution.has_value()),
      cpu_execution_counters_(options.cpu_execution_counters),
      parallel_region_collector_(std::move(options.parallel_region_collector)),
      verbose_(options.verbose) {
  EXT_ENFORCE_INVALID(
      !options.consume_initializers,
      "RuntimeSession: initializer consumption requires an exclusive mutable model.");
  SetDeclaredShapes(graph);
  SetInitializers(graph);
}

RuntimeSession::RuntimeSession(const ExecutionPlan &plan, int verbose)
    : RuntimeSession(plan, RuntimeSessionOptions{
                               .parameters = RuntimeParameters(),
                               .verbose = verbose,
                               .check_shapes = false,
                           }) {}

RuntimeSession::RuntimeSession(const ExecutionPlan &plan, RuntimeSessionOptions options)
    : plan_(plan), execution_executor_(std::move(options.execution_executor)),
      value_store_(SessionValueStore(std::move(options.value_store))),
      check_shapes_(options.check_shapes),
      allow_external_output_allocators_(options.allow_external_output_allocators),
      parameters_(std::move(options.parameters)),
      cpu_execution_(options.cpu_execution.has_value() ? *options.cpu_execution
                                                       : DefaultCpuExecutionPolicy(parameters_)),
      cpu_execution_explicit_(options.cpu_execution.has_value()),
      cpu_execution_counters_(options.cpu_execution_counters),
      parallel_region_collector_(std::move(options.parallel_region_collector)),
      verbose_(options.verbose) {
  EXT_ENFORCE_INVALID(!options.execution_planner,
                      "RuntimeSession: cannot select a planner for an existing execution plan.");
}

RuntimeSession::RuntimeSession(const FunctionProto &function, RuntimeSessionOptions options)
    : RuntimeSession(function, nullptr, std::move(options)) {}

RuntimeSession::RuntimeSession(const FunctionProto &function,
                               const OpsetImports *inherited_opset_imports,
                               RuntimeSessionOptions options, const FunctionMap *model_functions)
    : default_plan_(function, options.execution_planner), plan_(default_plan_),
      execution_executor_(std::move(options.execution_executor)),
      inherited_opset_imports_(inherited_opset_imports),
      inherited_model_functions_(model_functions),
      value_store_(SessionValueStore(std::move(options.value_store))),
      inherited_immutable_inputs_(std::move(options.immutable_inputs)),
      check_shapes_(options.check_shapes),
      allow_external_output_allocators_(options.allow_external_output_allocators),
      parameters_(std::move(options.parameters)),
      cpu_execution_(options.cpu_execution.has_value() ? *options.cpu_execution
                                                       : DefaultCpuExecutionPolicy(parameters_)),
      cpu_execution_explicit_(options.cpu_execution.has_value()),
      cpu_execution_counters_(options.cpu_execution_counters),
      parallel_region_collector_(std::move(options.parallel_region_collector)),
      verbose_(options.verbose) {
  SetNestedExecution();
  for (const std::string &name : function.output())
    output_names_.push_back(name);
  if (!function.opset_import().empty())
    owned_opset_imports_ = ParseOpsetImports(function.opset_import());
}

const OpsetImports *RuntimeSession::EffectiveOpsetImports() const noexcept {
  return owned_opset_imports_ ? &*owned_opset_imports_ : inherited_opset_imports_;
}

const FunctionMap *RuntimeSession::EffectiveModelFunctions() const noexcept {
  return inherited_model_functions_ ? inherited_model_functions_
                                    : (model_functions_.empty() ? nullptr : &model_functions_);
}

const std::shared_ptr<CpuExecutor> &RuntimeSession::cpu_executor() {
  if (!cpu_executor_) {
    cpu_executor_ = GlobalCpuExecutorRegistry().Acquire(cpu_execution_);
    if (cpu_execution_counters_) {
      cpu_executor_->EnableCounters();
    }
  }
  return cpu_executor_;
}

void RuntimeSession::SetDeclaredShapes(const GraphProto &graph) {
  value_directory_identity_ = 0;
  // Records the declared shape of every tensor-typed value the graph exposes
  // (inputs, outputs and value_info). A value contributes an entry only when
  // its type carries a shape; a missing shape means the rank is unknown and
  // nothing can be validated for it.
  auto record = [this](const ValueInfoProto &vi) {
    if (vi.name().empty() || !vi.has_type() || !vi.type().has_tensor_type()) {
      return;
    }
    const TypeProto::Tensor &tt = vi.type().tensor_type();
    if (tt.has_elem_type() && tt.elem_type() != TensorProto::UNDEFINED) {
      declared_tensor_types_[vi.name().value()] = static_cast<int32_t>(tt.elem_type());
    }
    if (!tt.has_shape()) {
      return;
    }
    const TensorShapeProto &shape = tt.shape();
    core::symbolic::SymShape dims;
    for (std::size_t i = 0; i < shape.dim().size(); ++i) {
      const TensorShapeProto::Dimension &d = shape.dim()[i];
      if (d.has_dim_value()) {
        dims.PushBack(core::symbolic::SymDim(static_cast<int64_t>(d.dim_value())));
      } else if (d.has_dim_param()) {
        dims.PushBack(core::symbolic::SymDim(d.dim_param().value()));
      } else {
        dims.PushBack(core::symbolic::SymDim(""));
      }
    }
    declared_shapes_[vi.name().value()] = std::move(dims);
  };
  for (std::size_t i = 0; i < graph.input().size(); ++i) {
    record(graph.input()[i]);
  }
  for (std::size_t i = 0; i < graph.output().size(); ++i) {
    record(graph.output()[i]);
  }
  // Record the graph's declared output names so Run() can detach any borrowed
  // output from the model before returning (see MaterializeBorrowedOutputs).
  output_names_.clear();
  output_names_set_.clear();
  for (std::size_t i = 0; i < graph.output().size(); ++i) {
    const std::string &name = graph.output()[i].name();
    if (!name.empty()) {
      output_names_.push_back(name);
      output_names_set_.insert(name);
    }
  }
  for (std::size_t i = 0; i < graph.value_info().size(); ++i) {
    record(graph.value_info()[i]);
  }
}

void RuntimeSession::SetInitializers(const GraphProto &graph) {
  value_directory_identity_ = 0;
  initializer_graph_ = &graph;
  immutable_initializer_names_.clear();
  std::unordered_set<std::string> overridable;
  overridable.reserve(graph.input().size());
  for (const ValueInfoProto &input : graph.input()) {
    overridable.insert(input.name());
  }
  for (const TensorProto &initializer : graph.initializer()) {
    declared_tensor_types_.try_emplace(initializer.name(), initializer.data_type());
    if (overridable.find(initializer.name()) == overridable.end()) {
      immutable_initializer_names_.insert(initializer.name());
    }
  }
}

void RuntimeSession::SetConsumableInitializers(GraphProto &graph) {
  EXT_ENFORCE_INVALID(!kernels_initialized_ && initializer_graph_ == &graph,
                      "RuntimeSession: initializer ownership must be granted before declaration.");
  consumable_initializers_.clear();
  consumable_initializer_names_.clear();
  std::unordered_map<std::string, size_t> readers;
  for (const auto &node : graph.node())
    for (const auto &name : CollectNodeInputs(node))
      ++readers[name];
  std::unordered_set<std::string> preserved;
  for (const auto &output : graph.output())
    preserved.insert(output.name());
  for (const auto &annotation : graph.quantization_annotation())
    for (const auto &mapping : annotation.quant_parameter_tensor_names())
      preserved.insert(mapping.value());
  // Views are rebuilt from their initializers whenever the session binds another context.
  for (const auto &value : graph.extended_initializer())
    if (value.has_view())
      for (const ViewProto *view = &value.view(); view != nullptr;
           view = view->has_column_index() ? &view->column_index() : nullptr)
        for (const auto &block : view->blocks())
          if (block.has_initializer())
            preserved.insert(std::string(block.initializer()));
  for (auto &tensor : graph.ref_initializer())
    if (immutable_initializer_names_.contains(tensor.name()) && readers[tensor.name()] == 1 &&
        !preserved.contains(tensor.name()) &&
        (tensor.is_raw_data() || tensor.data_location() == TensorProto::EXTERNAL)) {
      consumable_initializer_names_.insert(tensor.name());
      consumable_initializers_.emplace(tensor.name(), ConsumableInitializer{&tensor});
    }
}

void RuntimeSession::ConsumePreparationSources(size_t index, RuntimeContext &rt) {
  for (const auto &name : preparations_[index].info.source_inputs) {
    if (!consumable_initializer_names_.contains(name) || consumed_initializer_names_.contains(name))
      continue;
    bool claimed = false;
    bool ready = true;
    for (size_t consumer : preparation_source_consumers_.at(name)) {
      const auto &preparation = preparations_[consumer];
      ready = ready && preparation_complete_[consumer];
      if (std::find(preparation.info.consumed_inputs.begin(),
                    preparation.info.consumed_inputs.end(),
                    name) != preparation.info.consumed_inputs.end()) {
        claimed = true;
        ready = ready && preparation_complete_[consumer] && preparation.sources_consumed();
      }
    }
    if (!claimed || !ready)
      continue;
    auto &source = consumable_initializers_.at(name);
    auto &tensor = *source.tensor;
    const size_t required_index = source.required_input_index;
    EXT_ENFORCE_INVALID(required_index < required_inputs_.size() &&
                            required_inputs_[required_index] == name,
                        "RuntimeSession: consumed source is not a required input: ", name);
    const size_t bytes = rt.Get(name).size_bytes();
    EXT_ENFORCE_INVALID(bytes == tensor.raw_data().size() &&
                            rt.Get(name).bytes() == tensor.raw_data().data(),
                        "RuntimeSession: consumed source is not the owned initializer: ", name);
    EXT_ENFORCE_INVALID(bytes <= std::numeric_limits<size_t>::max() - consumed_initializer_bytes_,
                        "RuntimeSession: consumed initializer byte count overflows.");
    consumed_initializer_bytes_ += bytes;
    rt.Remove(name);
    tensor.ref_raw_data().clear();
    consumed_initializer_names_.insert(name);
    if (required_index != required_inputs_.size() - 1) {
      required_inputs_[required_index] = std::move(required_inputs_.back());
      if (kernel_slots_bound_)
        required_input_slots_[required_index] = required_input_slots_.back();
      const auto moved = consumable_initializers_.find(required_inputs_[required_index]);
      if (moved != consumable_initializers_.end())
        moved->second.required_input_index = required_index;
    }
    required_inputs_.pop_back();
    if (kernel_slots_bound_)
      required_input_slots_.pop_back();
  }
}

uint64_t RuntimeSession::NextSeedOwnerId() noexcept {
  static std::atomic<uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

namespace {

void ResolveViewBlocks(const GraphProto &graph, const std::string &view_name, ViewProto &view) {
  for (auto &block : *view.mutable_blocks()) {
    if (!block.has_initializer())
      continue;
    const std::string name = block.initializer();
    bool found = false;
    for (const auto &tensor : graph.initializer()) {
      if (tensor.name() != name)
        continue;
      EXT_ENFORCE_INVALID(tensor.data_location() != TensorProto::EXTERNAL || tensor.is_raw_data(),
                          "RuntimeSession: view '", view_name, "' references initializer '", name,
                          "' whose external data is not loaded.");
      block.mutable_tensor()->CopyFrom(tensor);
      found = true;
      break;
    }
    for (const auto &extended : graph.extended_initializer()) {
      if (found)
        break;
      if (extended.name() != name || !extended.has_encoded_value())
        continue;
      block.mutable_encoded_value()->CopyFrom(extended.encoded_value());
      found = true;
    }
    EXT_ENFORCE_INVALID(found, "RuntimeSession: view '", view_name,
                        "' references unknown initializer '", name, "'.");
  }
  // The verifier allows one level of column index, which has no column index itself.
  if (view.has_column_index())
    ResolveViewBlocks(graph, view_name, *view.mutable_column_index());
}

} // namespace

std::shared_ptr<const ViewProto> RuntimeSession::ResolveViewInitializer(const GraphProto &graph,
                                                                        const ViewProto &view) {
  auto resolved = std::make_shared<ViewProto>();
  resolved->CopyFrom(view);
  ResolveViewBlocks(graph, std::string(view.name()), *resolved);
  return resolved;
}

std::unordered_set<std::string> RuntimeSession::SeedInitializers(RuntimeContext &rt) const {
  std::unordered_set<std::string> seeded;
  if (struct_type_catalogue_)
    rt.set_struct_type_catalogue(*struct_type_catalogue_);
  if (quantization_parameters_)
    rt.set_quantization_parameters(quantization_parameters_);
  if (initializer_graph_ == nullptr)
    return seeded;
  // Initializer views are kept across invocations (ResetInvocation leaves them in
  // place), so a repeated run skips them. Views seeded by another session sharing
  // the slot directory are replaced. Graph outputs are excluded because callers
  // may move them out, and event logging keeps one kInitializer event per run.
  const bool keep = kernels_initialized_ && !rt.events_enabled();
  const auto may_seed = [&](uint32_t slot) {
    const uint64_t owner = rt.SeedOwner(slot);
    if (owner == seed_owner_id_)
      return false;
    if (owner != 0)
      rt.Remove(slot);
    return !rt.HasValue(slot);
  };
  const auto mark = [&](uint32_t slot) {
    if (keep && std::find(output_slots_.begin(), output_slots_.end(), slot) == output_slots_.end())
      rt.MarkSeeded(slot, seed_owner_id_);
  };
  for (size_t i = 0; i < initializer_slots_.size(); ++i) {
    const auto slot = initializer_slots_[i];
    if (!may_seed(slot))
      continue;
    const auto &initializer = initializer_graph_->initializer(i);
    if (!consumed_initializer_names_.contains(initializer.name()) &&
        (initializer.HasDeferredWeight() || initializer.data_location() != TensorProto::EXTERNAL ||
         initializer.is_raw_data())) {
      rt.Set(slot, Tensor::BorrowInitializer(initializer), RuntimeEventKind::kInitializer);
      if (!initializer.HasDeferredWeight())
        mark(slot);
      if (!kernels_initialized_)
        seeded.insert(initializer.name());
    }
  }
  for (size_t i = 0; i < extended_initializer_slots_.size(); ++i) {
    const auto &extended = initializer_graph_->extended_initializer(i);
    const auto slot = extended_initializer_slots_[i];
    EXT_ENFORCE_INVALID(extended.has_value(), "Extended initializer has no payload.");
    if (!extended.has_encoded_value())
      continue;
    const auto &initializer = extended.encoded_value();
    if (may_seed(slot)) {
      rt.struct_type_catalogue().ValidateEncodedValue(initializer);
      RuntimeValue value;
      if (initializer.has_parameter_ref()) {
        EXT_ENFORCE_INVALID(rt.quantization_parameters() != nullptr,
                            "Missing shared quantization parameter catalogue.");
        const auto &entry =
            rt.quantization_parameters()->Validate(initializer, rt.struct_type_catalogue());
        EncodedValueProto owned;
        owned.ParseFromString(initializer.SerializeAsString());
        *owned.mutable_struct_type() = entry.local_type;
        value = RuntimeValue(std::move(owned));
        value.quantization_parameters = rt.quantization_parameters();
      } else {
        value = RuntimeValue::FromEncodedView(initializer);
      }
      rt.PutValue(slot, std::move(value), RuntimeEventKind::kInitializer);
      mark(slot);
      if (!kernels_initialized_)
        seeded.insert(initializer.name());
    }
  }
  for (size_t i = 0; i < extended_initializer_slots_.size() && i < resolved_views_.size(); ++i) {
    if (!resolved_views_[i])
      continue;
    const auto slot = extended_initializer_slots_[i];
    if (may_seed(slot)) {
      RuntimeValue value;
      value.kind = RuntimeValue::Kind::kView;
      value.view = resolved_views_[i];
      rt.PutValue(slot, std::move(value), RuntimeEventKind::kInitializer);
      mark(slot);
      if (!kernels_initialized_)
        seeded.insert(resolved_views_[i]->name());
    }
  }
  for (size_t i = 0; i < extended_initializer_slots_.size(); ++i) {
    const auto &extended = initializer_graph_->extended_initializer(i);
    if (!extended.has_paged_cache())
      continue;
    const auto &initializer = extended.paged_cache();
    const auto slot = extended_initializer_slots_[i];
    if (may_seed(slot)) {
      rt.PutValue(slot,
                  RuntimeValue::FromPagedCache(initializer, rt.struct_type_catalogue(),
                                               rt.quantization_parameters()),
                  RuntimeEventKind::kInitializer);
      if (!kernels_initialized_)
        seeded.insert(initializer.name());
    }
  }
  return seeded;
}

std::vector<std::string>
RuntimeSession::CollectExternalInputs(const utils::RepeatedProtoField<NodeProto> &nodes) {
  return ::ONNX_LIGHT_NAMESPACE::core::graph::CollectExternalInputs(nodes);
}

std::vector<std::string> RuntimeSession::CollectNodeInputs(const NodeProto &node) {
  return ::ONNX_LIGHT_NAMESPACE::core::graph::CollectNodeInputs(node);
}

std::unique_ptr<KernelBase>
RuntimeSession::ResolveNodeKernel(const NodeProto &node, RuntimeContext &rt,
                                  const std::string &domain, const std::string &op_type,
                                  const KernelContext &kernel_context,
                                  const std::unordered_set<std::string> &preparable_inputs) const {
  return detail::ResolveNodeKernelDefault(
      node, rt, domain, op_type, kernel_context, EffectiveOpsetImports(), value_store_,
      preparable_inputs, EffectiveModelFunctions(), !execution_executor_, plan_.dim_ranges());
}

int32_t
RuntimeSession::TuningElementType(const NodeProto &node, const KernelBase &kernel,
                                  const RuntimeContext &rt,
                                  const std::unordered_set<std::string> *available_outputs) const {
  const int32_t selected = kernel.TuningInputIndex();
  for (int input_index = 0; input_index < node.input_size(); ++input_index) {
    if (selected >= 0 && selected != input_index)
      continue;
    const std::string &input = node.input(input_index);
    if (!input.empty() && rt.Has(input) &&
        (!node_output_names_.contains(input) ||
         (available_outputs != nullptr && available_outputs->contains(input))))
      return rt.Get(input).data_type;
  }
  for (int input_index = 0; input_index < node.input_size(); ++input_index) {
    if (selected >= 0 && selected != input_index)
      continue;
    const auto declared = declared_tensor_types_.find(node.input(input_index));
    if (declared != declared_tensor_types_.end())
      return declared->second;
  }
  return static_cast<int32_t>(DataType::UNDEFINED);
}

void RuntimeSession::ResolveDeferredTuning(size_t node_index, RuntimeContext &rt,
                                           const std::unordered_set<std::string> &available_outputs,
                                           bool at_consumer) {
  PreparedKernel &prepared = kernels_[node_index];
  if (!prepared.tuning_deferred)
    return;
  const int32_t element_type =
      TuningElementType(*plan_.nodes()[node_index], *prepared.instance, rt, &available_outputs);
  if (element_type == static_cast<int32_t>(DataType::UNDEFINED) && !at_consumer)
    return;
  const KernelTuningKey key = prepared.instance->TuningKey(element_type);
  if (key.device != Device::kUndefined) {
    try {
      const auto start = std::chrono::steady_clock::now();
      const CpuExecutionDescriptor execution{platform::GetCpuDescriptor(),
                                             rt.cpu_executor()->effective_threads()};
      const auto *parameters = tuning_snapshot_->Resolve(key, execution);
      tuning_resolution_statistics_.resolution_duration_ns +=
          static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                    std::chrono::steady_clock::now() - start)
                                    .count());
      ++tuning_resolution_statistics_.tunable_kernels;
      if (parameters != nullptr) {
        prepared.instance->Configure(*parameters);
        ++tuning_resolution_statistics_.resolved_profiles;
      }
    } catch (...) {
      preparation_failure_ = std::current_exception();
      throw;
    }
  }
  prepared.tuning_deferred = false;
  --pending_tuning_count_;
}

shapes::PeakMemoryEstimate
RuntimeSession::ComputePeakMemory(size_t node_index,
                                  const std::vector<symbolic::SymShape> &input_shapes) const {
  EXT_ENFORCE_INVALID(kernels_initialized_, "Peak-memory accounting requires resolved kernels.");
  if (node_index < kernels_.size() && kernels_[node_index].constant_initializer)
    return shapes::PeakMemoryEstimate::Exact(symbolic::SymDim(int64_t{0}));
  EXT_ENFORCE_INVALID(node_index < kernels_.size() && kernels_[node_index].instance != nullptr,
                      "Peak-memory accounting requires a resolved node index: ", node_index);
  return kernels_[node_index].instance->ComputePeakMemory(kernel_device_, input_shapes);
}

void RuntimeSession::InitializeKernels(RuntimeContext &rt,
                                       std::unordered_set<std::string> preparable_inputs) {
  kernel_device_ = rt.device();
  // Resolve and build the kernel instance for every node the plan will
  // execute, once and up front. Node indices come from the plan's
  // kExecuteNode actions so nodes the plan never runs (if any) are not
  // resolved. Each entry caches the normalised (domain, op_type) fused into
  // a single key alongside the resolved instance so :cpp:func:`Run` never
  // has to redo the dispatch lookup or reconstruct the concrete kernel.
  const std::vector<const NodeProto *> &nodes = plan_.nodes();
  for (const NodeProto *node : nodes)
    for (const auto &output : node->output())
      node_output_names_.insert(output);
  kernels_.clear();
  kernels_.resize(nodes.size());
  const auto *imports = EffectiveOpsetImports();
  const std::string constant_key = kDefaultOnnxDomain + ":Constant";
  const auto *constant_factory = FindKernelFn(constant_key, kernel_device_);
  // An explicit executor owns submission of every node in the original plan.
  if (!execution_executor_ &&
      (kernel_device_ == Device::kCPU || kernel_device_ == Device::kUndefined) &&
      (imports == nullptr || imports->contains(kDefaultOnnxDomain)) &&
      !rt.custom_kernels().contains(constant_key + symbolic::DeviceKeySuffix(kernel_device_)) &&
      !GlobalCustomKernels().contains(constant_key) &&
      (constant_factory == nullptr || SupportsLiteralConstant(*constant_factory))) {
    for (const ExecuteAction &action : plan_.actions()) {
      if (action.kind() != ExecuteActionKind::kExecuteNode || action.node_index() >= nodes.size())
        continue;
      const NodeProto &node = *nodes[action.node_index()];
      const AttributeProto *value = compute::ConstantValueAttribute(node);
      if (value == nullptr || !node.device_configurations().empty() || !node.overload().empty())
        continue;
      if (constant_factory == nullptr &&
          detail::FindModelLocalFunction(node, kDefaultOnnxDomain, node.op_type(),
                                         EffectiveModelFunctions(), rt.functions()) != nullptr)
        continue;
      if (value->has_t() &&
          (value->t().HasDeferredWeight() ||
           (value->t().data_location() == TensorProto::EXTERNAL && !value->t().is_raw_data())))
        continue;
      kernels_[action.node_index()].constant_initializer = true;
      constant_initializer_indices_.emplace(node.output(0), constant_initializers_.size());
      constant_initializers_.push_back({&node, value, std::nullopt});
      preparable_inputs.insert(node.output(0));
    }
  }
  // In-place reuse actions precede the execution of the node they belong to.
  // A reuse is kept only when the plan also releases the donor right after that
  // node, so graph inputs, initializers, outputs and longer-lived intermediates
  // keep their buffers even if the reuse metadata is stale.
  std::vector<compute::InPlaceReuse> pending_inplace;
  std::vector<std::string> pending_inplace_targets;
  std::set<std::pair<size_t, std::string>> released_after_node;
  for (const ExecuteAction &action : plan_.actions()) {
    if (action.kind() == ExecuteActionKind::kRemoveBuffer)
      released_after_node.emplace(action.node_index(), action.name());
  }
  for (const ExecuteAction &action : plan_.actions()) {
    if (action.kind() == ExecuteActionKind::kAllocateBuffer && action.is_inplace()) {
      pending_inplace.push_back(action.inplace());
      pending_inplace_targets.push_back(action.target());
    }
    if (action.kind() != ExecuteActionKind::kExecuteNode) {
      continue;
    }
    const std::vector<compute::InPlaceReuse> node_inplace = std::move(pending_inplace);
    const std::vector<std::string> node_inplace_targets = std::move(pending_inplace_targets);
    pending_inplace.clear();
    pending_inplace_targets.clear();
    const size_t index = action.node_index();
    EXT_ENFORCE_INVALID(index < nodes.size(), "RuntimeSession: plan references node index ", index,
                        " but only ", nodes.size(), " node(s) are available.");
    const NodeProto &node = *nodes[index];
    const std::string &domain = ONNX_LIGHT_NAMESPACE::NormaliseDispatchDomain(node);
    const std::string op_type = node.op_type().value();
    PreparedKernel &prepared = kernels_[index];
    if (prepared.constant_initializer)
      continue;
    prepared.key = domain + ":" + op_type;
    if (imports != nullptr) {
      const auto found = imports->find(domain);
      EXT_ENFORCE_INVALID(found != imports->end(),
                          "RuntimeSession: missing opset import for domain '", domain, "'.");
      KernelContext kernel_context(OpsetId(domain, found->second), rt.kernel_ctx().allocator,
                                   imports, EffectiveModelFunctions());
      kernel_context.consumable_inputs = &consumable_initializer_names_;
      prepared.instance =
          ResolveNodeKernel(node, rt, domain, op_type, kernel_context, preparable_inputs);
    } else {
      KernelContext kernel_context = rt.kernel_ctx();
      kernel_context.consumable_inputs = &consumable_initializer_names_;
      kernel_context.model_functions = EffectiveModelFunctions();
      prepared.instance =
          ResolveNodeKernel(node, rt, domain, op_type, kernel_context, preparable_inputs);
    }
    prepared.inplace_inputs.clear();
    for (size_t r = 0; r < node_inplace.size(); ++r) {
      const compute::InPlaceReuse &reuse = node_inplace[r];
      if (reuse.kind != compute::InPlaceReuseKind::kEqual || reuse.output_index < 0 ||
          reuse.output_index >= node.output_size() || reuse.input_index < 0 ||
          reuse.input_index >= node.input_size() || node_inplace_targets[r].empty() ||
          node.input(static_cast<int>(reuse.input_index)) != node_inplace_targets[r] ||
          released_after_node.count({index, node_inplace_targets[r]}) == 0 ||
          !prepared.instance->MayRunInPlace(static_cast<int>(reuse.input_index),
                                            static_cast<int>(reuse.output_index)))
        continue;
      if (prepared.inplace_inputs.empty())
        prepared.inplace_inputs.assign(static_cast<size_t>(node.output_size()), -1);
      prepared.inplace_inputs[static_cast<size_t>(reuse.output_index)] =
          static_cast<int32_t>(reuse.input_index);
    }
  }

  // Capture exactly one immutable registry generation after all factories have
  // run, then configure every tunable kernel from that generation.
  tuning_resolution_statistics_ = {};
  const auto snapshot_start = std::chrono::steady_clock::now();
  tuning_snapshot_ = GetKernelTuningRegistry().Snapshot();
  tuning_resolution_statistics_.snapshot_duration_ns =
      static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now() - snapshot_start)
                                .count());
  // Tuning describes the participants that actually run the graph, so the
  // descriptor reports the effective threads of the executor installed for
  // this run (the session's lease, or the enclosing session's executor when
  // this session is nested).
  const CpuExecutor *tuning_executor =
      rt.cpu_executor() != nullptr ? rt.cpu_executor() : cpu_executor().get();
  const CpuExecutionDescriptor tuning_execution{platform::GetCpuDescriptor(),
                                                tuning_executor->effective_threads()};
  struct PendingTuning {
    PreparedKernel *kernel;
    KernelTuningKey key;
  };
  std::vector<PendingTuning> pending_tuning;
  pending_tuning.reserve(kernels_.size());
  for (const ExecuteAction &action : plan_.actions()) {
    if (action.kind() != ExecuteActionKind::kExecuteNode) {
      continue;
    }
    const size_t index = action.node_index();
    const NodeProto &node = *nodes[index];
    PreparedKernel &prepared = kernels_[index];
    if (prepared.constant_initializer)
      continue;
    const int32_t element_type = TuningElementType(node, *prepared.instance, rt);
    if (element_type == static_cast<int32_t>(DataType::UNDEFINED) && node.input_size() != 0) {
      prepared.tuning_deferred = true;
      ++pending_tuning_count_;
      continue;
    }
    const KernelTuningKey tuning_key = prepared.instance->TuningKey(element_type);
    if (tuning_key.device == Device::kUndefined) {
      continue;
    }
    pending_tuning.push_back({&prepared, tuning_key});
  }
  tuning_resolution_statistics_.tunable_kernels = pending_tuning.size();
  std::vector<const KernelTuningParameters *> resolved_parameters;
  resolved_parameters.reserve(pending_tuning.size());
  if (!pending_tuning.empty()) {
    const auto resolution_start = std::chrono::steady_clock::now();
    for (const PendingTuning &pending : pending_tuning) {
      resolved_parameters.push_back(tuning_snapshot_->Resolve(pending.key, tuning_execution));
    }
    tuning_resolution_statistics_.resolution_duration_ns =
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - resolution_start)
                                  .count());
  }
  for (size_t i = 0; i < pending_tuning.size(); ++i) {
    const KernelTuningParameters *parameters = resolved_parameters[i];
    if (parameters != nullptr) {
      ++tuning_resolution_statistics_.resolved_profiles;
      pending_tuning[i].kernel->instance->Configure(*parameters);
    }
  }
  for (const ExecuteAction &action : plan_.actions()) {
    if (action.kind() == ExecuteActionKind::kExecuteNode) {
      PreparedKernel &prepared = kernels_[action.node_index()];
      if (prepared.constant_initializer)
        continue;
      KernelBase &kernel = *prepared.instance;
      prepared.preparation_begin = preparations_.size();
      if (kernel.HasPreparations(preparable_inputs)) {
        kernel.DeclarePreparations(preparable_inputs, preparations_);
      }
      prepared.preparation_end = preparations_.size();
      preparation_node_indices_.resize(preparations_.size(), action.node_index());
    }
  }
  preparation_complete_.assign(preparations_.size(), false);
  preparation_queued_.assign(preparations_.size(), false);
  preparation_dependents_.resize(preparations_.size());
  pending_preparation_count_ = preparations_.size();
  for (size_t index = 0; index < preparations_.size(); ++index) {
    const auto &preparation = preparations_[index];
    EXT_ENFORCE_INVALID(preparation.execute && preparation.estimate_memory,
                        "RuntimeSession: preparation requires execution and memory callbacks.");
    for (const auto &name : preparation.info.consumed_inputs) {
      const auto inputs = CollectNodeInputs(*nodes[preparation_node_indices_[index]]);
      EXT_ENFORCE_INVALID(consumable_initializer_names_.contains(name) &&
                              preparation.sources_consumed &&
                              std::find(inputs.begin(), inputs.end(), name) != inputs.end() &&
                              std::find(preparation.info.source_inputs.begin(),
                                        preparation.info.source_inputs.end(),
                                        name) != preparation.info.source_inputs.end(),
                          "RuntimeSession: invalid consumed preparation source: ", name);
    }
    for (size_t dependency : preparation.info.dependencies) {
      EXT_ENFORCE_INVALID(dependency < index,
                          "RuntimeSession: preparation dependency must precede its consumer.");
      preparation_dependents_[dependency].push_back(index);
    }
    for (const auto &source : preparation.info.source_inputs)
      preparation_source_consumers_[source].push_back(index);
    const size_t node_index = preparation_node_indices_[index];
    if (kernels_[node_index].tuning_deferred) {
      const auto &node = *nodes[node_index];
      const int32_t selected = kernels_[node_index].instance->TuningInputIndex();
      for (int input = 0; input < node.input_size(); ++input)
        if ((selected < 0 || selected == input) && !node.input(input).empty())
          preparation_source_consumers_[node.input(input)].push_back(index);
    }
    QueuePreparation(index);
  }

  // Record the external inputs the scheduled nodes read (names not produced by
  // any node in the plan, including values captured by subgraph attributes) so
  // :cpp:func:`Run` can verify the RuntimeContext supplies them before it
  // starts executing kernels.
  required_inputs_ = ::ONNX_LIGHT_NAMESPACE::core::graph::CollectExternalInputs(nodes);
  for (size_t index = 0; index < required_inputs_.size(); ++index) {
    const auto source = consumable_initializers_.find(required_inputs_[index]);
    if (source != consumable_initializers_.end())
      source->second.required_input_index = index;
  }
  kernels_initialized_ = true;
}

void RuntimeSession::BindInvocationSlots(RuntimeContext &rt) {
  if (value_directory_identity_ == rt.value_directory_identity())
    return;
  value_directory_identity_ = 0;
  kernel_slots_bound_ = false;
  ValueSlotResolver resolver(rt, plan_.value_names().size());
  invocation_slots_.clear();
  const auto bind = [&](const std::string &name) {
    const auto slot = resolver.Bind(name);
    if (slot != RuntimeContext::kMissingSlot)
      invocation_slots_.emplace(name, slot);
    return slot;
  };
  for (const auto &name : plan_.value_names())
    bind(name);
  initializer_slots_.clear();
  extended_initializer_slots_.clear();
  resolved_views_.clear();
  if (initializer_graph_) {
    for (const auto &input : initializer_graph_->input())
      bind(input.name());
    for (const auto &tensor : initializer_graph_->initializer())
      initializer_slots_.push_back(bind(tensor.name()));
    for (const auto &value : initializer_graph_->extended_initializer()) {
      extended_initializer_slots_.push_back(bind(value.name()));
      resolved_views_.push_back(
          value.has_view() ? ResolveViewInitializer(*initializer_graph_, value.view()) : nullptr);
    }
  }
  action_value_slots_.clear();
  for (const auto &action : plan_.actions())
    action_value_slots_.push_back(bind(action.name()));
  keep_slots_.clear();
  for (const auto &name : plan_.keep())
    keep_slots_.push_back(bind(name));
  output_slots_.clear();
  for (const auto &name : output_names_)
    output_slots_.push_back(bind(name));
  node_output_slots_.clear();
  for (const auto *node : plan_.nodes())
    for (const auto &name : node->output())
      if (!name.empty())
        node_output_slots_.push_back(bind(name));
  ranged_input_slots_.clear();
  for (const auto &name : plan_.ranged_inputs())
    ranged_input_slots_.push_back(bind(name));
  ranged_types_by_slot_.clear();
  ranged_arena_targets_.clear();
  for (const auto &[name, type] : plan_.ranged_values()) {
    const auto slot = bind(name);
    if (slot == RuntimeContext::kMissingSlot)
      continue;
    if (slot >= ranged_types_by_slot_.size())
      ranged_types_by_slot_.resize(static_cast<size_t>(slot) + 1);
    ranged_types_by_slot_[slot].push_back(&type);
    if (type.has_tensor_type() && !plan_.ranged_inputs().contains(name))
      ranged_arena_targets_.emplace_back(&type.tensor_type(), route_declared_outputs_to_io_ &&
                                                                  output_names_set_.contains(name));
  }
  declared_shapes_by_slot_.clear();
  for (const auto &[name, shape] : declared_shapes_) {
    const auto slot = bind(name);
    if (slot == RuntimeContext::kMissingSlot)
      continue;
    if (slot >= declared_shapes_by_slot_.size())
      declared_shapes_by_slot_.resize(static_cast<size_t>(slot) + 1);
    declared_shapes_by_slot_[slot] = &shape;
  }
  value_directory_identity_ = rt.value_directory_identity();
}

uint32_t RuntimeSession::InvocationSlot(std::string_view name) const {
  if (name.empty())
    return RuntimeContext::kMissingSlot;
  const auto found = invocation_slots_.find(name);
  EXT_ENFORCE_INVALID(found != invocation_slots_.end(), "RuntimeSession: unbound value '",
                      std::string(name), "'.");
  return found->second;
}

uint32_t RuntimeSession::FindInvocationSlot(RuntimeContext &rt, std::string_view name) {
  BindInvocationSlots(rt);
  if (const auto found = invocation_slots_.find(name); found != invocation_slots_.end())
    return found->second;
  return FindValueSlot(rt, name);
}

void RuntimeSession::ApplyOutputIORoles(PreparedKernel &prepared, const NodeProto &node,
                                        const std::vector<uint32_t> &nested_io_slots) const {
  prepared.output_io_roles.clear();
  prepared.produces_io_output = false;
  if (route_declared_outputs_to_io_) {
    for (const auto &name : node.output()) {
      const bool to_io = !name.empty() && output_names_set_.contains(name);
      prepared.output_io_roles.push_back(to_io);
      prepared.produces_io_output |= to_io;
    }
    return;
  }
  if (nested_io_slots.empty())
    return;
  for (const auto slot : prepared.output_slots) {
    const bool to_io =
        slot != RuntimeContext::kMissingSlot &&
        std::find(nested_io_slots.begin(), nested_io_slots.end(), slot) != nested_io_slots.end();
    prepared.output_io_roles.push_back(to_io);
    prepared.produces_io_output |= to_io;
  }
}

std::vector<uint32_t> RuntimeSession::NestedIOSlots() const {
  std::vector<uint32_t> slots;
  for (size_t i = 0; i < nested_io_outputs_.size() && i < output_slots_.size(); ++i)
    if (nested_io_outputs_[i] && output_slots_[i] != RuntimeContext::kMissingSlot)
      slots.push_back(output_slots_[i]);
  return slots;
}

void RuntimeSession::RouteNestedOutputsToIO(std::vector<bool> io_outputs) {
  if (route_declared_outputs_to_io_ || io_outputs == nested_io_outputs_)
    return;
  nested_io_outputs_ = std::move(io_outputs);
  if (!kernel_slots_bound_)
    return;
  const std::vector<uint32_t> nested_io_slots = NestedIOSlots();
  const std::vector<const NodeProto *> &nodes = plan_.nodes();
  for (size_t index = 0; index < kernels_.size(); ++index)
    ApplyOutputIORoles(kernels_[index], *nodes[index], nested_io_slots);
}

void RuntimeSession::ResolveKernelValueSlots() {
  const std::vector<const NodeProto *> &nodes = plan_.nodes();
  const std::vector<uint32_t> nested_io_slots = NestedIOSlots();
  required_input_slots_.clear();
  for (const auto &name : required_inputs_)
    required_input_slots_.push_back(InvocationSlot(name));
  for (size_t index = 0; index < kernels_.size(); ++index) {
    PreparedKernel &prepared = kernels_[index];
    const NodeProto &node = *nodes[index];
    prepared.input_slots.clear();
    prepared.input_slots.reserve(node.input_size());
    for (const auto &name : node.input()) {
      prepared.input_slots.push_back(InvocationSlot(name));
    }
    prepared.output_slots.clear();
    prepared.output_slots.reserve(node.output_size());
    for (const auto &name : node.output()) {
      prepared.output_slots.push_back(InvocationSlot(name));
    }
    ApplyOutputIORoles(prepared, node, nested_io_slots);
    const bool view_node = compute::IsInPlaceViewNode(node);
    prepared.aliased_view_output = view_node && plan_.alias_views().count(node.output(0)) != 0;
    prepared.owned_view_output = view_node && !prepared.aliased_view_output;
  }
  constant_initializer_slots_.clear();
  for (const auto &constant : constant_initializers_)
    constant_initializer_slots_.push_back(InvocationSlot(constant.node->output(0)));
  if (execution_executor_) {
    executor_dependencies_.clear();
    executor_dependencies_.resize(kernels_.size());
    std::unordered_map<uint32_t, size_t> producers;
    for (size_t i = 0; i < kernels_.size(); ++i)
      for (size_t j = 0; j < kernels_[i].output_slots.size(); ++j) {
        const auto slot = kernels_[i].output_slots[j];
        EXT_ENFORCE_INVALID(slot == RuntimeContext::kMissingSlot ||
                                producers.emplace(slot, i).second,
                            "RuntimeExecutor: multiple producers for '", nodes[i]->output(j), "'.");
      }
    for (size_t i = 0; i < kernels_.size(); ++i) {
      auto &dependencies = executor_dependencies_[i];
      for (size_t j = 0; j < kernels_[i].input_slots.size(); ++j) {
        const auto producer = producers.find(kernels_[i].input_slots[j]);
        if (producer == producers.end())
          continue;
        EXT_ENFORCE_INVALID(producer->second < i, "RuntimeExecutor: non-topological input '",
                            nodes[i]->input(j), "'.");
        dependencies.push_back(producer->second);
      }
      std::ranges::sort(dependencies);
      dependencies.erase(std::unique(dependencies.begin(), dependencies.end()), dependencies.end());
    }
  }
  kernel_slots_bound_ = true;
}

size_t RuntimeSession::prepared_bytes() const noexcept { return value_store_->prepared_bytes(); }

void RuntimeSession::CheckKernelDevice(symbolic::Device device) const {
  EXT_ENFORCE_INVALID(
      !kernels_initialized_ || kernel_device_ == device ||
          symbolic::DeviceKeySuffix(kernel_device_) == symbolic::DeviceKeySuffix(device),
      "RuntimeSession: kernels were prepared for device '", symbolic::DeviceName(kernel_device_),
      "', not '", symbolic::DeviceName(device), "'.");
}

void RuntimeSession::DeclarePreparations(RuntimeContext &rt) {
  CheckKernelDevice(rt.device());
  if (preparation_failure_)
    std::rethrow_exception(preparation_failure_);
  if (rt.value_store_owner() != value_store_)
    rt.SetValueStore(value_store_);
  if (kernels_initialized_)
    return;
  const bool inherits_executor = !cpu_execution_explicit_ && rt.cpu_executor() != nullptr;
  const SessionExecutorScope executor_scope(rt, inherits_executor ? rt.cpu_executor()
                                                                  : cpu_executor().get());
  std::unordered_set<std::string> immutable = inherited_immutable_inputs_;
  for (const std::string &name : immutable_initializer_names_) {
    if (!rt.HasValue(name) || seeded_initializer_names_.contains(name))
      immutable.insert(name);
  }
  try {
    InitializeKernels(rt, std::move(immutable));
  } catch (...) {
    preparation_failure_ = std::current_exception();
    throw;
  }
}

void RuntimeSession::Prepare(RuntimeContext &rt) {
  if (preparation_failure_)
    std::rethrow_exception(preparation_failure_);
  BindInvocationSlots(rt);
  const auto seeded = SeedInitializers(rt);
  seeded_initializer_names_.insert(seeded.begin(), seeded.end());
  DeclarePreparations(rt);
  if (!kernel_slots_bound_)
    ResolveKernelValueSlots();
  const auto available = SeedConstants(rt);
  for (size_t index = 0; index < preparations_.size(); ++index)
    QueuePreparation(index);
  ExecutePreparationsImpl(rt, std::numeric_limits<size_t>::max(), available);
}

Tensor RuntimeSession::ConstantInitializerView(size_t index) {
  auto &[node, value, tensor] = constant_initializers_[index];
  if (!tensor) {
    const auto attribute_tensor =
        value->type() == AttributeProto::TENSOR ? std::nullopt : compute::ConstantTensor(*node);
    const auto &proto =
        value->type() == AttributeProto::TENSOR ? value->t() : attribute_tensor.value();
    Tensor decoded = TensorFromProto(proto);
    if (decoded.is_borrowed()) {
      auto owner = proto.raw_data().share_storage();
      decoded = owner.use_count() != 0
                    ? Tensor::Borrow(decoded.data_type, decoded.shape, decoded.bytes(),
                                     decoded.size_bytes(), std::move(owner))
                    : decoded.ToOwned();
    }
    tensor = decoded.data_type == DataType::STRING ? std::move(decoded)
                                                   : std::move(decoded).RetainStorage();
  }
  return tensor->data_type == DataType::STRING ? tensor->ToOwned() : tensor->BorrowView();
}

std::unordered_set<std::string> RuntimeSession::SeedConstants(RuntimeContext &rt) {
  std::unordered_set<std::string> available;
  for (size_t index = 0; index < constant_initializers_.size(); ++index) {
    const auto &name = constant_initializers_[index].node->output(0);
    rt.Put(constant_initializer_slots_[index], ConstantInitializerView(index),
           RuntimeEventKind::kInitializer);
    if (pending_preparation_count_ || pending_tuning_count_)
      available.insert(name);
  }
  return available;
}

void RuntimeSession::ExecutePreparations(RuntimeContext &rt, size_t memory_limit) {
  DeclarePreparations(rt);
  for (size_t index = 0; index < preparations_.size(); ++index)
    QueuePreparation(index);
  ExecutePreparationsImpl(rt, memory_limit, {}, true);
}

void RuntimeSession::ExecutePreparations(RuntimeContext &rt, size_t memory_limit,
                                         std::span<const std::string> changed_sources) {
  DeclarePreparations(rt);
  for (const auto &source : changed_sources)
    QueuePreparationsForSource(source);
  ExecutePreparationsImpl(rt, memory_limit, {}, true);
}

void RuntimeSession::QueuePreparation(size_t index) {
  if (!preparation_complete_[index] && !preparation_queued_[index]) {
    preparation_candidates_.push_back(index);
    preparation_queued_[index] = true;
  }
}

void RuntimeSession::QueuePreparationsForSource(const std::string &name) {
  const auto found = preparation_source_consumers_.find(name);
  if (found != preparation_source_consumers_.end())
    for (size_t index : found->second)
      QueuePreparation(index);
}

void RuntimeSession::ExecutePreparationsImpl(
    RuntimeContext &rt, size_t memory_limit,
    const std::unordered_set<std::string> &available_outputs, bool seed_constants) {
  DeclarePreparations(rt);
  if (pending_preparation_count_ == 0)
    return;
  // Loading and incremental preparation borrow the caller's context. Preserve any
  // values that share a name with a folded output without copying their payloads.
  struct ScopedConstants {
    RuntimeContext &rt;
    struct SavedValue {
      uint32_t slot;
      RuntimeContext::SlotValue value;
    };
    std::vector<SavedValue> saved;
    std::unordered_set<std::string> available;

    void Put(const std::string &name, Tensor tensor) {
      const auto slot = BindValueSlot(rt, name);
      auto &entry = saved.emplace_back();
      entry.slot = slot;
      entry.value = rt.TakeSlot(slot);
      rt.Put(slot, std::move(tensor), RuntimeEventKind::kInitializer);
      available.insert(name);
    }

    ~ScopedConstants() {
      for (auto &entry : saved)
        rt.RestoreSlot(entry.slot, std::move(entry.value));
    }
  } constants{rt, {}, {}};
  const auto &available = seed_constants ? constants.available : available_outputs;
  const auto seed = [&](const std::string &name) {
    const auto found = constant_initializer_indices_.find(name);
    if (found != constant_initializer_indices_.end() && !available.contains(name))
      constants.Put(name, ConstantInitializerView(found->second));
  };
  const bool inherits_executor = !cpu_execution_explicit_ && rt.cpu_executor() != nullptr;
  const SessionExecutorScope executor_scope(rt, inherits_executor ? rt.cpu_executor()
                                                                  : cpu_executor().get());
  if (rt.value_store_owner() != value_store_)
    rt.SetValueStore(value_store_);
  if (memory_limit > preparation_memory_limit_ ||
      value_store_->prepared_bytes() < preparation_store_bytes_)
    for (size_t index : preparation_budget_blocked_)
      QueuePreparation(index);
  preparation_memory_limit_ = memory_limit;
  try {
    while (!preparation_candidates_.empty()) {
      const size_t index = preparation_candidates_.front();
      preparation_candidates_.pop_front();
      preparation_queued_[index] = false;
      if (preparation_complete_[index])
        continue;
      ++preparation_readiness_checks_;
      const size_t node_index = preparation_node_indices_[index];
      const KernelPreparation &preparation = preparations_[index];
      if (seed_constants) {
        for (const auto &name : preparation.info.source_inputs)
          seed(name);
        if (kernels_[node_index].tuning_deferred) {
          const auto &node = *plan_.nodes()[node_index];
          const int32_t selected = kernels_[node_index].instance->TuningInputIndex();
          for (int input = 0; input < node.input_size(); ++input)
            if (selected < 0 || selected == input)
              seed(node.input(input));
        }
      }
      ResolveDeferredTuning(node_index, rt, available);
      if (kernels_[node_index].tuning_deferred)
        continue;
      bool ready = true;
      for (const std::string &name : preparation.info.source_inputs)
        ready = ready && rt.HasValue(name) &&
                (!node_output_names_.contains(name) || available.contains(name));
      for (size_t dependency : preparation.info.dependencies)
        ready = ready && preparation_complete_[dependency];
      if (!ready)
        continue;
      const KernelPreparationMemory memory = preparation.estimate_memory(rt);
      size_t remaining = memory_limit;
      for (size_t bytes : {value_store_->prepared_bytes(), memory.source_bytes,
                           memory.temporary_bytes, memory.prepared_bytes}) {
        if (bytes > remaining) {
          ready = false;
          break;
        }
        remaining -= bytes;
      }
      if (!ready) {
        preparation_budget_blocked_.insert(index);
        continue;
      }
      preparation_peak_bytes_ = std::max(preparation_peak_bytes_, memory_limit - remaining);
      preparation.execute(rt);
      preparation_complete_[index] = true;
      ConsumePreparationSources(index, rt);
      preparation_budget_blocked_.erase(index);
      --pending_preparation_count_;
      for (size_t dependent : preparation_dependents_[index])
        QueuePreparation(dependent);
    }
    preparation_store_bytes_ = value_store_->prepared_bytes();
  } catch (...) {
    preparation_failure_ = std::current_exception();
    throw;
  }
}

KernelPreparationMemory RuntimeSession::EstimatePreparationMemory(const RuntimeContext &rt,
                                                                  size_t preparation_index) const {
  if (preparation_failure_)
    std::rethrow_exception(preparation_failure_);
  EXT_ENFORCE_INVALID(preparation_index < preparations_.size(),
                      "RuntimeSession: preparation index is out of bounds.");
  const KernelPreparation &preparation = preparations_[preparation_index];
  for (const std::string &name : preparation.info.source_inputs)
    EXT_ENFORCE_INVALID(rt.HasValue(name),
                        "RuntimeSession: preparation source is unavailable: ", name);
  return preparation.estimate_memory(rt);
}

std::vector<KernelPreparationInfo> RuntimeSession::pending_preparations() const {
  if (preparation_failure_ && preparation_node_indices_.size() < preparations_.size())
    std::rethrow_exception(preparation_failure_);
  std::vector<KernelPreparationInfo> pending;
  pending.reserve(preparations_.size());
  for (size_t index = 0; index < preparations_.size(); ++index) {
    if (index < preparation_complete_.size() && preparation_complete_[index])
      continue;
    pending.push_back(preparations_[index].info);
    pending.back().index = index;
    pending.back().awaits_runtime_tuning =
        kernels_[preparation_node_indices_[index]].tuning_deferred;
  }
  return pending;
}

std::vector<std::string> RuntimeSession::used_kernels() const {
  std::vector<std::string> result;
  if (!kernels_initialized_) {
    return result;
  }
  result.reserve(kernels_.size());
  for (const ExecuteAction &action : plan_.actions()) {
    if (action.kind() == ExecuteActionKind::kExecuteNode &&
        !kernels_[action.node_index()].constant_initializer) {
      result.push_back(kernels_[action.node_index()].key);
    }
  }
  return result;
}

void RuntimeSession::VerifyOutputAllocators(const NodeProto &node, const PreparedKernel &prepared,
                                            RuntimeContext &rt) const {
  if (session_allocator_ == nullptr && session_io_allocator_ == nullptr)
    return;
  for (int i = 0; i < node.output_size(); ++i) {
    const uint32_t slot = prepared.output_slots[i];
    if (slot == RuntimeContext::kMissingSlot) {
      continue;
    }
    // Resolve the allocation role of this individual output slot rather than of
    // the node as a whole. A declared graph output belongs to the I/O arena;
    // every other (intermediate) output belongs to the execution arena. This is
    // output-slot routing: a node that produces both a declared output and an
    // intermediate keeps each value in its own arena instead of sharing the
    // node-scoped allocator. The kernel invocation was routed node-scoped
    // through the I/O allocator when the node produces any declared output, so
    // the declared outputs are already in the I/O arena (no copy); only the
    // intermediates of such a mixed node are migrated back to the execution
    // arena here.
    const bool declared_output = !prepared.output_io_roles.empty() && prepared.output_io_roles[i];
    const bool slot_to_io = session_io_allocator_ != nullptr && declared_output;
    RawBufferAllocator *expected = slot_to_io ? session_io_allocator_ : session_allocator_;
    // A view shares a buffer the plan keeps alive; migrating it would copy it.
    if (i == 0 && prepared.aliased_view_output)
      continue;
    // Fast path: a host tensor already owned by the expected allocator needs no
    // migration and no further check.
    if (const auto *stored = rt.Find<Tensor>(slot);
        stored != nullptr && expected != nullptr && !stored->is_device_resident() &&
        stored->has_allocation() && stored->allocation_owner() == expected) {
      rt.ValidateTensorDevice(*stored);
      continue;
    }
    const bool retained_output = rt.retains_output(slot);
    const auto needs_migration = [&](const Tensor &tensor) {
      return tensor.data_type != DataType::STRING && tensor.size_bytes() != 0 &&
             tensor.borrowed_owner().use_count() == 0 &&
             (!retained_output || rt.OwnsExecutionAllocation(tensor));
    };
    if (auto *value = rt.Find<RuntimeValue>(slot)) {
      const auto migrate = [&](auto &&self, RuntimeValue &item, size_t depth) -> void {
        EXT_ENFORCE_INVALID(depth <= RuntimeValue::kMaxDepth,
                            "RuntimeSession: maximum structured output depth exceeded.");
        if (item.kind == RuntimeValue::Kind::kTensor) {
          Tensor &tensor = item.tensor;
          if (tensor.is_device_resident()) {
            rt.ValidateTensorDevice(tensor);
            return;
          }
          if (expected == nullptr)
            return;
          if ((!tensor.has_allocation() || tensor.allocation_owner() != expected) &&
              needs_migration(tensor)) {
            EXT_ENFORCE_INVALID(tensor.bytes() != nullptr,
                                "RuntimeSession: structured output has a null data pointer.");
            Tensor owned =
                MakeOutputTensor(tensor.data_type, tensor.shape, tensor.size_bytes(), expected);
            std::memcpy(owned.mutable_bytes(), tensor.bytes(), tensor.size_bytes());
            tensor = std::move(owned);
          }
        } else if (item.kind == RuntimeValue::Kind::kStruct) {
          for (auto &[field, child] : item.fields)
            self(self, child, depth + 1);
        } else if (item.kind == RuntimeValue::Kind::kSequence) {
          if (item.elements.retained())
            return;
          item.elements.TransformInPlace(
              [&](RuntimeValue &child) { self(self, child, depth + 1); });
        }
      };
      migrate(migrate, *value, 0);
    }
    const auto *tensor = rt.Find<Tensor>(slot);
    if (!tensor)
      continue;
    const Tensor &output = *tensor;
    rt.ValidateTensorDevice(output);
    if (output.is_device_resident() || expected == nullptr ||
        (output.has_allocation() && output.allocation_owner() == expected)) {
      continue;
    }
    const Tensor *verified_output = &output;
    if (needs_migration(output)) {
      const size_t output_size_bytes = output.size_bytes();
      const uint8_t *output_bytes = output.bytes();
      EXT_ENFORCE_INVALID(output_bytes != nullptr,
                          "RuntimeSession: output has non-zero size with a null data pointer.");
      const int32_t output_data_type = output.data_type;
      const Shape output_shape = output.shape;
      Tensor migrated =
          MakeOutputTensor(output_data_type, output_shape, output_size_bytes, expected);
      std::memcpy(migrated.mutable_bytes(), output_bytes, output_size_bytes);
      const RuntimeEventKind migrated_kind =
          declared_output ? RuntimeEventKind::kOutput : RuntimeEventKind::kIntermediate;
      rt.Put(slot, std::move(migrated), migrated_kind);
      verified_output = &rt.GetTensor(slot);
    }
    if (verified_output->data_type == DataType::STRING || !verified_output->has_allocation() ||
        verified_output->size_bytes() == 0) {
      continue;
    }
    EXT_ENFORCE_INVALID(
        verified_output->allocation_owner() == expected, "RuntimeSession: op '", node.op_type(),
        "' produced output '", rt.ValueName(slot), "' backed by an allocator other than ",
        slot_to_io ? "the session's I/O allocator" : "the session's execution allocator", ".");
  }
}

void RuntimeSession::VerifyDeclaredShape(uint32_t slot, const RuntimeContext &rt,
                                         core::shapes::ShapesContext &bindings) const {
  if (slot >= declared_shapes_by_slot_.size() || !declared_shapes_by_slot_[slot] || !rt.Has(slot)) {
    return;
  }
  VerifyConcreteShape(rt.ValueName(slot), *declared_shapes_by_slot_[slot], rt.GetTensor(slot).shape,
                      bindings);
}

void RuntimeSession::Run(RuntimeContext &rt) {
  CheckKernelDevice(rt.device());
  if (execution_executor_) {
    EXT_ENFORCE_INVALID(rt.persistent_session_ == nullptr,
                        "RuntimeExecutor: persistent append bindings are not supported.");
    for (const NodeProto *node : plan_.nodes()) {
      const auto &domain = NormaliseDispatchDomain(*node);
      const auto &op = node->op_type().value();
      EXT_ENFORCE_INVALID(domain != kDefaultOnnxDomain ||
                              (op != "If" && op != "Loop" && op != "Scan" && op != "SequenceMap"),
                          "RuntimeExecutor: control-flow nodes are not supported.");
      for (const AttributeProto &attribute : node->attribute())
        EXT_ENFORCE_INVALID(!attribute.has_g() && attribute.graphs().empty(),
                            "RuntimeExecutor: graph attributes are not supported.");
    }
    for (const auto &action : plan_.actions())
      EXT_ENFORCE_INVALID(!action.is_inplace(),
                          "RuntimeExecutor: planned in-place reuse is not supported.");
  }
  rt.BindExecutionPlan(plan_, static_cast<bool>(execution_executor_));
  // Binding may create the arenas, so run-based retention policies start here.
  RawBufferAllocator *const execution_allocator = rt.execution_allocator();
  RawBufferAllocator *const io_allocator = rt.io_allocator();
  const ArenaRunScope<RawBufferAllocator> execution_run(execution_allocator);
  const ArenaRunScope<RawBufferAllocator> io_run(io_allocator != execution_allocator ? io_allocator
                                                                                     : nullptr);
  // Submitted workspaces of a custom executor live in their own arena when the
  // execution allocator is caller-supplied.
  RawBufferAllocator *const scheduled_allocator = rt.scheduled_arena();
  const ArenaRunScope<RawBufferAllocator> scheduled_run(
      scheduled_allocator != execution_allocator && scheduled_allocator != io_allocator
          ? scheduled_allocator
          : nullptr);
  const ArenaRunScope<DeviceArena> device_run(rt.device_arena().get());
  BindInvocationSlots(rt);
  if (owned_opset_imports_ && inherited_opset_imports_ == nullptr &&
      rt.kernel_ctx().opset.version != 0) {
    const std::string domain = NormaliseDomain(rt.kernel_ctx().opset.domain);
    const auto found = owned_opset_imports_->find(domain);
    EXT_ENFORCE_INVALID(found == owned_opset_imports_->end() ||
                            found->second == rt.kernel_ctx().opset.version,
                        "RuntimeSession: RuntimeContext opset for domain '", domain,
                        "' does not match the session opset import.");
  }
  // Lease the shared executor before any kernel is prepared or executed and
  // install it for the whole run: every parallel region a kernel launches then
  // uses this session's resolved policy instead of a hidden process-wide pool.
  // A nested session (a subgraph body, a model-local function, ...) that did
  // not receive an explicit policy keeps running on the executor the enclosing
  // session installed, so nesting never wakes a second pool.
  const bool inherits_executor = !cpu_execution_explicit_ && rt.cpu_executor() != nullptr;
  const SessionExecutorScope executor_scope(rt, inherits_executor ? rt.cpu_executor()
                                                                  : cpu_executor().get());
  const ParallelRegionCollectorScope collector_scope(parallel_region_collector_ != nullptr
                                                         ? parallel_region_collector_.get()
                                                         : CurrentParallelRegionCollector());
  if (rt.value_store_owner() != value_store_) {
    rt.SetValueStore(value_store_);
  }
  const std::unordered_set<std::string> seeded_initializers = SeedInitializers(rt);
  std::unordered_map<std::string, int64_t> observed_dims;
  const auto verify_ranges = [&](const std::string &name, const TypeProto &type,
                                 std::span<const int64_t> shape) {
    EXT_ENFORCE_INVALID(type.has_tensor_type() || type.has_sparse_tensor_type(),
                        "RuntimeSession: expected a tensor for ranged value '", name, "'.");
    const auto &dims = type.has_tensor_type() ? type.tensor_type().shape().dim()
                                              : type.sparse_tensor_type().shape().dim();
    EXT_ENFORCE_INVALID(dims.size() == shape.size(), "RuntimeSession: wrong rank for '", name,
                        "' with a declared dimension range.");
    for (size_t i = 0; i < dims.size(); ++i) {
      if (!dims[i].has_dim_param())
        continue;
      const auto &symbol = dims[i].dim_param().value();
      const int64_t size = shape[i];
      auto [observed, inserted] = observed_dims.try_emplace(symbol, size);
      if (!inserted)
        observed->second = std::max(observed->second, size);
      const auto found = plan_.dim_ranges().find(symbol);
      if (found == plan_.dim_ranges().end())
        continue;
      const auto &range = found->second;
      EXT_ENFORCE_INVALID(size >= range.min && (!range.max || size <= *range.max),
                          "RuntimeSession: dimension '", symbol, "' of '", name, "' is ", size,
                          ", outside its declared range.");
      if (range.hint_max && size > *range.hint_max)
        ++rt.dim_hint_overflows_;
    }
  };
  const auto unwrap_optional = [](const TypeProto &type) -> const TypeProto & {
    const TypeProto *current = &type;
    while (current->has_optional_type())
      current = &current->optional_type().elem_type();
    return *current;
  };
  const auto verify_value_type = [&](uint32_t slot, const TypeProto &declared) {
    const auto &name = rt.ValueName(slot);
    const auto &type = unwrap_optional(declared);
    const auto &context = std::as_const(rt);
    if (context.Has(slot)) {
      verify_ranges(name, type, context.GetTensor(slot).shape);
    } else if (context.HasShape(slot)) {
      const int64_t length = static_cast<int64_t>(context.GetShape(slot).size());
      verify_ranges(name, type, {&length, 1});
    } else if (const auto *sequence = context.Find<Sequence>(slot)) {
      EXT_ENFORCE_INVALID(type.has_sequence_type(),
                          "RuntimeSession: unexpected sequence for ranged value '", name, "'.");
      for (const auto &tensor : sequence->values)
        verify_ranges(name, unwrap_optional(type.sequence_type().elem_type()), tensor.shape);
    } else if (const auto *value = context.Find<RuntimeValue>(slot)) {
      const auto visit = [&](const auto &self, const RuntimeValue &item,
                             const TypeProto &decl) -> void {
        const auto &expected = unwrap_optional(decl);
        if (item.kind == RuntimeValue::Kind::kTensor) {
          verify_ranges(name, expected, item.tensor.shape);
        } else if (item.kind == RuntimeValue::Kind::kEncoded) {
          const auto &encoded = item.Encoded();
          EXT_ENFORCE_INVALID(encoded.has_logical_type() &&
                                  encoded.logical_type().has_tensor_type() &&
                                  encoded.logical_type().tensor_type().has_shape(),
                              "RuntimeSession: encoded ranged value '", name,
                              "' requires a concrete logical tensor shape.");
          std::vector<int64_t> shape;
          for (const auto &dim : encoded.logical_type().tensor_type().shape().dim()) {
            EXT_ENFORCE_INVALID(dim.has_dim_value() && dim.dim_value() >= 0,
                                "RuntimeSession: encoded ranged value '", name,
                                "' requires a concrete logical tensor shape.");
            shape.push_back(dim.dim_value());
          }
          verify_ranges(name, expected, shape);
        } else {
          EXT_ENFORCE_INVALID(item.kind == RuntimeValue::Kind::kSequence &&
                                  expected.has_sequence_type(),
                              "RuntimeSession: incompatible kind for ranged value '", name, "'.");
          for (const auto &element : item.elements)
            self(self, element, expected.sequence_type().elem_type());
        }
      };
      visit(visit, *value, type);
    } else if (context.HasMap(slot)) {
      // Runtime maps store scalar values. A declared tensor axis is incompatible with them.
      EXT_THROW_INVALID("RuntimeSession: map cannot supply a ranged tensor axis for '", name, "'.");
    }
  };
  const auto verify_value_ranges = [&](uint32_t slot) {
    if (slot < ranged_types_by_slot_.size())
      for (const auto *type : ranged_types_by_slot_[slot])
        verify_value_type(slot, *type);
  };
  if (!plan_.ranged_values().empty()) {
    for (auto slot : ranged_input_slots_) {
      if (slot == RuntimeContext::kMissingSlot)
        continue;
      verify_value_ranges(slot);
      if (!rt.HasValue(slot) && slot < ranged_types_by_slot_.size()) {
        const auto &name = rt.ValueName(slot);
        const auto source = consumable_initializers_.find(name);
        if (source != consumable_initializers_.end())
          for (const auto *type : ranged_types_by_slot_[slot])
            verify_ranges(name, unwrap_optional(*type), source->second.tensor->dims().values());
      }
    }

    // Warm one reusable buffer per owned CPU arena.
    size_t execution_bytes = 0;
    size_t io_bytes = 0;
    if (!rt.device_arena()) {
      for (const auto &[type, to_io] : ranged_arena_targets_) {
        const size_t bytes = EstimateRangeBytes(*type, plan_.dim_ranges(), observed_dims);
        size_t &target = to_io ? io_bytes : execution_bytes;
        target = std::max(target, bytes);
      }
    }
    const auto warm = [&](auto *arena, size_t bytes) {
      if (!arena || bytes == 0 || bytes > arena->retention_cap())
        return;
      RawBuffer *buffer;
      try {
        buffer = arena->Allocate(bytes);
      } catch (const std::bad_alloc &) {
        return;
      }
      arena->Free(buffer);
      rt.dim_preallocated_bytes_ = std::max(rt.dim_preallocated_bytes_, bytes);
    };
    if (rt.execution_allocator() == rt.execution_arena_owner_.get())
      warm(rt.execution_arena_owner_.get(), execution_bytes);
    if (rt.io_allocator() == rt.io_arena_owner_.get())
      warm(rt.io_arena_owner_.get(), io_bytes);
  }
  // Kernels are resolved against ``rt`` on the first run and cached; later
  // runs reuse the same built instances without redoing the per-node
  // dispatch lookup or re-constructing concrete kernels.
  if (!kernels_initialized_) {
    seeded_initializer_names_.insert(seeded_initializers.begin(), seeded_initializers.end());
    DeclarePreparations(rt);
  }
  if (preparation_failure_)
    std::rethrow_exception(preparation_failure_);
  if (!kernel_slots_bound_)
    ResolveKernelValueSlots();
  auto available_preparation_outputs = SeedConstants(rt);
  if (!plan_.ranged_values().empty())
    for (auto slot : constant_initializer_slots_)
      verify_value_ranges(slot);
  if (pending_preparation_count_ != 0) {
    for (size_t index = 0; index < preparations_.size(); ++index)
      QueuePreparation(index);
    ExecutePreparationsImpl(rt, std::numeric_limits<size_t>::max(), available_preparation_outputs);
  }
  if (execution_executor_)
    EXT_ENFORCE_INVALID(pending_preparation_count_ == 0,
                        "RuntimeExecutor: execution-dependent preparations are not supported.");
  // Use the session's construction-time verbosity when it is non-zero;
  // otherwise fall back to the RuntimeContext's own verbosity. The context
  // itself is left untouched.
  const int effective_verbose = verbose_ != 0 ? verbose_ : rt.verbose();
  // Refresh the invocation's allocators on every run. A cached session may run
  // against short-lived contexts whose owned arenas differ between invocations.
  session_allocator_ = rt.execution_allocator();
  session_io_allocator_ = rt.io_allocator();
  // Every external input the scheduled nodes read must already be available in
  // ``rt`` (as a tensor, sequence or map) — graph initializers are seeded
  // before Run and graph inputs are supplied by the caller. Surface a missing
  // one as a clear error before executing any kernel rather than failing
  // partway through the plan.
  for (const auto slot : required_input_slots_) {
    EXT_ENFORCE_INVALID(rt.HasValue(slot) && !rt.HasShape(slot), "RuntimeSession: required input '",
                        rt.ValueName(slot), "' is not defined in the RuntimeContext before Run().");
  }
  const std::vector<const NodeProto *> &nodes = plan_.nodes();
  // When shape validation is enabled, resolve the declared (possibly symbolic)
  // shapes against the concrete tensors. ``shape_bindings`` binds each symbolic
  // ``dim_param`` to the first concrete value it resolves to during this run so
  // that every later occurrence of the same symbol is checked for consistency.
  // The graph inputs / initializers already present are validated up front;
  // each node's outputs are validated right after it runs.
  const bool check_shapes = check_shapes_ && !declared_shapes_.empty();
  core::shapes::ShapesContext shape_bindings;
  if (check_shapes) {
    for (const auto slot : required_input_slots_)
      VerifyDeclaredShape(slot, rt, shape_bindings);
    for (const std::string &name : consumed_initializer_names_) {
      const auto declared = declared_shapes_.find(name);
      if (declared != declared_shapes_.end()) {
        const TensorProto &tensor = *consumable_initializers_.at(name).tensor;
        VerifyConcreteShape(name, declared->second, tensor.dims().values(), shape_bindings);
      }
    }
  }
  const auto invoke = [&](size_t index, const ExecutorDispatch::Launch *launch,
                          ExecutorDispatch::Workspaces *workspaces, bool defer_verification) {
    const PreparedKernel &prepared = kernels_[index];
    if (prepared.tuning_deferred)
      ResolveDeferredTuning(index, rt, available_preparation_outputs, true);
    if (pending_preparation_count_ != 0 && prepared.preparation_begin != prepared.preparation_end) {
      for (size_t preparation = prepared.preparation_begin; preparation < prepared.preparation_end;
           ++preparation)
        QueuePreparation(preparation);
      ExecutePreparationsImpl(rt, std::numeric_limits<size_t>::max(),
                              available_preparation_outputs);
      for (size_t preparation = prepared.preparation_begin; preparation < prepared.preparation_end;
           ++preparation)
        EXT_ENFORCE_INVALID(preparation_complete_[preparation],
                            "RuntimeSession: preparation sources or dependencies are "
                            "unavailable before consumer node ",
                            index, ".");
    }
    NodeDispatchScope dispatch_scope(rt);
    // Every kExecuteNode index is resolved by InitializeKernels (which
    // walks the same plan), so a missing kernel instance here means the
    // plan was mutated after initialization — surface it as a clear error
    // instead of dereferencing an empty pointer.
    EXT_ENFORCE_INVALID(static_cast<bool>(prepared.instance),
                        "RuntimeSession: kernel for node index ", index,
                        " was not initialized before Run().");
    rt.set_current_node_index(static_cast<int64_t>(plan_.original_node_index(index)));
    rt.SetCurrentNodeValueSlots(&prepared.input_slots, &prepared.output_slots, this);
    const NodeProto &node = *nodes[index];
    for (auto slot : prepared.input_slots)
      rt.ValidateStoredValueDevices(slot);
    const std::string &domain = ONNX_LIGHT_NAMESPACE::NormaliseDispatchDomain(node);
    const std::string &op_type = node.op_type().value();
    detail::PrintNodeProgress(rt, node, domain, op_type, effective_verbose);

    // Route this node's kernel invocation through the I/O allocator instead
    // of the execution allocator when it produces at least one declared
    // graph output and an I/O allocator is attached to ``rt``. This lets a
    // kernel's zero-copy MakeOutputTensor call allocate the final result
    // directly from the I/O arena, with no promotion copy afterwards.
    const bool routed_to_io = session_io_allocator_ != nullptr && prepared.produces_io_output;
    if (!rt.device_arena())
      rt.SetActiveAllocator(routed_to_io ? session_io_allocator_ : session_allocator_);

    // Record the per-output-slot allocation roles so a slot-aware kernel can
    // materialize each output directly in its final arena (a declared graph
    // output in the I/O arena, every other output in the execution arena),
    // avoiding the migration copy VerifyOutputAllocators would otherwise
    // perform for a mixed-output node. Kernels that do not use the slot-aware
    // MakeOutputTensor API are unaffected and keep node-scoped routing.
    static const std::vector<bool> no_roles;
    rt.SetPreparedOutputRoles(session_io_allocator_ != nullptr ? &prepared.output_io_roles
                                                               : &no_roles);
    // Planned in-place reuse runs only sequentially and when released
    // intermediates are not observed after the run. Device kernels are ordered
    // on their stream, so a reused device buffer is never written early.
    rt.SetCurrentInPlaceInputs(!prepared.inplace_inputs.empty() && launch == nullptr &&
                                       !execution_executor_ && rt.release_intermediates()
                                   ? &prepared.inplace_inputs
                                   : nullptr);

    // Measures the dispatch only when event logging is active.
    NodeDispatchProfiler profiler(rt);

    if (launch != nullptr) {
      (*launch)([&] {
        auto *previous = std::exchange(rt.async_workspaces_, workspaces);
        try {
          prepared.instance->Run(rt);
          if (prepared.owned_view_output)
            OwnViewOutput(node, rt);
        } catch (...) {
          rt.async_workspaces_ = previous;
          throw;
        }
        rt.async_workspaces_ = previous;
      });
    } else {
      prepared.instance->Run(rt);
      if (prepared.owned_view_output)
        OwnViewOutput(node, rt);
    }
    for (auto slot : prepared.output_slots)
      rt.ValidateStoredValueDevices(slot);
    if (!plan_.ranged_values().empty())
      for (auto slot : prepared.output_slots)
        verify_value_ranges(slot);
    if (pending_preparation_count_ != 0 || pending_tuning_count_ != 0)
      for (const auto &output : node.output()) {
        available_preparation_outputs.insert(output);
        QueuePreparationsForSource(output);
      }

    profiler.Record(node, domain, op_type);
    if (!allow_external_output_allocators_ && !defer_verification) {
      VerifyOutputAllocators(*nodes[index], kernels_[index], rt);
    }
    if (check_shapes) {
      for (auto slot : prepared.output_slots)
        VerifyDeclaredShape(slot, rt, shape_bindings);
    }
  };
  const auto finalize_outputs = [&] {
    // The plan also keeps pass-through outputs that no node produces.
    for (auto slot : keep_slots_)
      rt.ValidateStoredValueDevices(slot);
    if (materialize_outputs_)
      MaterializeBorrowedOutputs(rt);
  };
  if (execution_executor_) {
    const bool device_dependencies = rt.device_arena() && !rt.allow_host_tensors_;
    const ExecutorDispatch::Invoke dispatch = invoke;
    ExecutorDispatch::Verify verify;
    if (!allow_external_output_allocators_) {
      verify = [&](size_t index) {
        NodeDispatchScope scope(rt);
        rt.set_current_node_index(static_cast<int64_t>(plan_.original_node_index(index)));
        VerifyOutputAllocators(*nodes[index], kernels_[index], rt);
      };
    }
    ExecutorDispatch(executor_dependencies_, dispatch, verify, device_dependencies)
        .Run(plan_, execution_executor_);
    // A borrowed output can alias an intermediate that the release actions destroy.
    finalize_outputs();
  }
  // Sequential execution interleaves prepared-node dispatch and planned releases.
  // With a custom executor, only releases remain after output finalization.
  for (size_t action_index = 0; action_index < plan_.actions().size(); ++action_index) {
    const ExecuteAction &action = plan_.actions()[action_index];
    switch (action.kind()) {
    case ExecuteActionKind::kExecuteNode:
      if (kernels_[action.node_index()].constant_initializer) {
        if (check_shapes)
          VerifyDeclaredShape(kernels_[action.node_index()].output_slots[0], rt, shape_bindings);
      } else if (!execution_executor_) {
        invoke(action.node_index(), nullptr, nullptr, false);
      }
      break;
    case ExecuteActionKind::kRemoveBuffer:
    case ExecuteActionKind::kRemoveShape:
    case ExecuteActionKind::kRemoveSequence:
    case ExecuteActionKind::kRemoveMap:
      // Releasing intermediates is opt-in (RuntimeContext::release_intermediates);
      // when it is disabled every intermediate stays observable in ``rt`` after
      // Run() returns, so the scheduled delete actions are skipped entirely.
      // The removal itself is recorded in the RuntimeContext event log (a
      // ``kRemove`` RuntimeEvent carrying the allocator's live / peak memory)
      // when event logging is enabled.
      if (!rt.release_intermediates()) {
        break;
      }
      rt.Remove(action_value_slots_[action_index]);
      break;
    // Actions this session performs no explicit work for: the kernels manage
    // their own buffers, so locks/unlocks, (temporary-)buffer allocations,
    // transfers and shape creation require nothing here — they are matched by
    // an explicit case only so no scheduled event is silently ignored.
    case ExecuteActionKind::kLockInitializer:
    case ExecuteActionKind::kUnlockInitializer:
    case ExecuteActionKind::kLockInput:
    case ExecuteActionKind::kUnlockInput:
    case ExecuteActionKind::kAllocateBuffer:
    case ExecuteActionKind::kTransfer:
    case ExecuteActionKind::kCreateShape:
    case ExecuteActionKind::kAllocateTemporaryBuffer:
    case ExecuteActionKind::kRemoveTemporaryBuffer:
      break;
    }
  }
  if (!execution_executor_)
    finalize_outputs();
}

void RuntimeSession::MaterializeBorrowedOutputs(RuntimeContext &rt) const {
  const auto materialize_tensor = [&](Tensor &tensor) {
    // An initializer view may carry a cleanup token that does not own its bytes.
    if (tensor.data_type == DataType::STRING || tensor.is_initializer_view() ||
        (tensor.is_borrowed() && tensor.borrowed_owner().use_count() == 0))
      tensor = tensor.ToOwned();
    if (tensor.data_type != DataType::STRING && rt.OwnsIOAllocation(tensor))
      tensor = std::move(tensor).RetainStorage();
  };
  for (auto slot : output_slots_) {
    if (rt.retains_output(slot))
      continue;
    if (const auto *shape = rt.Find<Shape>(slot)) {
      rt.Put(slot, Tensor::FromInt64({static_cast<int64_t>(shape->size())}, *shape),
             RuntimeEventKind::kOutput);
    }
    if (auto *value = rt.Find<RuntimeValue>(slot)) {
      const auto detach = [&](auto &&self, RuntimeValue &item, size_t depth) -> void {
        EXT_ENFORCE_INVALID(depth <= RuntimeValue::kMaxDepth,
                            "RuntimeSession: maximum structured output depth exceeded.");
        if (item.kind == RuntimeValue::Kind::kTensor) {
          materialize_tensor(item.tensor);
        } else if (item.kind == RuntimeValue::Kind::kEncoded ||
                   item.kind == RuntimeValue::Kind::kView ||
                   item.kind == RuntimeValue::Kind::kChart)
          item = item.DeepCopy();
        else if (item.kind == RuntimeValue::Kind::kStruct)
          for (auto &[field, child] : item.fields)
            self(self, child, depth + 1);
        else if (item.kind == RuntimeValue::Kind::kSequence) {
          if (item.elements.retained())
            return;
          item.elements.TransformInPlace(
              [&](RuntimeValue &child) { self(self, child, depth + 1); });
        }
      };
      detach(detach, *value, 0);
    }
    if (rt.Has(slot))
      materialize_tensor(rt.GetTensor(slot));
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
