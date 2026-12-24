// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/builder/graph_graph.h"

#include <algorithm>
#include <bit>
#include <charconv>
#include <chrono>
#include <cstring>
#include <exception>
#include <filesystem>
#include <functional>
#include <iterator>
#include <limits>
#include <map>
#include <queue>
#include <set>
#include <stdexcept>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "onnx_core/builder/pattern_registry.h"
#include "onnx_core/compute/constant_info.h"
#include "onnx_core/compute/peak_memory.h"
#include "onnx_core/compute/value_tags.h"
#include "onnx_core/graph/graph_manipulations.h"
#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/kernels/run_nodes_internal.h"
#include "onnx_core/shapes/dispatch_table.h"
#include "onnx_lib/common/scoped_resource.h"
#include "onnx_proto/deferred_weight_policy.h"
#include "onnx_proto/onnx_helper.h"
#include "onnx_threads/parallel_for.h"

namespace ONNX_LIGHT_NAMESPACE::core::builder {

ModelProto OptimizeModel(const ModelProto &model, const ModelOptimizationOptions &options,
                         GraphBuilder::SchemaLookupFn schema_lookup, OptimizationReport *report) {
  GraphBuilder function_orderer("function_orderer", schema_lookup);
  ModelProto ordered_model = utils::CopyWithSharedTensorStorage(model);
  ordered_model.ref_functions() =
      function_orderer.DependencyOrderFunctions(std::move(ordered_model.ref_functions()));
  GraphBuilder builder(ordered_model, std::move(schema_lookup));
  std::unique_ptr<GraphGraph> graph;
  if (options.patterns) {
    for (const auto &pattern : *options.patterns) {
      if (!pattern)
        throw BuilderError("OptimizeModel: a pattern cannot be null.");
    }
    graph = std::make_unique<GraphGraph>(builder, *options.patterns);
  } else if (options.device == symbolic::Device::kUndefined) {
    graph = std::make_unique<GraphGraph>(builder);
  } else {
    std::vector<std::shared_ptr<PatternOptimization>> patterns;
    for (auto &pattern : CreateRegisteredPatterns(options.device))
      patterns.push_back(std::move(pattern));
    graph = std::make_unique<GraphGraph>(builder, std::move(patterns));
  }
  if (options.device != symbolic::Device::kUndefined)
    graph->SetTargetDevice(options.device);
  graph->Optimize(options.max_iter, report, options.folding_options, options.remove_unused,
                  options.callback, options.parallel, options.canonicalize,
                  options.move_shape_and_size_nodes, options.keep_names);
  return builder.ToModel();
}

namespace detail {

struct RewritingUndoState {
  struct ScopeDevices {
    Device device = Device::kUndefined;
    std::unordered_map<std::string, Device> value_devices;
    core::compute::ComputeContext::TagState tags;
    std::vector<std::string> initializer_names;
    std::map<std::string, ScopeDevices> subgraphs;

    bool operator==(const ScopeDevices &) const = default;
  };

  struct Edit {
    Edit() = default;

    GraphProto before;
    GraphProto after;
    std::size_t node_count = 0;
    std::size_t initializer_count = 0;
    std::size_t extended_initializer_count = 0;
  };

  RewritingProto plan;
  std::vector<Edit> edits;
  GraphProto original_graph_headers;
  utils::RepeatedProtoField<OperatorSetIdProto> original_opsets;
  utils::RepeatedProtoField<FunctionProto> original_functions;
  utils::RepeatedProtoField<StructTypeProto> original_struct_types;
  ModelProto::rewritings_t original_rewritings;
  ScopeDevices devices;
  std::map<std::tuple<std::string, std::string, std::string>, ScopeDevices> function_devices;
};

} // namespace detail

namespace {

using UndoState = detail::RewritingUndoState;

constexpr int64_t kParallelMatchMinimumCandidates = 32;
constexpr int64_t kParallelMatchDispatchThreshold = 32;

struct PendingReplacement {
  std::size_t position;
  utils::RepeatedProtoField<NodeProto> nodes;
  LocalRewritingProto rewriting;
  UndoState::Edit undo;
};

struct AcceptedMatch {
  MatchResult match;
  const NodeProto *candidate;
  std::size_t pattern_index;
};

std::string RewriteDomain(const std::string &domain) {
  return domain.empty() || domain == "onnx.ai" ? "ai.onnx" : domain;
}

// Renders a tensor value type such as FLOAT[batch,4], or an empty string for other types.
std::string TensorTypeDescription(const ValueInfoProto &value) {
  if (!value.has_type() || !value.type().has_tensor_type())
    return {};
  const auto &tensor = value.type().tensor_type();
  std::string result = TensorProto::DataType_Name(static_cast<int>(tensor.elem_type()));
  if (!tensor.has_shape())
    return result;
  result += "[";
  for (std::size_t i = 0; i < tensor.shape().dim().size(); ++i) {
    const auto &dim = tensor.shape().dim()[i];
    result += i == 0 ? "" : ",";
    result += dim.has_dim_value()   ? std::to_string(dim.dim_value())
              : dim.has_dim_param() ? dim.dim_param().value()
                                    : "?";
  }
  return result + "]";
}

// Lists differing graph inputs or outputs by name, with tensor types when they differ.
void AppendInterfaceDifferences(const char *kind,
                                const utils::RepeatedProtoField<ValueInfoProto> &source,
                                const utils::RepeatedProtoField<ValueInfoProto> &target,
                                std::vector<std::string> &differences) {
  if (source.size() != target.size()) {
    differences.push_back(std::string(kind) + " count (source " + std::to_string(source.size()) +
                          ", target " + std::to_string(target.size()) + ")");
    return;
  }
  for (std::size_t i = 0; i < source.size(); ++i) {
    std::string difference;
    if (source[i].Equals(target[i], &difference))
      continue;
    const auto left = TensorTypeDescription(source[i]);
    const auto right = TensorTypeDescription(target[i]);
    differences.push_back(
        std::string(kind) + " '" + source[i].name().value() + "' " +
        (left != right ? "(source " + left + ", target " + right + ")" : "(" + difference + ")"));
  }
}

// Lists every model-level declaration that differs, with source and target values when scalar.
std::vector<std::string> ModelDeclarationDifferences(ModelProto source, ModelProto target) {
  std::vector<std::string> differences;
  const auto describe_int = [](bool present, int64_t value) {
    return present ? std::to_string(value) : std::string("unset");
  };
  const auto describe_string = [](bool present, const std::string &value) {
    return present ? "'" + value + "'" : std::string("unset");
  };
  const auto scalar = [&](const char *name, const std::string &left, const std::string &right) {
    if (left != right)
      differences.push_back(std::string(name) + " (source " + left + ", target " + right + ")");
  };
  scalar("ir_version", describe_int(source.has_ir_version(), source.ir_version()),
         describe_int(target.has_ir_version(), target.ir_version()));
  scalar("domain", describe_string(source.has_domain(), source.domain().value()),
         describe_string(target.has_domain(), target.domain().value()));
  scalar("model_version", describe_int(source.has_model_version(), source.model_version()),
         describe_int(target.has_model_version(), target.model_version()));
  source.ir_version_optional() = target.ir_version_optional();
  source.ref_domain() = target.domain();
  source.model_version_optional() = target.model_version_optional();
  const auto repeated = [&](const auto &field) {
    ModelProto left, right;
    field(left) = field(source);
    field(right) = field(target);
    std::string difference;
    if (!left.Equals(right, &difference))
      differences.push_back(difference);
    field(source) = field(target);
  };
  repeated([](ModelProto &model) -> auto & { return model.ref_metadata_props(); });
  repeated([](ModelProto &model) -> auto & { return model.ref_configuration(); });
  repeated([](ModelProto &model) -> auto & { return model.ref_struct_types(); });
  std::string difference;
  if (!source.Equals(target, &difference))
    differences.push_back(difference);
  return differences;
}

using FunctionKey = std::tuple<std::string, std::string, std::string>;

FunctionKey Identity(const FunctionProto &function) {
  return {RewriteDomain(function.domain().value()), function.name().value(),
          function.overload().value()};
}

FunctionKey Identity(const NodeProto &call) {
  return {RewriteDomain(call.domain().value()), call.op_type().value(), call.overload().value()};
}

bool IsRegisteredFunctionIdentity(
    const GraphBuilder &builder, const std::string &domain, const std::string &name,
    const std::string &overload,
    const utils::RepeatedProtoField<OperatorSetIdProto> *imports = nullptr) {
  if (imports != nullptr) {
    if (std::none_of(imports->begin(), imports->end(), [&](const auto &entry) {
          return RewriteDomain(entry.domain()) == RewriteDomain(domain);
        }))
      return false;
  } else if (builder.OpsetVersion(domain) <= 0) {
    return false;
  }
  NodeProto call;
  call.set_domain(domain);
  call.set_op_type(name);
  call.set_overload(overload);
  return builder.IsRegisteredOperator(call, imports);
}

std::unordered_set<std::string>
FunctionOnlyCallers(const GraphBuilder &builder,
                    const utils::RepeatedProtoField<FunctionProto> &functions,
                    const utils::RepeatedProtoField<FunctionProto> &added_functions =
                        utils::RepeatedProtoField<FunctionProto>(),
                    const std::set<std::string> &replaced_functions = {}) {
  std::map<FunctionKey, const FunctionProto *> definitions;
  for (const auto &function : functions)
    definitions.emplace(Identity(function), &function);
  for (const auto &function : added_functions) {
    const auto identity =
        ShapesContext::LocalFunctionKey(function.domain(), function.name(), function.overload());
    if (replaced_functions.count(identity) != 0)
      definitions[Identity(function)] = &function;
    else
      // An existing body remains authoritative without an explicit replacement.
      definitions.emplace(Identity(function), &function);
  }
  std::unordered_set<std::string> result;
  const auto visit = [&](const auto &self, const NodeProto &node,
                         const utils::RepeatedProtoField<OperatorSetIdProto> &imports) -> void {
    if (definitions.count(Identity(node)) != 0 &&
        !IsRegisteredFunctionIdentity(builder, node.domain(), node.op_type(), node.overload(),
                                      &imports))
      result.insert(
          ShapesContext::LocalFunctionKey(node.domain(), node.op_type(), node.overload()));
    for (const auto &attribute : node.attribute()) {
      if (attribute.has_g())
        for (const auto &child : attribute.g().node())
          self(self, child, imports);
      for (const auto &graph : attribute.graphs())
        for (const auto &child : graph.node())
          self(self, child, imports);
    }
  };
  for (const auto &[key, function] : definitions) {
    for (const auto &node : function->node())
      visit(visit, node, function->opset_import());
    for (const auto &attribute : function->attribute_proto()) {
      if (attribute.has_g())
        for (const auto &node : attribute.g().node())
          visit(visit, node, function->opset_import());
      for (const auto &graph : attribute.graphs())
        for (const auto &node : graph.node())
          visit(visit, node, function->opset_import());
    }
  }
  return result;
}

bool HasUnresolvedAttributeReferences(const NodeProto &node) {
  for (const auto &attribute : node.attribute()) {
    if (!attribute.ref_attr_name().empty())
      return true;
    if (attribute.has_g())
      for (const auto &child : attribute.g().node())
        if (HasUnresolvedAttributeReferences(child))
          return true;
    for (const auto &graph : attribute.graphs())
      for (const auto &child : graph.node())
        if (HasUnresolvedAttributeReferences(child))
          return true;
  }
  return false;
}

class PatternCandidates {
public:
  explicit PatternCandidates(const utils::RepeatedProtoField<NodeProto> &nodes) {
    all_.reserve(nodes.size());
    for (std::size_t index = 0; index < nodes.size(); ++index) {
      if (HasUnresolvedAttributeReferences(nodes[index]))
        continue;
      all_.push_back(index);
      by_type_[nodes[index].op_type().value()].push_back(index);
    }
  }

  const std::vector<std::size_t> &Select(const std::set<std::string> &types,
                                         std::vector<std::size_t> &merged) const {
    if (types.empty())
      return all_;
    merged.clear();
    if (types.size() == 1) {
      const auto found = by_type_.find(*types.begin());
      return found == by_type_.end() ? merged : found->second;
    }
    struct Cursor {
      const std::vector<std::size_t> *bucket;
      std::size_t offset = 0;
      bool operator>(const Cursor &other) const {
        return (*bucket)[offset] > (*other.bucket)[other.offset];
      }
    };
    std::priority_queue<Cursor, std::vector<Cursor>, std::greater<Cursor>> pending;
    std::size_t count = 0;
    for (const auto &type : types) {
      const auto found = by_type_.find(type);
      if (found != by_type_.end()) {
        pending.push(Cursor{&found->second});
        count += found->second.size();
      }
    }
    merged.reserve(count);
    while (!pending.empty()) {
      auto cursor = pending.top();
      pending.pop();
      merged.push_back((*cursor.bucket)[cursor.offset]);
      if (++cursor.offset < cursor.bucket->size())
        pending.push(cursor);
    }
    return merged;
  }

private:
  std::vector<std::size_t> all_;
  std::unordered_map<std::string, std::vector<std::size_t>> by_type_;
};

void MergeFunction(utils::RepeatedProtoField<FunctionProto> &functions,
                   const FunctionProto &function) {
  if (function.name().empty()) {
    throw BuilderError("ApplyRewriting: an added function must have a name.");
  }
  for (const auto &existing : functions) {
    if (Identity(existing) == Identity(function)) {
      if (!existing.Equals(function)) {
        throw BuilderError("ApplyRewriting: conflicting function definition '" +
                           function.name().value() + "'.");
      }
      return;
    }
    const auto runtime_key = [](const FunctionProto &value) {
      return RewriteDomain(value.domain().value()) + ":" + value.name().value() + ":" +
             value.overload().value();
    };
    if (runtime_key(existing) == runtime_key(function)) {
      throw BuilderError("ApplyRewriting: colliding function names '" + existing.name().value() +
                         "' and '" + function.name().value() + "'.");
    }
  }
  functions.push_back(utils::CopyWithSharedTensorStorage(function));
}

void MergeImport(utils::RepeatedProtoField<OperatorSetIdProto> &imports,
                 const OperatorSetIdProto &opset) {
  if (opset.version() <= 0 || opset.version() > std::numeric_limits<int>::max()) {
    throw BuilderError("ApplyRewriting: invalid opset version.");
  }
  for (const auto &existing : imports) {
    if (RewriteDomain(existing.domain().value()) == RewriteDomain(opset.domain().value())) {
      if (existing.version() != opset.version()) {
        throw BuilderError("ApplyRewriting: conflicting opset import for '" +
                           opset.domain().value() + "'.");
      }
      return;
    }
  }
  imports.push_back(opset);
}

NodeProto CaptureInitializerCall(const NodeProto &node, const GraphBuilder &builder,
                                 RewritingProto &collection) {
  FunctionProto function;
  function.set_domain("onnx.light.rewriting");
  NodeProto body = utils::CopyWithSharedTensorStorage(node);
  body.clear_name();
  body.clr_metadata_props();
  std::unordered_map<std::string, std::string> names;
  NodeProto call;
  call.set_domain(function.domain().value());
  for (std::size_t i = 0; i < node.input().size(); ++i) {
    const std::string input = node.input(i).value();
    if (input.empty()) {
      continue;
    }
    const auto [entry, inserted] = names.emplace(input, "input_" + std::to_string(names.size()));
    if (inserted) {
      function.add_input(entry->second);
      call.add_input(input);
    }
    body.ref_input()[i] = entry->second;
  }
  for (std::size_t i = 0; i < node.output().size(); ++i) {
    if (!node.output(i).empty()) {
      const std::string output = "output_" + std::to_string(i);
      function.add_output(output);
      call.add_output(node.output(i).value());
      body.ref_output()[i] = output;
    }
  }
  function.ref_node().push_back(std::move(body));
  const std::string domain = node.domain().value();
  const int version = builder.OpsetVersion(domain);
  if (version <= 0) {
    throw BuilderError("GraphGraph::Optimize: a recipe requires an explicit opset.");
  }
  function.add_opset(domain, version);
  // The unnamed, canonical body allows identical recipes to share one definition.
  for (const auto &existing : collection.added_functions()) {
    FunctionProto candidate = utils::CopyWithSharedTensorStorage(existing);
    candidate.clear_name();
    if (candidate.Equals(function)) {
      call.set_op_type(existing.name().value());
      return call;
    }
  }
  const std::string name =
      "PrepareInitializer_" + std::to_string(collection.added_functions().size());
  if (builder.HasLocalFunction(name) ||
      std::any_of(collection.added_functions().begin(), collection.added_functions().end(),
                  [&](const auto &existing) { return existing.name() == name; })) {
    throw BuilderError("GraphGraph::Optimize: preparation function name collision: '" + name +
                       "'.");
  }
  function.set_name(name);
  call.set_op_type(function.name().value());
  collection.ref_added_functions().push_back(std::move(function));
  OperatorSetIdProto opset;
  opset.set_domain(call.domain().value());
  opset.set_version(1);
  MergeImport(collection.ref_required_opset_imports(), opset);
  return call;
}

using FunctionIndex = std::map<FunctionKey, const FunctionProto *>;

void ValidateFunctionCalls(const NodeProto &node, const FunctionIndex &functions,
                           const GraphBuilder &builder,
                           const utils::RepeatedProtoField<OperatorSetIdProto> *imports = nullptr) {
  const auto function = functions.find(Identity(node));
  if (function != functions.end() && !builder.IsRegisteredOperator(node, imports) &&
      (node.input_size() != function->second->input_size() ||
       node.output_size() != function->second->output_size())) {
    throw BuilderError("ApplyRewriting: call to function '" + node.op_type().value() +
                       "' has an incompatible signature.");
  }
  for (const auto &attribute : node.attribute()) {
    const auto validate_graph = [&](const GraphProto &graph) {
      for (const auto &child : graph.node()) {
        ValidateFunctionCalls(child, functions, builder, imports);
      }
    };
    if (attribute.has_g()) {
      validate_graph(attribute.g());
    }
    for (const auto &graph : attribute.graphs()) {
      validate_graph(graph);
    }
  }
}

bool IsPreparationPrimitive(const NodeProto &node) {
  if (core::compute::IsNonDeterministicOp(node.domain(), node.op_type()) ||
      node.op_type() == "Dropout" || node.op_type() == "If" || node.op_type() == "Loop" ||
      node.op_type() == "Scan" || node.op_type() == "SequenceMap")
    return false;
  return std::none_of(node.attribute().begin(), node.attribute().end(), [](const auto &attribute) {
    return attribute.has_g() || !attribute.graphs().empty() || !attribute.ref_attr_name().empty();
  });
}

bool HasPreparationKernel(const NodeProto &node) {
  const std::string key = RewriteDomain(node.domain()) + ":" + node.op_type().value();
  return core::runtime::KernelDispatchTable().count(
             key + core::symbolic::DeviceKeySuffix(core::symbolic::Device::kCPU)) != 0 ||
         core::runtime::GlobalCustomKernels().count(key) != 0;
}

// Validates the complete dependency tree before any preparation code executes.
void ValidatePreparation(const NodeProto &call, const FunctionIndex &functions,
                         std::set<FunctionKey> &active) {
  const auto found = functions.find(Identity(call));
  if (found == functions.end()) {
    throw BuilderError("ApplyRewriting: initializer calls must reference a defined function.");
  }
  if (HasPreparationKernel(call)) {
    if (!IsPreparationPrimitive(call))
      throw BuilderError(
          "ApplyRewriting: initializer preparation must be deterministic and stateless.");
    return;
  }
  const FunctionProto &function = *found->second;
  if (!call.attribute().empty() || !function.attribute().empty() ||
      !function.attribute_proto().empty() || call.input().size() != function.input().size() ||
      call.output().size() != function.output().size()) {
    throw BuilderError("ApplyRewriting: invalid initializer function signature or attributes.");
  }
  if (active.size() >= 64 || !active.insert(Identity(function)).second) {
    throw BuilderError("ApplyRewriting: recursive initializer preparation is not allowed.");
  }
  std::unordered_set<std::string> available;
  for (const auto &input : function.input()) {
    if (input.empty() || !available.insert(input.value()).second) {
      throw BuilderError("ApplyRewriting: invalid initializer function input.");
    }
  }
  utils::RepeatedProtoField<OperatorSetIdProto> imports;
  for (const auto &opset : function.opset_import())
    MergeImport(imports, opset);
  for (const auto &node : function.node()) {
    for (const auto &input : node.input()) {
      if (!input.empty() && available.count(input.value()) == 0) {
        throw BuilderError("ApplyRewriting: initializer function captures an unavailable value.");
      }
    }
    for (const auto &attribute : node.attribute()) {
      if (attribute.has_g() || !attribute.graphs().empty() || !attribute.ref_attr_name().empty()) {
        throw BuilderError(
            "ApplyRewriting: preparation subgraphs and attribute references are unsupported.");
      }
    }
    const auto imported = std::find_if(imports.begin(), imports.end(), [&](const auto &opset) {
      return RewriteDomain(opset.domain()) == RewriteDomain(node.domain());
    });
    if (imported == imports.end())
      throw BuilderError("ApplyRewriting: initializer operation has no opset import.");
    if (!HasPreparationKernel(node) && functions.count(Identity(node)) != 0) {
      ValidatePreparation(node, functions, active);
    } else {
      if (!IsPreparationPrimitive(node)) {
        throw BuilderError(
            "ApplyRewriting: initializer preparation must be deterministic and stateless.");
      }
      const std::string key = RewriteDomain(node.domain().value()) + ":" + node.op_type().value();
      if (!HasPreparationKernel(node)) {
        throw BuilderError("ApplyRewriting: no implementation for initializer operation '" + key +
                           "'.");
      }
    }
    for (const auto &output : node.output()) {
      if (!output.empty() && !available.insert(output.value()).second) {
        throw BuilderError(
            "ApplyRewriting: initializer function output is defined more than once.");
      }
    }
  }
  for (const auto &output : function.output()) {
    if (output.empty() || available.count(output.value()) == 0) {
      throw BuilderError("ApplyRewriting: initializer function output is undefined.");
    }
  }
  active.erase(Identity(function));
}

std::size_t CheckedPosition(uint64_t position) {
  if (position > std::numeric_limits<std::size_t>::max()) {
    throw BuilderError("ApplyRewriting: position exceeds size_t.");
  }
  return static_cast<std::size_t>(position);
}

void ValidateInputDefault(const utils::RepeatedProtoField<ValueInfoProto> &inputs,
                          const TensorProto &initializer) {
  for (const auto &input : inputs) {
    if (input.name() != initializer.name() || !input.has_type()) {
      continue;
    }
    if (!input.type().has_tensor_type()) {
      throw BuilderError(
          "ApplyRewriting: an initializer cannot supply a non-tensor input default.");
    }
    const auto &declared = input.type().tensor_type();
    if (declared.elem_type() != TensorProto::UNDEFINED &&
        declared.elem_type() != initializer.data_type()) {
      throw BuilderError(
          "ApplyRewriting: initializer default element type differs from its input.");
    }
    if (!declared.has_shape()) {
      continue;
    }
    if (declared.shape().dim().size() != initializer.dims().size()) {
      throw BuilderError("ApplyRewriting: initializer default rank differs from its input.");
    }
    for (std::size_t i = 0; i < initializer.dims().size(); ++i) {
      const auto &dimension = declared.shape().dim(i);
      if (dimension.has_dim_value() && dimension.dim_value() != initializer.dims(i)) {
        throw BuilderError("ApplyRewriting: initializer default dimension differs from its input.");
      }
    }
  }
}

GraphProto GraphHeader(const GraphProto &graph) {
  GraphProto result;
  result.name_ = graph.name_;
  result.sparse_initializer_ = utils::CopyWithSharedTensorStorage(graph.sparse_initializer_);
  result.doc_string_ = graph.doc_string_;
  result.input_ = graph.input_;
  result.output_ = graph.output_;
  result.value_info_ = graph.value_info_;
  result.quantization_annotation_ = graph.quantization_annotation_;
  result.metadata_props_ = graph.metadata_props_;
  result.persistent_bindings_ = graph.persistent_bindings_;
  return result;
}

using PreparedInitializers = std::map<std::vector<std::string>, std::unordered_set<std::string>>;

PreparedInitializers PreparationOutputs(const RewritingProto &plan) {
  PreparedInitializers result;
  for (const auto &rewrite : plan.rewrites()) {
    std::vector<std::string> path;
    for (const auto &component : rewrite.graph_path())
      path.push_back(component.value());
    for (const auto &call : rewrite.initializer_calls())
      for (const auto &output : call.output())
        if (output.empty() || !result[path].insert(output.value()).second)
          throw BuilderError("Rewriting: ambiguous initializer preparation output.");
  }
  return result;
}

void ClearPreparedPayload(TensorProto &tensor) {
  tensor.clear_raw_data();
  tensor.clr_float_data();
  tensor.clr_int32_data();
  tensor.clr_string_data();
  tensor.clr_int64_data();
  tensor.clr_double_data();
  tensor.clr_uint64_data();
  tensor.clr_external_data();
}

void ProjectPreparedGraph(GraphProto &graph, const PreparedInitializers &prepared,
                          const std::vector<std::string> &path);

void ProjectPreparedNode(NodeProto &node, const PreparedInitializers &prepared,
                         const std::vector<std::string> &path) {
  for (auto &attribute : node.ref_attribute()) {
    const auto visit = [&](GraphProto &child) {
      auto child_path = path;
      child_path.push_back(child.name().value());
      ProjectPreparedGraph(child, prepared, child_path);
    };
    if (attribute.has_g())
      visit(*attribute.mutable_g());
    for (auto &child : attribute.ref_graphs())
      visit(child);
  }
}

void ProjectPreparedGraph(GraphProto &graph, const PreparedInitializers &prepared,
                          const std::vector<std::string> &path) {
  const auto found = prepared.find(path);
  if (found != prepared.end())
    for (auto &initializer : graph.ref_initializer())
      if (found->second.count(initializer.name().value()) != 0)
        ClearPreparedPayload(initializer);
  for (auto &node : graph.ref_node())
    ProjectPreparedNode(node, prepared, path);
}

GraphProto GraphHeaders(const GraphProto &graph) {
  GraphProto result = GraphHeader(graph);
  for (const auto &node : graph.node()) {
    auto &entry = *result.add_node();
    for (const auto &attribute : node.attribute()) {
      if (!attribute.has_g() && attribute.graphs().empty())
        continue;
      auto &copy = *entry.add_attribute();
      copy = utils::CopyWithSharedTensorStorage(attribute);
      if (attribute.has_g())
        *copy.mutable_g() = GraphHeaders(attribute.g());
      copy.clr_graphs();
      for (const auto &child : attribute.graphs())
        copy.ref_graphs().push_back(GraphHeaders(child));
    }
  }
  return result;
}

void RestoreGraphHeaders(GraphProto &graph, const GraphProto &headers) {
  if (graph.node().size() != headers.node().size() || !headers.initializer().empty() ||
      !headers.extended_initializer().empty())
    throw BuilderError("UndoRewritings: incompatible original graph structure.");
  for (std::size_t i = 0; i < graph.node().size(); ++i) {
    NodeProto shell = headers.node(i);
    shell.clr_attribute();
    if (!shell.Equals(NodeProto{}))
      throw BuilderError("UndoRewritings: malformed original graph headers.");
    auto &node = graph.ref_node()[i];
    std::size_t graph_attributes = 0;
    for (auto &attribute : node.ref_attribute()) {
      if (!attribute.has_g() && attribute.graphs().empty())
        continue;
      ++graph_attributes;
      const auto &expected = headers.node(i).attribute();
      const auto found = std::find_if(expected.begin(), expected.end(), [&](const auto &value) {
        return value.name() == attribute.name();
      });
      if (found == expected.end() || found->has_g() != attribute.has_g() ||
          found->graphs().size() != attribute.graphs().size())
        throw BuilderError("UndoRewritings: incompatible original subgraph structure.");
      if (attribute.has_g())
        RestoreGraphHeaders(*attribute.mutable_g(), found->g());
      for (std::size_t j = 0; j < attribute.graphs().size(); ++j)
        RestoreGraphHeaders(attribute.ref_graphs()[j], found->graphs(j));
    }
    if (graph_attributes != headers.node(i).attribute().size())
      throw BuilderError("UndoRewritings: missing original subgraph.");
  }
  GraphProto restored = GraphHeader(headers);
  restored.ref_node() = std::move(graph.ref_node());
  restored.ref_initializer() = std::move(graph.ref_initializer());
  restored.ref_extended_initializer() = std::move(graph.ref_extended_initializer());
  graph = std::move(restored);
}

template <typename Field, typename Positions>
Field SelectPositions(const Field &values, const Positions &positions) {
  Field result;
  std::unordered_set<std::size_t> seen;
  for (uint64_t encoded : positions) {
    const auto position = CheckedPosition(encoded);
    if (position >= values.size() || !seen.insert(position).second)
      throw BuilderError("Rewriting: invalid or duplicate inverse position.");
    result.add() = utils::CopyWithSharedTensorStorage(values[position]);
  }
  return result;
}

template <typename Field, typename Positions>
Field UndoEntries(const Field &current, const Positions &added_positions, const Field &added_values,
                  const Positions &removed_positions, const Field &removed_values,
                  uint64_t encoded_count, const PreparedInitializers *prepared = nullptr,
                  const std::vector<std::string> &path = {}) {
  const auto original_count = CheckedPosition(encoded_count);
  if (added_positions.size() != added_values.size() ||
      removed_positions.size() != removed_values.size() || removed_values.size() > original_count ||
      original_count - removed_values.size() >
          std::numeric_limits<std::size_t>::max() - added_values.size() ||
      current.size() != original_count - removed_values.size() + added_values.size())
    throw BuilderError("UndoRewritings: incomplete inverse payload or incompatible counts.");
  const auto expected = SelectPositions(current, added_positions);
  for (std::size_t i = 0; i < expected.size(); ++i) {
    auto actual = utils::CopyWithSharedTensorStorage(expected[i]);
    if (prepared != nullptr) {
      if constexpr (std::is_same_v<Field, utils::RepeatedProtoField<TensorProto>>) {
        const auto found = prepared->find(path);
        if (found != prepared->end() && found->second.count(actual.name().value()) != 0)
          ClearPreparedPayload(actual);
      } else if constexpr (std::is_same_v<Field, utils::RepeatedProtoField<NodeProto>>) {
        ProjectPreparedNode(actual, *prepared, path);
      }
    }
    std::string difference;
    if (!actual.Equals(added_values[i], &difference))
      throw BuilderError("UndoRewritings: replacement definition does not match: " + difference);
  }
  std::unordered_set<std::size_t> added;
  for (uint64_t position : added_positions)
    added.insert(CheckedPosition(position));
  std::unordered_map<std::size_t, std::size_t> removed;
  for (std::size_t i = 0; i < removed_positions.size(); ++i) {
    const auto position = CheckedPosition(removed_positions[i]);
    if (position >= original_count || !removed.emplace(position, i).second)
      throw BuilderError("UndoRewritings: invalid original position.");
  }
  Field result;
  std::size_t index = 0;
  for (std::size_t position = 0; position < original_count; ++position) {
    const auto found = removed.find(position);
    if (found != removed.end()) {
      result.add() = utils::CopyWithSharedTensorStorage(removed_values[found->second]);
    } else {
      while (index < current.size() && added.count(index) != 0)
        ++index;
      if (index == current.size())
        throw BuilderError("UndoRewritings: incomplete retained definitions.");
      result.add();
      result.get(result.size() - 1) = current.shared_at(index++);
    }
  }
  return result;
}

GraphProto *FindGraph(GraphProto &root, const utils::RepeatedStringField &path) {
  GraphProto *graph = &root;
  for (const auto &component : path) {
    GraphProto *found = nullptr;
    const auto visit = [&](GraphProto &child) {
      if (child.name().value() == component.value()) {
        if (found != nullptr)
          throw BuilderError("UndoRewritings: ambiguous subgraph path.");
        found = &child;
      }
    };
    for (auto &node : graph->ref_node())
      for (auto &attribute : node.ref_attribute()) {
        if (attribute.has_g())
          visit(*attribute.mutable_g());
        for (auto &child : attribute.ref_graphs())
          visit(child);
      }
    if (found == nullptr)
      throw BuilderError("UndoRewritings: unknown subgraph path.");
    graph = found;
  }
  return graph;
}

void RequireRewritingHashes(const RewritingProto &plan) {
  if (!plan.has_hash_before() || !plan.has_hash_after())
    throw BuilderError("RewritingProto: hash_before and hash_after are required; regenerate "
                       "the rewriting plan.");
}

using NodeMoveScope = std::pair<std::string, std::vector<std::string>>;

NodeMoveScope NodeMoveScopeKey(const MoveNodeProto &move) {
  std::vector<std::string> path;
  path.reserve(move.graph_path().size());
  for (const auto &component : move.graph_path())
    path.push_back(component.value());
  return {move.function_id().value(), std::move(path)};
}

std::vector<std::size_t>
MoveNodeOrder(std::size_t count, const std::vector<const MoveNodeProto *> &moves, bool inverse) {
  const auto empty = std::numeric_limits<std::size_t>::max();
  std::vector<std::size_t> order(count, empty);
  std::vector<bool> selected(count, false);
  for (const auto *move : moves) {
    if (!move->has_from_position() || !move->has_to_position())
      throw BuilderError("MoveNodeProto: from_position and to_position are required.");
    const auto from = CheckedPosition(inverse ? move->to_position() : move->from_position());
    const auto to = CheckedPosition(inverse ? move->from_position() : move->to_position());
    if (from >= count || to >= count)
      throw BuilderError("MoveNodeProto: node position is out of range.");
    if (selected[from] || order[to] != empty)
      throw BuilderError("MoveNodeProto: duplicate source or destination position.");
    selected[from] = true;
    order[to] = from;
  }
  std::size_t retained = 0;
  for (auto &position : order) {
    if (position != empty)
      continue;
    while (retained < count && selected[retained])
      ++retained;
    if (retained == count)
      throw BuilderError("MoveNodeProto: incomplete relocation permutation.");
    position = retained++;
  }
  return order;
}

utils::RepeatedProtoField<NodeProto> &MoveNodes(ModelProto &model, const MoveNodeProto &move) {
  auto *nodes = &model.mutable_graph()->ref_node();
  if (!move.function_id().empty()) {
    nodes = nullptr;
    for (auto &function : model.ref_functions())
      if (ShapesContext::LocalFunctionKey(function.domain(), function.name(),
                                          function.overload()) == move.function_id().value()) {
        if (nodes != nullptr)
          throw BuilderError("MoveNodeProto: ambiguous local function.");
        nodes = &function.ref_node();
      }
    if (nodes == nullptr)
      throw BuilderError("MoveNodeProto: unknown local function.");
  }
  for (const auto &component : move.graph_path()) {
    GraphProto *found = nullptr;
    const auto visit = [&](GraphProto &graph) {
      if (graph.name().value() != component.value())
        return;
      if (found != nullptr)
        throw BuilderError("MoveNodeProto: ambiguous subgraph path.");
      found = &graph;
    };
    for (auto &node : *nodes)
      for (auto &attribute : node.ref_attribute()) {
        if (attribute.has_g())
          visit(*attribute.mutable_g());
        for (auto &graph : attribute.ref_graphs())
          visit(graph);
      }
    if (found == nullptr)
      throw BuilderError("MoveNodeProto: unknown subgraph path.");
    nodes = &found->ref_node();
  }
  return *nodes;
}

void UndoNodeMoves(ModelProto &model, const utils::RepeatedProtoField<MoveNodeProto> &moves) {
  using Nodes = utils::RepeatedProtoField<NodeProto>;
  std::map<Nodes *, std::vector<const MoveNodeProto *>> groups;
  std::map<NodeMoveScope, Nodes *> scopes;
  for (const auto &move : moves) {
    const auto [scope, inserted] = scopes.emplace(NodeMoveScopeKey(move), nullptr);
    if (inserted)
      scope->second = &MoveNodes(model, move);
    groups[scope->second].push_back(&move);
  }
  std::vector<std::pair<Nodes *, std::vector<std::size_t>>> orders;
  for (const auto &[nodes, group] : groups)
    orders.emplace_back(nodes, MoveNodeOrder(nodes->size(), group, true));
  std::stable_sort(orders.begin(), orders.end(), [&](const auto &left, const auto &right) {
    return groups.at(left.first).front()->graph_path().size() >
           groups.at(right.first).front()->graph_path().size();
  });
  for (const auto &[nodes, order] : orders) {
    Nodes moved;
    moved.reserve(nodes->size());
    for (const auto position : order)
      moved.push_back(std::move((*nodes)[position]));
    *nodes = std::move(moved);
  }
}

// A Fenwick tree counts live entries before a fixed ordering rank.
class LiveRanks {
public:
  explicit LiveRanks(std::size_t size) : counts_(size + 1, 0) {}

  void Update(std::size_t rank, bool added) {
    for (std::size_t i = rank + 1; i < counts_.size(); i += i & (~i + 1)) {
      if (added)
        ++counts_[i];
      else
        --counts_[i];
    }
  }

  std::size_t Before(std::size_t rank) const {
    std::size_t count = 0;
    for (std::size_t i = rank; i != 0; i -= i & (~i + 1))
      count += counts_[i];
    return count;
  }

  std::size_t Find(std::size_t position) const {
    std::size_t rank = 0;
    for (std::size_t step = std::bit_floor(counts_.size() - 1); step != 0; step >>= 1) {
      const std::size_t next = rank + step;
      if (next < counts_.size() && counts_[next] <= position) {
        rank = next;
        position -= counts_[next];
      }
    }
    return rank;
  }

private:
  std::vector<std::size_t> counts_;
};

void OrderPreparationDependencies(std::vector<PendingReplacement> &replacements) {
  std::unordered_map<std::string, std::size_t> owners;
  for (std::size_t i = 0; i < replacements.size(); ++i) {
    const auto &rewrite = replacements[i].rewriting;
    for (const auto &literal : rewrite.added_initializers())
      owners.emplace(literal.name().value(), i);
    for (const auto &call : rewrite.initializer_calls())
      for (const auto &output : call.output())
        owners.emplace(output.value(), i);
  }
  std::vector<std::vector<std::size_t>> consumers(replacements.size());
  std::vector<std::size_t> dependencies(replacements.size(), 0);
  std::set<std::size_t> ready;
  for (std::size_t i = 0; i < replacements.size(); ++i) {
    std::unordered_set<std::size_t> producers;
    for (const auto &call : replacements[i].rewriting.initializer_calls()) {
      for (const auto &input : call.input()) {
        const auto producer = owners.find(input.value());
        if (producer != owners.end() && producer->second != i)
          producers.insert(producer->second);
      }
    }
    dependencies[i] = producers.size();
    for (std::size_t producer : producers)
      consumers[producer].push_back(i);
    if (producers.empty())
      ready.insert(i);
  }
  std::vector<PendingReplacement> ordered;
  ordered.reserve(replacements.size());
  while (!ready.empty()) {
    const std::size_t index = *ready.begin();
    ready.erase(ready.begin());
    ordered.push_back(std::move(replacements[index]));
    for (std::size_t consumer : consumers[index])
      if (--dependencies[consumer] == 0)
        ready.insert(consumer);
  }
  if (ordered.size() != replacements.size())
    throw BuilderError("GraphGraph::Optimize: cyclic initializer preparation dependencies.");
  replacements = std::move(ordered);
}

// Fixed slots reserve room for every batch addition. Independent edits only
// change live counts; dependency adjustments rewrite the affected slots.
class LiveNodeOrder {
public:
  LiveNodeOrder(std::vector<std::shared_ptr<NodeProto>> slots,
                const std::unordered_set<const NodeProto *> &originals)
      : slots_(std::move(slots)), counts_(slots_.size()) {
    for (std::size_t rank = 0; rank < slots_.size(); ++rank) {
      ranks_.emplace(slots_[rank].get(), rank);
      if (originals.count(slots_[rank].get()) != 0)
        Activate(slots_[rank].get());
    }
  }

  std::size_t Rank(const NodeProto *node) const { return ranks_.at(node); }
  std::size_t Position(const NodeProto *node) const { return counts_.Before(Rank(node)); }
  bool Contains(const NodeProto *node) const { return active_.count(node) != 0; }

  void Activate(const NodeProto *node) {
    const auto rank = Rank(node);
    if (!active_.insert(node).second)
      throw BuilderError("GraphGraph::Optimize: duplicate live batch node.");
    entries_.emplace(rank, slots_[rank]);
    counts_.Update(rank, true);
  }

  void Remove(const NodeProto *node) {
    if (active_.erase(node) == 0)
      throw BuilderError("GraphGraph::Optimize: missing live batch node.");
    const auto rank = Rank(node);
    entries_.erase(rank);
    counts_.Update(rank, false);
  }

  std::vector<std::shared_ptr<NodeProto>> Interval(std::size_t first, std::size_t last) const {
    std::vector<std::shared_ptr<NodeProto>> result;
    for (auto it = entries_.lower_bound(first); it != entries_.end() && it->first <= last; ++it)
      result.push_back(it->second);
    return result;
  }

  void ReplaceInterval(std::size_t first, const std::vector<std::shared_ptr<NodeProto>> &nodes) {
    auto it = entries_.lower_bound(first);
    for (const auto &node : nodes) {
      EXT_ENFORCE_INVALID(it != entries_.end(),
                          "GraphGraph::Optimize: replacement interval exceeds the live order.");
      const auto rank = it->first;
      slots_[rank] = node;
      ranks_[node.get()] = rank;
      it->second = node;
      ++it;
    }
  }

  utils::RepeatedProtoField<NodeProto> Materialize() const {
    utils::RepeatedProtoField<NodeProto> result;
    result.reserve(entries_.size());
    for (const auto &[rank, node] : entries_) {
      result.add();
      result.get(result.size() - 1) = node;
    }
    return result;
  }

private:
  std::vector<std::shared_ptr<NodeProto>> slots_;
  std::unordered_map<const NodeProto *, std::size_t> ranks_;
  std::unordered_set<const NodeProto *> active_;
  std::map<std::size_t, std::shared_ptr<NodeProto>> entries_;
  LiveRanks counts_;
};

// Rebases sequential coordinates without materializing the live graph per edit.
utils::RepeatedProtoField<NodeProto> NormalizeBatch(
    std::vector<PendingReplacement> &replacements,
    const utils::RepeatedProtoField<NodeProto> &original_nodes, std::size_t initializer_count,
    const std::unordered_set<std::string> &available,
    const std::function<std::vector<std::string>(const NodeProto &)> &node_references,
    const std::function<std::vector<std::size_t>(
        const utils::RepeatedProtoField<NodeProto> &, const std::unordered_set<std::string> &,
        const std::vector<std::vector<std::string>> &, const std::vector<bool> &)> &insert_nodes) {
  const std::size_t node_count = original_nodes.size();
  std::unordered_map<std::string, const NodeProto *> producers;
  std::unordered_map<std::string, std::vector<const NodeProto *>> consumers;
  std::unordered_map<const NodeProto *, std::vector<std::string>> references;
  const auto index_node = [&](const NodeProto &node) {
    references[&node] = node_references(node);
    for (const auto &input : references.at(&node))
      consumers[input].push_back(&node);
    for (const auto &output : node.output())
      if (!output.empty())
        producers[output.value()] = &node;
  };
  std::vector<uint64_t> initializer_positions;
  std::unordered_map<std::size_t, std::vector<std::shared_ptr<NodeProto>>> insertions;
  std::size_t total_nodes = node_count;
  for (std::size_t i = 0; i < replacements.size(); ++i) {
    const auto &replacement = replacements[i];
    if (replacement.position > node_count ||
        replacement.rewriting.added_nodes().size() >=
            std::numeric_limits<std::size_t>::max() - total_nodes) {
      throw BuilderError("GraphGraph::Optimize: invalid batch insertion size or position.");
    }
    total_nodes += replacement.rewriting.added_nodes().size();
    for (std::size_t added = 0; added < replacement.rewriting.added_nodes().size(); ++added)
      insertions[replacement.position].push_back(
          replacement.rewriting.added_nodes().shared_at(added));
    const auto &positions = replacement.rewriting.added_initializer_positions();
    initializer_positions.insert(initializer_positions.end(), positions.begin(), positions.end());
    const auto &computed = replacement.rewriting.computed_initializer_positions();
    initializer_positions.insert(initializer_positions.end(), computed.begin(), computed.end());
  }
  std::vector<std::shared_ptr<NodeProto>> slots;
  slots.reserve(total_nodes);
  std::unordered_set<const NodeProto *> originals;
  for (std::size_t index = 0; index <= node_count; ++index) {
    const auto additions = insertions.find(index);
    if (additions != insertions.end())
      slots.insert(slots.end(), additions->second.begin(), additions->second.end());
    if (index < node_count) {
      slots.push_back(original_nodes.shared_at(index));
      originals.insert(&original_nodes[index]);
      index_node(original_nodes[index]);
    }
  }
  LiveNodeOrder nodes(std::move(slots), originals);
  // Preparation order must not change the reserved insertion order at shared anchors.
  OrderPreparationDependencies(replacements);
  std::vector<bool> removed(node_count, false);
  std::sort(initializer_positions.begin(), initializer_positions.end());
  if (initializer_positions.size() > std::numeric_limits<std::size_t>::max() - initializer_count) {
    throw BuilderError("GraphGraph::Optimize: batch initializer count overflow.");
  }
  LiveRanks live_initializers(initializer_positions.size());
  const auto initializer_rank = [&](uint64_t position) {
    return static_cast<std::size_t>(
        std::lower_bound(initializer_positions.begin(), initializer_positions.end(), position) -
        initializer_positions.begin());
  };
  for (std::size_t i = 0; i < replacements.size(); ++i) {
    auto &rewrite = replacements[i].rewriting;
    const std::size_t added_node_count = rewrite.added_nodes().size();
    std::vector<std::size_t> matched_positions;
    std::vector<const NodeProto *> matched;
    std::unordered_set<std::string> changed_outputs;
    for (uint64_t &position : rewrite.ref_matched_nodes()) {
      const std::size_t original = CheckedPosition(position);
      if (original >= node_count || removed[original]) {
        throw BuilderError("GraphGraph::Optimize: overlapping batch matches.");
      }
      removed[original] = true;
      const NodeProto *node = &original_nodes[original];
      matched.push_back(node);
      position = nodes.Position(node);
      matched_positions.push_back(position);
      for (const auto &output : node->output())
        if (!output.empty()) {
          producers.erase(output.value());
          changed_outputs.insert(output.value());
        }
    }
    for (const auto *node : matched)
      nodes.Remove(node);
    std::vector<const NodeProto *> additions;
    for (const auto &node : rewrite.added_nodes())
      additions.push_back(&node);
    for (const auto *node : additions) {
      nodes.Activate(node);
      index_node(*node);
      for (const auto &output : node->output())
        if (!output.empty())
          changed_outputs.insert(output.value());
    }
    std::size_t first = total_nodes, last = 0;
    const auto check_reference = [&](const NodeProto *consumer, const std::string &input) {
      const auto producer = producers.find(input);
      if (producer == producers.end()) {
        if (available.count(input) == 0)
          throw BuilderError("GraphGraph::Optimize: unknown rewrite input '" + input + "'.");
      } else if (nodes.Rank(producer->second) >= nodes.Rank(consumer)) {
        first = std::min(first, nodes.Rank(consumer));
        last = std::max(last, nodes.Rank(producer->second));
      }
    };
    for (const auto &added : rewrite.added_nodes())
      for (const auto &input : references.at(&added))
        check_reference(&added, input);
    for (const auto &output : changed_outputs)
      for (const auto *consumer : consumers[output])
        if (nodes.Contains(consumer))
          check_reference(consumer, output);
    if (first < total_nodes) {
      utils::RepeatedProtoField<NodeProto> interval;
      std::vector<std::vector<std::string>> interval_references;
      std::vector<bool> interval_additions;
      std::unordered_set<const NodeProto *> added_nodes;
      for (const auto &node : rewrite.added_nodes())
        added_nodes.insert(&node);
      std::unordered_set<std::string> external;
      const auto previous = nodes.Interval(first, last);
      for (const auto &node : previous) {
        interval.add();
        interval.get(interval.size() - 1) = node;
        interval_references.push_back(references.at(node.get()));
        interval_additions.push_back(added_nodes.count(node.get()) != 0);
        for (const auto &input : references.at(node.get())) {
          const auto producer = producers.find(input);
          if (producer == producers.end() || nodes.Rank(producer->second) < first ||
              nodes.Rank(producer->second) > last)
            external.insert(input);
        }
      }
      const auto order = insert_nodes(interval, external, interval_references, interval_additions);
      EXT_ENFORCE_INVALID(order.size() == previous.size(),
                          "GraphGraph::Optimize: incomplete dependency insertion.");
      std::vector<std::shared_ptr<NodeProto>> ordered;
      std::vector<const NodeProto *> retained_before, retained_after;
      for (const auto &node : previous)
        if (added_nodes.count(node.get()) == 0)
          retained_before.push_back(node.get());
      for (const auto index : order) {
        ordered.push_back(previous[index]);
        if (added_nodes.count(previous[index].get()) == 0)
          retained_after.push_back(previous[index].get());
      }
      if (retained_before != retained_after) {
        std::sort(matched_positions.begin(), matched_positions.end());
        std::vector<std::size_t> added_ranks;
        for (const auto *node : additions)
          added_ranks.push_back(nodes.Rank(node));
        std::sort(added_ranks.begin(), added_ranks.end());
        std::size_t removed_before = 0;
        for (const auto &node : previous) {
          if (added_nodes.count(node.get()) != 0)
            continue;
          const auto added_before = static_cast<std::size_t>(
              std::lower_bound(added_ranks.begin(), added_ranks.end(), nodes.Rank(node.get())) -
              added_ranks.begin());
          auto position = nodes.Position(node.get()) - added_before;
          while (removed_before < matched_positions.size() &&
                 matched_positions[removed_before] <= position + removed_before)
            ++removed_before;
          position += removed_before;
          rewrite.add_matched_nodes(position);
          rewrite.ref_added_nodes().add();
          rewrite.ref_added_nodes().get(rewrite.added_nodes().size() - 1) = node;
        }
      }
      nodes.ReplaceInterval(first, ordered);
    }
    rewrite.clr_added_nodes_positions();
    for (const auto &added : rewrite.added_nodes()) {
      rewrite.add_added_nodes_positions(nodes.Position(&added));
    }
    // Cleanup moves live nodes; recorded retained nodes must own independent snapshots.
    for (std::size_t index = added_node_count; index < rewrite.added_nodes().size(); ++index) {
      rewrite.ref_added_nodes().get(index) =
          std::make_shared<NodeProto>(rewrite.added_nodes(index));
    }
    const auto final_positions = rewrite.added_initializer_positions();
    const auto computed_positions = rewrite.computed_initializer_positions();
    for (uint64_t position : final_positions)
      live_initializers.Update(initializer_rank(position), true);
    for (uint64_t position : computed_positions)
      live_initializers.Update(initializer_rank(position), true);
    for (std::size_t j = 0; j < final_positions.size(); ++j)
      rewrite.ref_added_initializer_positions()[j] =
          initializer_count + live_initializers.Before(initializer_rank(final_positions[j]));
    for (std::size_t j = 0; j < computed_positions.size(); ++j)
      rewrite.ref_computed_initializer_positions()[j] =
          initializer_count + live_initializers.Before(initializer_rank(computed_positions[j]));
  }
  return nodes.Materialize();
}

bool IsNodeOnlyRewrite(const LocalRewritingProto &rewrite) {
  return !rewrite.matched_nodes().empty() && rewrite.removed_initializers().empty() &&
         rewrite.removed_extended_initializers().empty() && rewrite.added_initializers().empty() &&
         rewrite.added_initializer_positions().empty() && rewrite.initializer_calls().empty() &&
         rewrite.computed_initializer_positions().empty();
}

bool SameGraphPath(const LocalRewritingProto &left, const LocalRewritingProto &right) {
  return left.graph_path().size() == right.graph_path().size() &&
         std::equal(left.graph_path().begin(), left.graph_path().end(), right.graph_path().begin());
}

bool HasNestedGraph(const NodeProto &node) {
  return std::any_of(node.attribute().begin(), node.attribute().end(), [](const auto &attribute) {
    return attribute.has_g() || !attribute.graphs().empty() ||
           attribute.type() == AttributeProto::GRAPH ||
           attribute.type() == AttributeProto::GRAPHS || attribute.name().value().ends_with("_ref");
  });
}

// Replay batches preserve input/output dependencies. Undo capture also batches
// cardinality-changing edits already applied by the optimizer.
// Buckets precede original nodes; live counts translate sequential coordinates.
class RewritingNodeBatch {
public:
  explicit RewritingNodeBatch(const utils::RepeatedProtoField<NodeProto> &nodes)
      : nodes_(nodes), removed_(nodes.size(), false), added_(nodes.size() + 1),
        live_(nodes.size() + 1) {
    for (std::size_t i = 0; i < removed_.size(); ++i)
      live_.Update(i, true);
  }

  bool Append(const LocalRewritingProto &rewrite, UndoState::Edit *inverse = nullptr) {
    if (!IsNodeOnlyRewrite(rewrite) ||
        rewrite.added_nodes().size() != rewrite.added_nodes_positions().size())
      return false;
    const std::size_t node_count = live_.Before(added_.size());
    std::vector<std::size_t> originals;
    utils::RepeatedProtoField<NodeProto> removed_nodes;
    std::unordered_set<const NodeProto *> matched;
    std::size_t insertion_position = node_count;
    for (uint64_t encoded : rewrite.matched_nodes()) {
      const std::size_t position = CheckedPosition(encoded);
      if (position >= node_count)
        return false;
      const std::size_t original = live_.Find(position);
      if (position - live_.Before(original) < added_[original].size() ||
          original == removed_.size() || removed_[original] ||
          !matched.insert(&nodes_[original]).second)
        return false;
      if (HasNestedGraph(nodes_[original]))
        return false;
      originals.push_back(original);
      if (inverse != nullptr)
        removed_nodes.push_back(utils::CopyWithSharedTensorStorage(nodes_[original]));
      insertion_position = std::min(insertion_position, position);
    }
    std::vector<std::pair<std::size_t, const NodeProto *>> additions;
    for (std::size_t i = 0; i < rewrite.added_nodes().size(); ++i)
      additions.emplace_back(CheckedPosition(rewrite.added_nodes_positions(i)),
                             &rewrite.added_nodes(i));
    std::sort(additions.begin(), additions.end(),
              [](const auto &left, const auto &right) { return left.first < right.first; });
    if (additions.size() >
        std::numeric_limits<std::size_t>::max() - (node_count - originals.size()))
      throw BuilderError("ApplyRewriting: batch node count overflow.");
    for (std::size_t i = 0; i < additions.size(); ++i) {
      if (additions[i].first != insertion_position + i || HasNestedGraph(*additions[i].second))
        return false;
    }
    if (inverse == nullptr) {
      if (originals.size() != additions.size())
        return false;
      std::sort(originals.begin(), originals.end());
      for (std::size_t i = 0; i < originals.size(); ++i) {
        const auto &original = nodes_[originals[i]];
        const auto &replacement = *additions[i].second;
        if (!std::equal(original.input().begin(), original.input().end(),
                        replacement.input().begin(), replacement.input().end()) ||
            !std::equal(original.output().begin(), original.output().end(),
                        replacement.output().begin(), replacement.output().end()))
          return false;
      }
    }
    for (std::size_t original : originals) {
      removed_[original] = true;
      live_.Update(original, false);
    }
    bool committed = false;
    ScopeExit restore([&]() noexcept {
      if (!committed) {
        for (std::size_t original : originals) {
          removed_[original] = false;
          live_.Update(original, true);
        }
      }
    });
    const std::size_t remaining = node_count - originals.size();
    const std::size_t anchor =
        insertion_position == remaining ? removed_.size() : live_.Find(insertion_position);
    if (insertion_position - live_.Before(anchor) != added_[anchor].size())
      return false;
    added_[anchor].reserve(added_[anchor].size() + additions.size());
    for (const auto &[position, node] : additions) {
      (void)position;
      added_[anchor].push_back(node);
      live_.Update(anchor, true);
    }
    if (inverse != nullptr) {
      inverse->node_count = node_count;
      inverse->before.ref_node() = std::move(removed_nodes);
    }
    committed = true;
    return true;
  }

  LocalRewritingProto Rewriting() const {
    LocalRewritingProto rewrite;
    std::size_t position = 0;
    for (std::size_t original = 0; original < added_.size(); ++original) {
      for (const NodeProto *node : added_[original]) {
        rewrite.ref_added_nodes().push_back(utils::CopyWithSharedTensorStorage(*node));
        rewrite.add_added_nodes_positions(position++);
      }
      if (original < removed_.size()) {
        if (removed_[original])
          rewrite.add_matched_nodes(original);
        else
          ++position;
      }
    }
    return rewrite;
  }

private:
  const utils::RepeatedProtoField<NodeProto> &nodes_;
  std::vector<bool> removed_;
  std::vector<std::vector<const NodeProto *>> added_;
  LiveRanks live_;
};

void CaptureInversePlan(const RewritingProto &plan, UndoState &undo, GraphProto &canonical) {
  if (undo.edits.size() != plan.rewrites().size())
    throw BuilderError("Optimize: incomplete in-memory undo capture.");
  std::size_t index = 0;
  while (index < plan.rewrites().size()) {
    const auto &rewrite = plan.rewrites(index);
    auto &inverse = undo.edits[index];
    GraphProto &graph = *FindGraph(canonical, rewrite.graph_path());
    const auto capture_counts = [&](UndoState::Edit &edit) {
      edit.initializer_count = graph.initializer().size();
      edit.extended_initializer_count = graph.extended_initializer().size();
    };
    RewritingNodeBatch batch(graph.node());
    std::size_t end = index;
    while (end < plan.rewrites().size()) {
      const auto &edit = plan.rewrites(end);
      auto &captured = undo.edits[end];
      if (!SameGraphPath(rewrite, edit) ||
          captured.after.node().size() != edit.added_nodes().size() ||
          !batch.Append(edit, &captured))
        break;
      capture_counts(captured);
      ++end;
    }
    if (end != index) {
      // Capture independent edits in live coordinates and materialize their combined edit once.
      const auto combined = batch.Rewriting();
      const auto removed = SelectPositions(graph.node(), combined.matched_nodes());
      graph.ref_node() =
          UndoEntries(graph.node(), combined.matched_nodes(), removed,
                      combined.added_nodes_positions(), combined.added_nodes(),
                      graph.node().size() - removed.size() + combined.added_nodes().size());
      index = end;
      continue;
    }
    inverse.node_count = graph.node().size();
    capture_counts(inverse);
    auto &before = inverse.before;
    before.ref_node() = SelectPositions(graph.node(), rewrite.matched_nodes());
    before.ref_initializer() = SelectPositions(graph.initializer(), rewrite.removed_initializers());
    before.ref_extended_initializer() =
        SelectPositions(graph.extended_initializer(), rewrite.removed_extended_initializers());
    auto &after = inverse.after;
    if (after.node().size() != rewrite.added_nodes().size())
      throw BuilderError("Optimize: incomplete materialized replacement definitions.");
    if (rewrite.initializer_calls().empty())
      after.ref_initializer() = utils::CopyWithSharedTensorStorage(rewrite.added_initializers());
    graph.ref_node() = UndoEntries(
        graph.node(), rewrite.matched_nodes(), before.node(), rewrite.added_nodes_positions(),
        after.node(), graph.node().size() - before.node().size() + after.node().size());
    if (!rewrite.removed_initializers().empty() || !after.initializer().empty()) {
      auto positions = rewrite.added_initializer_positions();
      for (auto position : rewrite.computed_initializer_positions())
        positions.push_back(position);
      graph.ref_initializer() = UndoEntries(
          graph.initializer(), rewrite.removed_initializers(), before.initializer(), positions,
          after.initializer(),
          graph.initializer().size() - before.initializer().size() + after.initializer().size());
    }
    if (!rewrite.removed_extended_initializers().empty()) {
      utils::RepeatedField<uint64_t> none;
      utils::RepeatedProtoField<ExtendedInitializerProto> no_values;
      graph.ref_extended_initializer() =
          UndoEntries(graph.extended_initializer(), rewrite.removed_extended_initializers(),
                      before.extended_initializer(), none, no_values,
                      graph.extended_initializer().size() - before.extended_initializer().size());
    }
    ++index;
  }
}

std::size_t UndoNodeBatch(GraphProto &graph, const RewritingProto &plan, const UndoState &undo,
                          std::size_t end) {
  const auto &last = plan.rewrites(end - 1);
  if (!IsNodeOnlyRewrite(last))
    return end;
  RewritingNodeBatch batch(graph.node());
  std::vector<LocalRewritingProto> reversed;
  std::size_t begin = end;
  while (begin != 0) {
    const auto &rewrite = plan.rewrites(begin - 1);
    const auto &inverse = undo.edits[begin - 1];
    if (!SameGraphPath(last, rewrite) || !IsNodeOnlyRewrite(rewrite))
      break;
    if (!GraphHeader(inverse.before).Equals(GraphProto{}) ||
        !GraphHeader(inverse.after).Equals(GraphProto{}) || !inverse.before.initializer().empty() ||
        !inverse.after.initializer().empty() || !inverse.before.extended_initializer().empty() ||
        !inverse.after.extended_initializer().empty() ||
        graph.initializer().size() != inverse.initializer_count ||
        graph.extended_initializer().size() != inverse.extended_initializer_count)
      throw BuilderError("UndoRewritings: incompatible node-only undo capture.");
    auto &reverse = reversed.emplace_back();
    reverse.ref_matched_nodes() = rewrite.added_nodes_positions();
    reverse.ref_added_nodes() = utils::CopyWithSharedTensorStorage(inverse.before.node());
    reverse.ref_added_nodes_positions() = rewrite.matched_nodes();
    UndoState::Edit displaced;
    if (!batch.Append(reverse, &displaced))
      break;
    if (displaced.before.node().size() != inverse.after.node().size() ||
        displaced.node_count - displaced.before.node().size() + inverse.before.node().size() !=
            inverse.node_count)
      throw BuilderError("UndoRewritings: incompatible node-only undo counts.");
    for (std::size_t i = 0; i < displaced.before.node().size(); ++i)
      if (!displaced.before.node(i).Equals(inverse.after.node(i)))
        throw BuilderError("UndoRewritings: replacement definition does not match.");
    --begin;
  }
  if (begin != end) {
    const auto combined = batch.Rewriting();
    const auto removed = SelectPositions(graph.node(), combined.matched_nodes());
    graph.ref_node() = UndoEntries(graph.node(), combined.matched_nodes(), removed,
                                   combined.added_nodes_positions(), combined.added_nodes(),
                                   undo.edits[begin].node_count);
  }
  return begin;
}

int64_t ElapsedNanoseconds(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() -
                                                              start)
      .count();
}

void RecordNoMatch(PatternOptimizationStatistics &statistics, std::string_view source_file,
                   std::uint_least32_t source_line, std::string_view reason,
                   std::size_t occurrences = 1) {
  const auto existing = std::find_if(statistics.no_matches.begin(), statistics.no_matches.end(),
                                     [&](const PatternNoMatchStatistics &candidate) {
                                       return candidate.source_file == source_file &&
                                              candidate.source_line == source_line &&
                                              candidate.reason == reason;
                                     });
  if (existing != statistics.no_matches.end()) {
    existing->occurrences += occurrences;
    return;
  }
  statistics.no_matches.push_back(
      {std::string(source_file), source_line, std::string(reason), occurrences});
}

} // namespace

GraphGraph::GraphGraph(GraphBuilder &builder)
    : GraphGraph(builder, CreateRegisteredPatterns(symbolic::Device::kUndefined)) {}

GraphGraph::GraphGraph(GraphBuilder &builder,
                       std::vector<std::unique_ptr<PatternOptimization>> patterns,
                       DoNotRemovePredicate do_not_remove)
    : builder_(builder), do_not_remove_(std::move(do_not_remove)) {
  patterns_.reserve(patterns.size());
  for (std::unique_ptr<PatternOptimization> &pattern : patterns) {
    if (pattern == nullptr) {
      throw BuilderError("GraphGraph: a pattern must not be null.");
    }
    if (pattern->Name().empty()) {
      throw BuilderError("GraphGraph: a pattern must have a stable diagnostic name.");
    }
    patterns_.push_back(std::move(pattern));
  }
  std::stable_sort(patterns_.begin(), patterns_.end(), [](const auto &left, const auto &right) {
    return left->priority < right->priority;
  });
  Rebuild();
}

GraphGraph::GraphGraph(GraphBuilder &builder,
                       std::vector<std::shared_ptr<PatternOptimization>> patterns)
    : builder_(builder), patterns_(std::move(patterns)) {
  for (const std::shared_ptr<PatternOptimization> &pattern : patterns_) {
    if (pattern == nullptr) {
      throw BuilderError("GraphGraph: a pattern must not be null.");
    }
    if (pattern->Name().empty()) {
      throw BuilderError("GraphGraph: a pattern must have a stable diagnostic name.");
    }
  }
  std::stable_sort(patterns_.begin(), patterns_.end(), [](const auto &left, const auto &right) {
    return left->priority < right->priority;
  });
  Rebuild();
}

GraphGraph::GraphGraph(GraphBuilder &builder,
                       const std::vector<std::shared_ptr<PatternOptimization>> &patterns,
                       DoNotRemovePredicate do_not_remove, const GraphGraph *parent_graph,
                       std::size_t parent_position_limit,
                       const OriginalFunctions *original_functions)
    : builder_(builder), patterns_(patterns), do_not_remove_(std::move(do_not_remove)),
      parent_graph_(parent_graph), parent_position_limit_(parent_position_limit),
      original_functions_(original_functions) {
  if (parent_graph_ != nullptr && builder_.device() == symbolic::Device::kUndefined)
    builder_.set_device(parent_graph_->builder_.device());
  Rebuild();
}

const FunctionProto *GraphGraph::FunctionBeforeOptimization(const std::string &domain,
                                                            const std::string &name,
                                                            const std::string &overload) const {
  if (original_functions_ == nullptr)
    return nullptr;
  const auto found =
      original_functions_->find(ShapesContext::LocalFunctionKey(domain, name, overload));
  return found == original_functions_->end() ? nullptr : found->second;
}

void GraphGraph::SetTargetDevice(symbolic::Device device) {
  if (device != symbolic::Device::kCPU && !symbolic::IsGPU(device))
    throw std::invalid_argument("Pattern selection requires a concrete device.");
  std::vector<GraphBuilder *> builders{&builder_};
  for (size_t index = 0; index < builders.size(); ++index) {
    const auto &builder = *builders[index];
    if (builder.device() != symbolic::Device::kUndefined && builder.device() != device)
      throw std::invalid_argument("Pattern device conflicts with builder device in '" +
                                  builder.name() + "'.");
    for (const auto &subgraph : builder.subgraphs_)
      builders.push_back(subgraph.get());
    for (const auto &function : builder.local_functions_)
      builders.push_back(function.get());
  }
  for (auto *builder : builders)
    builder->set_device(device);
}

const NodeProto *GraphGraph::FirstPatternCandidate() const { return first_pattern_candidate_; }

void GraphGraph::Rebuild() {
  first_pattern_candidate_ = nullptr;
  predecessors_.clear();
  successors_.clear();
  positions_.clear();
  output_names_.clear();
  subgraph_captured_.clear();
  initializers_.clear();
  computed_constants_.clear();
  materialized_constants_.clear();

  std::unordered_set<std::string> input_names;
  for (const ValueInfoProto &input : builder_.Inputs()) {
    input_names.insert(input.name().value());
  }
  for (const TensorProto &initializer : builder_.Initializers()) {
    if (!input_names.count(initializer.name().value())) {
      initializers_.emplace(initializer.name().value(), &initializer);
    }
  }
  for (const ValueInfoProto &output : builder_.Outputs()) {
    output_names_.insert(output.name().value());
  }

  const utils::RepeatedProtoField<NodeProto> &nodes = builder_.Nodes();
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const NodeProto &node = nodes[i];
    if (first_pattern_candidate_ == nullptr && !HasUnresolvedAttributeReferences(node))
      first_pattern_candidate_ = &node;
    positions_.emplace(&node, i);
    for (std::size_t o = 0; o < node.output().size(); ++o) {
      std::string name(node.output(static_cast<std::size_t>(o)));
      if (!name.empty()) {
        predecessors_[std::move(name)] = &node;
      }
    }
  }
  RebuildSuccessors();
}

std::size_t GraphGraph::Canonicalize(bool move_shape_and_size_nodes) {
  bool reference_changed = false;
  return CanonicalizeImpl(reference_changed, move_shape_and_size_nodes);
}

std::size_t GraphGraph::CanonicalizeImpl(bool &reference_changed, bool move_shape_and_size_nodes,
                                         const std::unordered_set<std::string> &keep_names) {
  std::size_t removed = 0;
  const auto original_nodes = utils::CopyWithSharedTensorStorage(builder_.nodes_);
  GraphBuilder::InitializerContentIndex inherited;
  std::vector<const EncodedValueProto *> encoded_inherited;
  std::unordered_set<std::string> inherited_names;
  if (!builder_.is_local_function_)
    for (auto *parent = builder_.parent_; parent != nullptr; parent = parent->parent_) {
      const auto visible = [&](const std::string &name) {
        return builder_.inherited_names_.count(name) != 0 && inherited_names.insert(name).second &&
               std::none_of(parent->inputs_.begin(), parent->inputs_.end(),
                            [&](const auto &input) { return input.name() == name; });
      };
      for (const auto &initializer : parent->initializers_)
        if (visible(initializer.name().value()))
          inherited[initializer.ContentHash(false)].push_back(&initializer);
      for (const auto &initializer : parent->extended_initializers_)
        if (initializer.has_encoded_value() && visible(initializer.name().value()))
          encoded_inherited.push_back(&initializer.encoded_value());
      if (parent->is_local_function_)
        break;
    }
  std::vector<std::string> original_initializers;
  for (const auto &initializer : builder_.initializers_)
    original_initializers.push_back(initializer.name().value());
  for (const auto &initializer : builder_.extended_initializers_)
    original_initializers.push_back(initializer.name().value());
  std::unordered_set<std::string> affected;
  std::size_t iteration, local_removed = 0;
  const auto cleanup = [&](const auto &run) {
    std::unordered_map<std::string, std::string> renames;
    const auto count = run(renames);
    for (const auto &[source, target] : renames) {
      affected.insert(source);
      affected.insert(target);
    }
    return count;
  };
  do {
    iteration = cleanup([&](auto &renames) {
      return builder_.RemoveDuplicateNodesImpl(false, &renames, keep_names);
    });
    iteration += cleanup([&](auto &renames) {
      return builder_.RemoveIdentityNodesImpl(false, &renames, keep_names);
    });
    iteration += cleanup([&](auto &renames) {
      return builder_.DeduplicateInitializers(inherited, false, &renames, encoded_inherited,
                                              keep_names);
    });
    local_removed += iteration;
  } while (iteration != 0);
  const auto value_info_count = builder_.value_infos_.size();
  builder_.PruneValueInfos();
  reference_changed |= local_removed != 0 || builder_.value_infos_.size() != value_info_count;
  if (local_removed != 0) {
    std::unordered_map<std::string, std::size_t> originals;
    for (std::size_t i = 0; i < original_nodes.size(); ++i)
      for (const auto &output : original_nodes[i].output())
        if (!output.empty())
          originals.emplace(output.value(), i);
    std::vector<std::size_t> indices;
    std::unordered_set<std::size_t> retained;
    for (const auto &node : builder_.nodes_) {
      const auto output = std::find_if(node.output().begin(), node.output().end(),
                                       [](const auto &value) { return !value.empty(); });
      if (output == node.output().end())
        throw BuilderError("Canonicalize: a node must produce a named value.");
      const auto index = originals.at(output->value());
      indices.push_back(index);
      retained.insert(index);
      if (!node.Equals(original_nodes[index]))
        for (const auto &name : node.output())
          if (!name.empty())
            affected.insert(name.value());
    }
    for (std::size_t i = 0; i < original_nodes.size(); ++i)
      if (retained.count(i) == 0) {
        builder_.compute_.Shapes().RemoveNodeConstraints(original_nodes[i]);
        for (const auto &output : original_nodes[i].output())
          if (!output.empty()) {
            affected.insert(output.value());
            builder_.compute_.Shapes().Remove(output.value());
          }
      }
    std::unordered_set<std::string> initializers;
    for (const auto &initializer : builder_.initializers_)
      initializers.insert(initializer.name().value());
    for (const auto &initializer : builder_.extended_initializers_)
      initializers.insert(initializer.name().value());
    for (const auto &name : original_initializers)
      if (initializers.count(name) == 0) {
        affected.insert(name);
        builder_.compute_.RemoveValue(name);
        builder_.compute_.Shapes().Remove(name);
      }
    builder_.RefreshAfterRewriting(indices, std::move(affected));
  }
  for (const auto &function : builder_.local_functions_) {
    GraphGraph child(*function, patterns_);
    removed += child.CanonicalizeImpl(reference_changed, move_shape_and_size_nodes);
  }
  for (const auto &subgraph : builder_.subgraphs_) {
    GraphGraph child(*subgraph, patterns_);
    removed += child.CanonicalizeImpl(reference_changed, move_shape_and_size_nodes);
  }
  if (move_shape_and_size_nodes)
    reference_changed |= builder_.MoveShapeAndSizeNodesImpl(false) != 0;
  computed_constants_.clear();
  Rebuild();
  return removed + local_removed;
}

RewritingProto GraphGraph::Optimize(int max_iter, OptimizationReport *report,
                                    const ConstantFoldingOptions &folding_options,
                                    bool remove_unused, const OptimizationCallback &callback,
                                    bool parallel, bool canonicalize,
                                    bool move_shape_and_size_nodes,
                                    const std::vector<std::string> &keep_names) {
  if (max_iter < -1)
    throw BuilderError("GraphGraph::Optimize: max_iter must be at least -1.");
  std::unordered_set<std::string> kept_values(keep_names.begin(), keep_names.end());
  kept_values.erase("");
  int64_t canonicalization_time_ns = 0;
  if (canonicalize) {
    const auto start = std::chrono::steady_clock::now();
    bool reference_changed = false;
    CanonicalizeImpl(reference_changed, false, kept_values);
    canonicalization_time_ns = ElapsedNanoseconds(start);
  }
  GraphBuilder *root = &builder_;
  while (root->parent_ != nullptr)
    root = root->parent_;
  GraphProto canonical;
  if (&builder_ == root)
    canonical = root->BuildGraph();
  const uint64_t hash_before = builder_.RewritingHash();
  const auto original_struct_types = root->Shapes().StructTypes();
  const auto original_opsets = root->opsets_;
  auto undo = std::make_shared<UndoState>();
  if (&builder_ == root)
    undo->original_rewritings = utils::CopyWithSharedTensorStorage(root->rewritings_);
  if (&builder_ == root) {
    const auto capture_devices = [&](const auto &self,
                                     const GraphBuilder &scope) -> UndoState::ScopeDevices {
      UndoState::ScopeDevices devices;
      devices.device = scope.device_;
      devices.value_devices = scope.declared_devices_;
      devices.tags = scope.compute_.CaptureTagState();
      if (scope.is_local_function_)
        for (const auto &initializer : scope.initializers_)
          devices.initializer_names.push_back(initializer.name().value());
      for (const auto &subgraph : scope.subgraphs_)
        devices.subgraphs.emplace(subgraph->name_, self(self, *subgraph));
      for (const auto &function : scope.local_functions_) {
        auto targets = self(self, *function);
        const FunctionKey key{RewriteDomain(function->function_domain_), function->name_,
                              function->function_template_.overload().value()};
        const auto [found, inserted] = undo->function_devices.emplace(key, targets);
        if (!inserted && found->second != targets)
          throw BuilderError("Optimize: conflicting device targets for exported function '" +
                             function->name_ + "'.");
      }
      return devices;
    };
    undo->devices = capture_devices(capture_devices, *root);
  }
  RewritingProto collection;
  const auto capture_functions =
      [&](const auto &self, const GraphBuilder &scope,
          utils::RepeatedProtoField<FunctionProto> &functions,
          const utils::RepeatedProtoField<FunctionProto> *originals) -> void {
    for (const auto &function : scope.local_functions_) {
      FunctionProto definition = function->BuildFunction(function->function_domain_);
      auto existing =
          std::find_if(functions.begin(), functions.end(), [&](const FunctionProto &candidate) {
            return Identity(candidate) == Identity(definition);
          });
      if (existing == functions.end()) {
        functions.push_back(std::move(definition));
      } else if (!existing->Equals(definition)) {
        if (originals == nullptr) {
          MergeFunction(functions, definition);
        } else {
          const auto original =
              std::find_if(originals->begin(), originals->end(), [&](const auto &candidate) {
                return Identity(candidate) == Identity(definition);
              });
          if (original == originals->end()) {
            MergeFunction(functions, definition);
          } else if (existing->Equals(*original)) {
            *existing = std::move(definition);
          } else {
            MergeFunction(functions, definition);
          }
        }
      }
      self(self, *function, functions, originals);
    }
    for (const auto &subgraph : scope.subgraphs_)
      self(self, *subgraph, functions, originals);
  };
  capture_functions(capture_functions, *root, collection.ref_added_functions(), nullptr);
  auto original_definitions = builder_.DependencyOrderFunctions(
      utils::CopyWithSharedTensorStorage(collection.added_functions()));
  FunctionIndex original_function_index;
  OriginalFunctions original_functions_by_key;
  for (const auto &function : original_definitions) {
    original_function_index.emplace(Identity(function), &function);
    original_functions_by_key.emplace(
        ShapesContext::LocalFunctionKey(function.domain(), function.name(), function.overload()),
        &function);
  }
  const std::size_t original_functions = collection.added_functions().size();
  struct OriginalFunctionsScope {
    const OriginalFunctions *&slot;
    const OriginalFunctions *previous;
    ~OriginalFunctionsScope() { slot = previous; }
  } original_functions_scope{original_functions_, original_functions_};
  original_functions_ = &original_functions_by_key;
  const auto function_only_callers = FunctionOnlyCallers(*root, original_definitions);
  auto result = OptimizeImpl(max_iter, report, {}, folding_options, remove_unused, collection,
                             *undo, callback, parallel, function_only_callers, true, kept_values);
  if (report != nullptr)
    report->cleanup_time_ns += canonicalization_time_ns;
  utils::RepeatedProtoField<FunctionProto> optimized_functions;
  capture_functions(capture_functions, *root, optimized_functions, &original_definitions);
  for (const auto &function : optimized_functions) {
    const auto original = original_function_index.find(Identity(function));
    if (original == original_function_index.end()) {
      MergeFunction(collection.ref_added_functions(), function);
    } else if (!original->second->Equals(function)) {
      collection.ref_added_functions().push_back(utils::CopyWithSharedTensorStorage(function));
      result.add_replaced_function_ids(
          ShapesContext::LocalFunctionKey(function.domain(), function.name(), function.overload()));
    }
  }
  FunctionIndex functions;
  for (const auto &function : collection.added_functions())
    functions[Identity(function)] = &function;
  for (const auto &rewrite : result.rewrites()) {
    for (const auto &call : rewrite.initializer_calls()) {
      for (const auto &node : functions.at(Identity(call))->node()) {
        if (functions.count(Identity(node)) != 0 && !HasPreparationKernel(node))
          throw BuilderError("GraphGraph::Optimize: a later function overrides a captured "
                             "initializer operation '" +
                             node.op_type().value() + "'.");
      }
    }
  }
  utils::RepeatedProtoField<OperatorSetIdProto> graph_imports;
  const auto capture_imports = [&](const auto &self, const GraphBuilder &scope) -> void {
    for (const auto &[domain, version] : scope.opsets_) {
      OperatorSetIdProto opset;
      opset.set_domain(domain);
      opset.set_version(version);
      MergeImport(graph_imports, opset);
    }
    for (const auto &subgraph : scope.subgraphs_)
      self(self, *subgraph);
  };
  capture_imports(capture_imports, *root);
  for (const auto &opset : graph_imports) {
    const std::string domain = RewriteDomain(opset.domain().value());
    const int64_t version = opset.version();
    const auto previous = original_opsets.find(domain);
    if (previous != original_opsets.end()) {
      if (previous->second != version)
        throw BuilderError("GraphGraph::Optimize: a rewrite changed an existing opset.");
      continue;
    }
    MergeImport(collection.ref_required_opset_imports(), opset);
  }
  for (const auto &opset : collection.required_opset_imports())
    MergeImport(graph_imports, opset);
  for (std::size_t i = 0; i < original_functions; ++i)
    collection.ref_added_functions().erase(collection.ref_added_functions().begin());
  result.ref_added_functions() =
      builder_.DependencyOrderFunctions(std::move(collection.ref_added_functions()));
  result.ref_required_opset_imports() = std::move(collection.ref_required_opset_imports());
  if (&builder_ == root) {
    undo->original_graph_headers = GraphHeaders(canonical);
    CaptureInversePlan(result, *undo, canonical);
    undo->original_functions = std::move(original_definitions);
    for (const auto &[domain, version] : original_opsets) {
      auto &opset = undo->original_opsets.add();
      opset.set_domain(domain);
      opset.set_version(version);
    }
    undo->original_struct_types = original_struct_types;
    const auto prepared = PreparationOutputs(result);
    for (std::size_t i = 0; i < result.rewrites().size(); ++i) {
      const auto &rewrite = result.rewrites(i);
      std::vector<std::string> path;
      for (const auto &component : rewrite.graph_path())
        path.push_back(component.value());
      ProjectPreparedGraph(undo->edits[i].before, prepared, path);
      ProjectPreparedGraph(undo->edits[i].after, prepared, path);
    }
  }
  // Replay retains model-scoped source functions and imports preparation helpers.
  for (const auto &opset : result.required_opset_imports())
    root->SetOpsetVersion(RewriteDomain(opset.domain().value()), static_cast<int>(opset.version()));
  std::set<FunctionKey> owned_functions;
  const auto collect_owned = [&](const auto &self, const GraphBuilder &scope) -> void {
    for (const auto &function : scope.local_functions_) {
      owned_functions.emplace(RewriteDomain(function->function_domain_), function->name_,
                              function->function_template_.overload().value());
      self(self, *function);
    }
    for (const auto &subgraph : scope.subgraphs_)
      self(self, *subgraph);
  };
  collect_owned(collect_owned, *root);
  const auto retain_function = [&](const FunctionProto &function) {
    if (owned_functions.insert(Identity(function)).second)
      root->ImportLocalFunction(function);
  };
  for (const auto &function : result.added_functions())
    retain_function(function);
  const auto &retained_functions =
      &builder_ == root ? undo->original_functions : original_definitions;
  for (const auto &function : retained_functions)
    retain_function(function);
  result.set_hash_before(hash_before);
  if (move_shape_and_size_nodes) {
    const auto start = std::chrono::steady_clock::now();
    std::size_t moved = 0;
    std::set<std::string> recorded_functions;
    const auto relocate = [&](const auto &self, GraphBuilder &scope,
                              const std::vector<std::string> &path, const std::string &function_id,
                              bool exported_graph, bool record) -> void {
      std::unordered_set<const GraphBuilder *> referenced;
      for (const auto &node : scope.nodes_)
        for (const auto *subgraph : scope.ReferencedSubgraphs(node))
          referenced.insert(subgraph);
      for (const auto &subgraph : scope.subgraphs_) {
        auto child_path = path;
        child_path.push_back(subgraph->name_);
        const bool exported = exported_graph && referenced.count(subgraph.get()) != 0;
        self(self, *subgraph, child_path, function_id, exported, record && exported);
      }
      for (const auto &function : scope.local_functions_) {
        const auto identity = ShapesContext::LocalFunctionKey(
            function->function_domain_, function->name_, function->function_template_.overload());
        self(self, *function, {}, identity, true, recorded_functions.insert(identity).second);
      }
      if (!exported_graph)
        return;
      std::vector<std::size_t> order;
      std::vector<bool> readers;
      const auto local_moved = scope.MoveShapeAndSizeNodesImpl(false, &order, &readers);
      moved += local_moved;
      if (local_moved == 0 || !record)
        return;
      const auto prefix = scope.is_local_function_ ? scope.initializers_.size() : 0;
      for (std::size_t position = 0; position < order.size(); ++position) {
        if (!readers[order[position]])
          continue;
        auto &move = *result.add_moved_nodes();
        move.set_from_position(order[position] + prefix);
        move.set_to_position(position + prefix);
        for (const auto &component : path)
          move.add_graph_path(component);
        if (!function_id.empty())
          move.set_function_id(function_id);
      }
    };
    relocate(relocate, builder_, {}, "", true, true);
    if (moved != 0)
      Rebuild();
    if (report != nullptr) {
      report->moved_shape_and_size_nodes = moved;
      report->move_shape_and_size_time_ns = ElapsedNanoseconds(start);
    }
  }
  result.set_hash_after(builder_.RewritingHash());
  if (&builder_ == root) {
    undo->plan = utils::CopyWithSharedTensorStorage(result);
    root->rewriting_undo_ = std::move(undo);
  }
  return result;
}

bool GraphGraph::IsInsideOperatorBody(const std::string &domain, const std::string &op_type) const {
  for (const GraphGraph *scope = this; scope->parent_graph_ != nullptr;
       scope = scope->parent_graph_) {
    const auto &parent = *scope->parent_graph_;
    if (scope->parent_position_limit_ >= parent.builder_.Nodes().size())
      continue;
    const auto &node = parent.builder_.Nodes()[scope->parent_position_limit_];
    if (node.domain().value() != domain || node.op_type().value() != op_type)
      continue;
    const auto children = parent.builder_.ReferencedSubgraphs(node);
    if (std::find(children.begin(), children.end(), &scope->builder_) != children.end())
      return true;
  }
  return false;
}

static bool ProducesKeptValue(const NodeProto &node,
                              const std::unordered_set<std::string> &keep_names) {
  return !keep_names.empty() &&
         std::any_of(node.output().begin(), node.output().end(),
                     [&](const auto &name) { return keep_names.contains(name.value()); });
}

bool GraphGraph::HasUnresolvedMatchAttributes(const MatchResult &match) const {
  for (const NodeProto *node : match.nodes) {
    if (node == nullptr)
      continue;
    if (HasUnresolvedAttributeReferences(*node))
      return true;
    for (const auto &input : node->input()) {
      const NodeProto *producer = NodeBefore(input);
      if (producer != nullptr && producer->op_type() == "Constant" &&
          RewriteDomain(producer->domain()) == "ai.onnx" &&
          HasUnresolvedAttributeReferences(*producer))
        return true;
    }
  }
  return false;
}

OptimizationReport
GraphGraph::InspectPatterns(const ModelProto &model,
                            std::vector<std::shared_ptr<PatternOptimization>> patterns,
                            GraphBuilder::SchemaLookupFn schema_lookup, symbolic::Device device) {
  GraphBuilder function_orderer("function_orderer", schema_lookup);
  ModelProto ordered_model = utils::CopyWithSharedTensorStorage(model);
  ordered_model.ref_functions() =
      function_orderer.DependencyOrderFunctions(std::move(ordered_model.ref_functions()));
  GraphBuilder builder(ordered_model, std::move(schema_lookup));
  OriginalFunctions originals;
  for (const auto &function : ordered_model.functions())
    originals.emplace(
        ShapesContext::LocalFunctionKey(function.domain(), function.name(), function.overload()),
        &function);
  GraphGraph graph(builder, std::move(patterns), {}, nullptr, 0, &originals);
  graph.SetTargetDevice(device);
  OptimizationReport report;
  std::vector<std::set<std::string>> fast_op_types;
  for (const auto &pattern : graph.patterns_) {
    report.patterns.push_back(PatternOptimizationStatistics{.pattern_name = pattern->Name()});
    fast_op_types.push_back(pattern->FastOpType());
  }
  std::unordered_set<GraphBuilder *> visited;
  graph.InspectPatternsImpl(report, fast_op_types, visited);
  return report;
}

void GraphGraph::InspectPatternsImpl(OptimizationReport &report,
                                     const std::vector<std::set<std::string>> &fast_op_types,
                                     std::unordered_set<GraphBuilder *> &visited) {
  if (!visited.insert(&builder_).second)
    return;
  const PatternCandidates candidate_index(builder_.nodes_);
  std::vector<std::size_t> merged;
  for (std::size_t p = 0; p < patterns_.size(); ++p) {
    auto &stats = report.patterns[p];
    for (const auto index : candidate_index.Select(fast_op_types[p], merged)) {
      ++stats.attempts;
      const MatchResult match = patterns_[p]->Match(*this, builder_.nodes_[index]);
      if (match.no_match) {
        RecordNoMatch(stats, match.no_match->source_file, match.no_match->source_line,
                      match.no_match->reason);
      } else if (match.pattern != nullptr) {
        if (HasUnresolvedMatchAttributes(match))
          RecordNoMatch(stats, {}, 0, "The match depends on unresolved function attributes.");
        else
          ++stats.matches;
      }
    }
  }
  const auto inspect_child = [&](GraphBuilder &child, GraphGraph *parent, std::size_t position) {
    if (!visited.contains(&child)) {
      GraphGraph graph(child, patterns_, {}, parent, position, original_functions_);
      graph.InspectPatternsImpl(report, fast_op_types, visited);
    }
  };
  for (std::size_t i = 0; i < builder_.nodes_.size(); ++i)
    for (GraphBuilder *subgraph : builder_.ReferencedSubgraphs(builder_.nodes_[i]))
      inspect_child(*subgraph, this, i);
  for (const auto &subgraph : builder_.subgraphs_)
    inspect_child(*subgraph, this, builder_.nodes_.size());
  for (const auto &function : builder_.local_functions_)
    inspect_child(*function, nullptr, 0);
}

RewritingProto GraphGraph::OptimizeImpl(
    int max_iter, OptimizationReport *report, const std::vector<std::string> &graph_path,
    const ConstantFoldingOptions &folding_options, bool remove_unused, RewritingProto &collection,
    detail::RewritingUndoState &undo, const OptimizationCallback &callback, bool parallel,
    const std::unordered_set<std::string> &function_only_callers, bool outermost_invocation,
    const std::unordered_set<std::string> &keep_names) {
  if (max_iter < -1) {
    throw BuilderError("GraphGraph::Optimize: max_iter must be at least -1.");
  }
  if (report != nullptr) {
    *report = OptimizationReport{};
    report->patterns.reserve(patterns_.size());
    for (const std::shared_ptr<PatternOptimization> &pattern : patterns_) {
      report->patterns.push_back(PatternOptimizationStatistics{.pattern_name = pattern->Name()});
    }
  }

  std::vector<std::set<std::string>> fast_op_types_by_pattern;
  fast_op_types_by_pattern.reserve(patterns_.size());
  for (const std::shared_ptr<PatternOptimization> &pattern : patterns_) {
    fast_op_types_by_pattern.push_back(pattern->FastOpType());
  }
  const auto can_optimize_function = [&](const GraphBuilder &function) {
    return function_only_callers.count(
               ShapesContext::LocalFunctionKey(function.function_domain_, function.name_,
                                               function.function_template_.overload())) != 0 ||
           !IsRegisteredFunctionIdentity(builder_, function.function_domain_, function.name_,
                                         function.function_template_.overload());
  };
  const std::size_t original_function_count = builder_.local_functions_.size();
  const std::size_t original_model_function_count = builder_.ModelBuilder().local_functions_.size();
  std::vector<GraphBuilder *> functions;
  functions.reserve(original_function_count);
  for (const auto &function : builder_.local_functions_)
    if (can_optimize_function(*function))
      functions.push_back(function.get());

  RewritingProto result;
  auto &applied = result.ref_rewrites();
  std::unordered_set<GraphBuilder *> optimized_subgraphs;
  std::size_t function_body_rewrites = 0;
  const auto optimize_subgraph = [&](GraphBuilder &subgraph, std::size_t position_limit) {
    std::vector<std::string> child_path = graph_path;
    child_path.push_back(subgraph.name());
    OptimizationReport child_report;
    std::chrono::steady_clock::time_point subgraph_start;
    if (report != nullptr) {
      subgraph_start = std::chrono::steady_clock::now();
    }
    GraphGraph child_graph(subgraph, patterns_, do_not_remove_, this, position_limit,
                           original_functions_);
    RewritingProto child_rewrites = child_graph.OptimizeImpl(
        max_iter, report == nullptr ? nullptr : &child_report, child_path, folding_options,
        remove_unused, collection, undo, callback, parallel, function_only_callers, false);

    const std::size_t graph_rewrites = child_rewrites.rewrites().size();
    applied.extend(std::move(child_rewrites.ref_rewrites()));

    if (report != nullptr) {
      const int64_t elapsed_time_ns = ElapsedNanoseconds(subgraph_start);
      report->iterations += child_report.iterations;
      if (child_report.rewrites < graph_rewrites)
        throw BuilderError("GraphGraph::Optimize: nested rewrite count is inconsistent.");
      function_body_rewrites += child_report.rewrites - graph_rewrites;
      report->subgraph_optimization_time_ns += elapsed_time_ns;
      report->moved_shape_and_size_nodes += child_report.moved_shape_and_size_nodes;
      for (std::size_t i = 0; i < report->patterns.size(); ++i) {
        report->patterns[i].attempts += child_report.patterns[i].attempts;
        report->patterns[i].matches += child_report.patterns[i].matches;
        report->patterns[i].match_time_ns += child_report.patterns[i].match_time_ns;
        report->patterns[i].apply_time_ns += child_report.patterns[i].apply_time_ns;
        for (const PatternNoMatchStatistics &no_match : child_report.patterns[i].no_matches) {
          RecordNoMatch(report->patterns[i], no_match.source_file, no_match.source_line,
                        no_match.reason, no_match.occurrences);
        }
      }
      report->subgraphs.push_back(
          {child_path, child_report.iterations, child_report.rewrites, elapsed_time_ns});
      report->subgraphs.insert(report->subgraphs.end(), child_report.subgraphs.begin(),
                               child_report.subgraphs.end());
    }
  };
  for (std::size_t position = 0; position < builder_.nodes_.size(); ++position) {
    for (GraphBuilder *subgraph : builder_.ReferencedSubgraphs(builder_.nodes_[position])) {
      if (optimized_subgraphs.insert(subgraph).second) {
        optimize_subgraph(*subgraph, position);
      }
    }
  }
  for (const std::unique_ptr<GraphBuilder> &subgraph : builder_.subgraphs_) {
    if (optimized_subgraphs.insert(subgraph.get()).second) {
      optimize_subgraph(*subgraph, builder_.nodes_.size());
    }
  }
  const auto optimize_function = [&, max_iter](GraphBuilder *function) {
    if (!optimized_subgraphs.insert(function).second) {
      return;
    }
    std::vector<std::string> function_path = graph_path;
    function_path.push_back("function:" + function->name());
    OptimizationReport child_report;
    const auto function_start = std::chrono::steady_clock::now();
    if (function->device() == symbolic::Device::kUndefined)
      function->set_device(builder_.device());
    GraphGraph child_graph(*function, patterns_, do_not_remove_, nullptr, 0, original_functions_);
    detail::RewritingUndoState child_undo;
    child_graph.OptimizeImpl(max_iter, report == nullptr ? nullptr : &child_report, function_path,
                             folding_options, remove_unused, collection, child_undo, callback,
                             parallel, function_only_callers, false);
    if (report != nullptr) {
      const int64_t elapsed_time_ns = ElapsedNanoseconds(function_start);
      report->iterations += child_report.iterations;
      function_body_rewrites += child_report.rewrites;
      report->subgraph_optimization_time_ns += elapsed_time_ns;
      report->moved_shape_and_size_nodes += child_report.moved_shape_and_size_nodes;
      for (std::size_t i = 0; i < report->patterns.size(); ++i) {
        report->patterns[i].attempts += child_report.patterns[i].attempts;
        report->patterns[i].matches += child_report.patterns[i].matches;
        report->patterns[i].match_time_ns += child_report.patterns[i].match_time_ns;
        report->patterns[i].apply_time_ns += child_report.patterns[i].apply_time_ns;
        for (const PatternNoMatchStatistics &no_match : child_report.patterns[i].no_matches) {
          RecordNoMatch(report->patterns[i], no_match.source_file, no_match.source_line,
                        no_match.reason, no_match.occurrences);
        }
      }
      report->subgraphs.push_back(
          {function_path, child_report.iterations, child_report.rewrites, elapsed_time_ns});
      report->subgraphs.insert(report->subgraphs.end(), child_report.subgraphs.begin(),
                               child_report.subgraphs.end());
    }
  };
  for (GraphBuilder *function : functions)
    optimize_function(function);

  std::vector<int> priorities;
  priorities.reserve(patterns_.size());
  for (const std::shared_ptr<PatternOptimization> &pattern : patterns_) {
    if (priorities.empty() || priorities.back() != pattern->priority) {
      priorities.push_back(pattern->priority);
    }
  }
  if (priorities.empty()) {
    priorities.push_back(0);
  }

  if (max_iter == -1) {
    max_iter =
        static_cast<int>(std::max<std::size_t>(builder_.nodes_.size(), 10) * priorities.size());
  }

  std::size_t priority_index = 0;
  for (int iteration = 0; iteration < max_iter; ++iteration) {
    if (report != nullptr) {
      ++report->iterations;
    }
    const int current_priority = priorities[priority_index];
    std::unordered_set<const NodeProto *> marked;
    std::vector<AcceptedMatch> matches;
    std::chrono::steady_clock::time_point matching_start;
    if (report != nullptr) {
      matching_start = std::chrono::steady_clock::now();
    }
    // Positions remain valid until this iteration's matching phase finishes.
    const PatternCandidates candidate_index(builder_.nodes_);
    std::vector<std::size_t> merged_candidates;
    for (std::size_t pattern_index = 0; pattern_index < patterns_.size(); ++pattern_index) {
      const std::shared_ptr<PatternOptimization> &pattern = patterns_[pattern_index];
      if (pattern->priority > current_priority) {
        break;
      }
      const std::set<std::string> &fast_op_types = fast_op_types_by_pattern[pattern_index];
      const auto &candidates = candidate_index.Select(fast_op_types, merged_candidates);
      const auto process_match = [&](const NodeProto &candidate, MatchResult match,
                                     int64_t match_time_ns) {
        if (report != nullptr) {
          PatternOptimizationStatistics &statistics = report->patterns[pattern_index];
          ++statistics.attempts;
          statistics.match_time_ns += match_time_ns;
        }
        if (match.pattern == nullptr) {
          if (report != nullptr && match.no_match.has_value()) {
            RecordNoMatch(report->patterns[pattern_index], match.no_match->source_file,
                          match.no_match->source_line, match.no_match->reason);
          }
          return;
        }
        if (match.pattern != pattern.get()) {
          throw BuilderError("GraphGraph::Optimize: a match refers to another pattern.");
        }
        if (match.nodes.empty()) {
          throw BuilderError("GraphGraph::Optimize: a non-empty match is required.");
        }

        if (HasUnresolvedMatchAttributes(match)) {
          if (report != nullptr) {
            RecordNoMatch(report->patterns[pattern_index], {}, 0,
                          "The match depends on unresolved function attributes.");
          }
          return;
        }

        bool skip = false;
        bool has_node = false;
        for (const NodeProto *node : match.nodes) {
          if (node == nullptr) {
            continue;
          }
          has_node = true;
          Position(*node);
          if (marked.find(node) != marked.end() || ProducesKeptValue(*node, keep_names) ||
              (do_not_remove_ && do_not_remove_(*node))) {
            skip = true;
            break;
          }
        }
        if (!has_node) {
          throw BuilderError(
              "GraphGraph::Optimize: a match must contain at least one non-null node.");
        }
        if (skip) {
          return;
        }
        if (match.insert_at != nullptr) {
          Position(*match.insert_at);
        }
        if (callback && !callback(*this, match)) {
          return;
        }
        for (const NodeProto *node : match.nodes) {
          if (node != nullptr) {
            marked.insert(node);
          }
        }
        if (report != nullptr) {
          ++report->patterns[pattern_index].matches;
        }
        // External hooks can invalidate prepared analysis during candidate selection.
        if (callback || do_not_remove_) {
          match.application.reset();
        }
        matches.push_back(AcceptedMatch{std::move(match), &candidate, pattern_index});
      };

      if (parallel && pattern->CanMatchInParallel()) {
        if (candidates.size() >= kParallelMatchMinimumCandidates) {
          std::vector<std::pair<MatchResult, int64_t>> candidate_matches(candidates.size());
          std::vector<std::exception_ptr> match_exceptions(candidates.size());
          core::runtime::ParallelFor(
              static_cast<int64_t>(candidates.size()), kParallelMatchDispatchThreshold,
              [&](int64_t begin, int64_t end) {
                for (int64_t candidate_index = begin; candidate_index < end; ++candidate_index) {
                  const auto match_start = std::chrono::steady_clock::now();
                  try {
                    MatchResult match =
                        pattern->Match(*this, builder_.nodes_[candidates[candidate_index]]);
                    const int64_t match_time_ns = ElapsedNanoseconds(match_start);
                    candidate_matches[candidate_index] = {std::move(match), match_time_ns};
                  } catch (...) {
                    match_exceptions[candidate_index] = std::current_exception();
                  }
                }
              });
          for (std::size_t candidate_index = 0; candidate_index < candidates.size();
               ++candidate_index) {
            if (match_exceptions[candidate_index] != nullptr) {
              std::rethrow_exception(match_exceptions[candidate_index]);
            }
            process_match(builder_.nodes_[candidates[candidate_index]],
                          std::move(candidate_matches[candidate_index].first),
                          candidate_matches[candidate_index].second);
          }
        } else {
          for (const auto index : candidates) {
            const NodeProto &candidate = builder_.nodes_[index];
            const auto match_start = std::chrono::steady_clock::now();
            MatchResult match = pattern->Match(*this, candidate);
            const int64_t match_time_ns = ElapsedNanoseconds(match_start);
            process_match(candidate, std::move(match), match_time_ns);
          }
        }
      } else {
        for (const auto index : candidates) {
          const NodeProto &candidate = builder_.nodes_[index];
          const auto match_start = std::chrono::steady_clock::now();
          MatchResult match = pattern->Match(*this, candidate);
          const int64_t match_time_ns = ElapsedNanoseconds(match_start);
          process_match(candidate, std::move(match), match_time_ns);
        }
      }
    }
    if (report != nullptr) {
      report->matching_time_ns += ElapsedNanoseconds(matching_start);
    }

    std::chrono::steady_clock::time_point rewriting_start;
    if (report != nullptr) {
      rewriting_start = std::chrono::steady_clock::now();
    }
    std::unordered_set<const NodeProto *> removed;
    const std::size_t batch_node_count = builder_.nodes_.size();
    utils::RepeatedProtoField<NodeProto> batch_nodes;
    std::unordered_map<const NodeProto *, std::size_t> original_indices;
    std::unordered_map<const NodeProto *, std::vector<std::string>> original_references;
    for (std::size_t index = 0; index < batch_node_count; ++index) {
      batch_nodes.add();
      batch_nodes.get(index) = builder_.nodes_.shared_at(index);
      original_indices.emplace(&builder_.nodes_[index], index);
      builder_.CollectNodeReferences(builder_.nodes_[index],
                                     original_references[&builder_.nodes_[index]]);
    }
    const std::size_t batch_initializer_count = builder_.initializers_.size();
    std::vector<PendingReplacement> replacements;
    int64_t constant_folding_time_ns = 0;
    replacements.reserve(matches.size());
    bool source_unchanged = true;
    for (const AcceptedMatch &accepted_match : matches) {
      GraphBuilder::AncestorRefreshGuard ancestor_refresh_guard(builder_);
      const MatchResult &match = accepted_match.match;
      const MatchResult verified = source_unchanged && match.application
                                       ? match
                                       : match.pattern->Match(*this, *accepted_match.candidate);
      if (verified.pattern != match.pattern || verified.nodes != match.nodes ||
          verified.insert_at != match.insert_at || HasUnresolvedMatchAttributes(verified)) {
        if (report != nullptr && verified.no_match.has_value()) {
          RecordNoMatch(report->patterns[accepted_match.pattern_index],
                        verified.no_match->source_file, verified.no_match->source_line,
                        verified.no_match->reason);
        }
        continue;
      }
      std::size_t position = builder_.nodes_.size();
      if (match.insert_at != nullptr) {
        position = Position(*match.insert_at);
      } else {
        for (const NodeProto *node : match.nodes) {
          if (node != nullptr) {
            position = std::min(position, Position(*node));
          }
        }
      }
      const std::size_t initializers_before = builder_.initializers_.size();
      const auto apply_start = std::chrono::steady_clock::now();
      source_unchanged = false;
      utils::RepeatedProtoField<NodeProto> replacement_nodes =
          verified.application ? verified.application->apply_()
                               : match.pattern->Apply(*this, match.nodes);
      const int64_t apply_time_ns = ElapsedNanoseconds(apply_start);
      LocalRewritingProto rewriting;
      rewriting.set_pattern_name(match.pattern->Name());
      for (const auto &name : graph_path) {
        rewriting.add_graph_path(name);
      }
      rewriting.ref_matched_nodes().reserve(match.nodes.size());
      std::unordered_set<const NodeProto *> persisted_nodes;
      for (const NodeProto *node : match.nodes) {
        if (node != nullptr && persisted_nodes.insert(node).second) {
          rewriting.add_matched_nodes(Position(*node));
        }
      }
      for (std::size_t i = initializers_before; i < builder_.initializers_.size(); ++i) {
        rewriting.ref_added_initializers().push_back(
            utils::CopyWithSharedTensorStorage(builder_.initializers_[i]));
        rewriting.add_added_initializer_positions(i);
      }
      replacements.push_back(
          PendingReplacement{position, std::move(replacement_nodes), std::move(rewriting), {}});
      for (const NodeProto *node : match.nodes) {
        if (node != nullptr) {
          removed.insert(node);
        }
      }
      if (report != nullptr) {
        report->patterns[accepted_match.pattern_index].apply_time_ns += apply_time_ns;
      }
    }

    if (!matches.empty()) {
      GraphBuilder::AncestorRefreshGuard ancestor_refresh_guard(builder_);
      utils::RepeatedProtoField<NodeProto> rebuilt;
      std::unordered_set<std::string> affected_values;
      for (const NodeProto *node : removed) {
        builder_.compute_.Shapes().RemoveNodeConstraints(*node);
        for (const auto &output : node->output()) {
          if (!output.empty()) {
            affected_values.insert(output.value());
            builder_.compute_.Shapes().Remove(output.value());
          }
        }
      }
      std::size_t replacement_nodes = 0;
      std::unordered_set<std::string> retained_names;
      for (PendingReplacement &replacement : replacements) {
        std::unordered_set<std::string> matched_names;
        for (const uint64_t index : replacement.rewriting.matched_nodes()) {
          const auto &name = batch_nodes[index].name();
          if (!name.empty())
            matched_names.insert(name.value());
        }
        for (auto &node : replacement.nodes) {
          if (node.name().empty())
            continue;
          const std::string name = node.name().value();
          // Replay removes this replacement's matches before inserting its nodes.
          if (matched_names.count(name) != 0 && retained_names.insert(name).second)
            continue;
          builder_.AssignNodeName(node);
        }
        replacement.rewriting.ref_added_nodes() =
            utils::CopyWithSharedTensorStorage(replacement.nodes);
        replacement_nodes += replacement.nodes.size();
      }
      for (const NodeProto *node : removed)
        builder_.RemoveNodeName(*node);
      for (const auto &name : retained_names)
        builder_.node_names_.insert(name);
      rebuilt.reserve(builder_.nodes_.size() - removed.size() + replacement_nodes);

      std::unordered_map<std::size_t, std::vector<std::size_t>> insertions;
      for (std::size_t i = 0; i < replacements.size(); ++i) {
        insertions[replacements[i].position].push_back(i);
      }
      for (std::size_t i = 0; i < builder_.nodes_.size(); ++i) {
        auto insertion = insertions.find(i);
        if (insertion != insertions.end()) {
          for (std::size_t replacement_index : insertion->second) {
            rebuilt.extend(std::move(replacements[replacement_index].nodes));
          }
        }
        const NodeProto *node = &builder_.nodes_[i];
        if (removed.find(node) == removed.end()) {
          rebuilt.add();
          rebuilt.get(rebuilt.size() - 1) = builder_.nodes_.shared_at(i);
        }
      }
      builder_.nodes_ = std::move(rebuilt);
      const auto metadata_count = builder_.compute_.Size();
      std::vector<std::size_t> old_indices;
      old_indices.reserve(builder_.nodes_.size());
      for (const auto &node : builder_.nodes_) {
        const auto found = original_indices.find(&node);
        old_indices.push_back(found == original_indices.end() || found->second >= metadata_count
                                  ? metadata_count
                                  : found->second);
        for (const auto &output : node.output())
          if (!output.empty())
            builder_.names_.insert(output.value());
      }
      builder_.PruneValueInfos();
      builder_.RefreshAfterRewriting(old_indices, std::move(affected_values));

      std::unordered_map<std::string, std::size_t> output_owners;
      std::unordered_set<std::string> replacement_outputs;
      for (std::size_t i = 0; i < replacements.size(); ++i) {
        for (const NodeProto &node : replacements[i].rewriting.added_nodes()) {
          const bool can_prepare = IsPreparationPrimitive(node);
          for (std::size_t o = 0; o < node.output().size(); ++o) {
            const std::string output(node.output(static_cast<std::size_t>(o)));
            if (!output.empty()) {
              output_owners.emplace(output, i);
              if (can_prepare && !keep_names.contains(output))
                replacement_outputs.insert(output);
            }
          }
        }
      }

      const std::size_t initializers_before_folding = builder_.initializers_.size();
      const auto constant_folding_start = std::chrono::steady_clock::now();
      builder_.ConstantFoldNodes(folding_options, replacement_outputs);
      constant_folding_time_ns = ElapsedNanoseconds(constant_folding_start);
      if (report != nullptr) {
        report->constant_folding_time_ns += constant_folding_time_ns;
      }

      std::unordered_set<std::string> folded_outputs;
      std::unordered_map<std::string, std::size_t> folded_positions;
      for (std::size_t i = initializers_before_folding; i < builder_.initializers_.size(); ++i) {
        const TensorProto &initializer = builder_.initializers_[i];
        const std::string name = initializer.name().value();
        const auto owner = output_owners.find(name);
        if (owner != output_owners.end()) {
          folded_outputs.insert(name);
          folded_positions.emplace(name, i);
        }
      }
      for (PendingReplacement &replacement : replacements) {
        replacement.undo.after.ref_initializer() =
            utils::CopyWithSharedTensorStorage(replacement.rewriting.added_initializers());
        utils::RepeatedProtoField<NodeProto> unfolded_nodes;
        for (const NodeProto &node : replacement.rewriting.added_nodes()) {
          bool folded = !node.output().empty();
          for (std::size_t o = 0; o < node.output().size(); ++o) {
            const std::string output(node.output(static_cast<std::size_t>(o)));
            if (!output.empty() && folded_outputs.find(output) == folded_outputs.end()) {
              folded = false;
              break;
            }
          }
          if (folded) {
            auto &rewrite = replacement.rewriting;
            rewrite.ref_initializer_calls().push_back(
                CaptureInitializerCall(node, builder_, collection));
            for (const auto &output : node.output()) {
              if (output.empty())
                continue;
              rewrite.add_computed_initializer_positions(folded_positions.at(output.value()));
              replacement.undo.after.ref_initializer().push_back(utils::CopyWithSharedTensorStorage(
                  builder_.initializers_[folded_positions.at(output.value())]));
            }
          } else {
            unfolded_nodes.push_back(utils::CopyWithSharedTensorStorage(node));
          }
        }
        replacement.rewriting.ref_added_nodes() = std::move(unfolded_nodes);
      }

      std::unordered_set<std::string> available = builder_.inherited_names_;
      for (const auto &input : builder_.inputs_)
        available.insert(input.name().value());
      for (const auto &initializer : builder_.initializers_)
        available.insert(initializer.name().value());
      for (const auto &initializer : builder_.extended_initializers_)
        available.insert(initializer.name().value());
      for (const auto &initializer : builder_.graph_template_.sparse_initializer())
        available.insert(initializer.values().name().value());
      const auto normalized = NormalizeBatch(
          replacements, batch_nodes, batch_initializer_count, available,
          [&](const auto &node) {
            const auto original = original_references.find(&node);
            if (original != original_references.end())
              return original->second;
            std::vector<std::string> references;
            builder_.CollectNodeReferences(node, references);
            return references;
          },
          [](const auto &nodes, const auto &external, const auto &references, const auto &added) {
            return GraphBuilder::InsertNodesInDependencyOrder(nodes, external, references, added);
          });
      std::unordered_map<std::string, std::size_t> current_indices;
      for (std::size_t index = 0; index < builder_.nodes_.size(); ++index)
        for (const auto &output : builder_.nodes_[index].output())
          if (!output.empty())
            current_indices.emplace(output.value(), index);
      utils::RepeatedProtoField<NodeProto> ordered;
      old_indices.clear();
      for (const auto &node : normalized) {
        const auto output = std::find_if(node.output().begin(), node.output().end(),
                                         [](const auto &name) { return !name.empty(); });
        if (output == node.output().end())
          throw BuilderError("GraphGraph::Optimize: a retained node must produce a named value.");
        const auto index = current_indices.at(output->value());
        old_indices.push_back(index);
        ordered.add();
        ordered.get(ordered.size() - 1) = builder_.nodes_.shared_at(index);
      }
      bool reordered = false;
      for (std::size_t index = 0; index < old_indices.size(); ++index)
        reordered |= old_indices[index] != index;
      if (reordered) {
        builder_.nodes_ = std::move(ordered);
        std::vector<std::vector<std::string>> references(builder_.nodes_.size());
        for (std::size_t index = 0; index < builder_.nodes_.size(); ++index)
          builder_.CollectNodeReferences(builder_.nodes_[index], references[index]);
        builder_.compute_.UpdateNodes(builder_.nodes_, old_indices, references, {},
                                      builder_.device_, builder_.MemoryNodeMaterializer());
      }
      for (auto &replacement : replacements) {
        auto &snapshot = replacement.undo.after;
        snapshot.ref_node() =
            utils::CopyWithSharedTensorStorage(replacement.rewriting.added_nodes());
        for (auto &node : snapshot.ref_node())
          builder_.MaterializeGraphReferences(node);
        for (auto &node : replacement.rewriting.ref_added_nodes())
          builder_.MaterializeGraphReferences(node);
        applied.push_back(std::move(replacement.rewriting));
        undo.edits.push_back(std::move(replacement.undo));
      }
    }
    if (report != nullptr) {
      report->rewriting_time_ns += ElapsedNanoseconds(rewriting_start) - constant_folding_time_ns;
    }

    std::chrono::steady_clock::time_point cleanup_start;
    if (report != nullptr) {
      cleanup_start = std::chrono::steady_clock::now();
    }
    const std::size_t rewrites_before_cleanup = applied.size();
    const std::size_t cleaned = Cleanup(applied, remove_unused, undo, keep_names);
    for (std::size_t i = rewrites_before_cleanup; i < applied.size(); ++i) {
      for (const auto &name : graph_path) {
        applied[i].add_graph_path(name);
      }
    }
    if (report != nullptr) {
      report->cleanup_time_ns += ElapsedNanoseconds(cleanup_start);
    }

    if (!matches.empty() || cleaned != 0) {
      continue;
    }
    if (priority_index + 1 == priorities.size()) {
      break;
    }
    ++priority_index;
  }
  // Function bodies are exported as final definitions rather than parent graph edits.
  for (std::size_t i = original_function_count; i < builder_.local_functions_.size(); ++i) {
    GraphBuilder *function = builder_.local_functions_[i].get();
    if (can_optimize_function(*function))
      optimize_function(function);
  }
  if (outermost_invocation && &builder_ != &builder_.ModelBuilder()) {
    auto &model = builder_.ModelBuilder();
    for (std::size_t i = original_model_function_count; i < model.local_functions_.size(); ++i) {
      GraphBuilder *function = model.local_functions_[i].get();
      if (can_optimize_function(*function))
        optimize_function(function);
    }
  }
  if (report != nullptr)
    report->rewrites = applied.size() + function_body_rewrites;
  return result;
}

std::size_t GraphGraph::Cleanup(utils::RepeatedProtoField<LocalRewritingProto> &rewrites,
                                bool remove_unused, detail::RewritingUndoState &undo,
                                const std::unordered_set<std::string> &keep_names) {
  LocalRewritingProto constants;
  constants.set_pattern_name("ConstantToInitializer");
  if (!builder_.is_local_function_ && builder_.SupportsStandaloneInitializers()) {
    for (std::size_t index = 0; index < builder_.nodes_.size(); ++index) {
      const auto &node = builder_.nodes_[index];
      if (node.op_type() != "Constant" || !node.device_configurations().empty() ||
          ProducesKeptValue(node, keep_names) || (do_not_remove_ && do_not_remove_(node)))
        continue;
      auto tensor = core::compute::ConstantTensor(node);
      if (!tensor)
        continue;
      KeepDeferredWeightOpaqueToShapeInference(*tensor);
      tensor->set_name(node.output(0).value());
      constants.add_matched_nodes(index);
      constants.add_added_initializer_positions(builder_.initializers_.size() +
                                                constants.added_initializers().size());
      constants.ref_added_initializers().push_back(std::move(*tensor));
    }
  }
  const std::size_t converted = constants.matched_nodes().size();
  if (converted != 0) {
    builder_.ApplyRewriting(constants, utils::RepeatedProtoField<FunctionProto>{});
    rewrites.push_back(std::move(constants));
    undo.edits.emplace_back();
  }
  const auto original_nodes = utils::CopyWithSharedTensorStorage(builder_.nodes_);
  const auto initializer_names = [](const auto &initializers) {
    std::vector<std::string> names;
    names.reserve(initializers.size());
    for (const auto &initializer : initializers)
      names.push_back(initializer.name().value());
    return names;
  };
  const auto all_initializer_names = [&]() {
    auto names = initializer_names(builder_.initializers_);
    for (const auto &initializer : builder_.extended_initializers_)
      names.push_back(initializer.name().value());
    return names;
  };
  const auto initializers_before = all_initializer_names();
  const auto record_removed_initializers = [](const std::vector<std::string> &original,
                                              const auto &initializers, auto &positions) {
    std::unordered_set<std::string> retained;
    for (const auto &initializer : initializers)
      retained.insert(initializer.name().value());
    for (std::size_t i = 0; i < original.size(); ++i)
      if (retained.count(original[i]) == 0)
        positions.push_back(i);
  };
  const auto record_unused_nodes = [&]() {
    std::vector<std::size_t> removed_nodes;
    const auto original_initializers = initializer_names(builder_.initializers_);
    const auto original_extended = initializer_names(builder_.extended_initializers_);
    const std::size_t removed = builder_.RemoveUnusedNodesImpl(false, &removed_nodes, keep_names);
    const std::size_t removed_initializers =
        original_initializers.size() - builder_.initializers_.size() + original_extended.size() -
        builder_.extended_initializers_.size();
    if (removed == 0 && removed_initializers == 0) {
      return std::size_t{0};
    }
    LocalRewritingProto rewriting;
    rewriting.set_pattern_name("RemoveUnusedNodes");
    rewriting.ref_matched_nodes().reserve(removed_nodes.size());
    for (const auto position : removed_nodes) {
      rewriting.add_matched_nodes(position);
    }
    UndoState::Edit inverse;
    if (removed_initializers != 0) {
      record_removed_initializers(original_initializers, builder_.initializers_,
                                  rewriting.ref_removed_initializers());
      record_removed_initializers(original_extended, builder_.extended_initializers_,
                                  rewriting.ref_removed_extended_initializers());
    }
    rewrites.push_back(std::move(rewriting));
    undo.edits.push_back(std::move(inverse));
    return removed + removed_initializers;
  };

  std::size_t cleaned = 0;
  if (remove_unused) {
    cleaned += record_unused_nodes();
  }
  const auto remaining_initializers = all_initializer_names();
  if (cleaned != 0 || initializers_before != remaining_initializers) {
    std::unordered_map<std::string, std::size_t> original_indices;
    for (std::size_t index = 0; index < original_nodes.size(); ++index)
      for (const auto &output : original_nodes[index].output())
        if (!output.empty())
          original_indices.emplace(output.value(), index);
    std::vector<std::size_t> old_indices;
    std::unordered_set<std::size_t> retained;
    std::unordered_set<std::string> affected_values;
    for (const auto &node : builder_.nodes_) {
      const auto output = std::find_if(node.output().begin(), node.output().end(),
                                       [](const auto &name) { return !name.empty(); });
      if (output == node.output().end())
        throw BuilderError("GraphGraph::Cleanup: a node must produce a named value.");
      const auto index = original_indices.at(output->value());
      old_indices.push_back(index);
      retained.insert(index);
      if (node.input().size() != original_nodes[index].input().size() ||
          !std::equal(node.input().begin(), node.input().end(),
                      original_nodes[index].input().begin()))
        for (const auto &name : node.output())
          if (!name.empty())
            affected_values.insert(name.value());
    }
    for (std::size_t index = 0; index < original_nodes.size(); ++index) {
      if (retained.count(index) == 0) {
        builder_.compute_.Shapes().RemoveNodeConstraints(original_nodes[index]);
        for (const auto &output : original_nodes[index].output()) {
          if (!output.empty()) {
            affected_values.insert(output.value());
            builder_.compute_.Shapes().Remove(output.value());
          }
        }
      }
    }
    std::unordered_set<std::string> retained_initializers;
    retained_initializers.insert(remaining_initializers.begin(), remaining_initializers.end());
    for (const auto &name : initializers_before) {
      if (retained_initializers.count(name) == 0) {
        affected_values.insert(name);
        builder_.compute_.RemoveValue(name);
        if (std::none_of(builder_.inputs_.begin(), builder_.inputs_.end(),
                         [&](const auto &input) { return input.name() == name; }))
          builder_.compute_.Shapes().Remove(name);
      }
    }
    builder_.RefreshAfterRewriting(old_indices, std::move(affected_values));
  } else {
    builder_.RefreshAncestors();
  }
  Rebuild();
  return cleaned + converted;
}

void GraphBuilder::ApplyRewriting(const LocalRewritingProto &rewrite,
                                  const utils::RepeatedProtoField<FunctionProto> &functions) {
  FunctionIndex function_index;
  for (const auto &function : functions) {
    function_index.emplace(Identity(function), &function);
  }
  for (const auto &node : rewrite.added_nodes()) {
    ValidateFunctionCalls(node, function_index, *this);
    const int opset = OpsetVersion(node.domain().value());
    if (opset <= 0) {
      throw BuilderError("ApplyRewriting: added node '" + node.op_type().value() +
                         "' has no explicit opset import.");
    }
    if (function_index.count(Identity(node)) == 0 || IsRegisteredOperator(node)) {
      const LightOpSchema *schema = FindSchema(node.op_type(), node.domain());
      if (schema != nullptr && (node.output_size() < schema->min_output() ||
                                node.output_size() > schema->max_output())) {
        throw BuilderError("ApplyRewriting: added node '" + node.op_type().value() +
                           "' has an incompatible output count.");
      }
    }
  }
  auto &nodes = nodes_;
  auto &initializers = initializers_;
  std::unordered_set<const NodeProto *> removed;
  std::unordered_set<std::size_t> removed_initializers;
  std::unordered_set<std::string> removed_values;
  struct AddedInitializer {
    std::size_t position;
    const TensorProto *initializer;
  };
  std::vector<AddedInitializer> added_initializers;
  struct AddedNode {
    std::size_t position;
    const NodeProto *node;
  };
  std::vector<AddedNode> added_nodes;
  if (rewrite.matched_nodes().empty() && rewrite.removed_initializers().empty() &&
      rewrite.removed_extended_initializers().empty() && rewrite.added_nodes().empty() &&
      rewrite.added_initializers().empty() && rewrite.initializer_calls().empty()) {
    throw BuilderError("ApplyRewriting: an empty rewrite is not allowed.");
  }
  for (const uint64_t encoded_position : rewrite.matched_nodes()) {
    const std::size_t position = CheckedPosition(encoded_position);
    if (position >= nodes.size()) {
      throw BuilderError("ApplyRewriting: matched node position " + std::to_string(position) +
                         " is outside the graph.");
    }
    if (!removed.insert(&nodes[position]).second) {
      throw BuilderError("ApplyRewriting: duplicate matched node position " +
                         std::to_string(position) + ".");
    }
    for (const auto &output : nodes[position].output())
      if (!output.empty())
        removed_values.insert(output.value());
  }
  if (rewrite.added_nodes_positions().size() != rewrite.added_nodes().size()) {
    throw BuilderError("ApplyRewriting: added node positions must align with added nodes.");
  }
  for (std::size_t node_index = 0; node_index < rewrite.added_nodes().size(); ++node_index) {
    added_nodes.push_back(AddedNode{CheckedPosition(rewrite.added_nodes_positions(node_index)),
                                    &rewrite.added_nodes(node_index)});
  }
  for (const uint64_t encoded_position : rewrite.removed_initializers()) {
    const std::size_t position = CheckedPosition(encoded_position);
    if (position >= initializers.size()) {
      throw BuilderError("ApplyRewriting: removed initializer position " +
                         std::to_string(position) + " is outside the graph.");
    }
    if (!removed_initializers.insert(position).second) {
      throw BuilderError("ApplyRewriting: duplicate removed initializer position " +
                         std::to_string(position) + ".");
    }
    removed_values.insert(initializers[position].name().value());
  }
  std::unordered_set<std::size_t> removed_extended;
  for (uint64_t encoded_position : rewrite.removed_extended_initializers()) {
    const std::size_t position = CheckedPosition(encoded_position);
    if (position >= extended_initializers_.size())
      throw BuilderError("ApplyRewriting: removed extended initializer position is outside "
                         "the graph.");
    if (!removed_extended.insert(position).second)
      throw BuilderError("ApplyRewriting: duplicate removed extended initializer position.");
    const auto &initializer = extended_initializers_[position];
    if (initializer.has_view() || initializer.has_chart())
      throw BuilderError("ApplyRewriting: view or chart '" + initializer.name().value() +
                         "' cannot be removed.");
  }
  utils::RepeatedProtoField<ExtendedInitializerProto> rebuilt_extended_initializers;
  if (!removed_extended.empty()) {
    rebuilt_extended_initializers.reserve(extended_initializers_.size() - removed_extended.size());
    for (std::size_t position = 0; position < extended_initializers_.size(); ++position) {
      if (removed_extended.count(position) == 0) {
        rebuilt_extended_initializers.add();
        rebuilt_extended_initializers.get(rebuilt_extended_initializers.size() - 1) =
            extended_initializers_.shared_at(position);
      }
    }
  }
  if (rewrite.added_initializer_positions().size() != rewrite.added_initializers().size()) {
    throw BuilderError(
        "ApplyRewriting: added initializer positions must align with added initializers.");
  }
  for (std::size_t initializer_index = 0; initializer_index < rewrite.added_initializers().size();
       ++initializer_index) {
    const TensorProto &initializer = rewrite.added_initializers(initializer_index);
    const std::size_t position =
        CheckedPosition(rewrite.added_initializer_positions(initializer_index));
    added_initializers.push_back(AddedInitializer{position, &initializer});
  }
  std::size_t computed_count = 0;
  for (const auto &call : rewrite.initializer_calls()) {
    if (call.output().size() > std::numeric_limits<std::size_t>::max() - computed_count)
      throw BuilderError("ApplyRewriting: initializer output count overflow.");
    computed_count += call.output().size();
  }
  if (computed_count != rewrite.computed_initializer_positions().size())
    throw BuilderError(
        "ApplyRewriting: computed initializer positions must align with call outputs.");
  std::unordered_set<std::size_t> initializer_positions;
  const std::size_t retained_count = initializers.size() - removed_initializers.size();
  if (computed_count > std::numeric_limits<std::size_t>::max() - added_initializers.size() ||
      computed_count + added_initializers.size() >
          std::numeric_limits<std::size_t>::max() - retained_count)
    throw BuilderError("ApplyRewriting: initializer count overflow.");
  const std::size_t initializer_count = retained_count + added_initializers.size() + computed_count;
  for (const auto &addition : added_initializers) {
    if (addition.position >= initializer_count ||
        !initializer_positions.insert(addition.position).second)
      throw BuilderError("ApplyRewriting: invalid or overlapping initializer positions.");
  }
  for (uint64_t encoded : rewrite.computed_initializer_positions()) {
    const std::size_t position = CheckedPosition(encoded);
    if (position >= initializer_count || !initializer_positions.insert(position).second)
      throw BuilderError("ApplyRewriting: invalid or overlapping computed initializer positions.");
  }
  std::vector<TensorProto> computed;
  computed.reserve(computed_count);
  if (!rewrite.initializer_calls().empty()) {
    std::unordered_map<std::string, const TensorProto *> constants;
    std::unordered_set<std::string> graph_inputs;
    std::vector<const GraphBuilder *> scopes;
    for (const GraphBuilder *scope = this; scope != nullptr; scope = scope->parent_)
      scopes.push_back(scope);
    for (auto scope = scopes.rbegin(); scope != scopes.rend(); ++scope) {
      for (const auto &input : (*scope)->inputs_) {
        graph_inputs.insert(input.name().value());
        constants.erase(input.name().value());
      }
      for (const auto &node : (*scope)->nodes_)
        for (const auto &output : node.output())
          constants.erase(output.value());
      for (const auto &initializer : (*scope)->extended_initializers_)
        constants.erase(initializer.name().value());
      for (const auto &initializer : (*scope)->graph_template_.sparse_initializer())
        constants.erase(initializer.values().name().value());
      for (const auto &initializer : (*scope)->initializers_) {
        const auto &inputs = (*scope)->inputs_;
        if (std::none_of(inputs.begin(), inputs.end(),
                         [&](const auto &input) { return input.name() == initializer.name(); }))
          constants[initializer.name().value()] = &initializer;
      }
    }
    for (const auto &literal : rewrite.added_initializers()) {
      if (!constants.emplace(literal.name().value(), &literal).second)
        throw BuilderError("ApplyRewriting: a preparation literal shadows an existing constant.");
    }
    std::unordered_set<std::string> available;
    for (const auto &[name, value] : constants)
      available.insert(name);
    std::unordered_set<std::string> call_outputs;
    for (const auto &call : rewrite.initializer_calls()) {
      std::set<FunctionKey> active;
      ValidatePreparation(call, function_index, active);
      for (const auto &input : call.input()) {
        if (input.empty() || graph_inputs.count(input.value()) != 0 ||
            available.count(input.value()) == 0)
          throw BuilderError(
              "ApplyRewriting: initializer call input is not an available constant.");
      }
      for (const auto &output : call.output()) {
        if (output.empty() || !call_outputs.insert(output.value()).second)
          throw BuilderError(
              "ApplyRewriting: initializer calls must have unique, nonempty outputs.");
        if (std::any_of(rewrite.added_initializers().begin(), rewrite.added_initializers().end(),
                        [&](const auto &literal) { return literal.name() == output.value(); }))
          throw BuilderError(
              "ApplyRewriting: an initializer cannot have both a literal and a recipe.");
        available.insert(output.value());
      }
    }
    core::runtime::RuntimeContext runtime;
    ModelProto preparation;
    preparation.mutable_graph();
    for (std::size_t i = 0; i < functions.size(); ++i) {
      preparation.ref_functions().add();
      preparation.ref_functions().get(i) = functions.shared_at(i);
    }
    core::runtime::RegisterModelFunctions(preparation, runtime);
    std::unordered_set<std::string> seeded;
    for (const auto &call : rewrite.initializer_calls()) {
      const auto &function = *function_index.at(Identity(call));
      if (function.node().empty() && !HasPreparationKernel(call)) {
        std::unordered_map<std::string, const TensorProto *> arguments;
        for (std::size_t i = 0; i < call.input().size(); ++i)
          arguments.emplace(function.input(i).value(), constants.at(call.input(i).value()));
        for (std::size_t i = 0; i < call.output().size(); ++i) {
          computed.push_back(
              utils::CopyWithSharedTensorStorage(*arguments.at(function.output(i).value())));
          computed.back().set_name(call.output(i).value());
        }
        for (std::size_t i = 0; i < call.output().size(); ++i) {
          const auto &name = call.output(i).value();
          constants[name] = &computed[computed.size() - call.output().size() + i];
          seeded.erase(name);
        }
        continue;
      }
      for (const auto &input : call.input()) {
        if (seeded.insert(input.value()).second) {
          const auto source = constants.find(input.value());
          if (source != constants.end())
            runtime.Put(input.value(), core::runtime::TensorFromProto(*source->second));
        }
      }
      core::runtime::RunNode(call, runtime);
      for (const auto &output : call.output()) {
        computed.push_back(
            GraphBuilder::ProtoFromRuntimeTensor(runtime.Get(output.value()), output.value()));
        constants[output.value()] = &computed.back();
        seeded.insert(output.value());
      }
    }
    for (std::size_t i = 0; i < computed.size(); ++i)
      added_initializers.push_back(
          {CheckedPosition(rewrite.computed_initializer_positions(i)), &computed[i]});
  }
  const std::size_t retained_nodes = nodes.size() - removed.size();
  const std::size_t retained_initializers = initializers.size() - removed_initializers.size();
  if (added_nodes.size() > std::numeric_limits<std::size_t>::max() - retained_nodes ||
      added_initializers.size() > std::numeric_limits<std::size_t>::max() - retained_initializers) {
    throw BuilderError("ApplyRewriting: rewritten graph size overflows size_t.");
  }

  const std::size_t final_node_count = retained_nodes + added_nodes.size();
  std::vector<const NodeProto *> nodes_by_position(final_node_count, nullptr);
  for (const AddedNode &addition : added_nodes) {
    if (addition.position >= final_node_count) {
      throw BuilderError("ApplyRewriting: added node position " +
                         std::to_string(addition.position) + " is outside the rewritten graph.");
    }
    if (nodes_by_position[addition.position] != nullptr) {
      throw BuilderError("ApplyRewriting: added node positions overlap at position " +
                         std::to_string(addition.position) + ".");
    }
    nodes_by_position[addition.position] = addition.node;
  }

  const std::size_t final_initializer_count = retained_initializers + added_initializers.size();
  std::vector<const TensorProto *> initializers_by_position(final_initializer_count, nullptr);
  for (const auto &addition : added_initializers) {
    if (addition.position >= final_initializer_count) {
      throw BuilderError(
          "ApplyRewriting: added initializer position is outside the rewritten graph.");
    }
    if (initializers_by_position[addition.position] != nullptr) {
      throw BuilderError("ApplyRewriting: duplicate added initializer position.");
    }
    initializers_by_position[addition.position] = addition.initializer;
  }
  utils::RepeatedProtoField<TensorProto> rebuilt_initializers;
  rebuilt_initializers.reserve(final_initializer_count);
  std::size_t original_initializer = 0;
  for (std::size_t position = 0; position < final_initializer_count; ++position) {
    if (initializers_by_position[position] != nullptr) {
      rebuilt_initializers.push_back(
          utils::CopyWithSharedTensorStorage(*initializers_by_position[position]));
      continue;
    }
    while (removed_initializers.count(original_initializer) != 0) {
      ++original_initializer;
    }
    if (original_initializer >= initializers.size()) {
      throw BuilderError("ApplyRewriting: invalid retained initializer positions.");
    }
    rebuilt_initializers.add();
    rebuilt_initializers.get(rebuilt_initializers.size() - 1) =
        initializers.shared_at(original_initializer++);
  }
  std::unordered_set<std::string> initializer_names;
  for (const auto &initializer : rebuilt_initializers) {
    if (!initializer.has_name() || initializer.name().empty() ||
        !initializer_names.insert(initializer.name().value()).second) {
      throw BuilderError("ApplyRewriting: initializers must have unique, nonempty names.");
    }
  }
  const auto validate_node_outputs = [&](const NodeProto &node) {
    for (const auto &output : node.output()) {
      if (initializer_names.count(output.value()) != 0) {
        throw BuilderError(
            "ApplyRewriting: an initializer name conflicts with a retained node output.");
      }
    }
  };
  for (const auto &node : nodes) {
    if (removed.count(&node) == 0) {
      validate_node_outputs(node);
    }
  }
  for (const auto &addition : added_nodes) {
    validate_node_outputs(*addition.node);
  }
  const auto &remaining_extended_initializers =
      removed_extended.empty() ? extended_initializers_ : rebuilt_extended_initializers;
  for (const auto &initializer : remaining_extended_initializers) {
    if (initializer_names.count(initializer.name().value()) != 0) {
      throw BuilderError(
          "ApplyRewriting: an initializer name conflicts with an extended initializer.");
    }
  }
  if (!removed_initializers.empty() || !removed_extended.empty()) {
    auto view_references = ViewNamesAndReferences(remaining_extended_initializers);
    for (const auto &initializer : remaining_extended_initializers)
      view_references.erase(initializer.name().value());
    bool replaced = false;
    for (const auto &name : view_references) {
      if (initializer_names.count(name) == 0)
        throw BuilderError("ApplyRewriting: initializer '" + name + "' is used by a view.");
      replaced |= std::any_of(
          added_initializers.begin(), added_initializers.end(),
          [&](const auto &addition) { return addition.initializer->name().value() == name; });
    }
    if (replaced)
      for (const auto &initializer : remaining_extended_initializers)
        if (initializer.has_view() || initializer.has_chart())
          ValidateViewInitializer(initializer, rebuilt_initializers,
                                  remaining_extended_initializers);
  }

  for (const auto &addition : added_initializers) {
    ValidateInputDefault(inputs_, *addition.initializer);
    const auto &name = addition.initializer->name();
    const bool replaces_removed_value = removed_values.count(name.value()) != 0;
    if (!replaces_removed_value) {
      const bool input_default = std::any_of(
          inputs_.begin(), inputs_.end(), [&](const auto &input) { return input.name() == name; });
      if (!input_default &&
          (inherited_names_.count(name.value()) != 0 || !names_.insert(name.value()).second))
        throw BuilderError("ApplyRewriting: initializer name is already reserved.");
    }
  }
  utils::RepeatedProtoField<NodeProto> rebuilt;
  rebuilt.reserve(final_node_count);
  std::vector<std::size_t> old_indices;
  old_indices.reserve(final_node_count);
  std::unordered_set<std::string> affected_values;
  for (const NodeProto *node : removed) {
    RemoveNodeName(*node);
    compute_.Shapes().RemoveNodeConstraints(*node);
    for (const auto &output : node->output()) {
      if (!output.empty()) {
        affected_values.insert(output.value());
        compute_.Shapes().Remove(output.value());
      }
    }
  }
  const auto remove_initializer_values = [&](const auto &initializers, const auto &positions) {
    for (const auto position : positions) {
      const std::string name = initializers[position].name().value();
      affected_values.insert(name);
      compute_.RemoveValue(name);
      if (std::none_of(inputs_.begin(), inputs_.end(),
                       [&](const auto &input) { return input.name() == name; })) {
        compute_.Shapes().Remove(name);
      }
    }
  };
  remove_initializer_values(initializers, removed_initializers);
  remove_initializer_values(extended_initializers_, removed_extended);
  for (const auto &addition : added_initializers) {
    affected_values.insert(addition.initializer->name().value());
  }
  std::unordered_set<std::string> retired_outputs;
  for (const NodeProto *node : removed)
    for (const auto &output : node->output())
      if (!output.empty())
        retired_outputs.insert(output.value());
  for (const NodeProto *node : nodes_by_position)
    if (node != nullptr)
      for (const auto &output : node->output())
        retired_outputs.erase(output.value());
  // Nested inference must see replacement capture values, not the retired initializers.
  initializers = std::move(rebuilt_initializers);
  for (const auto &initializer : initializers)
    retired_outputs.erase(initializer.name().value());
  if (!removed_extended.empty())
    extended_initializers_ = std::move(rebuilt_extended_initializers);
  for (const auto &addition : added_initializers) {
    const auto &initializer = *addition.initializer;
    if (std::none_of(inputs_.begin(), inputs_.end(),
                     [&](const auto &input) { return input.name() == initializer.name(); })) {
      core::symbolic::SymTensor descriptor;
      if (core::symbolic::SymTensorFromTensorProto(initializer, descriptor))
        compute_.Shapes().Set(initializer.name().value(), std::move(descriptor));
      compute_.SeedConstant(initializer.name().value());
    }
  }
  std::unordered_map<NodeProto *, std::unordered_set<std::string>> nested_imports;
  std::size_t original_position = 0;
  for (std::size_t position = 0; position < final_node_count; ++position) {
    if (nodes_by_position[position] != nullptr) {
      rebuilt.push_back(utils::CopyWithSharedTensorStorage(*nodes_by_position[position]));
      NodeProto &node = rebuilt.back();
      // Replaying older plans or a model diff must preserve optional absent names.
      if (!node.name().empty())
        AssignNodeName(node);
      if (NodeCarriesSubgraph(node)) {
        std::unordered_set<std::string> excluded(node.output().begin(), node.output().end());
        excluded.insert(retired_outputs.begin(), retired_outputs.end());
        nested_imports.emplace(&node, std::move(excluded));
      }
      old_indices.push_back(nodes.size());
      for (const auto &output : node.output()) {
        if (!output.empty()) {
          names_.insert(output.value());
        }
      }
      continue;
    }
    while (original_position < nodes.size() &&
           removed.find(&nodes[original_position]) != removed.end()) {
      ++original_position;
    }
    if (original_position == nodes.size()) {
      throw BuilderError("ApplyRewriting: added node positions leave no slot for a retained node.");
    }
    rebuilt.add();
    old_indices.push_back(original_position);
    rebuilt.get(rebuilt.size() - 1) = nodes.shared_at(original_position++);
  }
  while (original_position < nodes.size() &&
         removed.find(&nodes[original_position]) != removed.end()) {
    ++original_position;
  }
  if (original_position != nodes.size()) {
    throw BuilderError(
        "ApplyRewriting: added node positions do not leave enough slots for retained nodes.");
  }
  nodes = std::move(rebuilt);
  PruneValueInfos();
  RefreshAfterRewriting(old_indices, std::move(affected_values));
  // Import children only after enclosing producers publish their target values and descriptors.
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    auto &node = nodes[index];
    const auto pending = nested_imports.find(&node);
    if (pending == nested_imports.end())
      continue;
    for (std::size_t later = index + 1; later < nodes.size(); ++later)
      for (const auto &output : nodes[later].output())
        if (!output.empty())
          pending->second.insert(output.value());
    node.ref_attribute() = ImportAttributes(node, pending->second);
    SyncInferredSubgraphsFrom(index, Shapes(), {});
  }
}

void GraphBuilder::AddRewriting(const std::string &name, const RewritingProto &rewrites) {
  if (parent_ != nullptr || is_local_function_)
    throw BuilderError("AddRewriting requires a root model builder.");
  if (name.empty() || rewritings_.count(name) != 0)
    throw BuilderError("AddRewriting: empty or duplicate variant name '" + name + "'.");
  rewritings_.emplace(name, utils::CopyWithSharedTensorStorage(rewrites));
}

ModelProto ApplyNamedModelRewriting(const ModelProto &model, const std::string &name,
                                    GraphBuilder::SchemaLookupFn schema_lookup) {
  const auto &rewritings = model.rewritings();
  const auto found = rewritings.find(name);
  if (found == rewritings.end()) {
    std::string message = "Unknown rewriting '" + name + "'. Available rewritings: ";
    if (rewritings.empty())
      message += "(none)";
    for (auto it = rewritings.begin(); it != rewritings.end(); ++it) {
      if (it != rewritings.begin())
        message += ", ";
      message += "'" + it->first + "'";
    }
    throw std::invalid_argument(message + ".");
  }
  std::set<std::string> domains;
  for (const auto &opset : model.opset_import()) {
    const auto domain = NormaliseDomain(opset.domain());
    if (!domains.insert(domain).second)
      throw std::invalid_argument("ApplyNamedModelRewriting: duplicate opset import for domain '" +
                                  domain + "'.");
  }
  GraphBuilder function_orderer("function_orderer", schema_lookup);
  ModelProto ordered_model = utils::CopyWithSharedTensorStorage(model);
  ordered_model.ref_functions() =
      function_orderer.DependencyOrderFunctions(std::move(ordered_model.ref_functions()));
  return GraphBuilder(ordered_model, std::move(schema_lookup))
      .ApplyRewritings(found->second)
      .ToModel();
}

GraphBuilder GraphBuilder::ApplyRewritings(const std::string &name) const {
  const auto found = rewritings_.find(name);
  if (found == rewritings_.end())
    throw BuilderError("ApplyRewritings: unknown variant '" + name + "'.");
  GraphBuilder result = ApplyRewritings(found->second);
  const auto device = device_ == Device::kUndefined ? Device::kCPU : device_;
  std::set<FunctionKey> active, checked;
  std::function<void(const utils::RepeatedProtoField<NodeProto> &, std::size_t,
                     const GraphBuilder *)>
      check = [&](const utils::RepeatedProtoField<NodeProto> &nodes, std::size_t depth,
                  const GraphBuilder *scope) {
        if (depth >= 64)
          throw BuilderError("ApplyRewritings: implementation dependency nesting exceeds 64.");
        for (const auto &node : nodes) {
          const std::string key =
              RewriteDomain(node.domain().value()) + ":" + node.op_type().value();
          const bool registered = core::runtime::detail::HasRegisteredNodeKernel(node, device);
          if (RewriteDomain(node.domain().value()) == kDefaultOnnxDomain &&
              node.op_type() == "SequenceMap" && !core::runtime::GetSequenceMapPackFn()) {
            throw BuilderError("ApplyRewritings '" + name +
                               "': no SequenceMap packing function has been registered.");
          }
          const auto &functions = result.Shapes().LocalFunctions();
          const auto found_function = functions.find(
              ShapesContext::LocalFunctionKey(node.domain(), node.op_type(), node.overload()));
          const auto *function =
              !registered && found_function != functions.end() ? found_function->second : nullptr;
          if (function != nullptr) {
            const auto key = Identity(*function);
            const bool cacheable =
                function->attribute().empty() && function->attribute_proto().empty();
            if (!cacheable || checked.count(key) == 0) {
              if (!active.insert(key).second)
                throw BuilderError("ApplyRewritings: recursive local function dependency.");
              if (cacheable) {
                check(function->node(), depth + 1, nullptr);
              } else {
                NodeProto call = node;
                if (scope != nullptr)
                  scope->MaterializeGraphReferences(call, /*share_initializers=*/true);
                const auto bound = core::runtime::detail::BindFunctionAttributes(*function, call);
                check(bound.node(), depth + 1, nullptr);
              }
              active.erase(key);
              if (cacheable)
                checked.insert(key);
            }
            continue;
          } else {
            if (!registered) {
              throw BuilderError("ApplyRewritings '" + name + "': no implementation for '" + key +
                                 "'.");
            }
          }
          if (scope != nullptr) {
            for (const auto *child : scope->ReferencedSubgraphs(node))
              check(child->Nodes(), depth + 1, child);
          } else {
            for (const auto &attribute : node.attribute()) {
              if (attribute.has_g())
                check(attribute.g().node(), depth + 1, nullptr);
              for (const auto &graph : attribute.graphs())
                check(graph.node(), depth + 1, nullptr);
            }
          }
        }
      };
  check(result.Nodes(), 0, &result);
  result.set_device(device_);
  return result;
}

ModelProto GraphBuilder::RewritingReference() const {
  ModelProto model = model_template_;
  *model.mutable_graph() = BuildGraph();
  model.clr_functions();
  const auto collect = [&](const auto &self, const GraphBuilder &scope) -> void {
    for (const auto &function : scope.local_functions_) {
      MergeFunction(model.ref_functions(), function->BuildFunction(function->function_domain_));
      self(self, *function);
    }
    for (const auto &subgraph : scope.subgraphs_)
      self(self, *subgraph);
  };
  collect(collect, *this);
  return model;
}

uint64_t GraphBuilder::RewritingHash() const { return RewritingReference().RewritingHash(); }

void GraphBuilder::ApplyNodeMoves(const utils::RepeatedProtoField<MoveNodeProto> &moves) {
  if (moves.empty())
    return;
  std::map<std::string, std::vector<GraphBuilder *>> functions;
  const auto collect = [&](const auto &self, GraphBuilder &scope) -> void {
    for (const auto &function : scope.local_functions_) {
      functions[ShapesContext::LocalFunctionKey(function->function_domain_, function->name_,
                                                function->function_template_.overload())]
          .push_back(function.get());
      self(self, *function);
    }
    for (const auto &subgraph : scope.subgraphs_)
      self(self, *subgraph);
  };
  collect(collect, *this);
  std::map<GraphBuilder *, std::vector<const MoveNodeProto *>> groups;
  std::map<NodeMoveScope, std::vector<GraphBuilder *>> scopes;
  for (const auto &move : moves) {
    const auto [scope, inserted] =
        scopes.emplace(NodeMoveScopeKey(move), std::vector<GraphBuilder *>{});
    if (inserted) {
      scope->second = {this};
      if (!move.function_id().empty()) {
        const auto found = functions.find(move.function_id().value());
        if (found == functions.end())
          throw BuilderError("MoveNodeProto: unknown local function.");
        scope->second = found->second;
      }
      for (auto *&target : scope->second)
        for (const auto &component : move.graph_path())
          target = &NamedBuilderOrThrow(target->subgraphs_, component.value(), "subgraph");
    }
    for (auto *target : scope->second)
      groups[target].push_back(&move);
  }
  std::map<GraphBuilder *, std::vector<std::size_t>> orders;
  for (const auto &[scope, group] : groups) {
    auto order = MoveNodeOrder(scope->nodes_.size(), group, false);
    scope->ValidateNodeOrder(&order);
    orders.emplace(scope, std::move(order));
  }
  for (const auto &[scope, order] : orders) {
    utils::RepeatedProtoField<NodeProto> moved;
    moved.reserve(scope->nodes_.size());
    for (const auto position : order)
      moved.push_back(std::move(scope->nodes_[position]));
    scope->nodes_ = std::move(moved);
    std::vector<std::vector<std::string>> references(scope->nodes_.size());
    for (std::size_t position = 0; position < scope->nodes_.size(); ++position)
      scope->CollectNodeReferences(scope->nodes_[position], references[position]);
    scope->compute_.UpdateNodes(scope->nodes_, order, references, {}, scope->device_,
                                scope->MemoryNodeMaterializer());
    scope->RefreshAfterMutation();
    scope->InvalidateRewritings();
  }
}

GraphBuilder GraphBuilder::ApplyRewritings(const RewritingProto &rewrites) const {
  return ReplayRewritings(rewrites, nullptr);
}

RewritingProto GraphBuilder::CaptureRewritings(const RewritingProto &rewrites) const {
  if (rewrites.has_hash_before() || rewrites.has_hash_after())
    throw BuilderError("CaptureRewritings: the plan already contains hashes.");
  std::pair<uint64_t, uint64_t> hashes;
  ReplayRewritings(rewrites, &hashes);
  auto result = utils::CopyWithSharedTensorStorage(rewrites);
  result.set_hash_before(hashes.first);
  result.set_hash_after(hashes.second);
  return result;
}

RewritingProto GraphBuilder::DiffRewritings(const ModelProto &target_model,
                                            const std::string &base_dir,
                                            const std::string &target_dir) const {
  if (parent_ != nullptr || is_local_function_ || !target_model.has_graph())
    throw BuilderError("DiffRewritings requires two complete root models.");
  GraphBuilder target(target_model, schema_lookup_, LocalRegistry());
  return DiffRewritings(target, base_dir, target_dir);
}

RewritingProto GraphBuilder::DiffRewritings(const GraphBuilder &target, const std::string &base_dir,
                                            const std::string &target_dir) const {
  // Check model declarations and opsets before planning graph-local changes.
  if (parent_ != nullptr || is_local_function_ || target.parent_ != nullptr ||
      target.is_local_function_)
    throw BuilderError("DiffRewritings requires two complete root builders.");
  auto before_header = model_template_;
  auto after_header = target.model_template_;
  for (auto *header : {&before_header, &after_header}) {
    if (!header->has_ir_version())
      header->set_ir_version(static_cast<int64_t>(IR_VERSION));
    header->set_producer_name("");
    header->set_producer_version("");
    header->set_doc_string("");
  }
  before_header.ref_struct_types() = Shapes().StructTypes();
  after_header.ref_struct_types() = target.Shapes().StructTypes();
  auto differences = ModelDeclarationDifferences(before_header, after_header);
  for (const auto &[domain, version] : opsets_) {
    const auto found = target.opsets_.find(domain);
    if (found == target.opsets_.end() || found->second != version)
      differences.push_back(
          "opset '" + RewriteDomain(domain) + "' (source " + std::to_string(version) + ", target " +
          (found == target.opsets_.end() ? "absent" : std::to_string(found->second)) +
          "); removing or changing an existing opset is unsupported");
  }
  if (!differences.empty()) {
    std::string message = "DiffRewritings: incompatible model declarations: ";
    for (std::size_t i = 0; i < differences.size(); ++i)
      message += (i == 0 ? "" : "; ") + differences[i];
    throw BuilderError(message + ".");
  }
  RewritingProto plan;
  for (const auto &[domain, version] : target.opsets_) {
    if (opsets_.count(domain) == 0) {
      auto *opset = plan.add_required_opset_imports();
      opset->set_domain(domain);
      opset->set_version(version);
    }
  }
  // Validate storage metadata even when an unchanged tensor takes the no-I/O path.
  const auto validate_tensor = [](const TensorProto &tensor) {
    if (!TensorProto::DataType_IsValid(tensor.data_type()) ||
        tensor.data_type() == TensorProto::UNDEFINED)
      throw BuilderError("DiffRewritings: invalid initializer dtype.");
    bool empty = false;
    for (const auto dim : tensor.dims()) {
      if (dim < 0)
        throw BuilderError("DiffRewritings: negative initializer dimension.");
      empty |= dim == 0;
    }
    if (tensor.data_location() == TensorProto::EXTERNAL) {
      std::unordered_set<std::string> keys;
      bool has_location = false;
      uint64_t offset = 0, length = 0;
      for (const auto &entry : tensor.external_data()) {
        const auto key = entry.key().value();
        if (!keys.insert(key).second)
          throw BuilderError("DiffRewritings: duplicate external data key.");
        if (key == "location") {
          has_location = IsSafeExternalDataLocation(entry.value().sv());
        } else if (key == "offset" || key == "length" || key == "size") {
          uint64_t value = 0;
          const auto &text = entry.value();
          const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
          if (parsed.ec != std::errc() || parsed.ptr != text.data() + text.size() ||
              value > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()))
            throw BuilderError("DiffRewritings: invalid external tensor byte range.");
          (key == "offset" ? offset : length) = value;
        }
      }
      if (!has_location || (keys.count("length") != 0 && keys.count("size") != 0) ||
          offset > static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) - length)
        throw BuilderError("DiffRewritings: invalid external tensor location or byte range.");
    } else if (!tensor.HasDeferredWeight() && !empty && tensor.raw_data().empty() &&
               tensor.float_data().empty() && tensor.int32_data().empty() &&
               tensor.int64_data().empty() && tensor.uint64_data().empty() &&
               tensor.double_data().empty() && tensor.string_data().empty()) {
      throw BuilderError("DiffRewritings: missing initializer payload; do not use skip_raw_data.");
    }
  };
  const auto strip_annotations = [](auto &message) {
    utils::RepeatedProtoField<StringStringEntryProto> retained;
    for (const auto &entry : message.metadata_props()) {
      const auto &key = entry.key();
      if (key != core::compute::kValueTagMetadataKey &&
          key != core::compute::kValueTagsMetadataKey &&
          key != core::compute::kNodeTagMetadataKey &&
          key != core::compute::kInPlaceReuseMetadataKey &&
          key != core::compute::kLifetimeNamesEncodingMetadataKey &&
          key != core::compute::kReleaseAfterMetadataKey &&
          key != core::compute::kNotUsedAfterMetadataKey &&
          key != core::compute::kReleaseAfterShapeTagMetadataKey &&
          key != core::compute::kConstantMetadataKey &&
          key != core::compute::kNodePeakMemoryMetadataKey &&
          key != core::compute::kNodePeakMemoryMaxMetadataKey &&
          key != core::compute::kNodePeakMemoryAverageMetadataKey)
        retained.push_back(entry);
    }
    message.ref_metadata_props() = std::move(retained);
  };
  // Compare payloads only when shared backing sources cannot establish equality.
  const auto same_tensor = [&](const TensorProto &left, const TensorProto &right,
                               const std::string &left_dir, const std::string &right_dir) {
    validate_tensor(left);
    validate_tensor(right);
    auto a = utils::CopyWithSharedTensorStorage(left);
    auto b = utils::CopyWithSharedTensorStorage(right);
    a.set_doc_string("");
    b.set_doc_string("");
    strip_annotations(a);
    strip_annotations(b);
    const auto external_path = [](const TensorProto &tensor, const std::string &dir) {
      for (const auto &entry : tensor.external_data())
        if (entry.key() == "location")
          return std::filesystem::absolute(std::filesystem::path(dir) / entry.value().value())
              .lexically_normal();
      throw BuilderError("DiffRewritings: external tensor has no location.");
    };
    const bool external_a = a.data_location() == TensorProto::EXTERNAL;
    const bool external_b = b.data_location() == TensorProto::EXTERNAL;
    const bool deferred = a.HasDeferredWeight() || b.HasDeferredWeight();
    const bool same_source =
        deferred ? HaveSameDeferredWeightSource(a, b)
                 : (!external_a ||
                    (external_b && external_path(a, left_dir) == external_path(b, right_dir)));
    if (same_source && a.Equals(b))
      return true;
    if (a.HasDeferredWeight())
      a.LoadDeferredWeight();
    else if (external_a && a.raw_data().empty())
      a.LoadExternalData(left_dir);
    if (b.HasDeferredWeight())
      b.LoadDeferredWeight();
    else if (external_b && b.raw_data().empty())
      b.LoadExternalData(right_dir);
    a.clr_external_data();
    b.clr_external_data();
    a.set_data_location(TensorProto::DEFAULT);
    b.set_data_location(TensorProto::DEFAULT);
    const auto left_value = core::runtime::TensorFromProto(a);
    const auto right_value = core::runtime::TensorFromProto(b);
    if (left_value.string_data != right_value.string_data ||
        left_value.size_bytes() != right_value.size_bytes() ||
        (left_value.size_bytes() != 0 &&
         std::memcmp(left_value.bytes(), right_value.bytes(), left_value.size_bytes()) != 0))
      return false;
    const auto clear_payload = [](TensorProto &tensor) {
      tensor.clear_raw_data();
      tensor.clr_float_data();
      tensor.clr_int32_data();
      tensor.clr_int64_data();
      tensor.clr_uint64_data();
      tensor.clr_double_data();
      tensor.clr_string_data();
    };
    clear_payload(a);
    clear_payload(b);
    return a.Equals(b);
  };
  // Detach copied deferred weights and embed external payloads from other directories.
  const bool same_storage_directory =
      std::filesystem::absolute(base_dir.empty() ? "." : base_dir).lexically_normal() ==
      std::filesystem::absolute(target_dir.empty() ? "." : target_dir).lexically_normal();
  const auto copy_initializer = [&](const TensorProto &tensor) {
    validate_tensor(tensor);
    auto result = utils::CopyWithSharedTensorStorage(tensor);
    const bool deferred = result.HasDeferredWeight();
    if (deferred) {
      result.LoadDeferredWeight();
      result.deferred_weight_source.reset();
    }
    if (deferred || (!same_storage_directory && result.data_location() == TensorProto::EXTERNAL)) {
      if (!deferred && result.raw_data().empty())
        result.LoadExternalData(target_dir);
      result.clr_external_data();
      result.set_data_location(TensorProto::DEFAULT);
    }
    return result;
  };
  const auto validate_extended_storage = [&](const GraphProto &graph) {
    if (same_storage_directory)
      return;
    const auto external = [](const auto &value) {
      return value.data_location() == TensorProto::EXTERNAL;
    };
    for (const auto &initializer : graph.extended_initializer()) {
      if (initializer.has_encoded_value() && external(initializer.encoded_value()))
        throw BuilderError("DiffRewritings: external encoded declarations require the same "
                           "storage directory.");
      if (initializer.has_paged_cache())
        for (const auto &block : initializer.paged_cache().blocks())
          if ((block.has_key() && external(block.key())) ||
              (block.has_value() && external(block.value())) ||
              (block.has_encoded_key() && external(block.encoded_key())) ||
              (block.has_encoded_value() && external(block.encoded_value())))
            throw BuilderError("DiffRewritings: external cache declarations require the same "
                               "storage directory.");
      if (!initializer.has_view() && !initializer.has_chart())
        continue;
      const ViewProto *view =
          initializer.has_view() ? &initializer.view() : &initializer.chart().view();
      for (; view != nullptr; view = view->has_column_index() ? &view->column_index() : nullptr)
        for (const auto &block : view->blocks())
          if ((block.has_tensor() && external(block.tensor())) ||
              (block.has_encoded_value() && external(block.encoded_value())) ||
              (block.has_validity() && external(block.validity())) ||
              (block.has_dictionary() && external(block.dictionary())))
            throw BuilderError("DiffRewritings: external view declarations require the same "
                               "storage directory.");
    }
  };
  // Use one traversal for node attributes, function defaults, and materialized subgraphs.
  const auto tensor_fields = [&](auto &message) {
    std::vector<TensorProto *> tensors;
    const auto visit = [&](const auto &self, auto &value) -> void {
      using Message = std::remove_cvref_t<decltype(value)>;
      if constexpr (std::is_same_v<Message, TensorProto>) {
        tensors.push_back(&value);
      } else {
        if constexpr (std::is_same_v<Message, GraphProto>)
          validate_extended_storage(value);
        if constexpr (std::is_same_v<Message, SparseTensorProto>) {
          self(self, value.ref_values());
          self(self, value.ref_indices());
        }
        if constexpr (std::is_same_v<Message, AttributeProto>) {
          if (value.has_t())
            self(self, value.ref_t());
          if (value.has_sparse_tensor())
            self(self, value.ref_sparse_tensor());
          if (value.has_g())
            self(self, value.ref_g());
          for (auto &tensor : value.ref_tensors())
            self(self, tensor);
          for (auto &tensor : value.ref_sparse_tensors())
            self(self, tensor);
          for (auto &graph : value.ref_graphs())
            self(self, graph);
        }
        if constexpr (requires { value.ref_node(); })
          for (auto &node : value.ref_node())
            self(self, node);
        if constexpr (requires { value.ref_attribute(); })
          for (auto &attribute : value.ref_attribute())
            self(self, attribute);
        if constexpr (requires { value.ref_attribute_proto(); })
          for (auto &attribute : value.ref_attribute_proto())
            self(self, attribute);
        if constexpr (requires { value.ref_initializer(); })
          for (auto &tensor : value.ref_initializer())
            self(self, tensor);
        if constexpr (requires { value.ref_sparse_initializer(); })
          for (auto &tensor : value.ref_sparse_initializer())
            self(self, tensor);
      }
    };
    visit(visit, message);
    return tensors;
  };
  const auto same_message = [&](const auto &left, const auto &right, const std::string &left_dir,
                                const std::string &right_dir, std::string *difference = nullptr) {
    auto a = utils::CopyWithSharedTensorStorage(left);
    auto b = utils::CopyWithSharedTensorStorage(right);
    const auto left_tensors = tensor_fields(a);
    const auto right_tensors = tensor_fields(b);
    if (left_tensors.size() != right_tensors.size()) {
      if (difference != nullptr)
        *difference = "tensor count differs (" + std::to_string(left_tensors.size()) +
                      " != " + std::to_string(right_tensors.size()) + ")";
      return false;
    }
    for (std::size_t i = 0; i < left_tensors.size(); ++i) {
      if (!same_tensor(*left_tensors[i], *right_tensors[i], left_dir, right_dir)) {
        if (difference != nullptr)
          *difference = "tensor '" + left_tensors[i]->name().value() + "' differs";
        return false;
      }
      *left_tensors[i] = TensorProto();
      *right_tensors[i] = TensorProto();
    }
    return a.Equals(b, difference);
  };
  const auto copy_message = [&](const auto &message) {
    auto result = utils::CopyWithSharedTensorStorage(message);
    for (auto *tensor : tensor_fields(result))
      *tensor = copy_initializer(*tensor);
    return result;
  };
  // Index nodes by stable value identity and ignore regenerated diagnostic annotations.
  const auto node_key = [](const NodeProto &node, std::size_t position) {
    for (const auto &output : node.output())
      if (!output.empty())
        return "output:" + output.value();
    return node.name().empty() ? "position:" + std::to_string(position)
                               : "name:" + node.name().value();
  };
  const auto skeleton = [&](const GraphBuilder &scope, const NodeProto &node) {
    auto result = utils::CopyWithSharedTensorStorage(node);
    result.set_name("");
    result.set_doc_string("");
    strip_annotations(result);
    for (auto &attribute : result.ref_attribute()) {
      attribute.set_doc_string("");
      if (scope.IsGraphReference(node, attribute)) {
        const auto name = scope.GraphAttributeName(attribute);
        const bool single = attribute.type() == AttributeProto::STRING;
        const auto count = attribute.strings().size();
        attribute = AttributeProto();
        attribute.set_name(name);
        if (single) {
          attribute.set_type(AttributeProto::GRAPH);
          attribute.mutable_g();
        } else {
          attribute.set_type(AttributeProto::GRAPHS);
          for (std::size_t i = 0; i < count; ++i)
            attribute.add_graphs();
        }
      }
    }
    return result;
  };
  // Existing local functions must keep the same definition, including tensor contents.
  std::map<FunctionKey, FunctionProto> source_functions;
  std::map<FunctionKey, FunctionProto> target_functions;
  const auto collect = [&](const auto &self, const GraphBuilder &scope,
                           std::map<FunctionKey, FunctionProto> &functions,
                           const std::string &directory) -> void {
    for (const auto &function : scope.local_functions_) {
      auto definition = function->BuildFunction(function->function_domain_);
      const auto [found, inserted] =
          functions.emplace(Identity(definition), utils::CopyWithSharedTensorStorage(definition));
      if (!inserted && !same_message(found->second, definition, directory, directory))
        throw BuilderError("DiffRewritings: conflicting local function definitions.");
      self(self, *function, functions, directory);
    }
    for (const auto &child : scope.subgraphs_)
      self(self, *child, functions, directory);
  };
  collect(collect, *this, source_functions, base_dir);
  collect(collect, target, target_functions, target_dir);
  const auto function_name = [](const FunctionKey &key) {
    const auto &[domain, name, overload] = key;
    return "'" + domain + ":" + name + (overload.empty() ? "" : ":" + overload) + "'";
  };
  for (const auto &[key, function] : target_functions) {
    const auto found = source_functions.find(key);
    if (found != source_functions.end()) {
      std::string difference;
      if (!same_message(found->second, function, base_dir, target_dir, &difference))
        throw BuilderError("DiffRewritings: conflicting local function definitions for " +
                           function_name(key) + ": " + difference + ".");
    } else {
      plan.ref_added_functions().push_back(copy_message(function));
    }
  }
  std::string removed_functions;
  for (const auto &[key, function] : source_functions)
    if (target_functions.count(key) == 0)
      removed_functions += (removed_functions.empty() ? "" : ", ") + function_name(key);
  if (!removed_functions.empty())
    throw BuilderError(
        "DiffRewritings: removing local functions is unsupported: " + removed_functions + ".");
  // Express initializer permutations through an ordinary local-function preparation recipe.
  std::string forwarding_name;
  const auto forwarding_call = [&](const std::string &name) {
    NodeProto call;
    call.set_domain("onnx_light.rewriting");
    if (forwarding_name.empty()) {
      std::size_t suffix = 0;
      do {
        forwarding_name = "ForwardInitializer_" + std::to_string(suffix++);
        call.set_op_type(forwarding_name);
      } while (source_functions.count(Identity(call)) != 0 ||
               target_functions.count(Identity(call)) != 0 || HasPreparationKernel(call));
      auto *function = plan.add_added_functions();
      function->set_domain(call.domain());
      function->set_name(forwarding_name);
      function->add_input("value");
      function->add_output("value");
    }
    call.set_op_type(forwarding_name);
    call.add_input(name);
    call.add_output(name);
    return call;
  };
  const auto diff_scope = [&](const auto &self, const GraphBuilder &source,
                              const GraphBuilder &destination,
                              const std::vector<std::string> &path) -> void {
    // Preserve each scope's public interface, declarations, and effective value tags.
    auto a = utils::CopyWithSharedTensorStorage(source.graph_template_);
    auto b = utils::CopyWithSharedTensorStorage(destination.graph_template_);
    a.set_name("");
    b.set_name("");
    a.set_doc_string("");
    b.set_doc_string("");
    a.ref_input() = source.inputs_;
    b.ref_input() = destination.inputs_;
    a.ref_output() = source.outputs_;
    b.ref_output() = destination.outputs_;
    const auto normalize_interface = [&](auto &values, const GraphBuilder &scope) {
      for (auto &value : values) {
        value.set_doc_string("");
        const auto &name = value.name().value();
        if (!value.has_type()) {
          if (scope.Shapes().HasType(name))
            *value.mutable_type() = scope.Shapes().GetType(name);
          else if (scope.HasShape(name))
            core::symbolic::SymTensorToValueInfo(scope.GetShape(name), value);
        }
        const auto &source_tags = source.Compute().ValueTags();
        const auto &target_tags = destination.Compute().ValueTags();
        const auto source_tag = source_tags.find(name);
        const auto target_tag = target_tags.find(name);
        if ((source_tag == source_tags.end()) != (target_tag == target_tags.end()) ||
            (source_tag != source_tags.end() && source_tag->second != target_tag->second))
          throw BuilderError("DiffRewritings: incompatible interface value tags.");
        strip_annotations(value);
      }
    };
    normalize_interface(a.ref_input(), source);
    normalize_interface(b.ref_input(), destination);
    normalize_interface(a.ref_output(), source);
    normalize_interface(b.ref_output(), destination);
    const auto value_metadata = [&](const GraphBuilder &scope) {
      std::map<std::string, ValueInfoProto> metadata;
      for (const auto &value : scope.value_infos_) {
        ValueInfoProto entry;
        entry.set_name(value.name().value());
        entry.ref_metadata_props() = value.metadata_props();
        strip_annotations(entry);
        if (!entry.metadata_props().empty())
          metadata.emplace(entry.name().value(), std::move(entry));
      }
      return metadata;
    };
    const auto source_metadata = value_metadata(source);
    const auto target_metadata = value_metadata(destination);
    std::set<std::string> changed_metadata;
    for (const auto &[name, value] : source_metadata) {
      const auto found = target_metadata.find(name);
      if (found == target_metadata.end() || !value.Equals(found->second))
        changed_metadata.insert(name);
    }
    for (const auto &[name, value] : target_metadata)
      if (source_metadata.count(name) == 0)
        changed_metadata.insert(name);
    if (!changed_metadata.empty()) {
      constexpr std::size_t kMaxReportedNames = 10;
      std::string names;
      std::size_t reported = 0;
      for (const auto &name : changed_metadata) {
        if (reported++ == kMaxReportedNames)
          break;
        names += (names.empty() ? "'" : ", '") + name + "'";
      }
      if (changed_metadata.size() > kMaxReportedNames)
        names += " and " + std::to_string(changed_metadata.size() - kMaxReportedNames) + " more";
      throw BuilderError(
          "DiffRewritings: changing internal value metadata is unsupported: " + names + ".");
    }
    a.ref_extended_initializer() =
        utils::CopyWithSharedTensorStorage(source.extended_initializers_);
    b.ref_extended_initializer() =
        utils::CopyWithSharedTensorStorage(destination.extended_initializers_);
    if (!same_storage_directory) {
      const auto external = [](const auto &value) {
        return value.data_location() == TensorProto::EXTERNAL;
      };
      for (const auto *header : {&a, &b}) {
        for (const auto &sparse : header->sparse_initializer())
          if (external(sparse.values()) || external(sparse.indices()))
            throw BuilderError("DiffRewritings: external sparse declarations require the same "
                               "storage directory.");
        validate_extended_storage(*header);
      }
    }
    std::vector<std::string> interface_differences;
    AppendInterfaceDifferences("input", a.input(), b.input(), interface_differences);
    AppendInterfaceDifferences("output", a.output(), b.output(), interface_differences);
    std::string difference;
    if (interface_differences.empty() && !same_message(a, b, base_dir, target_dir, &difference))
      interface_differences.push_back(difference);
    if (!interface_differences.empty()) {
      constexpr std::size_t kMaxReportedDifferences = 10;
      std::string message =
          "DiffRewritings: incompatible graph interface or persistent declarations: ";
      for (std::size_t i = 0; i < interface_differences.size() && i < kMaxReportedDifferences; ++i)
        message += (i == 0 ? "" : "; ") + interface_differences[i];
      if (interface_differences.size() > kMaxReportedDifferences)
        message += "; and " +
                   std::to_string(interface_differences.size() - kMaxReportedDifferences) + " more";
      throw BuilderError(message + ".");
    }
    for (const auto &initializer : source.initializers_)
      validate_tensor(initializer);
    for (const auto &initializer : destination.initializers_)
      validate_tensor(initializer);
    // Stage genuinely new constants early, but replace existing producers atomically.
    LocalRewritingProto edit;
    edit.set_pattern_name("ModelDiff");
    for (const auto &component : path)
      edit.add_graph_path(component);
    LocalRewritingProto additions;
    additions.set_pattern_name("ModelDiffInitializers");
    for (const auto &component : path)
      additions.add_graph_path(component);
    std::unordered_map<std::string, std::size_t> initializers;
    for (std::size_t i = 0; i < source.initializers_.size(); ++i)
      initializers.emplace(source.initializers_[i].name().value(), i);
    std::unordered_set<std::size_t> kept_initializers;
    for (std::size_t i = 0; i < destination.initializers_.size(); ++i) {
      const auto &initializer = destination.initializers_[i];
      const auto found = initializers.find(initializer.name().value());
      if (found != initializers.end() &&
          same_tensor(source.initializers_[found->second], initializer, base_dir, target_dir)) {
        kept_initializers.insert(found->second);
      } else {
        if (found == initializers.end() && !source.HasName(initializer.name().value())) {
          additions.add_added_initializer_positions(source.initializers_.size() +
                                                    additions.added_initializers().size());
          additions.ref_added_initializers().push_back(copy_initializer(initializer));
        } else {
          edit.ref_added_initializers().push_back(copy_initializer(initializer));
          edit.add_added_initializer_positions(i);
        }
      }
    }
    for (std::size_t i = 0; i < source.initializers_.size(); ++i)
      if (kept_initializers.count(i) == 0)
        edit.add_removed_initializers(i);
    // Forward only the constants whose positions still differ after ordinary edits.
    std::vector<std::string> retained_names;
    for (std::size_t i = 0; i < source.initializers_.size(); ++i)
      if (kept_initializers.count(i) != 0)
        retained_names.push_back(source.initializers_[i].name().value());
    for (const auto &initializer : additions.added_initializers())
      retained_names.push_back(initializer.name().value());
    std::vector<std::string> current_order(destination.initializers_.size());
    for (std::size_t i = 0; i < edit.added_initializers().size(); ++i)
      current_order.at(edit.added_initializer_positions(i)) =
          edit.added_initializers(i).name().value();
    std::size_t retained_position = 0;
    for (auto &name : current_order)
      if (name.empty())
        name = retained_names.at(retained_position++);
    LocalRewritingProto reorder;
    reorder.set_pattern_name("ModelDiffInitializerOrder");
    for (const auto &component : path)
      reorder.add_graph_path(component);
    for (std::size_t i = 0; i < current_order.size(); ++i) {
      const auto &name = destination.initializers_[i].name().value();
      if (current_order[i] == name)
        continue;
      if (std::any_of(source.inputs_.begin(), source.inputs_.end(),
                      [&](const auto &input) { return input.name() == name; }))
        throw BuilderError("DiffRewritings: reordering graph input defaults is unsupported.");
      reorder.add_removed_initializers(i);
      reorder.ref_initializer_calls().push_back(forwarding_call(name));
      reorder.add_computed_initializer_positions(i);
    }
    std::unordered_set<std::string> changed_values;
    for (const auto position : edit.removed_initializers())
      changed_values.insert(source.initializers_[position].name().value());
    for (const auto &initializer : edit.added_initializers())
      changed_values.insert(initializer.name().value());
    for (const auto &initializer : additions.added_initializers())
      changed_values.insert(initializer.name().value());
    // New captures must be visible before descendant edits; old captures
    // remain available until the parent edit retires them.
    if (!additions.added_initializers().empty())
      plan.ref_rewrites().push_back(std::move(additions));

    // New or replaced enclosing captures require atomic subgraph replacement.
    std::unordered_map<std::string, std::size_t> nodes;
    for (std::size_t i = 0; i < source.nodes_.size(); ++i)
      if (!nodes.emplace(node_key(source.nodes_[i], i), i).second)
        throw BuilderError("DiffRewritings: ambiguous source node identity.");
    std::unordered_map<std::size_t, std::size_t> kept_nodes;
    for (std::size_t i = 0; i < destination.nodes_.size(); ++i) {
      const auto &node = destination.nodes_[i];
      const auto found = nodes.find(node_key(node, i));
      bool retained =
          found != nodes.end() && same_message(skeleton(source, source.nodes_[found->second]),
                                               skeleton(destination, node), base_dir, target_dir);
      std::vector<std::string> references;
      destination.CollectNodeReferences(node, references);
      const bool consumes_changed =
          std::any_of(references.begin(), references.end(),
                      [&](const auto &name) { return changed_values.count(name) != 0; });
      if (retained && !destination.ReferencedSubgraphs(node).empty()) {
        retained =
            !consumes_changed &&
            std::all_of(references.begin(), references.end(), [&](const auto &name) {
              const auto initializer = initializers.find(name);
              return source.HasName(name) && (initializer == initializers.end() ||
                                              kept_initializers.count(initializer->second) != 0);
            });
      }
      const auto rewrites_before = plan.rewrites().size();
      if (retained) {
        for (const auto &output : node.output()) {
          if (output.empty())
            continue;
          const auto &left = source.Compute().ValueTags();
          const auto &right = destination.Compute().ValueTags();
          const auto a = left.find(output.value());
          const auto b = right.find(output.value());
          if ((a == left.end()) != (b == right.end()) ||
              (a != left.end() && a->second != b->second))
            throw BuilderError("DiffRewritings: changing retained value tags is unsupported.");
        }
        if (!kept_nodes.emplace(found->second, i).second)
          throw BuilderError("DiffRewritings: ambiguous target node identity.");
        const auto children = source.ReferencedSubgraphs(source.nodes_[found->second]);
        const auto targets = destination.ReferencedSubgraphs(node);
        if (children.size() != targets.size())
          throw BuilderError("DiffRewritings: incompatible nested graph count.");
        for (std::size_t child = 0; child < children.size(); ++child) {
          auto child_path = path;
          child_path.push_back(children[child]->name_);
          self(self, *children[child], *targets[child], child_path);
        }
      } else {
        auto materialized = utils::CopyWithSharedTensorStorage(node);
        destination.MaterializeGraphReferences(materialized, true);
        edit.ref_added_nodes().push_back(copy_message(materialized));
        edit.add_added_nodes_positions(i);
      }
      if (!retained || consumes_changed || plan.rewrites().size() != rewrites_before)
        for (const auto &output : node.output())
          if (!output.empty())
            changed_values.insert(output.value());
    }
    for (std::size_t i = 0; i < source.nodes_.size(); ++i)
      if (kept_nodes.count(i) == 0)
        edit.add_matched_nodes(i);
    if (!edit.matched_nodes().empty() || !edit.added_nodes().empty() ||
        !edit.removed_initializers().empty() || !edit.added_initializers().empty())
      plan.ref_rewrites().push_back(std::move(edit));
    if (!reorder.initializer_calls().empty())
      plan.ref_rewrites().push_back(std::move(reorder));
  };
  diff_scope(diff_scope, *this, target, {});
  // Replay edits before computing moves: incremental dependency repair can reorder nodes.
  std::pair<uint64_t, uint64_t> hashes;
  auto reconstructed = ReplayRewritings(plan, &hashes);
  const auto align_nodes = [&](const auto &self, const GraphBuilder &actual,
                               const GraphBuilder &expected,
                               const std::vector<std::string> &path) -> void {
    if (actual.nodes_.size() != expected.nodes_.size())
      throw BuilderError("DiffRewritings: reconstructed node count differs.");
    std::unordered_map<std::string, std::size_t> positions;
    for (std::size_t i = 0; i < expected.nodes_.size(); ++i)
      if (!positions.emplace(node_key(expected.nodes_[i], i), i).second)
        throw BuilderError("DiffRewritings: ambiguous target node identity.");
    for (std::size_t i = 0; i < actual.nodes_.size(); ++i) {
      const auto found = positions.find(node_key(actual.nodes_[i], i));
      if (found == positions.end())
        throw BuilderError("DiffRewritings: reconstructed node identity differs.");
      if (i != found->second) {
        auto *move = plan.add_moved_nodes();
        move->set_from_position(i);
        move->set_to_position(found->second);
        for (const auto &component : path)
          move->add_graph_path(component);
      }
      const auto children = actual.ReferencedSubgraphs(actual.nodes_[i]);
      const auto targets = expected.ReferencedSubgraphs(expected.nodes_[found->second]);
      if (children.size() != targets.size())
        throw BuilderError("DiffRewritings: reconstructed nested graph count differs.");
      for (std::size_t child = 0; child < children.size(); ++child) {
        auto child_path = path;
        child_path.push_back(children[child]->name_);
        self(self, *children[child], *targets[child], child_path);
      }
    }
  };
  align_nodes(align_nodes, reconstructed, target, {});
  reconstructed.ApplyNodeMoves(plan.moved_nodes());
  hashes.second = reconstructed.RewritingHash();
  // Verify target structure, tags, and actual weight contents before recording replay hashes.
  const auto verified_node = [&](const GraphBuilder &scope, const NodeProto &node) {
    auto result = utils::CopyWithSharedTensorStorage(node);
    scope.MaterializeGraphReferences(result, true);
    result.set_name("");
    result.set_doc_string("");
    strip_annotations(result);
    for (auto &attribute : result.ref_attribute()) {
      attribute.set_doc_string("");
      // Nested bodies are verified recursively; semantic strings remain exact.
      if (attribute.has_g())
        attribute.ref_g() = GraphProto();
      for (auto &graph : attribute.ref_graphs())
        graph = GraphProto();
    }
    return result;
  };
  const auto verify_result = [&](const auto &self, const GraphBuilder &actual,
                                 const GraphBuilder &expected) -> void {
    if (actual.Compute().ValueTags() != expected.Compute().ValueTags() ||
        actual.nodes_.size() != expected.nodes_.size() ||
        actual.initializers_.size() != expected.initializers_.size() ||
        actual.graph_template_.sparse_initializer().size() !=
            expected.graph_template_.sparse_initializer().size())
      throw BuilderError("DiffRewritings: reconstructed value tags or node count differ.");
    for (std::size_t i = 0; i < actual.graph_template_.sparse_initializer().size(); ++i)
      if (!same_message(actual.graph_template_.sparse_initializer(i),
                        expected.graph_template_.sparse_initializer(i), base_dir, target_dir))
        throw BuilderError("DiffRewritings: reconstructed sparse initializer differs.");
    for (std::size_t i = 0; i < actual.initializers_.size(); ++i)
      if (!same_tensor(actual.initializers_[i], expected.initializers_[i], base_dir, target_dir))
        throw BuilderError("DiffRewritings: reconstructed initializer differs from the target.");
    for (std::size_t i = 0; i < actual.nodes_.size(); ++i) {
      if (!same_message(verified_node(actual, actual.nodes_[i]),
                        verified_node(expected, expected.nodes_[i]), base_dir, target_dir))
        throw BuilderError("DiffRewritings: reconstructed node differs from the target.");
      const auto children = actual.ReferencedSubgraphs(actual.nodes_[i]);
      const auto targets = expected.ReferencedSubgraphs(expected.nodes_[i]);
      if (children.size() != targets.size())
        throw BuilderError("DiffRewritings: reconstructed nested graph count differs.");
      for (std::size_t child = 0; child < children.size(); ++child)
        self(self, *children[child], *targets[child]);
    }
  };
  verify_result(verify_result, reconstructed, target);
  std::map<FunctionKey, FunctionProto> reconstructed_functions;
  collect(collect, reconstructed, reconstructed_functions, base_dir);
  if (reconstructed_functions.size() != target_functions.size())
    throw BuilderError("DiffRewritings: reconstructed local function count differs.");
  for (const auto &[key, function] : target_functions) {
    const auto found = reconstructed_functions.find(key);
    if (found == reconstructed_functions.end() ||
        !same_message(found->second, function, base_dir, target_dir))
      throw BuilderError("DiffRewritings: reconstructed local function differs from the target.");
  }
  auto captured = utils::CopyWithSharedTensorStorage(plan);
  captured.set_hash_before(hashes.first);
  captured.set_hash_after(hashes.second);
  if (captured.hash_after() != target.RewritingHash())
    throw BuilderError("DiffRewritings: target structural hash differs after validated replay.");
  return captured;
}

GraphBuilder GraphBuilder::ReplayRewritings(const RewritingProto &rewrites,
                                            std::pair<uint64_t, uint64_t> *captured_hashes) const {
  if (parent_ != nullptr || is_local_function_)
    throw BuilderError("ApplyRewritings requires a root model builder.");
  if (captured_hashes == nullptr)
    RequireRewritingHashes(rewrites);
  const auto hash_before = RewritingHash();
  if (captured_hashes == nullptr && hash_before != rewrites.hash_before())
    throw BuilderError("ApplyRewritings: initial structural hash mismatch.");
  ModelProto model = model_template_;
  model.ref_struct_types() = Shapes().StructTypes();
  for (const auto &[domain, version] : opsets_)
    model.add_opset(domain, version);
  for (const auto &opset : rewrites.required_opset_imports())
    MergeImport(model.ref_opset_import(), opset);
  std::map<FunctionKey, const GraphBuilder *> source_function_builders;
  const auto collect_source_functions = [&](const auto &self, const GraphBuilder &scope) -> void {
    for (const auto &function : scope.local_functions_) {
      source_function_builders.emplace(FunctionKey(RewriteDomain(function->function_domain_),
                                                   function->name_,
                                                   function->function_template_.overload().value()),
                                       function.get());
      self(self, *function);
    }
    for (const auto &subgraph : scope.subgraphs_)
      self(self, *subgraph);
  };
  collect_source_functions(collect_source_functions, *this);
  const auto merge_source_functions = [&](const auto &self, const GraphBuilder &scope) -> void {
    for (const auto &function : scope.local_functions_) {
      self(self, *function);
      MergeFunction(model.ref_functions(), function->BuildFunction(function->function_domain_));
    }
    for (const auto &subgraph : scope.subgraphs_)
      self(self, *subgraph);
  };
  merge_source_functions(merge_source_functions, *this);
  std::set<std::string> requested_replacements;
  for (const auto &identity : rewrites.replaced_function_ids())
    requested_replacements.insert(identity.value());
  const auto function_only_callers = FunctionOnlyCallers(
      *this, model.functions(), rewrites.added_functions(), requested_replacements);
  FunctionIndex planned_functions;
  std::set<FunctionKey> new_functions;
  std::set<std::string> replaceable_functions;
  for (const auto &function : rewrites.added_functions()) {
    const auto key = Identity(function);
    const bool existing = source_function_builders.count(key) != 0;
    if (existing)
      replaceable_functions.insert(
          ShapesContext::LocalFunctionKey(function.domain(), function.name(), function.overload()));
    const auto identity =
        ShapesContext::LocalFunctionKey(function.domain(), function.name(), function.overload());
    const bool registered =
        requested_replacements.count(identity) == 0 && function_only_callers.count(identity) == 0 &&
        IsRegisteredFunctionIdentity(*this, function.domain(), function.name(), function.overload(),
                                     &model.opset_import());
    if (registered && existing)
      continue;
    const auto [previous, inserted] = planned_functions.emplace(key, &function);
    if (!inserted && !registered && !previous->second->Equals(function))
      throw BuilderError(
          "ApplyRewritings: conflicting added function definitions for '" +
          ShapesContext::LocalFunctionKey(function.domain(), function.name(), function.overload()) +
          "'.");
    if (!existing)
      new_functions.insert(key);
  }
  std::set<std::string> replaced_functions;
  for (const auto &identity : rewrites.replaced_function_ids()) {
    const std::string &value = identity.value();
    if (replaceable_functions.count(value) == 0) {
      throw BuilderError("ApplyRewritings: replacement function identity '" + value +
                         "' is not replaceable.");
    }
    if (!replaced_functions.insert(value).second) {
      throw BuilderError("ApplyRewritings: duplicate replacement function identity '" + value +
                         "'.");
    }
  }
  if (!new_functions.empty()) {
    const auto check_overrides =
        [&](const auto &self, const NodeProto &node,
            const utils::RepeatedProtoField<OperatorSetIdProto> &imports) -> void {
      if (new_functions.count(Identity(node)) != 0 && !IsRegisteredOperator(node, &imports))
        throw BuilderError("ApplyRewritings: an added function overrides an operation in an "
                           "existing function body.");
      for (const auto &attribute : node.attribute()) {
        if (attribute.has_g())
          for (const auto &child : attribute.g().node())
            self(self, child, imports);
        for (const auto &graph : attribute.graphs())
          for (const auto &child : graph.node())
            self(self, child, imports);
      }
    };
    for (const auto &function : model.functions()) {
      for (const auto &node : function.node())
        check_overrides(check_overrides, node, function.opset_import());
      NodeProto defaults;
      defaults.ref_attribute() = utils::CopyWithSharedTensorStorage(function.attribute_proto());
      check_overrides(check_overrides, defaults, function.opset_import());
    }
  }
  for (const auto &function : rewrites.added_functions()) {
    const auto key = Identity(function);
    if (planned_functions.count(key) == 0 || planned_functions.at(key) != &function)
      continue;
    if (source_function_builders.count(key) == 0) {
      MergeFunction(model.ref_functions(), function);
    }
  }
  model.ref_functions() = GraphBuilder::DependencyOrderFunctions(std::move(model.ref_functions()));
  std::map<FunctionKey, std::size_t> function_positions;
  for (std::size_t index = 0; index < model.functions().size(); ++index)
    function_positions.emplace(Identity(model.functions(index)), index);
  std::set<FunctionKey> changed_definitions;
  for (const auto &[key, function] : planned_functions) {
    const auto position = function_positions.at(key);
    if (!model.functions(position).Equals(*function))
      changed_definitions.insert(key);
  }
  std::set<FunctionKey> conflicting_definitions;
  if (!changed_definitions.empty()) {
    ModelProto comparison;
    comparison.mutable_graph();
    comparison.ref_struct_types() = Shapes().StructTypes();
    for (const auto &[domain, version] : opsets_)
      comparison.add_opset(domain, version);
    comparison.ref_functions() = utils::CopyWithSharedTensorStorage(model.functions());
    for (const auto &key : changed_definitions)
      comparison.ref_functions()[function_positions.at(key)] =
          utils::CopyWithSharedTensorStorage(*planned_functions.at(key));
    comparison.ref_functions() =
        GraphBuilder::DependencyOrderFunctions(std::move(comparison.ref_functions()));
    GraphBuilder normalized(comparison, schema_lookup_, LocalRegistry());
    for (const auto &candidate : normalized.local_functions_) {
      const FunctionKey key{RewriteDomain(candidate->function_domain_), candidate->name_,
                            candidate->function_template_.overload().value()};
      if (changed_definitions.count(key) == 0)
        continue;
      const auto *source = source_function_builders.at(key);
      const auto position = function_positions.at(key);
      auto canonical = candidate->BuildFunction(source->function_domain_);
      if (candidate->opsets_ == source->opsets_)
        canonical.ref_opset_import() = model.functions(position).opset_import();
      if (replaced_functions.count(ShapesContext::LocalFunctionKey(
              canonical.domain(), canonical.name(), canonical.overload())) == 0 &&
          !source->BuildFunction(source->function_domain_).Equals(canonical))
        conflicting_definitions.insert(key);
      model.ref_functions()[position] = std::move(canonical);
    }
    if (!conflicting_definitions.empty()) {
      ModelProto original;
      original.mutable_graph();
      original.ref_struct_types() = Shapes().StructTypes();
      for (const auto &[domain, version] : opsets_)
        original.add_opset(domain, version);
      for (const auto &[key, source] : source_function_builders) {
        (void)key;
        original.ref_functions().push_back(source->BuildFunction(source->function_domain_));
      }
      original.ref_functions() = DependencyOrderFunctions(std::move(original.ref_functions()));
      GraphBuilder normalized_original(original, schema_lookup_, LocalRegistry());
      const auto expected = normalized_original.ToModel();
      auto actual = normalized.ToModel();
      FunctionIndex expected_functions;
      for (const auto &function : expected.functions())
        expected_functions.emplace(Identity(function), &function);
      for (auto &function : actual.ref_functions()) {
        const auto key = Identity(function);
        if (conflicting_definitions.count(key) == 0)
          continue;
        function.set_domain(source_function_builders.at(key)->function_domain_);
        if (expected_functions.at(key)->Equals(function))
          conflicting_definitions.erase(key);
      }
    }
  }
  model.ref_functions() = GraphBuilder::DependencyOrderFunctions(std::move(model.ref_functions()));
  *model.mutable_graph() =
      BuildGraphImpl(/*validate_persistent_bindings=*/true, /*share_initializers=*/true);
  FunctionIndex functions;
  for (const auto &function : model.functions()) {
    functions.emplace(Identity(function), &function);
  }
  for (const auto &node : model.graph().node()) {
    ValidateFunctionCalls(node, functions, *this, &model.opset_import());
  }
  for (const auto &function : model.functions()) {
    for (const auto &node : function.node()) {
      ValidateFunctionCalls(node, functions, *this, &function.opset_import());
    }
    for (const auto &attribute : function.attribute_proto()) {
      NodeProto defaults;
      defaults.ref_attribute().push_back(utils::CopyWithSharedTensorStorage(attribute));
      ValidateFunctionCalls(defaults, functions, *this, &function.opset_import());
    }
  }
  std::set<FunctionKey> preparation_only;
  for (const auto &rewrite : rewrites.rewrites())
    for (const auto &call : rewrite.initializer_calls()) {
      const auto key = Identity(call);
      const auto found = functions.find(key);
      if (found != functions.end() && found->second->node().empty() &&
          source_function_builders.count(key) == 0 && !HasPreparationKernel(call))
        preparation_only.insert(key);
    }
  std::set<FunctionKey> runtime_functions;
  const auto retain_runtime_function = [&](const auto &self, const NodeProto &node) -> void {
    const auto key = Identity(node);
    const auto found = functions.find(key);
    if (found != functions.end() && runtime_functions.insert(key).second) {
      preparation_only.erase(key);
      for (const auto &child : found->second->node())
        self(self, child);
      NodeProto defaults;
      defaults.ref_attribute() =
          utils::CopyWithSharedTensorStorage(found->second->attribute_proto());
      self(self, defaults);
    }
    for (const auto &attribute : node.attribute()) {
      if (attribute.has_g())
        for (const auto &child : attribute.g().node())
          self(self, child);
      for (const auto &graph : attribute.graphs())
        for (const auto &child : graph.node())
          self(self, child);
    }
  };
  for (const auto &node : model.graph().node())
    retain_runtime_function(retain_runtime_function, node);
  for (const auto &rewrite : rewrites.rewrites())
    for (const auto &node : rewrite.added_nodes())
      retain_runtime_function(retain_runtime_function, node);
  for (const auto &function : model.functions())
    if (preparation_only.count(Identity(function)) == 0) {
      NodeProto call;
      call.set_domain(function.domain());
      call.set_op_type(function.name());
      call.set_overload(function.overload());
      retain_runtime_function(retain_runtime_function, call);
    }
  auto preparation_functions = std::move(model.ref_functions());
  for (std::size_t i = 0; i < preparation_functions.size(); ++i)
    if (preparation_only.count(Identity(preparation_functions[i])) == 0) {
      model.ref_functions().add();
      model.ref_functions().get(model.functions().size() - 1) = preparation_functions.shared_at(i);
    }
  GraphBuilder result(model, schema_lookup_, LocalRegistry());
  const auto validate_tags = [&](const auto &self, const GraphBuilder &source,
                                 GraphBuilder &reconstructed, const std::string &path,
                                 bool allow_node_changes) -> void {
    const auto &tags = reconstructed.Compute().ValueTags();
    std::unordered_set<std::string> reconstructed_values;
    if (allow_node_changes) {
      for (const auto &input : reconstructed.inputs_)
        reconstructed_values.insert(input.name().value());
      for (const auto &output : reconstructed.outputs_)
        reconstructed_values.insert(output.name().value());
      for (const auto &initializer : reconstructed.initializers_)
        reconstructed_values.insert(initializer.name().value());
      for (const auto &node : reconstructed.nodes_)
        for (const auto &output : node.output())
          if (!output.empty())
            reconstructed_values.insert(output.value());
    }
    for (const auto &[name, tag] : source.Compute().ValueTags()) {
      const auto found = tags.find(name);
      if (allow_node_changes && found == tags.end() && !reconstructed_values.count(name))
        continue;
      if (found == tags.end() || found->second != tag) {
        throw BuilderError("ApplyRewritings: value '" + name + "' in '" + path +
                           "' has existing tag '" + tag + "' but reconstructed tag " +
                           (found == tags.end() ? "<absent>" : "'" + found->second + "'") + ".");
      }
    }
    reconstructed.RestoreValueDevices(source.declared_devices_);
    if (allow_node_changes) {
      std::unordered_map<std::string, const GraphBuilder *> source_children;
      std::unordered_map<std::string, GraphBuilder *> reconstructed_children;
      std::unordered_map<std::string, const NodeProto *> reconstructed_producers;
      std::unordered_map<std::string, const NodeProto *> reconstructed_named_nodes;
      for (const auto &child : source.subgraphs_)
        source_children.emplace(child->name_, child.get());
      for (const auto &child : reconstructed.subgraphs_)
        reconstructed_children.emplace(child->name_, child.get());
      for (const auto &node : reconstructed.nodes_) {
        for (const auto &output : node.output())
          if (!output.empty())
            reconstructed_producers.emplace(output.value(), &node);
        if (!node.name().empty())
          reconstructed_named_nodes.emplace(node.name().value(), &node);
      }
      std::set<std::pair<const GraphBuilder *, const GraphBuilder *>> checked;
      const auto check_child = [&](const GraphBuilder *original, GraphBuilder *child) {
        if (checked.emplace(original, child).second)
          self(self, *original, *child, path + "/subgraph:" + original->name_, true);
      };
      const auto attribute_graphs = [](const auto &children, const AttributeProto &attribute) {
        std::vector<typename std::decay_t<decltype(children)>::mapped_type> graphs;
        const auto append = [&](const std::string &name) {
          const auto found = children.find(name);
          graphs.push_back(found == children.end() ? nullptr : found->second);
        };
        if (attribute.type() == AttributeProto::STRING && attribute.has_s())
          append(attribute.s().value());
        else if (attribute.type() == AttributeProto::STRINGS)
          for (const auto &name : attribute.strings())
            append(std::string(name));
        return graphs;
      };
      for (const auto &node : source.nodes_) {
        const NodeProto *retained = nullptr;
        for (const auto &output : node.output()) {
          const auto found = reconstructed_producers.find(output.value());
          if (found != reconstructed_producers.end()) {
            retained = found->second;
            break;
          }
        }
        if (retained == nullptr && !node.name().empty()) {
          const auto found = reconstructed_named_nodes.find(node.name().value());
          if (found != reconstructed_named_nodes.end())
            retained = found->second;
        }
        if (retained == nullptr)
          continue;
        for (const auto &attribute : node.attribute()) {
          if (!source.IsGraphReference(node, attribute))
            continue;
          const auto *replacement = FindAttribute(*retained, attribute.name().value().c_str());
          if (replacement == nullptr || !reconstructed.IsGraphReference(*retained, *replacement))
            continue;
          const auto originals = attribute_graphs(source_children, attribute);
          const auto children = attribute_graphs(reconstructed_children, *replacement);
          for (std::size_t index = 0; index < std::min(originals.size(), children.size()); ++index)
            if (originals[index] != nullptr && children[index] != nullptr)
              check_child(originals[index], children[index]);
        }
      }
      for (const auto &child : reconstructed.subgraphs_) {
        const std::string &original_name = child->graph_template_.name().empty()
                                               ? child->name_
                                               : child->graph_template_.name().value();
        const auto found = source_children.find(original_name);
        if (found != source_children.end())
          check_child(found->second, child.get());
      }
      return;
    }
    if (source.nodes_.size() != reconstructed.nodes_.size()) {
      throw BuilderError("ApplyRewritings: incompatible reconstructed node count in '" + path +
                         "'.");
    }
    for (std::size_t index = 0; index < source.nodes_.size(); ++index) {
      const auto originals = source.ReferencedSubgraphs(source.nodes_[index]);
      const auto children = reconstructed.ReferencedSubgraphs(reconstructed.nodes_[index]);
      for (std::size_t child = 0; child < originals.size(); ++child)
        self(self, *originals[child], *children.at(child),
             path + "/subgraph:" + originals[child]->name_, false);
    }
  };
  validate_tags(validate_tags, *this, result, name_, false);
  std::set<FunctionKey> rewritten_functions;
  for (const auto &function : rewrites.added_functions())
    if (replaced_functions.count(ShapesContext::LocalFunctionKey(function.domain(), function.name(),
                                                                 function.overload())) != 0)
      rewritten_functions.insert(Identity(function));
  using ScopedFunction = std::pair<const GraphBuilder *, std::string>;
  std::map<FunctionIdentifier, std::vector<ScopedFunction>> source_functions;
  const auto collect_functions = [&](const auto &self, const GraphBuilder &scope,
                                     const std::string &path) -> void {
    for (const auto &function : scope.local_functions_) {
      const auto identity = MakeFunctionIdentifier(function->function_domain_, function->name_,
                                                   function->function_template_.overload());
      const auto function_path = path + "/function:" + function->function_domain_ +
                                 "::" + function->name_ + ":" +
                                 function->function_template_.overload().value();
      source_functions[identity].emplace_back(function.get(), function_path);
      self(self, *function, function_path);
    }
    for (const auto &subgraph : scope.subgraphs_)
      self(self, *subgraph, path + "/subgraph:" + subgraph->name_);
  };
  collect_functions(collect_functions, *this, name_);
  const auto validate_functions = [&](const auto &self, const GraphBuilder &scope) -> void {
    for (const auto &function : scope.local_functions_) {
      const auto identity = MakeFunctionIdentifier(function->function_domain_, function->name_,
                                                   function->function_template_.overload());
      const auto originals = source_functions.find(identity);
      if (originals != source_functions.end()) {
        const FunctionProto definition = function->BuildFunction(function->function_domain_);
        bool allow_node_changes = false;
        if (rewritten_functions.count(Identity(definition)) != 0) {
          for (const auto &[original, path] : originals->second) {
            (void)path;
            allow_node_changes |=
                !original->BuildFunction(original->function_domain_).Equals(definition);
          }
        }
        for (const auto &[original, path] : originals->second)
          validate_tags(validate_tags, *original, *function, path, allow_node_changes);
      }
      self(self, *function);
    }
    for (const auto &subgraph : scope.subgraphs_)
      self(self, *subgraph);
  };
  validate_functions(validate_functions, result);
  if (!conflicting_definitions.empty()) {
    const auto &[domain, name, overload] = *conflicting_definitions.begin();
    throw BuilderError("ApplyRewritings: conflicting function definition '" +
                       ShapesContext::LocalFunctionKey(domain, name, overload) + "'.");
  }
  result.set_device(device_);
  std::size_t index = 0;
  while (index < rewrites.rewrites().size()) {
    const auto &rewrite = rewrites.rewrites(index);
    GraphBuilder *target = &result;
    for (const auto &path_component : rewrite.graph_path()) {
      const std::string name = path_component.value();
      GraphBuilder *child = FindNamedBuilder(target->subgraphs_, name);
      if (child == nullptr)
        throw BuilderError("ApplyRewriting: unknown subgraph '" + name + "'.");
      target = child;
    }
    std::size_t end = index;
    if (IsNodeOnlyRewrite(rewrite) && index + 1 < rewrites.rewrites().size() &&
        SameGraphPath(rewrite, rewrites.rewrites(index + 1)) &&
        IsNodeOnlyRewrite(rewrites.rewrites(index + 1))) {
      RewritingNodeBatch batch(target->nodes_);
      while (end < rewrites.rewrites().size() && SameGraphPath(rewrite, rewrites.rewrites(end)) &&
             batch.Append(rewrites.rewrites(end)))
        ++end;
      if (end > index + 1)
        target->ApplyRewriting(batch.Rewriting(), preparation_functions);
    }
    if (end <= index + 1) {
      target->ApplyRewriting(rewrite, preparation_functions);
      end = index + 1;
    }
    index = end;
  }
  result.ApplyNodeMoves(rewrites.moved_nodes());
  const auto restore_retained_devices = [&](const auto &self, const GraphBuilder &source,
                                            GraphBuilder &target) -> void {
    target.device_ = source.device_;
    auto devices = target.declared_devices_;
    for (const auto &[name, device] : source.declared_devices_)
      devices.insert_or_assign(name, device);
    target.RestoreValueDevices(devices);

    std::unordered_map<std::string, const NodeProto *> target_producers;
    std::unordered_map<std::string, const NodeProto *> target_named_nodes;
    if (!source.subgraphs_.empty() && !target.subgraphs_.empty())
      for (const auto &node : target.nodes_) {
        for (const auto &output : node.output())
          if (!output.empty())
            target_producers.emplace(output.value(), &node);
        if (!node.name().empty())
          target_named_nodes.emplace(node.name().value(), &node);
      }
    std::unordered_set<const NodeProto *> matched_nodes;
    for (const NodeProto &source_node : source.nodes_) {
      if (target_producers.empty() && target_named_nodes.empty())
        break;
      const auto source_children = source.ReferencedSubgraphs(source_node);
      if (source_children.empty())
        continue;
      const NodeProto *target_node = nullptr;
      for (const auto &output : source_node.output()) {
        if (output.empty())
          continue;
        const auto found = target_producers.find(output.value());
        if (found != target_producers.end() && matched_nodes.insert(found->second).second) {
          target_node = found->second;
          break;
        }
      }
      if (target_node == nullptr && !source_node.name().empty()) {
        const auto found = target_named_nodes.find(source_node.name().value());
        if (found != target_named_nodes.end() && matched_nodes.insert(found->second).second)
          target_node = found->second;
      }
      if (target_node == nullptr)
        continue;

      const auto target_children = target.ReferencedSubgraphs(*target_node);
      std::unordered_map<std::string, const GraphBuilder *> sources_by_name;
      for (const auto *child : source_children)
        sources_by_name.emplace(child->name_, child);
      for (auto *child : target_children) {
        if (child->graph_template_.name().empty())
          continue;
        const auto found = sources_by_name.find(child->graph_template_.name().value());
        if (found != sources_by_name.end())
          self(self, *found->second, *child);
      }
    }

    for (const auto &source_function : source.local_functions_) {
      const auto identity =
          MakeFunctionIdentifier(source_function->function_domain_, source_function->name_,
                                 source_function->function_template_.overload());
      const auto found = std::find_if(
          target.local_functions_.begin(), target.local_functions_.end(), [&](const auto &item) {
            return MakeFunctionIdentifier(item->function_domain_, item->name_,
                                          item->function_template_.overload()) == identity;
          });
      if (found != target.local_functions_.end())
        self(self, *source_function, **found);
    }
  };
  restore_retained_devices(restore_retained_devices, *this, result);
  result.BuildGraphImpl(/*validate_persistent_bindings=*/true, /*share_initializers=*/true);
  const auto hash_after = result.RewritingHash();
  if (captured_hashes == nullptr && hash_after != rewrites.hash_after())
    throw BuilderError("ApplyRewritings: final structural hash mismatch.");
  if (captured_hashes != nullptr)
    *captured_hashes = {hash_before, hash_after};
  return result;
}

GraphBuilder GraphBuilder::UndoRewritings(const RewritingProto &rewrites) const {
  RequireRewritingHashes(rewrites);
  if (RewritingHash() != rewrites.hash_after())
    throw BuilderError("UndoRewritings: final structural hash mismatch before undo.");
  if (parent_ != nullptr || is_local_function_ || rewriting_undo_ == nullptr)
    throw BuilderError("UndoRewritings: requires an in-memory root-model capture.");
  const auto &undo = *rewriting_undo_;
  if (!rewrites.Equals(undo.plan))
    throw BuilderError("UndoRewritings: plan does not match the in-memory capture.");
  ModelProto model = RewritingReference();
  UndoNodeMoves(model, rewrites.moved_nodes());
  const auto prepared = PreparationOutputs(rewrites);
  std::size_t index = rewrites.rewrites().size();
  while (index != 0) {
    const auto &rewrite = rewrites.rewrites(index - 1);
    const auto &inverse = undo.edits[index - 1];
    GraphProto &graph = *FindGraph(*model.mutable_graph(), rewrite.graph_path());
    const auto begin = UndoNodeBatch(graph, rewrites, undo, index);
    if (begin != index) {
      index = begin;
      continue;
    }
    const auto &before = inverse.before;
    const auto &after = inverse.after;
    std::vector<std::string> path;
    for (const auto &component : rewrite.graph_path())
      path.push_back(component.value());
    if (!GraphHeader(before).Equals(GraphProto{}) || !GraphHeader(after).Equals(GraphProto{}) ||
        rewrite.added_nodes().size() != rewrite.added_nodes_positions().size() ||
        rewrite.added_initializers().size() != rewrite.added_initializer_positions().size())
      throw BuilderError("UndoRewritings: graph header or edit positions do not match.");
    auto initializer_positions = rewrite.added_initializer_positions();
    for (auto position : rewrite.computed_initializer_positions())
      initializer_positions.push_back(position);
    std::size_t prepared_count = 0;
    for (const auto &call : rewrite.initializer_calls()) {
      if (call.output().size() > std::numeric_limits<std::size_t>::max() - prepared_count)
        throw BuilderError("UndoRewritings: initializer count overflow.");
      prepared_count += call.output().size();
    }
    if (prepared_count != rewrite.computed_initializer_positions().size() ||
        prepared_count >
            std::numeric_limits<std::size_t>::max() - rewrite.added_initializers().size() ||
        after.initializer().size() != rewrite.added_initializers().size() + prepared_count ||
        !after.extended_initializer().empty())
      throw BuilderError("UndoRewritings: incomplete initializer preparation payload.");
    if (!rewrite.matched_nodes().empty() || !rewrite.added_nodes().empty())
      graph.ref_node() =
          UndoEntries(graph.node(), rewrite.added_nodes_positions(), after.node(),
                      rewrite.matched_nodes(), before.node(), inverse.node_count, &prepared, path);
    else if (graph.node().size() != inverse.node_count)
      throw BuilderError("UndoRewritings: incompatible retained node count.");
    if (!initializer_positions.empty() || !rewrite.removed_initializers().empty())
      graph.ref_initializer() =
          UndoEntries(graph.initializer(), initializer_positions, after.initializer(),
                      rewrite.removed_initializers(), before.initializer(),
                      inverse.initializer_count, &prepared, path);
    else if (graph.initializer().size() != inverse.initializer_count)
      throw BuilderError("UndoRewritings: incompatible retained initializer count.");
    if (!rewrite.removed_extended_initializers().empty()) {
      utils::RepeatedField<uint64_t> none;
      utils::RepeatedProtoField<ExtendedInitializerProto> no_values;
      graph.ref_extended_initializer() = UndoEntries(
          graph.extended_initializer(), none, no_values, rewrite.removed_extended_initializers(),
          before.extended_initializer(), inverse.extended_initializer_count);
    } else if (graph.extended_initializer().size() != inverse.extended_initializer_count) {
      throw BuilderError("UndoRewritings: incompatible retained extended initializer count.");
    }
    --index;
  }
  model.ref_opset_import() = undo.original_opsets;
  model.ref_functions() = utils::CopyWithSharedTensorStorage(undo.original_functions);
  model.ref_struct_types() = undo.original_struct_types;
  RestoreGraphHeaders(*model.mutable_graph(), undo.original_graph_headers);
  model.clr_rewritings();
  GraphBuilder result(model, schema_lookup_, LocalRegistry());
  const auto restore_devices = [&](const auto &self, GraphBuilder &scope,
                                   const UndoState::ScopeDevices &devices) -> void {
    if (scope.subgraphs_.size() != devices.subgraphs.size())
      throw BuilderError("UndoRewritings: incompatible restored device scopes.");
    std::size_t node_offset = 0;
    if (scope.is_local_function_ && scope.nodes_.size() != devices.tags.nodes.size()) {
      node_offset = devices.initializer_names.size();
      if (node_offset > scope.nodes_.size())
        throw BuilderError("UndoRewritings: incompatible restored function initializers.");
      for (std::size_t index = 0; index < node_offset; ++index) {
        const auto &node = scope.nodes_[index];
        if (node.op_type() != "Constant" || RewriteDomain(node.domain().value()) != "ai.onnx" ||
            node.output().size() != 1 || node.output(0) != devices.initializer_names[index])
          throw BuilderError("UndoRewritings: incompatible restored function initializer.");
      }
    }
    scope.compute_.RestoreTagState(devices.tags, scope.nodes_, node_offset,
                                   scope.MemoryNodeMaterializer());
    scope.set_device(devices.device);
    scope.RestoreValueDevices(devices.value_devices);
    for (const auto &subgraph : scope.subgraphs_) {
      const auto found = devices.subgraphs.find(subgraph->name_);
      if (found == devices.subgraphs.end())
        throw BuilderError("UndoRewritings: missing captured subgraph device.");
      self(self, *subgraph, found->second);
    }
    for (const auto &function : scope.local_functions_) {
      const FunctionKey key{RewriteDomain(function->function_domain_), function->name_,
                            function->function_template_.overload().value()};
      const auto found = undo.function_devices.find(key);
      if (found == undo.function_devices.end())
        throw BuilderError("UndoRewritings: missing captured function device.");
      self(self, *function, found->second);
    }
  };
  restore_devices(restore_devices, result, undo.devices);
  result.rewritings_ = utils::CopyWithSharedTensorStorage(undo.original_rewritings);
  if (result.RewritingHash() != rewrites.hash_before())
    throw BuilderError("UndoRewritings: initial structural hash mismatch after undo.");
  return result;
}

void GraphGraph::RebuildSuccessors() {
  const utils::RepeatedProtoField<NodeProto> &nodes = builder_.Nodes();
  for (const NodeProto &node : nodes) {
    for (std::size_t in = 0; in < node.input().size(); ++in) {
      std::string name(node.input(static_cast<std::size_t>(in)));
      if (name.empty()) {
        continue;
      }
      std::vector<const NodeProto *> &consumers = successors_[name];
      // Avoid recording the same consumer twice when a node reads the same
      // value from more than one input slot. Consumer lists are short, so a
      // linear membership scan is cheap.
      bool present = false;
      for (const NodeProto *consumer : consumers) {
        if (consumer == &node) {
          present = true;
          break;
        }
      }
      if (!present) {
        consumers.push_back(&node);
      }
    }
    // Mark every value a referenced subgraph reads from the enclosing scope so
    // a rewrite never deletes a producer the subgraph still relies on.
    for (const GraphBuilder *subgraph : builder_.ReferencedSubgraphs(node)) {
      std::unordered_set<std::string> captured;
      subgraph->CollectImplicitInputs(captured);
      for (const std::string &name : captured) {
        subgraph_captured_.insert(name);
      }
    }
  }
}

const NodeProto *GraphGraph::NodeBefore(const std::string &name) const {
  auto it = predecessors_.find(name);
  return it == predecessors_.end() ? nullptr : it->second;
}

const std::vector<const NodeProto *> &GraphGraph::NextNodes(const std::string &name) const {
  auto it = successors_.find(name);
  return it == successors_.end() ? EmptyNodeList() : it->second;
}

std::vector<const NodeProto *> GraphGraph::Predecessors(const NodeProto &node) const {
  std::vector<const NodeProto *> result;
  for (std::size_t in = 0; in < node.input().size(); ++in) {
    std::string name(node.input(static_cast<std::size_t>(in)));
    if (name.empty()) {
      continue;
    }
    const NodeProto *producer = NodeBefore(name);
    if (producer == nullptr) {
      continue;
    }
    if (std::find(result.begin(), result.end(), producer) == result.end()) {
      result.push_back(producer);
    }
  }
  return result;
}

std::vector<const NodeProto *> GraphGraph::Successors(const NodeProto &node) const {
  std::vector<const NodeProto *> result;
  for (std::size_t o = 0; o < node.output().size(); ++o) {
    std::string name(node.output(static_cast<std::size_t>(o)));
    if (name.empty()) {
      continue;
    }
    for (const NodeProto *consumer : NextNodes(name)) {
      if (std::find(result.begin(), result.end(), consumer) == result.end()) {
        result.push_back(consumer);
      }
    }
  }
  return result;
}

bool GraphGraph::IsOutput(const std::string &name) const { return output_names_.count(name) != 0; }

bool GraphGraph::IsUsedBySubgraph(const std::string &name) const {
  return subgraph_captured_.count(name) != 0;
}

bool GraphGraph::IsUsed(const std::string &name) const {
  return IsUsedBySubgraph(name) || successors_.count(name) != 0 || IsOutput(name);
}

bool GraphGraph::IsUsedMoreThanOnce(const std::string &name) const {
  if (IsUsedBySubgraph(name) || IsOutput(name)) {
    return true;
  }
  auto it = successors_.find(name);
  return it != successors_.end() && it->second.size() > 1;
}

std::size_t GraphGraph::Position(const NodeProto &node) const {
  auto it = positions_.find(&node);
  if (it == positions_.end()) {
    throw BuilderError("GraphGraph::Position: node is not part of the index.");
  }
  return it->second;
}

bool GraphGraph::HasShape(const std::string &name) const {
  return builder_.HasShape(name) || (parent_graph_ != nullptr &&
                                     parent_graph_->IsVisibleBefore(name, parent_position_limit_) &&
                                     parent_graph_->HasShape(name));
}

const SymTensor &GraphGraph::GetShape(const std::string &name) const {
  if (!builder_.HasShape(name) && parent_graph_ != nullptr &&
      parent_graph_->IsVisibleBefore(name, parent_position_limit_)) {
    return parent_graph_->GetShape(name);
  }
  return builder_.GetShape(name);
}

bool GraphGraph::HasType(const std::string &name) const {
  return HasShape(name) && GetShape(name).Dtype() != TensorType::kUndefined;
}

TensorType GraphGraph::GetType(const std::string &name) const { return GetShape(name).Dtype(); }

bool GraphGraph::IsConstant(const std::string &name) const {
  return initializers_.find(name) != initializers_.end() ||
         computed_constants_.find(name) != computed_constants_.end() ||
         builder_.Compute().IsConstantValue(name) ||
         (parent_graph_ != nullptr &&
          parent_graph_->IsVisibleBefore(name, parent_position_limit_) &&
          parent_graph_->IsConstant(name));
}

const TensorProto *GraphGraph::GetComputedConstant(const std::string &name) const {
  const TensorProto *tensor = GetConstantMetadata(name);
  if (tensor == nullptr || !tensor->HasDeferredWeight() ||
      (tensor->has_raw_data() && tensor->data_location() != TensorProto::EXTERNAL))
    return tensor;
  std::lock_guard<std::mutex> lock(materialized_constants_mutex_);
  auto cached = materialized_constants_.find(name);
  if (cached != materialized_constants_.end())
    return &cached->second;
  auto loaded = utils::CopyWithSharedTensorStorage(*tensor);
  loaded.LoadDeferredWeight();
  loaded.clr_external_data();
  if (loaded.data_location() == TensorProto::EXTERNAL)
    loaded.set_data_location(TensorProto::DEFAULT);
  return &materialized_constants_.emplace(name, std::move(loaded)).first->second;
}

const TensorProto *GraphGraph::GetConstantMetadata(const std::string &name) const {
  auto cached = computed_constants_.find(name);
  if (cached != computed_constants_.end()) {
    return &cached->second;
  }
  auto init = initializers_.find(name);
  if (init != initializers_.end()) {
    return init->second;
  }
  const NodeProto *node = NodeBefore(name);
  if (node != nullptr && !HasUnresolvedAttributeReferences(*node) &&
      RewriteDomain(node->domain()) == "ai.onnx" && node->op_type() == "Constant") {
    const AttributeProto *value = FindAttribute(*node, "value");
    if (value != nullptr && value->has_t()) {
      return &value->t();
    }
  }
  if (node != nullptr)
    return nullptr;
  return parent_graph_ == nullptr || !parent_graph_->IsVisibleBefore(name, parent_position_limit_)
             ? nullptr
             : parent_graph_->GetConstantMetadata(name);
}

const GraphGraph *GraphGraph::GetConstantScope(const std::string &name) const {
  if (computed_constants_.count(name) != 0 || initializers_.count(name) != 0)
    return this;
  if (const auto *node = NodeBefore(name)) {
    if (HasUnresolvedAttributeReferences(*node) || RewriteDomain(node->domain()) != "ai.onnx" ||
        node->op_type() != "Constant")
      return nullptr;
    const auto *value = FindAttribute(*node, "value");
    return value != nullptr && value->has_t() ? this : nullptr;
  }
  if (builder_.names_.count(name) != 0)
    return nullptr;
  return parent_graph_ == nullptr || !parent_graph_->IsVisibleBefore(name, parent_position_limit_)
             ? nullptr
             : parent_graph_->GetConstantScope(name);
}

bool GraphGraph::IsVisibleBefore(const std::string &name, std::size_t position_limit) const {
  const NodeProto *producer = NodeBefore(name);
  return producer == nullptr || Position(*producer) < position_limit;
}

void GraphGraph::SetComputedConstant(const std::string &name, TensorProto value) {
  materialized_constants_.erase(name);
  computed_constants_[name] = std::move(value);
}

bool GraphGraph::ConstantShape(const std::string &name, std::vector<int64_t> &dims) const {
  const TensorProto *tensor = GetConstantMetadata(name);
  if (tensor != nullptr) {
    dims.clear();
    for (std::size_t i = 0; i < tensor->dims().size(); ++i) {
      dims.push_back(tensor->dims()[static_cast<std::size_t>(i)]);
    }
    return true;
  }
  // A ``Constant`` node using ``value_int`` / ``value_float`` is a scalar.
  const NodeProto *node = NodeBefore(name);
  if (node != nullptr && !HasUnresolvedAttributeReferences(*node) &&
      RewriteDomain(node->domain()) == "ai.onnx" && node->op_type() == "Constant") {
    if (FindAttribute(*node, "value_int") != nullptr ||
        FindAttribute(*node, "value_float") != nullptr) {
      dims.clear();
      return true;
    }
  }
  return false;
}

bool GraphGraph::ConstantScalarValue(const std::string &name, double &out) const {
  const TensorProto *tensor = GetComputedConstant(name);
  if (tensor != nullptr) {
    return ReadScalarAsDouble(*tensor, out);
  }
  const NodeProto *node = NodeBefore(name);
  if (node != nullptr && !HasUnresolvedAttributeReferences(*node) &&
      RewriteDomain(node->domain()) == "ai.onnx" && node->op_type() == "Constant") {
    const AttributeProto *value_int = FindAttribute(*node, "value_int");
    if (value_int != nullptr && value_int->has_i()) {
      out = static_cast<double>(value_int->i());
      return true;
    }
    const AttributeProto *value_float = FindAttribute(*node, "value_float");
    if (value_float != nullptr && value_float->has_f()) {
      out = static_cast<double>(value_float->f());
      return true;
    }
  }
  return false;
}

namespace {

// Returns ``true`` when the concrete shape ``dims`` is a scalar shape according
// to the broadcast rule: without broadcasting only ``()`` and ``(1,)`` qualify;
// with broadcasting every dimension must be ``1``.
bool IsScalarShape(const std::vector<int64_t> &dims, bool broadcast) {
  if (broadcast) {
    for (int64_t d : dims) {
      if (d != 1) {
        return false;
      }
    }
    return true;
  }
  return dims.empty() || (dims.size() == 1 && dims[0] == 1);
}

} // namespace

bool GraphGraph::IsConstantScalar(const std::string &name, bool broadcast) const {
  if (!IsConstant(name)) {
    return false;
  }
  std::vector<int64_t> dims;
  if (!ConstantShape(name, dims)) {
    return false;
  }
  return IsScalarShape(dims, broadcast);
}

bool GraphGraph::IsConstantScalar(const std::string &name, double value, bool broadcast) const {
  if (!IsConstantScalar(name, broadcast)) {
    return false;
  }
  double scalar = 0.0;
  if (!ConstantScalarValue(name, scalar)) {
    return false;
  }
  return scalar == value;
}

} // namespace ONNX_LIGHT_NAMESPACE::core::builder
