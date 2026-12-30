// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/compute/compute_context.h"

#include <algorithm>
#include <cctype>
#include <deque>
#include <limits>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>

#include "onnx_core/compute/constant_info.h"
#include "onnx_core/compute/inplace_reuse.h"
#include "onnx_core/compute/result_lifetime.h"
#include "onnx_core/compute/value_tags.h"
#include "onnx_core/graph/graph_manipulations.h"
#include "onnx_core/shapes/dispatch_table.h"
#include "onnx_core/shapes/shape_inference.h"
#include "onnx_core/symbolic/symbolic_helper.h"
#include "onnx_proto/onnx_helper.h"
#include "onnx_proto/simple_span.h"

namespace ONNX_LIGHT_NAMESPACE::core::compute {

namespace {

void ValidateInitializerAllocations(const GraphProto &graph) {
  EXT_ENFORCE_INVALID(graph.sparse_initializer().empty(),
                      "Memory analysis does not support sparse initializers.");
  EXT_ENFORCE_INVALID(graph.extended_initializer().empty(),
                      "Memory analysis does not support extended initializers.");
}

template <typename GraphOrFunction>
void ValidateScopeAllocations(const GraphOrFunction &scope,
                              const utils::RepeatedProtoField<NodeProto> &nodes,
                              const ShapesContext &ctx) {
  std::unordered_map<std::string, std::optional<expressions::DimType>> byte_sizes;
  const auto bytes = [&](const std::string &name) -> expressions::DimType {
    EXT_ENFORCE_INVALID(!ctx.HasSequence(name) && !ctx.HasEncodedValue(name) &&
                            (!ctx.HasType(name) || ctx.GetType(name).has_tensor_type()),
                        "Memory analysis: unsupported non-tensor allocation for '", name,
                        "'. Complete analysis requires fixed-width dense tensors.");
    EXT_ENFORCE_INVALID(ctx.Has(name), "Memory analysis: unresolved allocation for '", name, "'.");
    const auto &size = GetCachedByteSizeExpr(ctx, name, byte_sizes, &ctx.ExpressionCache());
    EXT_ENFORCE_INVALID(size.has_value(),
                        "Memory analysis: unsupported or unresolved allocation for '", name, "'.");
    return *size;
  };
  std::unordered_map<std::string, std::unordered_set<std::string>> dimension_tokens;
  const auto tokens =
      [&](const std::string &expression) -> const std::unordered_set<std::string> & {
    const auto [it, inserted] = dimension_tokens.try_emplace(expression);
    if (inserted)
      it->second = expressions::parse_expression_tokens(expression);
    return it->second;
  };
  expressions::DimSum initial_allocations;
  std::unordered_set<std::string> initial_names;
  std::unordered_set<std::string> input_dimensions;
  if constexpr (std::is_same_v<GraphOrFunction, GraphProto>) {
    ValidateInitializerAllocations(scope);
    for (const TensorProto &tensor : scope.initializer()) {
      initial_allocations.Add(bytes(tensor.name()));
      initial_names.insert(tensor.name());
    }
  }
  for (const auto &input : scope.input()) {
    std::string name;
    if constexpr (std::is_same_v<GraphOrFunction, GraphProto>) {
      name = input.name();
      if (initial_names.count(name) != 0)
        continue;
      EXT_ENFORCE_INVALID(input.has_type() && input.type().has_tensor_type() &&
                              input.type().tensor_type().has_shape(),
                          "Memory analysis: unsupported or unresolved input allocation for '", name,
                          "'.");
    } else {
      name = input;
      if (!(ctx.Has(name) || ctx.HasType(name) || ctx.HasSequence(name) ||
            ctx.HasEncodedValue(name)))
        continue;
    }
    if constexpr (std::is_same_v<GraphOrFunction, GraphProto>) {
      if (initial_names.insert(name).second)
        initial_allocations.Add(bytes(name));
    } else {
      bytes(name);
    }
    const SymShape &shape = ctx.Get(name).Shape();
    for (std::size_t i = 0; i < shape.Rank(); ++i) {
      if (!shape[i].IsInt()) {
        const auto &variables = tokens(shape[i].AsExpr());
        input_dimensions.insert(variables.begin(), variables.end());
      }
    }
  }
  if constexpr (std::is_same_v<GraphOrFunction, GraphProto>)
    initial_allocations.Build(&ctx.ExpressionCache());
  std::unordered_set<std::string> validated_values;
  const auto resolved_bytes = [&](const std::string &name) {
    if (!validated_values.insert(name).second)
      return;
    bytes(name);
    const SymShape &shape = ctx.Get(name).Shape();
    for (std::size_t i = 0; i < shape.Rank(); ++i) {
      if (!shape[i].IsInt()) {
        for (const auto &variable : tokens(shape[i].AsExpr()))
          EXT_ENFORCE_INVALID(input_dimensions.count(variable) != 0,
                              "Memory analysis: unresolved dimension '", variable,
                              "' in allocation for '", name, "'.");
      }
    }
  };
  for (const NodeProto &node : nodes) {
    for (const AttributeProto &attribute : node.attribute()) {
      EXT_ENFORCE_INVALID(!attribute.has_g() && attribute.graphs().empty(),
                          "Memory analysis does not support graph-valued attributes on ",
                          node.op_type(), ".");
    }
    for (const std::string &name : node.input()) {
      if (!name.empty())
        resolved_bytes(name);
    }
    for (const std::string &name : node.output()) {
      if (!name.empty())
        resolved_bytes(name);
    }
  }
  for (const auto &output : scope.output()) {
    if constexpr (std::is_same_v<GraphOrFunction, GraphProto>)
      resolved_bytes(output.name());
    else
      resolved_bytes(output);
  }
}

void ValidateScratchTotal(const NodeMemoryProfile &profile, const PeakMemoryEstimate &scratch) {
  const auto &total = std::get<expressions::DimType>(profile.at(kNodeMemoryTotalBytesKey));
  // Checks the combined footprint without changing the tensor-only profile.
  if (std::holds_alternative<int64_t>(total) && scratch.worst_case.IsInt())
    expressions::dim_add(total, symbolic::ToDimType(scratch.worst_case));
}

std::string EncodeLifetimeName(const std::string &name, bool encode) {
  if (!encode) {
    return name;
  }
  std::string result;
  for (char c : name) {
    if (c == '%') {
      result += "%25";
    } else if (c == ';') {
      result += "%3B";
    } else {
      result += c;
    }
  }
  return result;
}

void EncodeLifetimeNamesMetadata(NodeProto &node, const char *key) {
  std::string raw;
  for (const auto &entry : node.metadata_props()) {
    if (entry.key() == key) {
      raw = entry.value();
      break;
    }
  }
  if (raw.empty()) {
    return;
  }
  std::string encoded;
  std::size_t start = 0;
  while (start <= raw.size()) {
    const std::size_t end = raw.find(';', start);
    if (!encoded.empty() || start != 0) {
      encoded += ';';
    }
    encoded += EncodeLifetimeName(
        raw.substr(start, end == std::string::npos ? std::string::npos : end - start), true);
    if (end == std::string::npos) {
      break;
    }
    start = end + 1;
  }
  node.add_metadata(key, encoded);
}

// ── Helpers for ComputeInPlaceReuseGraph ─────────────────────────────────────

enum class MemoryValueSource : uint8_t {
  kInput,
  kInitializer,
  kIntermediate,
};

struct LiveAllocation {
  expressions::DimType bytes = int64_t{0};
  MemoryValueSource source = MemoryValueSource::kIntermediate;
  ShapeTag tag;
};

ShapeTag ValueTag(const std::unordered_map<std::string, std::string> &value_tags,
                  const std::string &name) {
  auto it = value_tags.find(name);
  if (it == value_tags.end()) {
    return {};
  }
  return it->second;
}

// Accessors for the scalar / bucket entries of a NodeMemoryProfile. Only used
// while assembling the per-node profiles below, so they live here rather than
// in the header.
expressions::DimType &NodeMemoryProfileScalar(NodeMemoryProfile &profile, const std::string &key) {
  auto it = profile.find(key);
  if (it == profile.end()) {
    it = profile.emplace(key, expressions::DimType{int64_t{0}}).first;
  }
  return std::get<expressions::DimType>(it->second);
}

TaggedMemory &NodeMemoryProfileBucket(NodeMemoryProfile &profile, const std::string &key) {
  auto it = profile.find(key);
  if (it == profile.end()) {
    it = profile.emplace(key, TaggedMemory{}).first;
  }
  return std::get<TaggedMemory>(it->second);
}

// Accumulates a sum of DimType terms while collapsing string-identical byte-size
// expressions into integer coefficients (and folding integer constants). A node
// memory profile sums the byte sizes of every live allocation, and many of those
// allocations share the exact same symbolic expression (e.g. identically shaped
// weights). expressions::simplify_expression is super-linear in the number of
// additive terms, so simplifying the fully expanded sum once per node dominates
// the cost of profiling large graphs. Because simplify_expression is canonical,
// pre-merging identical terms into "coeff*(term)" before simplifying yields a
// byte-identical result while feeding the simplifier only as many terms as there
// are *distinct* byte-size expressions. This grouping is performed by
// expressions::DimSum (see onnx_core/expressions/dim_sum.h).

void FillTaggedMemory(TaggedMemory &dst, const std::map<ShapeTag, expressions::DimSum> &sums,
                      expressions::SimplifiedExpressionCache *cache) {
  dst.clear();
  for (const auto &kv : sums) {
    dst[kv.first] = kv.second.Build(cache);
  }
}

struct LiveMemorySum {
  expressions::DimSum sum;
  std::size_t count = 0;
  mutable std::optional<expressions::DimType> built;

  void Add(const expressions::DimType &bytes) {
    sum.Add(bytes);
    ++count;
    built.reset();
  }

  void Remove(const expressions::DimType &bytes) {
    EXT_ENFORCE_INVALID(count != 0, "Cannot remove an absent live allocation.");
    sum.Remove(bytes);
    --count;
    built.reset();
  }

  const expressions::DimType &Build(expressions::SimplifiedExpressionCache *cache) const {
    if (!built)
      built = sum.Build(cache);
    return *built;
  }
};

using LiveTaggedMemory = std::map<ShapeTag, LiveMemorySum>;

void FillTaggedMemory(TaggedMemory &dst, const LiveTaggedMemory &sums,
                      expressions::SimplifiedExpressionCache *cache) {
  dst.clear();
  for (const auto &[tag, sum] : sums)
    dst[tag] = sum.Build(cache);
}

NodeMemoryProfile MakeEmptyNodeMemoryProfile() {
  NodeMemoryProfile profile;
  NodeMemoryProfileScalar(profile, kNodeMemoryTotalBytesKey) = int64_t{0};
  NodeMemoryProfileScalar(profile, kNodeMemoryAlreadyAllocatedBytesKey) = int64_t{0};
  NodeMemoryProfileScalar(profile, kNodeMemoryOutputAllocationBytesKey) = int64_t{0};
  NodeMemoryProfileScalar(profile, kNodeMemoryBeforeBytesKey) = int64_t{0};
  NodeMemoryProfileScalar(profile, kNodeMemoryDuringBytesKey) = int64_t{0};
  NodeMemoryProfileScalar(profile, kNodeMemoryAfterBytesKey) = int64_t{0};
  NodeMemoryProfileScalar(profile, kNodeMemoryReleasedBytesKey) = int64_t{0};
  NodeMemoryProfileBucket(profile, kNodeMemoryInputsKey);
  NodeMemoryProfileBucket(profile, kNodeMemoryInitializersKey);
  NodeMemoryProfileBucket(profile, kNodeMemoryIntermediatesKey);
  NodeMemoryProfileBucket(profile, kNodeMemoryOutputsKey);
  return profile;
}

void UpdateNodeMemoryBoundaries(NodeMemoryProfile &profile, const PeakMemoryEstimate *scratch,
                                expressions::SimplifiedExpressionCache *cache) {
  const auto &total = std::get<expressions::DimType>(profile.at(kNodeMemoryTotalBytesKey));
  auto workspace =
      scratch ? symbolic::ToDimType(scratch->worst_case) : expressions::DimType{int64_t{0}};
  if (scratch && !scratch->attribute_symbols.empty()) {
    if (const auto *live = std::get_if<std::string>(&total)) {
      std::unordered_set<std::string> dimensions;
      expressions::collect_expression_names(*live, dimensions);
      auto separate = *scratch;
      shapes::SeparatePeakMemoryAttributeSymbols(
          separate, [&](const std::string &name) { return dimensions.contains(name); });
      workspace = symbolic::ToDimType(separate.worst_case);
    }
  }
  const expressions::DimType during = expressions::dim_add(total, workspace, cache);
  NodeMemoryProfileScalar(profile, kNodeMemoryDuringBytesKey) = during;
  NodeMemoryProfileScalar(profile, kNodeMemoryReleasedBytesKey) = expressions::dim_sub(
      during, NodeMemoryProfileScalar(profile, kNodeMemoryAfterBytesKey), cache);
}

struct FunctionBodyMemoryEstimate {
  expressions::DimType internal_peak = int64_t{0};
  PeakMemoryEstimate workspace_peak = PeakMemoryEstimate::Exact(SymDim(int64_t{0}));
  bool has_body = false;
};

PeakMemoryEstimate MaxWorkspace(const PeakMemoryEstimate &a, const PeakMemoryEstimate &b,
                                expressions::SimplifiedExpressionCache *cache = nullptr) {
  if (b.worst_case.IsInt() && b.worst_case.AsInt() == 0)
    return a;
  if (a.worst_case.IsInt() && a.worst_case.AsInt() == 0)
    return b;
  const auto combine = [&](const PeakMemoryEstimate &lhs, const PeakMemoryEstimate &rhs) {
    const SymDim maximum = symbolic::FromDimType(expressions::dim_max(
        symbolic::ToDimType(lhs.worst_case), symbolic::ToDimType(rhs.worst_case), cache));
    // The maximum of expectations is not the expectation of the maximum.
    const bool exact = lhs.average_case && rhs.average_case &&
                       *lhs.average_case == lhs.worst_case && *rhs.average_case == rhs.worst_case;
    auto attributes = lhs.attribute_symbols;
    for (const auto &name : rhs.attribute_symbols)
      if (std::find(attributes.begin(), attributes.end(), name) == attributes.end())
        attributes.push_back(name);
    return PeakMemoryEstimate(maximum, exact ? std::optional<SymDim>{maximum} : std::nullopt,
                              std::move(attributes));
  };
  if (a.attribute_symbols.empty() && b.attribute_symbols.empty())
    return combine(a, b);

  std::unordered_set<std::string> dimensions;
  for (const PeakMemoryEstimate *estimate : {&a, &b}) {
    std::unordered_set<std::string> names;
    if (estimate->worst_case.IsExpr())
      expressions::collect_expression_names(estimate->worst_case.AsExpr(), names);
    for (const auto &symbol : estimate->attribute_symbols)
      names.erase(symbol);
    dimensions.merge(names);
  }
  auto lhs = a;
  auto rhs = b;
  const auto is_dimension = [&](const std::string &name) { return dimensions.contains(name); };
  shapes::SeparatePeakMemoryAttributeSymbols(lhs, is_dimension);
  shapes::SeparatePeakMemoryAttributeSymbols(rhs, is_dimension);
  return combine(lhs, rhs);
}

PeakMemoryEstimate NodeWorkspace(const NodeProto &node, const ShapesContext &ctx, Device device,
                                 const FunctionBodyMemoryEstimate &body) {
  if (body.has_body) {
    const std::string key =
        NormaliseDomain(node.domain()) + ":" + node.op_type() + symbolic::DeviceKeySuffix(device);
    const auto &table = shapes::PeakMemoryDispatchTable();
    const auto it = table.find(key);
    if (it == table.end() || !it->second)
      return body.workspace_peak;
  }
  const auto estimate = shapes::ComputePeakMemory(ctx, device, node);
  return body.has_body ? MaxWorkspace(estimate, body.workspace_peak, &ctx.ExpressionCache())
                       : estimate;
}

using FunctionAttributeMap = std::unordered_map<std::string, const AttributeProto *>;

void BindFunctionAttributes(GraphProto &graph, const FunctionAttributeMap &attributes);

void BindFunctionAttributes(NodeProto &node, const FunctionAttributeMap &attributes) {
  utils::RepeatedProtoField<AttributeProto> bound_attributes;
  for (const AttributeProto &attribute : node.attribute()) {
    AttributeProto bound = utils::CopyWithSharedTensorStorage(attribute);
    if (!attribute.ref_attr_name().empty()) {
      const auto found = attributes.find(attribute.ref_attr_name());
      if (found == attributes.end())
        continue;
      const std::string name = attribute.name();
      bound = utils::CopyWithSharedTensorStorage(*found->second);
      bound.set_name(name);
    } else {
      if (bound.has_g())
        BindFunctionAttributes(*bound.mutable_g(), attributes);
      for (GraphProto &graph : bound.ref_graphs())
        BindFunctionAttributes(graph, attributes);
    }
    bound_attributes.push_back(std::move(bound));
  }
  node.ref_attribute() = std::move(bound_attributes);
}

void BindFunctionAttributes(GraphProto &graph, const FunctionAttributeMap &attributes) {
  for (NodeProto &node : graph.ref_node())
    BindFunctionAttributes(node, attributes);
}

using FunctionBodyMemoryCache = std::unordered_map<std::string, FunctionBodyMemoryEstimate>;

std::string CanonicalizeDimension(const std::string &dimension,
                                  std::unordered_map<std::string, std::size_t> &symbols) {
  std::string canonical;
  for (std::size_t index = 0; index < dimension.size();) {
    const auto character = static_cast<unsigned char>(dimension[index]);
    const bool starts_identifier =
        dimension[index] == '_' || std::isalpha(character) != 0 || character >= 0x80;
    if (!starts_identifier) {
      canonical.push_back(dimension[index++]);
      continue;
    }
    const std::size_t begin = index++;
    while (index < dimension.size()) {
      const auto next = static_cast<unsigned char>(dimension[index]);
      if (dimension[index] != '_' && std::isalnum(next) == 0 && next < 0x80)
        break;
      ++index;
    }
    const std::string symbol = dimension.substr(begin, index - begin);
    const auto [it, inserted] = symbols.emplace(symbol, symbols.size());
    static_cast<void>(inserted);
    canonical += "S" + std::to_string(it->second) + ";";
  }
  return canonical;
}

bool SameFunctionInputShape(const SymTensor &declared, const SymTensor &actual,
                            std::unordered_map<std::string, std::size_t> &declared_symbols,
                            std::unordered_map<std::string, std::size_t> &actual_symbols) {
  if (declared.Dtype() != actual.Dtype() || declared.Shape().Rank() != actual.Shape().Rank())
    return false;
  for (std::size_t index = 0; index < declared.Shape().Rank(); ++index) {
    if (CanonicalizeDimension(declared.Shape()[index].ToString(), declared_symbols) !=
        CanonicalizeDimension(actual.Shape()[index].ToString(), actual_symbols))
      return false;
  }
  return true;
}

bool RequiresPreinferredFunctionShapes(const FunctionProto &function) {
  if (function.domain() != "ai.rt")
    return false;
  const std::string name = function.name();
  return name.rfind("Layer_", 0) == 0 || name.rfind("RepeatedLayer_", 0) == 0;
}

FunctionBodyMemoryEstimate
EstimateFunctionBodyMemory(const NodeProto &node, const ShapesContext &ctx, Device device,
                           std::unordered_set<std::string> &active_functions,
                           bool validate_allocations, FunctionBodyMemoryCache *cache) {
  const std::string function_key =
      ShapesContext::LocalFunctionKey(node.domain(), node.op_type(), node.overload());
  const FunctionProto *function = ctx.GetLocalFunction(function_key);
  if (function == nullptr)
    return {};
  const bool inserted = active_functions.insert(function_key).second;
  EXT_ENFORCE_INVALID(!validate_allocations || inserted,
                      "Memory analysis: recursive local function '", function_key, "'.");
  if (!inserted)
    return {int64_t{0}, shapes::UnknownPeakMemory(node.domain(), node.op_type()), true};
  struct PopFunction {
    std::unordered_set<std::string> &active;
    const std::string &key;
    ~PopFunction() { active.erase(key); }
  } pop_function{active_functions, function_key};

  ShapesContext body_shapes = ctx.MakeChildContext();
  body_shapes.set_events_enabled(false);
  for (const OperatorSetIdProto &opset : function->opset_import())
    body_shapes.SetOpsetVersion(opset.domain(), static_cast<int>(opset.version()));
  std::unordered_map<std::string, SymTensor> declared;
  for (const ValueInfoProto &value_info : function->value_info()) {
    SymTensor descriptor;
    if (value_info.has_type() && value_info.type().has_tensor_type() &&
        value_info.type().tensor_type().has_shape() &&
        SymTensorFromValueInfo(value_info, descriptor))
      declared.emplace(value_info.name().value(), std::move(descriptor));
  }
  // A function declaring the shapes of all body values was built for those
  // shapes, so memory analysis can use the retained annotations directly.
  const bool has_declared_input_shapes =
      !function->input().empty() &&
      std::all_of(function->input().begin(), function->input().end(),
                  [&](const auto &name) { return declared.count(std::string(name)) != 0; });
  const bool requires_preinferred_shapes = RequiresPreinferredFunctionShapes(*function);
  bool matches_declared_input_shapes = has_declared_input_shapes;
  if (has_declared_input_shapes) {
    std::unordered_map<std::string, std::size_t> declared_symbols;
    std::unordered_map<std::string, std::size_t> actual_symbols;
    for (std::size_t i = 0; i < std::min(function->input().size(), node.input().size()); ++i) {
      const std::string &actual = node.input(i);
      if (actual.empty() || !ctx.Has(actual))
        continue;
      const std::string formal = function->input(i);
      const SymTensor &expected = declared.at(formal);
      const SymTensor &passed = ctx.Get(actual);
      if (!SameFunctionInputShape(expected, passed, declared_symbols, actual_symbols)) {
        EXT_ENFORCE_INVALID(!requires_preinferred_shapes, "Memory analysis: call '", node.name(),
                            "' of local function '", function_key, "' uses ", passed.ToString(),
                            " for '", formal, "', but the function was built for ",
                            expected.ToString(), ".");
        matches_declared_input_shapes = false;
        break;
      }
    }
  }
  FunctionAttributeMap attributes;
  for (const AttributeProto &attribute : function->attribute_proto())
    attributes[attribute.name()] = &attribute;
  for (const AttributeProto &attribute : node.attribute())
    attributes[attribute.name()] = &attribute;
  utils::RepeatedProtoField<NodeProto> bound_nodes;
  for (const NodeProto &inner : function->node()) {
    NodeProto bound = utils::CopyWithSharedTensorStorage(inner);
    BindFunctionAttributes(bound, attributes);
    bound_nodes.push_back(std::move(bound));
  }
  const auto has_body_shape = [&](const std::string &name) {
    return name.empty() || declared.count(name) != 0 || body_shapes.Has(name) ||
           body_shapes.HasType(name) || body_shapes.HasSequence(name) ||
           body_shapes.HasEncodedValue(name);
  };
  const bool shape_bound =
      matches_declared_input_shapes &&
      std::all_of(bound_nodes.begin(), bound_nodes.end(), [&](const NodeProto &inner) {
        return std::all_of(inner.input().begin(), inner.input().end(), has_body_shape) &&
               std::all_of(inner.output().begin(), inner.output().end(), has_body_shape);
      });
  EXT_ENFORCE_INVALID(
      !requires_preinferred_shapes || shape_bound, "Memory analysis: extracted layer function '",
      function_key, "' is missing inferred shapes; run shape inference before extracting layers.");
  const bool cacheable =
      shape_bound && cache != nullptr && !validate_allocations && node.attribute().empty();
  const std::string cache_key = function_key + symbolic::DeviceKeySuffix(device);
  if (cacheable) {
    const auto found = cache->find(cache_key);
    if (found != cache->end())
      return found->second;
  }
  if (shape_bound) {
    for (const auto &[name, descriptor] : declared)
      body_shapes.Set(name, SymTensor(descriptor));
    const auto check_body_value = [&](const std::string &name) {
      EXT_ENFORCE_INVALID(has_body_shape(name), "Memory analysis: local function '", function_key,
                          "' declares no shape for '", name,
                          "'; run shape inference before building the function.");
    };
    for (const NodeProto &inner : bound_nodes) {
      for (const std::string &input : inner.input())
        check_body_value(input);
      for (const std::string &output : inner.output())
        check_body_value(output);
    }
  } else {
    const std::size_t input_count = std::min(function->input().size(), node.input().size());
    for (std::size_t i = 0; i < input_count; ++i) {
      const std::string &actual = node.input(i);
      if (actual.empty())
        continue;
      if (!(ctx.Has(actual) || ctx.HasType(actual) || ctx.HasSequence(actual) ||
            ctx.HasEncodedValue(actual))) {
        EXT_ENFORCE_INVALID(!validate_allocations,
                            "Memory analysis: unresolved local-function input '", actual, "'.");
        return {int64_t{0}, shapes::UnknownPeakMemory(node.domain(), node.op_type()), true};
      }
      body_shapes.CopyValueFrom(function->input(i), ctx, actual);
    }
    const auto contains_unbound_attributes = [](const auto &self, const NodeProto &candidate) {
      for (const AttributeProto &attribute : candidate.attribute()) {
        if (!attribute.ref_attr_name().empty())
          return true;
        const auto graph_contains_unbound = [&](const GraphProto &graph) {
          return std::any_of(graph.node().begin(), graph.node().end(),
                             [&](const NodeProto &nested) { return self(self, nested); });
        };
        if ((attribute.has_g() && graph_contains_unbound(attribute.g())) ||
            std::any_of(attribute.graphs().begin(), attribute.graphs().end(),
                        graph_contains_unbound))
          return true;
      }
      return false;
    };
    std::unordered_map<std::string, const ValueInfoProto *> declared_outputs;
    for (const ValueInfoProto &value_info : function->value_info())
      declared_outputs[value_info.name()] = &value_info;
    for (const NodeProto &inner : bound_nodes) {
      if (shapes::ShapeInputsAvailable(body_shapes, inner) &&
          !contains_unbound_attributes(contains_unbound_attributes, inner)) {
        if (!shapes::TrySeedAnnotatedOutputsForUnknownCustomOp(body_shapes, inner,
                                                               declared_outputs))
          body_shapes.ComputeShapeNode(inner);
      }
    }
    for (const auto &[name, descriptor] : declared)
      if (!body_shapes.Has(name))
        body_shapes.Set(name, SymTensor(descriptor));
  }
  if (validate_allocations)
    ValidateScopeAllocations(*function, bound_nodes, body_shapes);

  std::unordered_set<std::string> formal_inputs(function->input().begin(), function->input().end());
  std::unordered_set<std::string> boundary_outputs(function->output().begin(),
                                                   function->output().end());
  std::unordered_map<std::string, int64_t> producers;
  std::unordered_map<std::string, int64_t> last_uses;
  // Views allocate nothing and keep the buffer they alias alive until their last use.
  AliasParentMap alias_parent;
  const int64_t node_count = bound_nodes.size();
  for (std::size_t index = 0; index < bound_nodes.size(); ++index) {
    const NodeProto &inner = bound_nodes[index];
    for (const std::string &input :
         ExtendAliasReferences(core::graph::CollectNodeInputs(inner), alias_parent)) {
      if (!input.empty())
        last_uses[input] = static_cast<int64_t>(index);
    }
    if (IsInPlaceViewNode(inner) && boundary_outputs.count(inner.output(0)) == 0)
      alias_parent.emplace(inner.output(0), inner.input(0));
    for (const std::string &output : inner.output()) {
      if (!output.empty()) {
        producers[output] = static_cast<int64_t>(index);
        last_uses[output] = static_cast<int64_t>(index);
      }
    }
  }

  auto &expression_cache = body_shapes.ExpressionCache();
  std::unordered_map<std::string, std::optional<expressions::DimType>> byte_sizes;
  const auto byte_size = [&](const std::string &name) -> std::optional<expressions::DimType> {
    if (!body_shapes.Has(name))
      return std::nullopt;
    return GetCachedByteSizeExpr(body_shapes, name, byte_sizes, &expression_cache);
  };
  std::vector<expressions::DimSum> allocations_starting(static_cast<std::size_t>(node_count));
  std::vector<expressions::DimSum> allocations_ending(static_cast<std::size_t>(node_count));
  for (const auto &[name, producer] : producers) {
    if (formal_inputs.count(name) != 0 || boundary_outputs.count(name) != 0 ||
        alias_parent.count(name) != 0)
      continue;
    const auto last_use = last_uses.find(name);
    if (last_use == last_uses.end() || last_use->second < producer)
      continue;
    const auto bytes = byte_size(name);
    if (!bytes.has_value())
      continue;
    allocations_starting[static_cast<std::size_t>(producer)].Add(*bytes);
    if (last_use->second < node_count)
      allocations_ending[static_cast<std::size_t>(last_use->second)].Add(*bytes);
  }

  FunctionBodyMemoryEstimate estimate;
  estimate.has_body = true;
  expressions::DimType live = int64_t{0};
  for (std::size_t index = 0; index < bound_nodes.size(); ++index) {
    const NodeProto &inner = bound_nodes[index];
    const FunctionBodyMemoryEstimate nested = EstimateFunctionBodyMemory(
        inner, body_shapes, device, active_functions, validate_allocations, cache);
    const PeakMemoryEstimate workspace = NodeWorkspace(inner, body_shapes, device, nested);
    live = expressions::dim_add(live, allocations_starting[index].Build(&expression_cache),
                                &expression_cache);
    const expressions::DimType peak =
        expressions::dim_add(live, nested.internal_peak, &expression_cache);
    estimate.internal_peak = expressions::dim_max(estimate.internal_peak, peak, &expression_cache);
    live = expressions::dim_sub(live, allocations_ending[index].Build(&expression_cache),
                                &expression_cache);
    estimate.workspace_peak = MaxWorkspace(estimate.workspace_peak, workspace, &expression_cache);
  }
  if (cacheable)
    cache->emplace(cache_key, estimate);
  return estimate;
}

FunctionBodyMemoryEstimate EstimateFunctionBodyMemory(const NodeProto &node,
                                                      const ShapesContext &ctx, Device device,
                                                      const NodeMaterializerFn &materialize = {},
                                                      bool validate_allocations = false,
                                                      FunctionBodyMemoryCache *cache = nullptr) {
  std::unordered_set<std::string> active_functions;
  if (materialize &&
      std::any_of(node.attribute().begin(), node.attribute().end(),
                  [](const AttributeProto &attribute) {
                    const std::string &name = attribute.name();
                    return name.size() > 4 && name.compare(name.size() - 4, 4, "_ref") == 0 &&
                           (attribute.type() == AttributeProto::STRING ||
                            attribute.type() == AttributeProto::STRINGS);
                  }) &&
      ctx.GetLocalFunction(ShapesContext::LocalFunctionKey(node.domain(), node.op_type(),
                                                           node.overload())) != nullptr) {
    NodeProto resolved = utils::CopyWithSharedTensorStorage(node);
    materialize(resolved);
    return EstimateFunctionBodyMemory(resolved, ctx, device, active_functions, validate_allocations,
                                      cache);
  }
  return EstimateFunctionBodyMemory(node, ctx, device, active_functions, validate_allocations,
                                    cache);
}

void AddFunctionBodyMemory(NodeMemoryProfile &profile, const FunctionBodyMemoryEstimate &estimate,
                           expressions::SimplifiedExpressionCache *cache) {
  const expressions::DimType &additional = estimate.internal_peak;
  if (expressions::is_zero_dim(additional))
    return;
  NodeMemoryProfileScalar(profile, kNodeMemoryAlreadyAllocatedBytesKey) = expressions::dim_add(
      NodeMemoryProfileScalar(profile, kNodeMemoryAlreadyAllocatedBytesKey), additional, cache);
  NodeMemoryProfileScalar(profile, kNodeMemoryTotalBytesKey) = expressions::dim_add(
      NodeMemoryProfileScalar(profile, kNodeMemoryTotalBytesKey), additional, cache);
  TaggedMemory &intermediates = NodeMemoryProfileBucket(profile, kNodeMemoryIntermediatesKey);
  intermediates[""] = expressions::dim_add(
      intermediates.contains("") ? intermediates.at("") : expressions::DimType{int64_t{0}},
      additional, cache);
}

} // namespace

// ── ComputeContext method implementations ────────────────────────────────────

void ComputeContext::ClearMemoryProfiles() noexcept {
  memory_.clear();
  memory_matches_shapes_ = false;
  peak_memory_.clear();
  incr_allocation_bytes_.clear();
  incr_memory_alive_.clear();
  incr_memory_alive_before_refresh_.clear();
  incr_memory_refresh_from_ =
      memory_profiling_ == MemoryProfiling::kIncremental ? 0 : static_cast<std::size_t>(-1);
  incr_memory_refresh_prepared_ = false;
}

void ComputeContext::Clear() noexcept {
  value_tags_.clear();
  node_tags_.clear();
  constant_values_.clear();
  node_constant_.clear();
  reuse_.clear();
  release_after_.clear();
  not_used_after_.clear();
  release_after_shape_tagged_.clear();
  memory_.clear();
  memory_matches_shapes_ = false;
  peak_memory_.clear();
  shapes_.Clear();
  node_tag_custom_override_.clear();
  tag_producer_node_.clear();
  tag_consumers_.clear();
  incr_producer_.clear();
  incr_last_use_.clear();
  incr_keep_.clear();
  incr_graph_inputs_.clear();
  incr_graph_initializers_.clear();
  incr_graph_outputs_.clear();
  incr_node_references_.clear();
  incr_lifetime_references_.clear();
  incr_alias_parent_.clear();
  incr_byte_size_expr_cache_.clear();
  incr_allocation_bytes_.clear();
  incr_memory_alive_.clear();
  incr_memory_alive_before_refresh_.clear();
  incr_memory_refresh_from_ = static_cast<std::size_t>(-1);
  incr_memory_refresh_prepared_ = false;
}

void ComputeContext::ResetMetadata() noexcept {
  value_tags_.clear();
  node_tags_.clear();
  constant_values_.clear();
  node_constant_.clear();
  reuse_.clear();
  release_after_.clear();
  not_used_after_.clear();
  release_after_shape_tagged_.clear();
  memory_.clear();
  memory_matches_shapes_ = false;
  peak_memory_.clear();
  custom_value_tags_changed_ = false;
  node_tag_custom_override_.clear();
  tag_producer_node_.clear();
  tag_consumers_.clear();
  incr_producer_.clear();
  incr_last_use_.clear();
  incr_keep_.clear();
  incr_graph_inputs_.clear();
  incr_graph_initializers_.clear();
  incr_graph_outputs_.clear();
  incr_node_references_.clear();
  incr_lifetime_references_.clear();
  incr_alias_parent_.clear();
  incr_byte_size_expr_cache_.clear();
  incr_allocation_bytes_.clear();
  incr_memory_alive_.clear();
  incr_memory_alive_before_refresh_.clear();
  incr_memory_refresh_from_ = static_cast<std::size_t>(-1);
  incr_memory_refresh_prepared_ = false;
}

std::pair<std::unordered_map<std::string, std::string>, std::vector<std::string>>
ComputeContext::ComputeValueAndNodeTags(const GraphProto &graph) {
  value_tags_.clear();
  node_tags_.clear();
  CollectGraphSeedTags(graph, value_tags_);
  std::vector<const NodeProto *> nodes;
  nodes.reserve(graph.node().size());
  for (std::size_t i = 0; i < graph.node().size(); ++i) {
    nodes.push_back(&graph.node()[i]);
  }
  InferNodesTags(nodes, value_tags_, node_tags_, this);
  return {value_tags_, node_tags_};
}

std::pair<std::unordered_map<std::string, std::string>, std::vector<std::string>>
ComputeContext::ComputeValueAndNodeTags(const FunctionProto &function) {
  value_tags_.clear();
  node_tags_.clear();
  CollectFunctionSeedTags(function, value_tags_);
  std::vector<const NodeProto *> nodes;
  nodes.reserve(function.node().size());
  for (std::size_t i = 0; i < function.node().size(); ++i) {
    nodes.push_back(&function.node()[i]);
  }
  InferNodesTags(nodes, value_tags_, node_tags_, this);
  return {value_tags_, node_tags_};
}

std::pair<std::unordered_map<std::string, std::string>, std::vector<std::string>>
ComputeContext::ComputeValueAndNodeTags(const utils::RepeatedProtoField<NodeProto> &nodes) {
  value_tags_.clear();
  node_tags_.clear();
  std::vector<const NodeProto *> ptrs;
  ptrs.reserve(nodes.size());
  for (const NodeProto &node : nodes) {
    ptrs.push_back(&node);
  }
  InferNodesTags(ptrs, value_tags_, node_tags_, this);
  return {value_tags_, node_tags_};
}

ComputeContext::ValueTagPreservationGuard::ValueTagPreservationGuard(ComputeContext &context)
    : context_(context) {
  EXT_ENFORCE_INVALID(!context_.new_rewrite_tags_.has_value(),
                      "Value-tag preservation scopes must not overlap.");
  context_.new_rewrite_tags_.emplace();
}

ComputeContext::ValueTagPreservationGuard::~ValueTagPreservationGuard() {
  context_.new_rewrite_tags_.reset();
}

bool ComputeContext::TrySetValueTag(const std::string &name, const std::string &tag) {
  if (IsValueTagPreserved(name)) {
    return false;
  }
  const bool changed =
      ::ONNX_LIGHT_NAMESPACE::core::compute::TrySetValueTag(value_tags_, name, tag);
  if (changed) {
    if (new_rewrite_tags_.has_value()) {
      new_rewrite_tags_->insert(name);
    }
    custom_value_tags_changed_ = true;
  }
  return changed;
}

bool ComputeContext::SetNodeTag(std::size_t node_index, const std::string &tag) {
  if (node_index >= node_tags_.size()) {
    throw std::out_of_range("SetNodeTag: node_index out of bounds.");
  }
  const std::string norm = NormalizeValueTag(tag);
  if (norm.empty()) {
    return false;
  }
  if (node_tags_[node_index] == norm) {
    return false;
  }
  node_tags_[node_index] = norm;
  custom_value_tags_changed_ = true;
  return true;
}

void ComputeContext::SeedValueTag(const std::string &name, const std::string &tag) {
  TrySetValueTag(name, tag);
}

void ComputeContext::SeedValueTag(const std::string &name, const std::string &tag,
                                  const utils::RepeatedProtoField<NodeProto> &nodes) {
  if (!TrySetValueTag(name, tag)) {
    return;
  }
  std::vector<int> seeds;
  auto producer = tag_producer_node_.find(name);
  if (producer != tag_producer_node_.end()) {
    seeds.push_back(producer->second);
  }
  auto consumers = tag_consumers_.find(name);
  if (consumers != tag_consumers_.end()) {
    seeds.insert(seeds.end(), consumers->second.begin(), consumers->second.end());
  }
  PropagateNodeTags(nodes, seeds, {name});
}

void ComputeContext::SeedConstant(const std::string &name) {
  if (!name.empty()) {
    constant_values_.insert(name);
  }
}

void ComputeContext::AppendNodeConstant(const NodeProto &node, std::size_t node_index) {
  if (node_constant_.size() <= node_index) {
    node_constant_.resize(node_index + 1, ConstantInfo::kNotConstant);
  }
  const bool is_constant =
      ::ONNX_LIGHT_NAMESPACE::core::compute::IsNodeConstant(node, constant_values_);
  node_constant_[node_index] = is_constant ? ConstantInfo::kConstant : ConstantInfo::kNotConstant;
  if (is_constant) {
    for (std::size_t o = 0; o < node.output().size(); ++o) {
      const std::string &out = node.output(static_cast<std::size_t>(o));
      if (!out.empty()) {
        constant_values_.insert(out);
      }
    }
  }
}

void ComputeContext::ComputeConstants(const GraphProto &graph) {
  auto constants = InferConstants(graph);
  constant_values_ = std::move(constants.first);
  node_constant_ = std::move(constants.second);
}

void ComputeContext::AppendNodeTags(const utils::RepeatedProtoField<NodeProto> &nodes,
                                    std::size_t node_index) {
  if (node_tags_.size() <= node_index) {
    node_tags_.resize(node_index + 1);
  }
  if (node_tag_custom_override_.size() <= node_index) {
    node_tag_custom_override_.resize(node_index + 1, 0);
  }
  const NodeProto &new_node = nodes[node_index];
  // Register the new node's producer/consumer edges so tag changes flowing out
  // of it (forward) or back into its inputs (backward) can re-queue the exact
  // set of dependent nodes without scanning the whole graph.
  for (std::size_t i = 0; i < new_node.input().size(); ++i) {
    const std::string &in = new_node.input(static_cast<std::size_t>(i));
    if (!in.empty()) {
      tag_consumers_[in].push_back(static_cast<int>(node_index));
    }
  }
  for (std::size_t o = 0; o < new_node.output().size(); ++o) {
    const std::string &out = new_node.output(static_cast<std::size_t>(o));
    if (!out.empty()) {
      tag_producer_node_.emplace(out, static_cast<int>(node_index));
    }
  }

  // Monotone worklist: process the new node, then any node that produces or
  // consumes a value whose tag changed, until nothing changes. Tags only ever
  // escalate (weight → shape/axes → ambiguous), so this terminates at the same
  // least fixed point a whole-graph pass would reach.
  PropagateNodeTags(nodes, {static_cast<int>(node_index)});
}

void ComputeContext::PropagateNodeTags(const utils::RepeatedProtoField<NodeProto> &nodes,
                                       const std::vector<int> &seeds,
                                       const std::vector<std::string> &initial_changes) {
  std::deque<int> queue;
  std::unordered_set<int> queued;
  std::unordered_set<std::size_t> changed_release_nodes;
  const auto track_release = [&](const std::string &name) {
    const auto use = incr_last_use_.find(name);
    if (use != incr_last_use_.end() && use->second >= 0 &&
        static_cast<std::size_t>(use->second) < release_after_shape_tagged_.size()) {
      changed_release_nodes.insert(static_cast<std::size_t>(use->second));
    }
  };
  const auto mark_tag_memory_refresh = [&](const std::string &name) {
    const auto allocation_producer = incr_producer_.find(name);
    if (allocation_producer != incr_producer_.end()) {
      MarkMemoryRefresh(allocation_producer->second < 0
                            ? 0
                            : static_cast<std::size_t>(allocation_producer->second));
      return;
    }
    const auto tag_producer = tag_producer_node_.find(name);
    MarkMemoryRefresh(tag_producer == tag_producer_node_.end() || tag_producer->second < 0
                          ? 0
                          : static_cast<std::size_t>(tag_producer->second));
  };
  for (const std::string &name : initial_changes) {
    track_release(name);
    mark_tag_memory_refresh(name);
  }
  for (int seed : seeds) {
    if (queued.insert(seed).second) {
      queue.push_back(seed);
    }
  }
  std::vector<std::string> changed;
  while (!queue.empty()) {
    const int n = queue.front();
    queue.pop_front();
    queued.erase(n);
    changed.clear();
    ProcessNodeTags(nodes[static_cast<std::size_t>(n)], static_cast<std::size_t>(n), value_tags_,
                    node_tags_, node_tag_custom_override_, this, &changed);
    for (const std::string &value : changed) {
      track_release(value);
      mark_tag_memory_refresh(value);
      auto producer_it = tag_producer_node_.find(value);
      if (producer_it != tag_producer_node_.end() && producer_it->second != n &&
          queued.insert(producer_it->second).second) {
        queue.push_back(producer_it->second);
      }
      auto consumers_it = tag_consumers_.find(value);
      if (consumers_it != tag_consumers_.end()) {
        for (int consumer : consumers_it->second) {
          if (consumer != n && queued.insert(consumer).second) {
            queue.push_back(consumer);
          }
        }
      }
    }
  }
  for (std::size_t index : changed_release_nodes) {
    auto &shape_releases = release_after_shape_tagged_[index];
    shape_releases.clear();
    for (const std::string &name : release_after_[index]) {
      const auto tag = value_tags_.find(name);
      if (tag != value_tags_.end() && tag->second == "shape") {
        shape_releases.push_back(name);
      }
    }
  }
}

void ComputeContext::RefreshValueTags(const utils::RepeatedProtoField<NodeProto> &nodes,
                                      const std::unordered_set<std::string> &changed_values) {
  std::unordered_set<int> seeds;
  for (const auto &name : changed_values) {
    const auto producer = tag_producer_node_.find(name);
    if (producer != tag_producer_node_.end()) {
      seeds.insert(producer->second);
    }
    const auto consumers = tag_consumers_.find(name);
    if (consumers != tag_consumers_.end()) {
      seeds.insert(consumers->second.begin(), consumers->second.end());
    }
  }
  PropagateNodeTags(nodes, {seeds.begin(), seeds.end()},
                    {changed_values.begin(), changed_values.end()});
}

void ComputeContext::RestoreTagState(const TagState &state,
                                     const utils::RepeatedProtoField<NodeProto> &nodes,
                                     std::size_t node_offset,
                                     const NodeMaterializerFn &materialize) {
  EXT_ENFORCE_INVALID(
      node_offset <= nodes.size() && state.nodes.size() == nodes.size() - node_offset &&
          state.custom_overrides.size() == state.nodes.size() &&
          node_tags_.size() == nodes.size() && node_tag_custom_override_.size() == nodes.size(),
      "RestoreTagState: inconsistent node coordinates.");
  std::vector<std::string> changed;
  for (const auto &[name, tag] : value_tags_) {
    const auto found = state.values.find(name);
    if (found == state.values.end() || found->second != tag)
      changed.push_back(name);
  }
  for (const auto &[name, tag] : state.values)
    if (value_tags_.count(name) == 0)
      changed.push_back(name);
  value_tags_ = state.values;
  for (std::size_t index = 0; index < state.nodes.size(); ++index) {
    node_tags_[node_offset + index] = state.nodes[index];
    node_tag_custom_override_[node_offset + index] = state.custom_overrides[index];
  }
  // Empty seeds update tag-dependent bookkeeping without re-inferring captured tags.
  PropagateNodeTags(nodes, {}, changed);
  if (memory_profiling_ == MemoryProfiling::kIncremental)
    RefreshIncrementalMemory(nodes, shapes_, Device::kUndefined, materialize);
}

void ComputeContext::SeedReuseInput(const std::string &name, bool is_graph_input,
                                    bool is_initializer, bool allow_input_overwrite) {
  EXT_ENFORCE_INVALID(!allow_input_overwrite,
                      "SeedReuseInput: graph inputs cannot be overwritten or shadowed.");
  if (name.empty()) {
    return;
  }
  if (is_graph_input) {
    incr_graph_inputs_.insert(name);
    incr_keep_.insert(name);
  }
  if (is_initializer) {
    incr_graph_initializers_.insert(name);
    incr_keep_.insert(name);
  }
  MarkMemoryRefresh(0);
}

namespace {

// Removes every occurrence of ``value`` from ``list``.
void RemoveValueFromList(std::vector<std::string> &list, const std::string &value) {
  list.erase(std::remove(list.begin(), list.end(), value), list.end());
}

} // namespace

void ComputeContext::RefreshNodeReuse(const utils::RepeatedProtoField<NodeProto> &nodes,
                                      std::size_t index, const ShapesContext &ctx) {
  auto &expression_cache = ctx.ExpressionCache();
  reuse_[index] = ComputeSingleNodeReuse(nodes[index], static_cast<int>(index), ctx, incr_keep_,
                                         incr_producer_, incr_last_use_, incr_byte_size_expr_cache_,
                                         expression_cache, incr_alias_parent_);
}

std::vector<std::string> ComputeContext::UpdateAliasParents(const NodeProto &node) {
  std::vector<std::string> changed;
  const bool view = IsInPlaceViewNode(node);
  for (int o = 0; o < node.output_size(); ++o) {
    const std::string output = node.output(o);
    if (output.empty())
      continue;
    const auto current = incr_alias_parent_.find(output);
    if (view && o == 0 && incr_keep_.count(output) == 0) {
      const std::string input = node.input(0);
      if (current == incr_alias_parent_.end() || current->second != input) {
        incr_alias_parent_[output] = input;
        changed.push_back(output);
      }
    } else if (current != incr_alias_parent_.end()) {
      incr_alias_parent_.erase(current);
      changed.push_back(output);
    }
  }
  return changed;
}

std::unordered_set<std::string>
ComputeContext::AliasSubtreeMembers(const std::unordered_set<std::string> &roots) const {
  std::unordered_set<std::string> members(roots.begin(), roots.end());
  if (roots.empty() || incr_alias_parent_.empty())
    return members;
  std::unordered_map<std::string, std::vector<std::string>> children;
  for (const auto &[view, parent] : incr_alias_parent_)
    children[parent].push_back(view);
  std::vector<std::string> pending(roots.begin(), roots.end());
  while (!pending.empty()) {
    const std::string name = std::move(pending.back());
    pending.pop_back();
    const auto found = children.find(name);
    if (found == children.end())
      continue;
    for (const std::string &view : found->second)
      if (members.insert(view).second)
        pending.push_back(view);
  }
  return members;
}

std::set<std::size_t>
ComputeContext::NodesReadingAliasSubtrees(const std::unordered_set<std::string> &roots,
                                          std::size_t node_count) const {
  std::set<std::size_t> readers;
  if (roots.empty())
    return readers;
  const std::unordered_set<std::string> members = AliasSubtreeMembers(roots);
  const std::size_t count = std::min(node_count, incr_node_references_.size());
  for (std::size_t index = 0; index < count; ++index) {
    const auto &references = incr_node_references_[index];
    if (std::any_of(references.begin(), references.end(),
                    [&](const std::string &name) { return members.count(name) != 0; }))
      readers.insert(index);
  }
  return readers;
}

void ComputeContext::SeedReuseOutput(const std::string &name,
                                     const utils::RepeatedProtoField<NodeProto> &nodes,
                                     const ShapesContext &ctx) {
  if (name.empty()) {
    return;
  }
  const auto last_use = incr_last_use_.find(name);
  MarkMemoryRefresh(last_use == incr_last_use_.end() || last_use->second < 0
                        ? 0
                        : static_cast<std::size_t>(last_use->second));
  // A kept view gets its own buffer: the values it aliased may now die earlier.
  const bool was_view = incr_alias_parent_.count(name) != 0;
  if (was_view) {
    const auto root = incr_producer_.find(AliasRoot(incr_alias_parent_, name));
    MarkMemoryRefresh(root == incr_producer_.end() || root->second < 0
                          ? 0
                          : static_cast<std::size_t>(root->second));
  }
  PrepareMemoryRefresh(nodes, nodes.size());
  incr_keep_.insert(name);
  incr_graph_outputs_.insert(name);
  if (was_view) {
    incr_alias_parent_.erase(name);
    incr_allocation_bytes_.erase(name);
    RefreshAliasLifetimes(nodes, ctx, NodesReadingAliasSubtrees({name}, nodes.size()));
    const auto producer = incr_producer_.find(name);
    if (producer != incr_producer_.end() && producer->second >= 0 &&
        static_cast<std::size_t>(producer->second) < reuse_.size())
      RefreshNodeReuse(nodes, static_cast<std::size_t>(producer->second), ctx);
  }
  // A graph output must survive the run, so undo any earlier node's decision to
  // release it (declared graph outputs are usually added after the nodes).
  auto last_use_it = incr_last_use_.find(name);
  if (last_use_it != incr_last_use_.end() && last_use_it->second >= 0) {
    const std::size_t idx = static_cast<std::size_t>(last_use_it->second);
    if (idx < release_after_.size()) {
      RemoveValueFromList(release_after_[idx], name);
    }
    if (idx < release_after_shape_tagged_.size()) {
      RemoveValueFromList(release_after_shape_tagged_[idx], name);
    }
    if (idx < reuse_.size()) {
      RefreshNodeReuse(nodes, idx, ctx);
    }
  }
}

void ComputeContext::RefreshAliasLifetimes(const utils::RepeatedProtoField<NodeProto> &nodes,
                                           const ShapesContext &ctx,
                                           const std::set<std::size_t> &indices) {
  std::unordered_set<std::string> changed;
  std::set<std::size_t> touched(indices.begin(), indices.end());
  for (const std::size_t index : indices) {
    if (index >= incr_lifetime_references_.size())
      continue;
    std::vector<std::string> extended =
        ExtendAliasReferences(incr_node_references_[index], incr_alias_parent_);
    auto &previous = incr_lifetime_references_[index];
    if (extended == previous)
      continue;
    changed.insert(previous.begin(), previous.end());
    changed.insert(extended.begin(), extended.end());
    previous = std::move(extended);
  }
  for (const std::string &name : changed) {
    if (name.empty())
      continue;
    const auto producer = incr_producer_.find(name);
    int last = producer == incr_producer_.end() ? -1 : producer->second;
    for (std::size_t index = 0; index < incr_lifetime_references_.size(); ++index) {
      const auto &references = incr_lifetime_references_[index];
      if (std::find(references.begin(), references.end(), name) != references.end())
        last = static_cast<int>(index);
    }
    const auto previous = incr_last_use_.find(name);
    const int old_last = previous == incr_last_use_.end() ? -1 : previous->second;
    if (old_last == last)
      continue;
    if (old_last >= 0) {
      const auto index = static_cast<std::size_t>(old_last);
      RemoveValueFromList(release_after_[index], name);
      RemoveValueFromList(not_used_after_[index], name);
      RemoveValueFromList(release_after_shape_tagged_[index], name);
      touched.insert(index);
    }
    if (last < 0) {
      incr_last_use_.erase(name);
      continue;
    }
    incr_last_use_[name] = last;
    const auto index = static_cast<std::size_t>(last);
    touched.insert(index);
    if (incr_graph_inputs_.count(name) != 0 || incr_graph_initializers_.count(name) != 0)
      not_used_after_[index].push_back(name);
    if (incr_keep_.count(name) == 0 && producer != incr_producer_.end() && producer->second >= 0 &&
        producer->second <= last) {
      release_after_[index].push_back(name);
      const auto tag = value_tags_.find(name);
      if (tag != value_tags_.end() && tag->second == "shape")
        release_after_shape_tagged_[index].push_back(name);
    }
  }
  for (const std::size_t index : touched)
    if (index < reuse_.size())
      RefreshNodeReuse(nodes, index, ctx);
}

void ComputeContext::AppendNodeReuse(const utils::RepeatedProtoField<NodeProto> &nodes,
                                     std::size_t node_index, const ShapesContext &ctx,
                                     const std::vector<std::string> &direct_references) {
  const NodeProto &node = nodes[node_index];
  const int i = static_cast<int>(node_index);
  // Reading a view reads the buffer of every ancestor, so they live until this node too.
  const std::vector<std::string> referenced =
      ExtendAliasReferences(direct_references, incr_alias_parent_);

  // Advance the last-use of every referenced value to this node, remembering
  // the previous last-use so the earlier node's release bookkeeping can be
  // corrected: a value used again here is no longer releasable back there.
  std::unordered_map<std::string, int> previous_last_use;
  for (const std::string &name : referenced) {
    if (name.empty()) {
      continue;
    }
    auto it = incr_last_use_.find(name);
    previous_last_use.emplace(name, it != incr_last_use_.end() ? it->second : -1);
    if (incr_keep_.count(name) == 0) {
      if (it != incr_last_use_.end() && it->second >= 0) {
        MarkMemoryRefresh(static_cast<std::size_t>(it->second));
      } else {
        const auto producer = incr_producer_.find(name);
        if (producer != incr_producer_.end()) {
          MarkMemoryRefresh(producer->second < 0 ? 0 : static_cast<std::size_t>(producer->second));
        }
      }
    }
  }
  MarkMemoryRefresh(node_index);
  PrepareMemoryRefresh(nodes, node_index);
  for (const std::string &name : referenced) {
    if (name.empty()) {
      continue;
    }
    incr_last_use_[name] = i;
  }
  for (const auto &entry : previous_last_use) {
    const int prev = entry.second;
    if (prev < 0 || static_cast<std::size_t>(prev) >= release_after_.size()) {
      continue;
    }
    const std::size_t p = static_cast<std::size_t>(prev);
    RemoveValueFromList(release_after_[p], entry.first);
    if (p < not_used_after_.size()) {
      RemoveValueFromList(not_used_after_[p], entry.first);
    }
    if (p < release_after_shape_tagged_.size()) {
      RemoveValueFromList(release_after_shape_tagged_[p], entry.first);
    }
    if (incr_keep_.count(entry.first) == 0) {
      RefreshNodeReuse(nodes, p, ctx);
    }
  }

  // In-place reuse matches for this node, from the running lifetime maps. This
  // is the very same per-node core the whole-graph analysis runs.
  UpdateAliasParents(node);
  auto &expression_cache = ctx.ExpressionCache();
  std::vector<InPlaceReuse> matches =
      ComputeSingleNodeReuse(node, i, ctx, incr_keep_, incr_producer_, incr_last_use_,
                             incr_byte_size_expr_cache_, expression_cache, incr_alias_parent_);

  // Register this node's outputs as producers (first producer wins), matching
  // ComputeResultLifetimeInfo.
  for (int o = 0; o < node.output_size(); ++o) {
    const std::string name = node.output(o);
    if (!name.empty()) {
      incr_producer_.emplace(name, i);
      incr_last_use_.emplace(name, i);
    }
  }

  // Release-after / not-used-after for this node (mirrors the second pass of
  // ComputeResultLifetimeInfo, restricted to the current node).
  std::vector<std::string> release_after;
  std::vector<std::string> not_used_after;
  for (const std::string &name : referenced) {
    if (name.empty()) {
      continue;
    }
    auto use_it = incr_last_use_.find(name);
    if (use_it == incr_last_use_.end() || use_it->second != i) {
      continue;
    }
    if (incr_graph_inputs_.count(name) || incr_graph_initializers_.count(name)) {
      not_used_after.push_back(name);
    }
    if (incr_keep_.count(name)) {
      continue;
    }
    auto prod_it = incr_producer_.find(name);
    if (prod_it == incr_producer_.end() || prod_it->second < 0 || prod_it->second >= i) {
      continue;
    }
    release_after.push_back(name);
  }
  for (const std::string &name : node.output()) {
    if (!name.empty() && incr_keep_.count(name) == 0 && incr_producer_.at(name) == i &&
        incr_last_use_.at(name) == i) {
      release_after.push_back(name);
    }
  }

  // Shape-tagged subset of the release list, from the tags computed so far.
  std::vector<std::string> release_after_shape_tagged;
  for (const std::string &name : release_after) {
    auto tag_it = value_tags_.find(name);
    if (tag_it != value_tags_.end() && tag_it->second == "shape") {
      release_after_shape_tagged.push_back(name);
    }
  }

  // Keep the eager lifetime annotations aligned. Optional profiles are absent
  // in explicit-profiling contexts until an analysis is requested.
  reuse_.push_back(std::move(matches));
  release_after_.push_back(std::move(release_after));
  not_used_after_.push_back(std::move(not_used_after));
  release_after_shape_tagged_.push_back(std::move(release_after_shape_tagged));
  if (memory_profiling_ == MemoryProfiling::kIncremental)
    memory_.push_back(MakeEmptyNodeMemoryProfile());
  incr_node_references_.push_back(direct_references);
  incr_lifetime_references_.push_back(referenced);
}

void ComputeContext::RefreshNode(const utils::RepeatedProtoField<NodeProto> &nodes,
                                 std::size_t node_index, const ShapesContext &ctx,
                                 const std::vector<std::string> &references, Device device,
                                 const NodeMaterializerFn &materialize) {
  EXT_ENFORCE_INVALID(node_index < nodes.size() && node_index < incr_node_references_.size(),
                      "RefreshNode: node index is out of bounds.");
  const auto &outputs = nodes[node_index].output();
  RefreshNodes(nodes, {{node_index, references}}, ctx, {outputs.begin(), outputs.end()}, device,
               materialize);
}

void ComputeContext::RefreshNodes(const utils::RepeatedProtoField<NodeProto> &nodes,
                                  const std::map<std::size_t, std::vector<std::string>> &references,
                                  const ShapesContext &ctx,
                                  const std::unordered_set<std::string> &changed_values,
                                  Device device, const NodeMaterializerFn &materialize) {
  std::size_t refresh_from = nodes.size();
  // Refreshed view nodes may gain, lose or move an alias edge. Their readers then
  // read other ancestors, so their extended references and reuse decisions change.
  std::unordered_set<std::string> alias_changed;
  for (const auto &[index, current] : references) {
    EXT_ENFORCE_INVALID(index < nodes.size() && index < incr_node_references_.size(),
                        "RefreshNodes: node index is out of bounds.");
    for (std::string &name : UpdateAliasParents(nodes[index]))
      alias_changed.insert(std::move(name));
  }
  const std::set<std::size_t> alias_readers =
      NodesReadingAliasSubtrees(alias_changed, incr_node_references_.size());
  std::map<std::size_t, std::vector<std::string>> lifetime_references;
  for (const auto &[index, current] : references)
    lifetime_references[index] = ExtendAliasReferences(current, incr_alias_parent_);
  for (const std::size_t index : alias_readers)
    if (references.count(index) == 0)
      lifetime_references[index] =
          ExtendAliasReferences(incr_node_references_[index], incr_alias_parent_);
  for (const auto &name : alias_changed) {
    const auto producer = incr_producer_.find(name);
    refresh_from = std::min(refresh_from, producer == incr_producer_.end() || producer->second < 0
                                              ? 0
                                              : static_cast<std::size_t>(producer->second));
  }
  for (const std::size_t index : alias_readers)
    refresh_from = std::min(refresh_from, index);
  std::unordered_set<std::string> changed_references;
  for (const auto &[index, current] : lifetime_references) {
    const auto &previous = incr_lifetime_references_[index];
    if (previous == current) {
      continue;
    }
    refresh_from = std::min(refresh_from, index);
    const std::unordered_set<std::string> old_names(previous.begin(), previous.end());
    const std::unordered_set<std::string> new_names(current.begin(), current.end());
    for (const auto &name : old_names) {
      if (new_names.count(name) == 0) {
        changed_references.insert(name);
      }
    }
    for (const auto &name : new_names) {
      if (old_names.count(name) == 0) {
        changed_references.insert(name);
      }
    }
  }
  for (const auto &name : changed_values) {
    if (name.empty()) {
      continue;
    }
    incr_byte_size_expr_cache_.erase(name);
    const auto producer = incr_producer_.find(name);
    refresh_from = std::min(refresh_from, producer == incr_producer_.end() || producer->second < 0
                                              ? 0
                                              : static_cast<std::size_t>(producer->second));
  }

  const auto updated_references = [&](std::size_t index) -> const std::vector<std::string> & {
    const auto updated = lifetime_references.find(index);
    return updated == lifetime_references.end() ? incr_lifetime_references_[index]
                                                : updated->second;
  };
  std::unordered_map<std::string, int> updated_last_use;
  std::unordered_set<std::size_t> changed_last_use_nodes;
  for (const std::string &name : changed_references) {
    if (name.empty()) {
      continue;
    }
    const auto old = incr_last_use_.find(name);
    if (old != incr_last_use_.end() && old->second >= 0) {
      refresh_from = std::min(refresh_from, static_cast<std::size_t>(old->second));
      changed_last_use_nodes.insert(static_cast<std::size_t>(old->second));
    }
    const auto value_producer = incr_producer_.find(name);
    int last = value_producer == incr_producer_.end() ? -1 : value_producer->second;
    for (std::size_t index = 0; index < incr_node_references_.size(); ++index) {
      const auto &node_references = updated_references(index);
      if (std::find(node_references.begin(), node_references.end(), name) !=
          node_references.end()) {
        last = static_cast<int>(index);
      }
    }
    updated_last_use.emplace(name, last);
    if (last >= 0) {
      refresh_from = std::min(refresh_from, static_cast<std::size_t>(last));
      changed_last_use_nodes.insert(static_cast<std::size_t>(last));
    }
    const auto producer = incr_producer_.find(name);
    if (producer != incr_producer_.end() && producer->second >= 0) {
      refresh_from = std::min(refresh_from, static_cast<std::size_t>(producer->second));
    }
  }
  if (refresh_from == nodes.size()) {
    return;
  }
  MarkMemoryRefresh(refresh_from);
  PrepareMemoryRefresh(nodes, nodes.size());
  for (const auto &name : changed_values) {
    incr_allocation_bytes_.erase(name);
  }
  for (const auto &name : alias_changed) {
    incr_allocation_bytes_.erase(name);
  }
  for (const auto &[index, current] : references) {
    if (incr_node_references_[index] != current) {
      incr_node_references_[index] = current;
    }
  }
  for (auto &[index, current] : lifetime_references) {
    incr_lifetime_references_[index] = std::move(current);
  }

  for (const auto &[name, last] : updated_last_use) {
    const auto previous = incr_last_use_.find(name);
    if (previous != incr_last_use_.end() && previous->second >= 0) {
      const std::size_t index = static_cast<std::size_t>(previous->second);
      RemoveValueFromList(release_after_[index], name);
      RemoveValueFromList(not_used_after_[index], name);
      RemoveValueFromList(release_after_shape_tagged_[index], name);
    }
    if (last < 0) {
      incr_last_use_.erase(name);
      continue;
    }
    incr_last_use_[name] = last;
    const std::size_t index = static_cast<std::size_t>(last);
    if (incr_graph_inputs_.count(name) != 0 || incr_graph_initializers_.count(name) != 0) {
      not_used_after_[index].push_back(name);
    }
    const auto producer = incr_producer_.find(name);
    if (incr_keep_.count(name) == 0 && producer != incr_producer_.end() && producer->second >= 0 &&
        producer->second <= last) {
      release_after_[index].push_back(name);
      const auto tag = value_tags_.find(name);
      if (tag != value_tags_.end() && tag->second == "shape") {
        release_after_shape_tagged_[index].push_back(name);
      }
    }
  }

  std::unordered_set<std::size_t> reclassified_last_uses;
  for (const auto &name : changed_values) {
    const auto last = incr_last_use_.find(name);
    if (last != incr_last_use_.end() && last->second >= 0 &&
        (incr_graph_inputs_.count(name) != 0 || incr_graph_initializers_.count(name) != 0)) {
      const auto index = static_cast<std::size_t>(last->second);
      reclassified_last_uses.insert(index);
      RemoveValueFromList(release_after_[index], name);
      RemoveValueFromList(release_after_shape_tagged_[index], name);
    }
  }
  for (const auto index : reclassified_last_uses) {
    not_used_after_[index].clear();
    for (const auto &name : incr_lifetime_references_[index]) {
      const auto last = incr_last_use_.find(name);
      if (last != incr_last_use_.end() && last->second == static_cast<int>(index) &&
          (incr_graph_inputs_.count(name) != 0 || incr_graph_initializers_.count(name) != 0)) {
        not_used_after_[index].push_back(name);
      }
    }
  }

  for (std::size_t index = refresh_from; index < nodes.size(); ++index) {
    if (references.count(index) == 0 && changed_last_use_nodes.count(index) == 0 &&
        alias_readers.count(index) == 0 &&
        std::none_of(incr_node_references_[index].begin(), incr_node_references_[index].end(),
                     [&](const auto &name) { return changed_values.count(name) != 0; }) &&
        std::none_of(nodes[index].output().begin(), nodes[index].output().end(),
                     [&](const std::string &name) { return changed_values.count(name) != 0; }))
      continue;
    RefreshNodeReuse(nodes, index, ctx);
    if (memory_profiling_ == MemoryProfiling::kIncremental)
      AppendNodePeakMemory(nodes[index], index, device, materialize);
  }
  if (memory_profiling_ == MemoryProfiling::kIncremental)
    RefreshIncrementalMemory(nodes, ctx, device, materialize);
}

void ComputeContext::RemoveValue(const std::string &name) {
  if (incr_graph_inputs_.count(name) != 0) {
    incr_graph_initializers_.erase(name);
    return;
  }
  value_tags_.erase(name);
  constant_values_.erase(name);
  incr_graph_initializers_.erase(name);
  if (incr_graph_outputs_.count(name) == 0) {
    incr_keep_.erase(name);
  }
  incr_producer_.erase(name);
  incr_alias_parent_.erase(name);
  tag_producer_node_.erase(name);
  incr_byte_size_expr_cache_.erase(name);
  incr_allocation_bytes_.erase(name);
  incr_memory_alive_.erase(name);
  incr_memory_alive_before_refresh_.erase(name);
  MarkMemoryRefresh(0);
}

void ComputeContext::UpdateNodes(const utils::RepeatedProtoField<NodeProto> &nodes,
                                 const std::vector<std::size_t> &old_indices,
                                 const std::vector<std::vector<std::string>> &references,
                                 const std::unordered_set<std::string> &changed_values,
                                 Device device, const NodeMaterializerFn &materialize) {
  const std::size_t old_count = Size();
  if (memory_profiling_ == MemoryProfiling::kExplicit)
    ClearMemoryProfiles();
  EXT_ENFORCE_INVALID(old_indices.size() == nodes.size() && references.size() == nodes.size(),
                      "UpdateNodes: inconsistent node coordinates.");
  EXT_ENFORCE_INVALID(nodes.size() <= static_cast<std::size_t>(std::numeric_limits<int>::max()),
                      "UpdateNodes: too many nodes for incremental indices.");
  std::vector<int> new_indices(old_count, -1);
  for (std::size_t index = 0; index < old_indices.size(); ++index) {
    EXT_ENFORCE_INVALID(old_indices[index] <= old_count, "UpdateNodes: invalid old node index.");
    if (old_indices[index] < old_count) {
      EXT_ENFORCE_INVALID(new_indices[old_indices[index]] == -1,
                          "UpdateNodes: duplicate old node index.");
      new_indices[old_indices[index]] = static_cast<int>(index);
    }
  }
  std::unordered_set<std::string> changed_references;
  for (std::size_t index = 0; index < old_count; ++index) {
    if (new_indices[index] != static_cast<int>(index)) {
      changed_references.insert(incr_lifetime_references_[index].begin(),
                                incr_lifetime_references_[index].end());
      if (new_indices[index] >= 0) {
        for (const std::string &output :
             nodes[static_cast<std::size_t>(new_indices[index])].output()) {
          if (!output.empty()) {
            changed_references.insert(output);
          }
        }
      }
    }
  }
  const auto remap = [&](auto &values) {
    using Values = std::decay_t<decltype(values)>;
    Values updated(nodes.size());
    for (std::size_t index = 0; index < old_indices.size(); ++index) {
      if (old_indices[index] < values.size()) {
        updated[index] = std::move(values[old_indices[index]]);
      }
    }
    values = std::move(updated);
  };
  remap(node_tags_);
  remap(node_tag_custom_override_);
  remap(node_constant_);
  remap(reuse_);
  remap(release_after_);
  remap(not_used_after_);
  remap(release_after_shape_tagged_);
  if (memory_profiling_ == MemoryProfiling::kIncremental) {
    remap(memory_);
    remap(peak_memory_);
  }
  remap(incr_node_references_);
  remap(incr_lifetime_references_);
  const auto remap_producers = [&](auto &producers) {
    for (auto it = producers.begin(); it != producers.end();) {
      if (it->second >= 0) {
        const int updated = new_indices.at(static_cast<std::size_t>(it->second));
        if (updated < 0) {
          it = producers.erase(it);
          continue;
        }
        it->second = updated;
      }
      ++it;
    }
  };
  remap_producers(incr_producer_);
  remap_producers(tag_producer_node_);
  remap_producers(incr_last_use_);
  for (auto &[name, consumers] : tag_consumers_) {
    std::vector<int> updated;
    for (int index : consumers) {
      if (new_indices.at(static_cast<std::size_t>(index)) >= 0) {
        updated.push_back(new_indices[static_cast<std::size_t>(index)]);
      }
    }
    consumers = std::move(updated);
  }
  // Alias edges follow the reordered and replaced view nodes. Only values whose
  // edge changed, and the readers of their views, see different lifetimes.
  const AliasParentMap previous_alias_parent = std::move(incr_alias_parent_);
  incr_alias_parent_.clear();
  for (const NodeProto &node : nodes)
    UpdateAliasParents(node);
  // Only new nodes, nodes with new references and readers of a changed alias
  // group see different extended references; the others keep their cache.
  std::unordered_set<std::string> alias_changed;
  for (const auto &[view, parent] : previous_alias_parent) {
    const auto current = incr_alias_parent_.find(view);
    if (current == incr_alias_parent_.end() || current->second != parent)
      alias_changed.insert(view);
  }
  for (const auto &[view, parent] : incr_alias_parent_)
    if (previous_alias_parent.count(view) == 0)
      alias_changed.insert(view);
  const std::unordered_set<std::string> alias_members = AliasSubtreeMembers(alias_changed);
  std::vector<std::vector<std::string>> lifetime_references(nodes.size());
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    if (old_indices[index] == old_count || incr_node_references_[index] != references[index] ||
        std::any_of(references[index].begin(), references[index].end(),
                    [&](const std::string &name) { return alias_members.count(name) != 0; }))
      lifetime_references[index] = ExtendAliasReferences(references[index], incr_alias_parent_);
    else
      lifetime_references[index] = incr_lifetime_references_[index];
  }
  for (const std::string &view : alias_changed) {
    changed_references.insert(view);
    incr_allocation_bytes_.erase(view);
  }
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    if (old_indices[index] == old_count ||
        incr_lifetime_references_[index] != lifetime_references[index]) {
      changed_references.insert(incr_lifetime_references_[index].begin(),
                                incr_lifetime_references_[index].end());
      changed_references.insert(lifetime_references[index].begin(),
                                lifetime_references[index].end());
    }
    if (old_indices[index] == old_count || incr_node_references_[index] != references[index]) {
      for (const auto &name : incr_node_references_[index]) {
        auto &consumers = tag_consumers_[name];
        consumers.erase(std::remove(consumers.begin(), consumers.end(), static_cast<int>(index)),
                        consumers.end());
      }
      for (const auto &input : nodes[index].input()) {
        if (!input.empty()) {
          tag_consumers_[input.value()].push_back(static_cast<int>(index));
        }
      }
    }
    if (old_indices[index] == old_count ||
        std::any_of(nodes[index].output().begin(), nodes[index].output().end(),
                    [&](const auto &name) { return changed_values.count(name) != 0; })) {
      node_tags_[index].clear();
      node_tag_custom_override_[index] = 0;
    }
    for (const std::string &output : nodes[index].output()) {
      if (!output.empty()) {
        incr_producer_[output] = static_cast<int>(index);
        tag_producer_node_[output] = static_cast<int>(index);
        if (old_indices[index] == old_count || changed_values.count(output) != 0) {
          changed_references.insert(output);
        }
      }
    }
    incr_node_references_[index] = references[index];
    incr_lifetime_references_[index] = std::move(lifetime_references[index]);
  }
  for (const auto &name : changed_values) {
    constant_values_.erase(name);
    incr_byte_size_expr_cache_.erase(name);
    incr_allocation_bytes_.erase(name);
  }
  for (const auto &name : changed_references) {
    incr_last_use_.erase(name);
  }
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    for (const std::string &output : nodes[index].output()) {
      if (!output.empty() && changed_references.count(output) != 0) {
        incr_last_use_.emplace(output, static_cast<int>(index));
      }
    }
    for (const auto &name : incr_lifetime_references_[index]) {
      if (changed_references.count(name) != 0) {
        incr_last_use_[name] = static_cast<int>(index);
      }
    }
  }
  for (const auto &name : changed_values) {
    // Retained names keep their existing tags, including inferred input tags.
    if (incr_producer_.count(name) == 0 && incr_graph_inputs_.count(name) == 0 &&
        incr_graph_initializers_.count(name) == 0 && incr_last_use_.count(name) == 0) {
      value_tags_.erase(name);
    }
  }
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    const auto &lifetime = incr_lifetime_references_[index];
    if (old_indices[index] != old_count &&
        std::none_of(lifetime.begin(), lifetime.end(),
                     [&](const auto &name) { return changed_references.count(name) != 0; }) &&
        std::none_of(
            nodes[index].output().begin(), nodes[index].output().end(),
            [&](const std::string &name) { return changed_references.count(name) != 0; })) {
      continue;
    }
    release_after_[index].clear();
    not_used_after_[index].clear();
    release_after_shape_tagged_[index].clear();
    std::vector<std::string> release_candidates = lifetime;
    for (const std::string &output : nodes[index].output()) {
      if (!output.empty()) {
        release_candidates.push_back(output);
      }
    }
    for (const auto &name : release_candidates) {
      const auto last = incr_last_use_.find(name);
      if (last == incr_last_use_.end() || last->second != static_cast<int>(index)) {
        continue;
      }
      if (incr_graph_inputs_.count(name) != 0 || incr_graph_initializers_.count(name) != 0) {
        not_used_after_[index].push_back(name);
      }
      const auto producer = incr_producer_.find(name);
      if (incr_keep_.count(name) == 0 && producer != incr_producer_.end() &&
          producer->second >= 0 && producer->second <= last->second) {
        release_after_[index].push_back(name);
        const auto tag = value_tags_.find(name);
        if (tag != value_tags_.end() && tag->second == "shape") {
          release_after_shape_tagged_[index].push_back(name);
        }
      }
    }
  }
  shapes_.ReindexSubgraphContexts(new_indices);
  for (std::size_t index = 0; index < nodes.size(); ++index) {
    const auto &lifetime = incr_lifetime_references_[index];
    if (old_indices[index] != index ||
        std::any_of(lifetime.begin(), lifetime.end(),
                    [&](const auto &name) { return changed_references.count(name) != 0; }) ||
        std::any_of(nodes[index].output().begin(), nodes[index].output().end(),
                    [&](const std::string &name) { return changed_references.count(name) != 0; })) {
      RefreshNodeReuse(nodes, index, shapes_);
      if (memory_profiling_ == MemoryProfiling::kIncremental)
        AppendNodePeakMemory(nodes[index], index, device, materialize);
      MarkMemoryRefresh(index);
    }
  }
}

void ComputeContext::MarkMemoryRefresh(std::size_t node_index) {
  if (memory_profiling_ == MemoryProfiling::kExplicit) {
    ClearMemoryProfiles();
    return;
  }
  if (node_index < incr_memory_refresh_from_) {
    incr_memory_refresh_from_ = node_index;
    incr_memory_refresh_prepared_ = false;
  }
}

void ComputeContext::PrepareMemoryRefresh(const utils::RepeatedProtoField<NodeProto> &nodes,
                                          std::size_t end_exclusive) {
  if (incr_memory_refresh_from_ == static_cast<std::size_t>(-1) || incr_memory_refresh_prepared_) {
    return;
  }
  incr_memory_alive_before_refresh_ = incr_memory_alive_;
  if (incr_memory_refresh_from_ == 0) {
    incr_memory_alive_before_refresh_.clear();
    incr_memory_refresh_prepared_ = true;
    return;
  }
  for (std::size_t position = end_exclusive; position-- > incr_memory_refresh_from_;) {
    const NodeProto &node = nodes[position];
    if (position < release_after_.size()) {
      for (const std::string &name : release_after_[position]) {
        if (incr_allocation_bytes_.count(name) != 0) {
          incr_memory_alive_before_refresh_.insert(name);
        }
      }
    }
    for (const std::string &output : node.output()) {
      if (!output.empty()) {
        incr_memory_alive_before_refresh_.erase(output);
      }
    }
  }
  incr_memory_refresh_prepared_ = true;
}

void ComputeContext::RefreshIncrementalMemory(const utils::RepeatedProtoField<NodeProto> &nodes,
                                              const ShapesContext &ctx, Device device,
                                              const NodeMaterializerFn &materialize) {
  if (memory_profiling_ == MemoryProfiling::kExplicit) {
    incr_memory_refresh_from_ = 0;
    incr_memory_refresh_prepared_ = false;
  }
  if (incr_memory_refresh_from_ == static_cast<std::size_t>(-1)) {
    return;
  }
  PrepareMemoryRefresh(nodes, nodes.size());
  const std::size_t start = std::min(incr_memory_refresh_from_, nodes.size());
  std::unordered_set<std::string> alive = incr_memory_alive_before_refresh_;
  auto &expression_cache = ctx.ExpressionCache();
  static const std::optional<expressions::DimType> missing_allocation;
  const auto allocation_bytes =
      [&](const std::string &name) -> const std::optional<expressions::DimType> & {
    if (!ctx.Has(name)) {
      return missing_allocation;
    }
    return GetCachedByteSizeExpr(ctx, name, incr_byte_size_expr_cache_, &expression_cache);
  };
  if (start == 0) {
    alive.clear();
    for (const std::string &name : incr_graph_initializers_) {
      const auto &bytes = allocation_bytes(name);
      if (bytes.has_value()) {
        incr_allocation_bytes_[name] = expressions::simplify_dim_type(*bytes, &expression_cache);
        alive.insert(name);
      }
    }
    for (const std::string &name : incr_graph_inputs_) {
      if (alive.count(name) != 0) {
        continue;
      }
      const auto &bytes = allocation_bytes(name);
      if (bytes.has_value()) {
        incr_allocation_bytes_[name] = expressions::simplify_dim_type(*bytes, &expression_cache);
        alive.insert(name);
      }
    }
  }

  if (memory_.size() < nodes.size()) {
    memory_.resize(nodes.size(), MakeEmptyNodeMemoryProfile());
  }
  // Replay allocation events, not the complete live set at every node. In
  // particular, hoisted weight transforms can remain alive for hundreds of nodes.
  LiveMemorySum already_sum;
  LiveTaggedMemory inputs_bucket;
  LiveTaggedMemory initializers_bucket;
  LiveTaggedMemory intermediates_bucket;
  const auto update_sum = [&](const std::string &name, bool add) {
    const auto allocation = incr_allocation_bytes_.find(name);
    if (allocation == incr_allocation_bytes_.end())
      return;
    const auto &bytes = allocation->second;
    if (expressions::is_zero_dim(bytes))
      return;
    auto &bucket = incr_graph_initializers_.count(name) != 0 ? initializers_bucket
                   : incr_graph_inputs_.count(name) != 0     ? inputs_bucket
                                                             : intermediates_bucket;
    const auto tag = ValueTag(value_tags_, name);
    if (add) {
      already_sum.Add(bytes);
      bucket[tag].Add(bytes);
    } else {
      already_sum.Remove(bytes);
      const auto found = bucket.find(tag);
      EXT_ENFORCE_INVALID(found != bucket.end(), "Missing live allocation tag bucket.");
      found->second.Remove(bytes);
      if (found->second.count == 0)
        bucket.erase(found);
    }
  };
  for (const auto &name : alive)
    update_sum(name, true);
  const auto release = [&](const std::string &name) {
    if (alive.erase(name) != 0)
      update_sum(name, false);
  };
  FunctionBodyMemoryCache function_memory;
  for (std::size_t index = start; index < nodes.size(); ++index) {
    NodeMemoryProfile &profile = memory_[index];
    const NodeProto &node = nodes[index];
    std::unordered_map<int, int> reuse_by_output;
    if (index < reuse_.size()) {
      for (const InPlaceReuse &reuse : reuse_[index]) {
        reuse_by_output[static_cast<int>(reuse.output_index)] = static_cast<int>(reuse.input_index);
      }
    }
    expressions::DimSum output_sum;
    std::map<ShapeTag, expressions::DimSum> outputs_bucket;
    std::unordered_set<std::string> outputs_to_add;
    for (int output_index = 0; output_index < node.output_size(); ++output_index) {
      const std::string output = node.output(output_index);
      if (output.empty()) {
        continue;
      }
      auto reused = reuse_by_output.find(output_index);
      if (incr_alias_parent_.count(output) != 0) {
        // A view shares the buffer its aliased root keeps counting until the group ends.
        incr_allocation_bytes_[output] = expressions::DimType{int64_t{0}};
      } else if (reused != reuse_by_output.end()) {
        const std::string input = node.input(reused->second);
        auto allocation = incr_allocation_bytes_.find(input);
        if (allocation != incr_allocation_bytes_.end()) {
          incr_allocation_bytes_[output] = allocation->second;
        }
      } else {
        const auto &bytes = allocation_bytes(output);
        if (bytes.has_value()) {
          const expressions::DimType simplified =
              expressions::simplify_dim_type(*bytes, &expression_cache);
          incr_allocation_bytes_[output] = simplified;
          output_sum.Add(simplified);
          if (!expressions::is_zero_dim(simplified)) {
            outputs_bucket[ValueTag(value_tags_, output)].Add(simplified);
          }
        }
      }
      const auto last_use = incr_last_use_.find(output);
      if (incr_graph_outputs_.count(output) != 0 ||
          (last_use != incr_last_use_.end() && last_use->second > static_cast<int>(index))) {
        outputs_to_add.insert(output);
      }
    }

    const expressions::DimType already_allocated = already_sum.Build(&expression_cache);
    const expressions::DimType output_allocation = output_sum.Build(&expression_cache);
    NodeMemoryProfileScalar(profile, kNodeMemoryAlreadyAllocatedBytesKey) = already_allocated;
    NodeMemoryProfileScalar(profile, kNodeMemoryBeforeBytesKey) = already_allocated;
    NodeMemoryProfileScalar(profile, kNodeMemoryOutputAllocationBytesKey) = output_allocation;
    NodeMemoryProfileScalar(profile, kNodeMemoryTotalBytesKey) =
        expressions::dim_add(already_allocated, output_allocation, &expression_cache);
    FillTaggedMemory(NodeMemoryProfileBucket(profile, kNodeMemoryInputsKey), inputs_bucket,
                     &expression_cache);
    FillTaggedMemory(NodeMemoryProfileBucket(profile, kNodeMemoryInitializersKey),
                     initializers_bucket, &expression_cache);
    FillTaggedMemory(NodeMemoryProfileBucket(profile, kNodeMemoryIntermediatesKey),
                     intermediates_bucket, &expression_cache);
    FillTaggedMemory(NodeMemoryProfileBucket(profile, kNodeMemoryOutputsKey), outputs_bucket,
                     &expression_cache);
    AddFunctionBodyMemory(
        profile,
        EstimateFunctionBodyMemory(node, ctx, device, materialize, false, &function_memory),
        &expression_cache);
    if (index < peak_memory_.size())
      ValidateScratchTotal(profile, peak_memory_[index]);
    if (index < release_after_.size()) {
      for (const std::string &name : release_after_[index]) {
        release(name);
      }
    }
    for (const std::string &output : node.output()) {
      release(output);
    }
    for (const auto &name : outputs_to_add)
      if (alive.insert(name).second)
        update_sum(name, true);
    NodeMemoryProfileScalar(profile, kNodeMemoryAfterBytesKey) =
        already_sum.Build(&expression_cache);
    UpdateNodeMemoryBoundaries(
        profile, index < peak_memory_.size() ? &peak_memory_[index] : nullptr, &expression_cache);
  }
  incr_memory_alive_ = std::move(alive);
  memory_matches_shapes_ = true;
  incr_memory_alive_before_refresh_.clear();
  incr_memory_refresh_from_ = static_cast<std::size_t>(-1);
  incr_memory_refresh_prepared_ = false;
}

void ComputeContext::AppendNodePeakMemory(const NodeProto &node, std::size_t node_index,
                                          Device device, const NodeMaterializerFn &materialize) {
  if (peak_memory_.size() <= node_index) {
    peak_memory_.resize(node_index + 1, PeakMemoryEstimate::Exact(SymDim(int64_t{0})));
  }
  peak_memory_[node_index] = NodeWorkspace(
      node, shapes_, device, EstimateFunctionBodyMemory(node, shapes_, device, materialize));
  if (memory_matches_shapes_ && node_index < memory_.size()) {
    UpdateNodeMemoryBoundaries(memory_[node_index], &peak_memory_[node_index],
                               &shapes_.ExpressionCache());
  }
}

void ComputeContext::ComputeInPlaceReuseGraph(
    const GraphProto &graph, const ShapesContext &ctx, bool allow_input_overwrite,
    const std::unordered_map<std::string, std::string> &value_tags) {
  ComputeInPlaceReuseGraphImpl(graph, ctx, allow_input_overwrite, value_tags);
}

void ComputeContext::ComputeInPlaceReuseGraph(
    const FunctionProto &function, const ShapesContext &ctx, bool allow_input_overwrite,
    const std::unordered_map<std::string, std::string> &value_tags) {
  ComputeInPlaceReuseGraphImpl(function, ctx, allow_input_overwrite, value_tags);
}

template <typename GraphOrFunction>
void ComputeContext::ComputeInPlaceReuseGraphImpl(
    const GraphOrFunction &graph, const ShapesContext &ctx, bool allow_input_overwrite,
    const std::unordered_map<std::string, std::string> &value_tags, bool validate_allocations) {
  const int num_nodes = graph.node().size();
  std::vector<NodeMemoryProfile> memory(static_cast<std::size_t>(num_nodes),
                                        MakeEmptyNodeMemoryProfile());
  auto &expression_cache = ctx.ExpressionCache();
  std::unordered_map<std::string, std::optional<expressions::DimType>> byte_size_expr_cache;
  FunctionBodyMemoryCache function_memory;
  incr_allocation_bytes_.clear();

  ResultLifetimeInfo lifetime = ComputeResultLifetimeInfo(graph, allow_input_overwrite);
  const std::unordered_set<std::string> &graph_inputs = lifetime.graph_inputs;
  const std::unordered_set<std::string> &graph_outputs = lifetime.graph_outputs;
  const std::unordered_map<std::string, int> &last_use = lifetime.last_use;
  incr_node_references_.clear();
  incr_node_references_.reserve(graph.node().size());
  for (const NodeProto &node : graph.node()) {
    incr_node_references_.push_back(core::graph::CollectNodeInputs(node));
  }
  incr_lifetime_references_ = lifetime.references;
  incr_alias_parent_ = lifetime.alias_parent;
  const AliasParentMap &alias_parent = lifetime.alias_parent;
  if (events_enabled_) {
    for (std::size_t i = 0; i < lifetime.size(); ++i) {
      for (const std::string &name : lifetime[i].release_after) {
        ComputeEvent ev;
        ev.action = ComputeEventAction::kRelease;
        ev.node_index = static_cast<int>(i);
        ev.name = name;
        events_.push_back(std::move(ev));
      }
    }
  }

  std::vector<std::vector<InPlaceReuse>> result = ComputeInPlaceReuseMatches(graph, ctx, lifetime);
  if (events_enabled_) {
    for (std::size_t i = 0; i < result.size(); ++i) {
      for (const InPlaceReuse &reuse : result[i]) {
        ComputeEvent ev;
        ev.action = ComputeEventAction::kInPlace;
        ev.node_index = static_cast<int>(i);
        ev.output_index = static_cast<int>(reuse.output_index);
        ev.input_index = static_cast<int>(reuse.input_index);
        ev.kind = reuse.kind;
        events_.push_back(std::move(ev));
      }
    }
  }

  std::unordered_map<std::string, LiveAllocation> alive;
  for (const std::string &name : lifetime.graph_initializers) {
    if (name.empty() || !ctx.Has(name)) {
      continue;
    }
    const std::optional<expressions::DimType> &bytes =
        GetCachedByteSizeExpr(ctx, name, byte_size_expr_cache, &expression_cache);
    if (!bytes.has_value()) {
      continue;
    }
    alive[name] = LiveAllocation{expressions::simplify_dim_type(*bytes, &expression_cache),
                                 MemoryValueSource::kInitializer, ValueTag(value_tags, name)};
  }
  for (const std::string &name : graph_inputs) {
    if (name.empty() || alive.find(name) != alive.end() || !ctx.Has(name)) {
      continue;
    }
    const std::optional<expressions::DimType> &bytes =
        GetCachedByteSizeExpr(ctx, name, byte_size_expr_cache, &expression_cache);
    if (!bytes.has_value()) {
      continue;
    }
    alive[name] = LiveAllocation{expressions::simplify_dim_type(*bytes, &expression_cache),
                                 MemoryValueSource::kInput, ValueTag(value_tags, name)};
  }

  for (int i = 0; i < num_nodes; ++i) {
    NodeMemoryProfile &profile = memory[static_cast<std::size_t>(i)];

    // Aggregate the byte sizes of every live allocation, grouping identical
    // expressions via DimSum so the symbolic simplifier only sees the distinct
    // terms. This is byte-identical to summing and simplifying each allocation
    // individually but avoids re-simplifying an ever-growing sum for every node.
    expressions::DimSum already_sum;
    std::map<ShapeTag, expressions::DimSum> inputs_bucket;
    std::map<ShapeTag, expressions::DimSum> initializers_bucket;
    std::map<ShapeTag, expressions::DimSum> intermediates_bucket;
    for (const auto &kv : alive) {
      const LiveAllocation &alloc = kv.second;
      already_sum.Add(alloc.bytes);
      if (expressions::is_zero_dim(alloc.bytes)) {
        continue;
      }
      switch (alloc.source) {
      case MemoryValueSource::kInput:
        inputs_bucket[alloc.tag].Add(alloc.bytes);
        break;
      case MemoryValueSource::kInitializer:
        initializers_bucket[alloc.tag].Add(alloc.bytes);
        break;
      case MemoryValueSource::kIntermediate:
        intermediates_bucket[alloc.tag].Add(alloc.bytes);
        break;
      }
    }

    const NodeProto &node = graph.node()[i];
    std::unordered_map<int, int> reuse_by_output;
    for (const InPlaceReuse &reuse : result[static_cast<std::size_t>(i)]) {
      reuse_by_output[static_cast<int>(reuse.output_index)] = static_cast<int>(reuse.input_index);
    }

    expressions::DimSum output_sum;
    std::map<ShapeTag, expressions::DimSum> outputs_bucket;
    for (int o = 0; o < node.output_size(); ++o) {
      if (reuse_by_output.find(o) != reuse_by_output.end()) {
        continue;
      }
      const std::string out_name = node.output(o);
      // A view shares the buffer of the value it aliases: nothing is allocated.
      if (out_name.empty() || !ctx.Has(out_name) || alias_parent.count(out_name) != 0) {
        continue;
      }
      const std::optional<expressions::DimType> &out_bytes =
          GetCachedByteSizeExpr(ctx, out_name, byte_size_expr_cache, &expression_cache);
      if (!out_bytes.has_value()) {
        continue;
      }
      const expressions::DimType out_simplified =
          expressions::simplify_dim_type(*out_bytes, &expression_cache);
      output_sum.Add(out_simplified);
      if (!expressions::is_zero_dim(out_simplified)) {
        outputs_bucket[ValueTag(value_tags, out_name)].Add(out_simplified);
      }
    }

    const expressions::DimType already_allocated = already_sum.Build(&expression_cache);
    const expressions::DimType output_allocation = output_sum.Build(&expression_cache);
    NodeMemoryProfileScalar(profile, kNodeMemoryAlreadyAllocatedBytesKey) = already_allocated;
    NodeMemoryProfileScalar(profile, kNodeMemoryBeforeBytesKey) = already_allocated;
    NodeMemoryProfileScalar(profile, kNodeMemoryOutputAllocationBytesKey) = output_allocation;
    NodeMemoryProfileScalar(profile, kNodeMemoryTotalBytesKey) =
        expressions::dim_add(already_allocated, output_allocation, &expression_cache);
    FillTaggedMemory(NodeMemoryProfileBucket(profile, kNodeMemoryInputsKey), inputs_bucket,
                     &expression_cache);
    FillTaggedMemory(NodeMemoryProfileBucket(profile, kNodeMemoryInitializersKey),
                     initializers_bucket, &expression_cache);
    FillTaggedMemory(NodeMemoryProfileBucket(profile, kNodeMemoryIntermediatesKey),
                     intermediates_bucket, &expression_cache);
    FillTaggedMemory(NodeMemoryProfileBucket(profile, kNodeMemoryOutputsKey), outputs_bucket,
                     &expression_cache);
    AddFunctionBodyMemory(profile,
                          EstimateFunctionBodyMemory(node, ctx, Device::kUndefined, {},
                                                     validate_allocations, &function_memory),
                          &expression_cache);
    std::unordered_map<std::string, LiveAllocation> outputs_to_add;
    std::unordered_set<std::string> inputs_reused_from_graph_input;
    for (int o = 0; o < node.output_size(); ++o) {
      const std::string out_name = node.output(o);
      if (out_name.empty() || !ctx.Has(out_name)) {
        continue;
      }
      expressions::DimType alloc_bytes = int64_t{0};
      auto reuse_it = reuse_by_output.find(o);
      if (alias_parent.count(out_name) != 0) {
        // The aliased root keeps counting the shared buffer until the group ends.
      } else if (reuse_it != reuse_by_output.end()) {
        const std::string in_name = node.input(reuse_it->second);
        auto alive_it = alive.find(in_name);
        if (alive_it == alive.end()) {
          continue;
        }
        alloc_bytes = alive_it->second.bytes;
        if (graph_inputs.find(in_name) != graph_inputs.end()) {
          inputs_reused_from_graph_input.insert(in_name);
        }
      } else {
        const std::optional<expressions::DimType> &out_bytes =
            GetCachedByteSizeExpr(ctx, out_name, byte_size_expr_cache, &expression_cache);
        if (!out_bytes.has_value()) {
          continue;
        }
        alloc_bytes = expressions::simplify_dim_type(*out_bytes, &expression_cache);
      }
      incr_allocation_bytes_[out_name] = alloc_bytes;
      const auto use_it = last_use.find(out_name);
      const bool survives_after_node = graph_outputs.find(out_name) != graph_outputs.end() ||
                                       (use_it != last_use.end() && use_it->second > i);
      if (!survives_after_node) {
        continue;
      }
      outputs_to_add.emplace(
          out_name,
          LiveAllocation{expressions::simplify_dim_type(alloc_bytes, &expression_cache),
                         MemoryValueSource::kIntermediate, ValueTag(value_tags, out_name)});
    }

    for (const std::string &name : lifetime[static_cast<std::size_t>(i)].release_after) {
      alive.erase(name);
    }
    for (const std::string &name : inputs_reused_from_graph_input) {
      alive.erase(name);
    }
    for (auto &entry : outputs_to_add) {
      alive[entry.first] = std::move(entry.second);
    }
    expressions::DimSum after_sum;
    for (const auto &entry : alive) {
      after_sum.Add(entry.second.bytes);
    }
    NodeMemoryProfileScalar(profile, kNodeMemoryAfterBytesKey) = after_sum.Build(&expression_cache);
    UpdateNodeMemoryBoundaries(profile, nullptr, &expression_cache);
  }

  reuse_ = std::move(result);
  release_after_ = lifetime.MoveReleaseAfter();
  not_used_after_ = lifetime.MoveNotUsedAfter();
  memory_ = std::move(memory);
  memory_matches_shapes_ = true;
  incr_memory_alive_.clear();
  for (const auto &entry : alive) {
    incr_memory_alive_.insert(entry.first);
    incr_allocation_bytes_[entry.first] = entry.second.bytes;
  }
  incr_memory_alive_before_refresh_.clear();
  incr_memory_refresh_from_ = static_cast<std::size_t>(-1);
  incr_memory_refresh_prepared_ = false;

  // Populate the shape-tagged subset from value_tags (when provided).
  // Only allocate the per-node sub-vectors when value_tags is actually non-empty
  // so that WriteToMetadata can use release_after_shape_tagged_.size() ==
  // reuse_.size() to detect whether shape-tag info was supplied.
  const auto &effective_value_tags = value_tags.empty() ? value_tags_ : value_tags;
  release_after_shape_tagged_.clear();
  if (!effective_value_tags.empty()) {
    const std::size_t n = release_after_.size();
    release_after_shape_tagged_.assign(n, {});
    for (std::size_t i = 0; i < n; ++i) {
      for (const std::string &name : release_after_[i]) {
        auto it = effective_value_tags.find(name);
        if (it != effective_value_tags.end() && it->second == "shape") {
          release_after_shape_tagged_[i].push_back(name);
          if (events_enabled_) {
            ComputeEvent ev;
            ev.action = ComputeEventAction::kReleaseShapeTag;
            ev.node_index = i;
            ev.name = name;
            events_.push_back(std::move(ev));
          }
        }
      }
    }
  }
}

void ComputeContext::WriteToMetadata(GraphProto &graph) const { WriteToMetadataImpl(graph); }

template <typename GraphOrFunction>
void ComputeContext::WriteToMetadataImpl(GraphOrFunction &graph) const {
  EXT_ENFORCE_INVALID(static_cast<std::size_t>(graph.node().size()) == reuse_.size(),
                      "ComputeContext::WriteToMetadata: graph has ", graph.node().size(),
                      " node(s) but the computed reuse result has ", reuse_.size(),
                      " entry(ies); call WriteToMetadata on the same graph passed to ",
                      "ComputeInPlaceReuseGraph.");
  const bool has_shape_tag_info = release_after_shape_tagged_.size() == reuse_.size();
  for (std::size_t i = 0; i < reuse_.size(); ++i) {
    const bool has_shape_tagged = has_shape_tag_info && !release_after_shape_tagged_[i].empty();
    if (reuse_[i].empty() && release_after_[i].empty() && not_used_after_[i].empty() &&
        !has_shape_tagged) {
      continue;
    }
    NodeProto &node = (*graph.mutable_node())[i];
    const auto needs_encoding = [](const std::vector<std::string> &names) {
      return std::any_of(names.begin(), names.end(), [](const std::string &name) {
        return name.find_first_of("%;") != std::string::npos;
      });
    };
    bool encode_names = needs_encoding(release_after_[i]) || needs_encoding(not_used_after_[i]) ||
                        (has_shape_tagged && needs_encoding(release_after_shape_tagged_[i]));
    bool has_lifetime_encoding = false;
    for (const auto &entry : node.metadata_props()) {
      if (entry.key() == kLifetimeNamesEncodingMetadataKey) {
        encode_names = true;
        has_lifetime_encoding = true;
      }
    }
    if (encode_names) {
      if (!has_lifetime_encoding) {
        if (release_after_[i].empty()) {
          EncodeLifetimeNamesMetadata(node, kReleaseAfterMetadataKey);
        }
        if (not_used_after_[i].empty()) {
          EncodeLifetimeNamesMetadata(node, kNotUsedAfterMetadataKey);
        }
        if (!has_shape_tagged) {
          EncodeLifetimeNamesMetadata(node, kReleaseAfterShapeTagMetadataKey);
        }
      }
      node.add_metadata(kLifetimeNamesEncodingMetadataKey, "percent");
    }
    if (!reuse_[i].empty()) {
      std::ostringstream value;
      for (std::size_t j = 0; j < reuse_[i].size(); ++j) {
        const InPlaceReuse &r = reuse_[i][j];
        if (j != 0) {
          value << ";";
        }
        value << r.output_index << ":" << r.input_index << ":"
              << (r.kind == InPlaceReuseKind::kEqual ? "equal" : "greater");
      }
      node.add_metadata(kInPlaceReuseMetadataKey, value.str());
    }
    if (!release_after_[i].empty()) {
      std::ostringstream value;
      for (std::size_t j = 0; j < release_after_[i].size(); ++j) {
        if (j != 0) {
          value << ";";
        }
        value << EncodeLifetimeName(release_after_[i][j], encode_names);
      }
      node.add_metadata(kReleaseAfterMetadataKey, value.str());
    }
    if (!not_used_after_[i].empty()) {
      std::ostringstream value;
      for (std::size_t j = 0; j < not_used_after_[i].size(); ++j) {
        if (j != 0) {
          value << ";";
        }
        value << EncodeLifetimeName(not_used_after_[i][j], encode_names);
      }
      node.add_metadata(kNotUsedAfterMetadataKey, value.str());
    }
    if (has_shape_tagged) {
      std::ostringstream value;
      for (std::size_t j = 0; j < release_after_shape_tagged_[i].size(); ++j) {
        if (j != 0) {
          value << ";";
        }
        value << EncodeLifetimeName(release_after_shape_tagged_[i][j], encode_names);
      }
      node.add_metadata(kReleaseAfterShapeTagMetadataKey, value.str());
    }
  }
}

const ShapesContext &ComputeContext::ComputeShapes(const GraphProto &graph) {
  memory_matches_shapes_ = false;
  shapes_.Clear();
  shapes_.ComputeShapeGraph(graph);
  return shapes_;
}

const ShapesContext &ComputeContext::ComputeShapes(const ModelProto &model,
                                                   bool prefill_with_value_info_output) {
  memory_matches_shapes_ = false;
  shapes_.Clear();
  shapes_.ComputeShapeModel(model, prefill_with_value_info_output);
  return shapes_;
}

const ShapesContext &ComputeContext::ComputeShapes(const FunctionProto &function,
                                                   const InputShapes &input_shapes) {
  memory_matches_shapes_ = false;
  shapes_.Clear();
  for (std::size_t i = 0; i < function.opset_import().size(); ++i) {
    const OperatorSetIdProto &osi = function.opset_import()[i];
    shapes_.SetOpsetVersion(osi.domain(), static_cast<int>(osi.version()));
  }
  for (const auto &entry : input_shapes) {
    shapes_.Set(entry.first, SymTensor(entry.second));
  }
  shapes_.ComputeShapes(function.node());
  return shapes_;
}

const ShapesContext &
ComputeContext::ComputeShapes(const utils::RepeatedProtoField<NodeProto> &nodes,
                              const InputShapes &input_shapes) {
  memory_matches_shapes_ = false;
  shapes_.Clear();
  for (const auto &entry : input_shapes) {
    shapes_.Set(entry.first, SymTensor(entry.second));
  }
  shapes_.ComputeShapes(nodes);
  return shapes_;
}

const std::vector<PeakMemoryEstimate> &ComputeContext::ComputePeakMemory(const GraphProto &graph,
                                                                         Device device) {
  return ComputePeakMemoryNodes(graph.node(), device);
}

const std::vector<PeakMemoryEstimate> &
ComputeContext::ComputePeakMemory(const FunctionProto &function, Device device) {
  return ComputePeakMemoryNodes(function.node(), device);
}

const std::vector<PeakMemoryEstimate> &
ComputeContext::ComputePeakMemoryNodes(const utils::RepeatedProtoField<NodeProto> &nodes,
                                       Device device) {
  peak_memory_.assign(static_cast<std::size_t>(nodes.size()), {});
  FunctionBodyMemoryCache function_memory;
  for (std::size_t i = 0; i < nodes.size(); ++i) {
    const NodeProto &node = nodes[i];
    peak_memory_[i] = NodeWorkspace(
        node, shapes_, device,
        EstimateFunctionBodyMemory(node, shapes_, device, {}, false, &function_memory));
    if (memory_matches_shapes_ && i < memory_.size()) {
      UpdateNodeMemoryBoundaries(memory_[i], &peak_memory_[i], &shapes_.ExpressionCache());
    }
  }
  return peak_memory_;
}

void ComputeContext::Compute(const GraphProto &graph, Device device, bool allow_input_overwrite) {
  ValidateInitializerAllocations(graph);
  ComputeShapes(graph);
  ValidateScopeAllocations(graph, graph.node(), shapes_);
  const auto tags = ComputeValueAndNodeTags(graph);
  ComputeConstants(graph);
  ComputeInPlaceReuseGraphImpl(graph, shapes_, allow_input_overwrite, tags.first, true);
  ComputePeakMemory(graph, device);
  for (std::size_t i = 0; i < memory_.size(); ++i)
    ValidateScratchTotal(memory_[i], peak_memory_[i]);
}

void ComputeContext::Compute(const ModelProto &model, Device device, bool allow_input_overwrite,
                             bool prefill_with_value_info_output) {
  ValidateInitializerAllocations(model.graph());
  ComputeShapes(model, prefill_with_value_info_output);
  const GraphProto &graph = model.graph();
  ValidateScopeAllocations(graph, graph.node(), shapes_);
  const auto tags = ComputeValueAndNodeTags(graph);
  ComputeConstants(graph);
  ComputeInPlaceReuseGraphImpl(graph, shapes_, allow_input_overwrite, tags.first, true);
  ComputePeakMemory(graph, device);
  for (std::size_t i = 0; i < memory_.size(); ++i)
    ValidateScratchTotal(memory_[i], peak_memory_[i]);
}

void ComputeContext::WriteToGraph(GraphProto &graph) const {
  shapes_.ApplyInferredShapesToGraph(graph);
  WriteToMetadata(graph);
  WritePeakMemoryToNodes(*graph.mutable_node());
}

void ComputeContext::WriteToFunction(FunctionProto &function) const {
  shapes_.ApplyInferredShapesToFunction(function);
  WriteToMetadataImpl(function);
  WritePeakMemoryToNodes(*function.mutable_node());
}

void ComputeContext::WritePeakMemoryToNodes(utils::RepeatedProtoField<NodeProto> &nodes) const {
  if (peak_memory_.size() == static_cast<std::size_t>(nodes.size())) {
    for (std::size_t i = 0; i < nodes.size(); ++i) {
      WritePeakMemoryEstimate(nodes[i], peak_memory_[i]);
    }
  }
}

void ComputeContext::WriteToModel(ModelProto &model) const { WriteToGraph(*model.mutable_graph()); }

runtime::ExecutionPlan ComputeContext::BuildExecutionPlan(GraphProto &graph) const {
  WriteToGraph(graph);
  return runtime::ExecutionPlan(graph);
}

runtime::ExecutionPlan ComputeContext::BuildExecutionPlan(ModelProto &model) const {
  return BuildExecutionPlan(*model.mutable_graph());
}

} // namespace ONNX_LIGHT_NAMESPACE::core::compute
