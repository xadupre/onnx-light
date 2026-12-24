// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/builder/model_diagnostic.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <tuple>
#include <unordered_map>
#include <unordered_set>

#include "onnx_core/builder/graph_graph.h"
#include "onnx_core/builder/pattern_registry.h"
#include "onnx_core/compute/constant_info.h"
#include "onnx_core/compute/inplace_reuse.h"
#include "onnx_core/compute/inplace_reuse_types.h"
#include "onnx_core/compute/result_lifetime.h"
#include "onnx_core/graph/graph_manipulations.h"
#include "onnx_core/runtime/memory/simple_tensor.h"
#include "onnx_proto/onnx_helper.h"

namespace ONNX_LIGHT_NAMESPACE::core::builder {

using Severity = ModelDiagnostic::Severity;

const char *SeverityName(Severity severity) {
  switch (severity) {
  case Severity::kInfo:
    return "info";
  case Severity::kWarning:
    return "warning";
  case Severity::kError:
    return "error";
  }
  return "info";
}

namespace {

// Lifetime extension below this number of nodes is not worth reporting.
constexpr std::size_t kLifetimeExtensionThreshold = 8;

template <typename T> std::string Text(const T &value) { return std::string(value.sv()); }

bool IsDefaultDomain(const std::string &domain) { return domain.empty() || domain == "ai.onnx"; }

std::string NodeLabel(const NodeProto &node, std::size_t index) {
  if (!node.name().empty())
    return Text(node.name());
  return Text(node.op_type()) + "#" + std::to_string(index);
}

void AppendKey(std::string &key, std::string_view field) {
  key += std::to_string(field.size());
  key += ':';
  key += field;
}

std::string NodeIdentity(const NodeProto &node) {
  for (const auto &output : node.output())
    if (!output.empty())
      return "output:" + Text(output);
  if (!node.name().empty())
    return "node:" + Text(node.name());
  std::string key = "operation:";
  AppendKey(key, node.domain().sv());
  AppendKey(key, node.op_type().sv());
  AppendKey(key, node.overload().sv());
  for (const auto &input : node.input())
    AppendKey(key, input.sv());
  return key;
}

// One graph, function or nested subgraph with the facts the checks share.
struct Scope {
  std::vector<std::string> path;
  std::string identity;
  const utils::RepeatedProtoField<NodeProto> *nodes = nullptr;
  const utils::RepeatedProtoField<TensorProto> *initializers = nullptr;
  const utils::RepeatedProtoField<ExtendedInitializerProto> *extended_initializers = nullptr;
  const utils::RepeatedProtoField<ValueInfoProto> *value_info = nullptr;
  const utils::RepeatedProtoField<ValueInfoProto> *inputs = nullptr;
  const utils::RepeatedProtoField<ValueInfoProto> *outputs = nullptr;
  std::vector<std::string> function_inputs;
  std::vector<std::string> function_outputs;
  // Direct inputs and lexical captures, per node position.
  std::vector<std::vector<std::string>> references;
};

// Alias groups of the view operators of one scope, in node order.
struct ViewGroups {
  // Positions of the nodes reading a name (sorted); a kept output is also read at nodes.size().
  std::unordered_map<std::string, std::vector<std::size_t>> readers;
  std::unordered_map<std::string, std::size_t> producer;
  // Member of an alias group (root excluded) -> root owning the buffer.
  std::unordered_map<std::string, std::string> root_of;
  // Root -> views sharing its buffer.
  std::unordered_map<std::string, std::vector<std::string>> views;
  struct LastUse {
    std::size_t index;
    std::string member;
  };
  std::unordered_map<std::string, LastUse> last_group_use;
  // View nodes whose output is kept and therefore needs its own buffer.
  std::vector<std::size_t> forced;
  std::unordered_set<std::string> kept;
  std::unordered_set<std::string> external;
  std::unordered_set<std::string> shape_tagged;
};

// Facts about the whole model computed once and shared by every check.
struct DiagnosticContext {
  const ModelProto &model;
  const ModelDiagnosticOptions &options;
  GraphBuilder::SchemaLookupFn schema_lookup;
  std::deque<Scope> scopes;
  ModelSummary summary;
  std::vector<SkippedCheck> skipped;
  std::vector<std::shared_ptr<const ViewGroups>> views;

  struct PatternAnalysis {
    bool done = false;
    bool ok = false;
    std::string failure;
    OptimizationReport report;
  } pattern_analysis;

  DiagnosticContext(const ModelProto &m, const ModelDiagnosticOptions &o,
                    GraphBuilder::SchemaLookupFn lookup)
      : model(m), options(o), schema_lookup(std::move(lookup)) {}

  void AddGraphScope(const GraphProto &graph, std::vector<std::string> path, std::string identity) {
    scopes.emplace_back();
    Scope &scope = scopes.back();
    scope.path = std::move(path);
    scope.identity = std::move(identity);
    scope.nodes = &graph.node();
    scope.initializers = &graph.initializer();
    scope.extended_initializers = &graph.extended_initializer();
    scope.value_info = &graph.value_info();
    scope.inputs = &graph.input();
    scope.outputs = &graph.output();
    summary.nodes += static_cast<int64_t>(graph.node().size());
    summary.initializers += static_cast<int64_t>(graph.initializer().size());
    for (const auto &initializer : graph.initializer())
      summary.initializer_bytes += TensorBytes(initializer);
    AddNodeScopes(scope);
  }

  void AddNodeScopes(Scope &scope) {
    // `scope` stays valid: std::deque never relocates its elements.
    std::size_t index = 0;
    for (const auto &node : *scope.nodes) {
      scope.references.push_back(graph::CollectNodeInputs(node));
      for (const auto &attribute : node.attribute()) {
        const auto add = [&](const GraphProto &graph, const std::string &suffix) {
          ++summary.subgraphs;
          auto path = scope.path;
          path.push_back(NodeLabel(node, index) + "." + Text(attribute.name()) + suffix);
          auto identity = scope.identity;
          AppendKey(identity, NodeIdentity(node));
          AppendKey(identity, attribute.name().sv());
          AppendKey(identity, suffix);
          AddGraphScope(graph, std::move(path), std::move(identity));
        };
        if (attribute.has_g()) {
          add(attribute.g(), "");
        }
        std::size_t g = 0;
        for (const auto &graph_item : attribute.graphs())
          add(graph_item, "[" + std::to_string(g++) + "]");
      }
      ++index;
    }
  }

  void AddFunctionScope(const FunctionProto &function) {
    scopes.emplace_back();
    Scope &scope = scopes.back();
    scope.path = {
        "function:" + (function.domain().empty() ? std::string() : Text(function.domain()) + "::") +
        Text(function.name())};
    if (!function.overload().empty())
      scope.path.push_back("overload:" + Text(function.overload()));
    scope.identity = "function:";
    AppendKey(scope.identity, function.domain().sv());
    AppendKey(scope.identity, function.name().sv());
    AppendKey(scope.identity, function.overload().sv());
    scope.nodes = &function.node();
    scope.value_info = &function.value_info();
    for (const auto &input : function.input())
      scope.function_inputs.push_back(Text(input));
    for (const auto &output : function.output())
      scope.function_outputs.push_back(Text(output));
    summary.nodes += static_cast<int64_t>(function.node().size());
    AddNodeScopes(scope);
  }

  void Build() {
    summary.path = options.model_path;
    for (const auto &opset : model.opset_import())
      summary.opsets[opset.domain().empty() ? std::string() : Text(opset.domain())] =
          static_cast<int64_t>(opset.version());
    summary.functions = static_cast<int64_t>(model.functions().size());
    if (model.has_graph())
      AddGraphScope(model.graph(),
                    {model.graph().name().empty() ? "main" : Text(model.graph().name())}, "graph:");
    for (const auto &function : model.functions())
      AddFunctionScope(function);
  }

  static int64_t TensorBytes(const TensorProto &tensor) {
    int64_t total = static_cast<int64_t>(tensor.raw_data().size());
    total += static_cast<int64_t>(tensor.float_data().size() * sizeof(float));
    total += static_cast<int64_t>(tensor.int32_data().size() * sizeof(int32_t));
    total += static_cast<int64_t>(tensor.int64_data().size() * sizeof(int64_t));
    total += static_cast<int64_t>(tensor.double_data().size() * sizeof(double));
    total += static_cast<int64_t>(tensor.uint64_data().size() * sizeof(uint64_t));
    for (const auto &s : tensor.string_data())
      total += static_cast<int64_t>(s.size());
    return total;
  }

  void Skip(const std::string &check, const std::string &reason) {
    for (const auto &entry : skipped)
      if (entry.check == check && entry.reason == reason)
        return;
    skipped.push_back({check, reason});
  }
};

ModelDiagnostic MakeDiagnostic(const std::string &check, Severity severity, const Scope &scope,
                               std::string message) {
  ModelDiagnostic d;
  d.check = check;
  d.severity = severity;
  d.graph_path = scope.path;
  AppendKey(d.match_identity, scope.identity);
  d.message = std::move(message);
  return d;
}

void SetNode(ModelDiagnostic &d, const NodeProto &node, std::size_t index) {
  d.node = NodeLabel(node, index);
  d.op_type = Text(node.op_type());
  AppendKey(d.match_identity, NodeIdentity(node));
}

// Returns the number of bytes of a value with fully static shape, or 0.
int64_t StaticBytes(const ValueInfoProto &value) {
  if (!value.has_type() || !value.type().has_tensor_type())
    return 0;
  const auto &tensor = value.type().tensor_type();
  if (!tensor.has_shape())
    return 0;
  const uint32_t bits = FixedBitWidth(static_cast<TensorProto::DataType>(tensor.elem_type()));
  if (bits == 0)
    return 0;
  int64_t count = 1;
  constexpr auto max = std::numeric_limits<int64_t>::max();
  for (const auto &dim : tensor.shape().dim()) {
    if (!dim.has_dim_value() || dim.dim_value() <= 0 || count > max / dim.dim_value())
      return 0;
    count *= dim.dim_value();
  }
  const int64_t tail = ((count % 8) * bits + 7) / 8;
  return count / 8 > (max - tail) / bits ? 0 : (count / 8) * bits + tail;
}

std::unordered_map<std::string, int64_t> StaticByteSizes(const Scope &scope) {
  std::unordered_map<std::string, int64_t> sizes;
  for (const auto *values : {scope.value_info, scope.inputs, scope.outputs}) {
    if (values == nullptr)
      continue;
    for (const auto &value : *values) {
      const int64_t bytes = StaticBytes(value);
      if (bytes > 0)
        sizes[Text(value.name())] = bytes;
    }
  }
  return sizes;
}

std::unordered_set<std::string> OutputNames(const Scope &scope) {
  std::unordered_set<std::string> names;
  if (scope.outputs != nullptr)
    for (const auto &output : *scope.outputs)
      names.insert(Text(output.name()));
  for (const auto &name : scope.function_outputs)
    names.insert(name);
  return names;
}

std::unordered_set<std::string> ExternalNames(const Scope &scope) {
  std::unordered_set<std::string> names;
  if (scope.inputs != nullptr)
    for (const auto &input : *scope.inputs)
      names.insert(Text(input.name()));
  for (const auto &name : scope.function_inputs)
    names.insert(name);
  if (scope.initializers != nullptr)
    for (const auto &initializer : *scope.initializers)
      names.insert(Text(initializer.name()));
  if (scope.extended_initializers != nullptr)
    for (const auto &initializer : *scope.extended_initializers)
      names.insert(Text(initializer.name()));
  return names;
}

using Diagnostics = std::vector<ModelDiagnostic>;

std::shared_ptr<const ViewGroups> AnalyseViews(const Scope &scope) {
  auto groups = std::make_shared<ViewGroups>();
  const auto &nodes = *scope.nodes;
  groups->kept = OutputNames(scope);
  groups->external = ExternalNames(scope);
  for (const auto &node : nodes)
    for (auto &name : compute::ReadLifetimeNames(node, compute::kReleaseAfterShapeTagMetadataKey))
      groups->shape_tagged.insert(std::move(name));
  const auto add_reader = [&](const std::string &name, std::size_t position) {
    auto &list = groups->readers[name];
    if (list.empty() || list.back() != position)
      list.push_back(position);
  };
  std::size_t index = 0;
  for (const auto &node : nodes) {
    for (const auto &name : scope.references[index])
      add_reader(name, index);
    for (const auto &output : node.output())
      if (!output.empty())
        groups->producer[Text(output)] = index;
    if (compute::IsInPlaceViewNode(node) && !node.input().empty() && !node.output().empty() &&
        !node.input(0).empty() && !node.output(0).empty()) {
      const std::string input = Text(node.input(0));
      const std::string output = Text(node.output(0));
      if (groups->shape_tagged.contains(input) || groups->shape_tagged.contains(output)) {
        ++index;
        continue;
      }
      if (groups->kept.count(output) > 0) {
        groups->forced.push_back(index);
      } else {
        const auto known = groups->root_of.find(input);
        const std::string root = known == groups->root_of.end() ? input : known->second;
        groups->root_of[output] = root;
        groups->views[root].push_back(output);
      }
    }
    ++index;
  }
  for (const auto &[root, views] : groups->views) {
    ViewGroups::LastUse last{0, root};
    const auto inspect = [&](const std::string &member) {
      std::size_t position = 0;
      if (const auto reader = groups->readers.find(member); reader != groups->readers.end())
        position = reader->second.back();
      else if (const auto producer = groups->producer.find(member);
               producer != groups->producer.end())
        position = producer->second;
      if (position > last.index)
        last = {position, member};
    };
    inspect(root);
    for (const auto &view : views)
      inspect(view);
    groups->last_group_use.emplace(root, std::move(last));
  }
  for (const auto &name : groups->kept)
    add_reader(name, nodes.size());
  return groups;
}

const ViewGroups &ViewsOf(DiagnosticContext &ctx, std::size_t scope_index) {
  if (ctx.views.size() != ctx.scopes.size())
    ctx.views.resize(ctx.scopes.size());
  if (!ctx.views[scope_index])
    ctx.views[scope_index] = AnalyseViews(ctx.scopes[scope_index]);
  return *ctx.views[scope_index];
}

std::size_t LastReader(const ViewGroups &groups, const std::string &name) {
  const auto found = groups.readers.find(name);
  return found == groups.readers.end() || found->second.empty() ? 0 : found->second.back();
}

std::vector<std::string> Split(const std::string &value, char separator) {
  std::vector<std::string> parts;
  std::string current;
  for (const char c : value) {
    if (c == separator) {
      if (!current.empty())
        parts.push_back(std::move(current));
      current.clear();
    } else {
      current += c;
    }
  }
  if (!current.empty())
    parts.push_back(std::move(current));
  return parts;
}

std::string NodeMetadata(const NodeProto &node, const char *key) {
  for (std::size_t i = 0; i < node.metadata_props().size(); ++i)
    if (node.metadata_props()[i].key() == key)
      return std::string(node.metadata_props()[i].value());
  return {};
}

struct ReuseEntry {
  long long output_index;
  long long input_index;
};

std::vector<ReuseEntry> ParseReuse(const NodeProto &node) {
  std::vector<ReuseEntry> entries;
  for (const auto &triplet : Split(NodeMetadata(node, compute::kInPlaceReuseMetadataKey), ';')) {
    const std::size_t first = triplet.find(':');
    const std::size_t second = first == std::string::npos ? first : triplet.find(':', first + 1);
    if (second == std::string::npos)
      continue;
    entries.push_back(
        {std::strtoll(triplet.substr(0, first).c_str(), nullptr, 10),
         std::strtoll(triplet.substr(first + 1, second - first - 1).c_str(), nullptr, 10)});
  }
  return entries;
}

// ── view.* ───────────────────────────────────────────────────────────────

Diagnostics CheckViewForcedCopy(DiagnosticContext &ctx) {
  Diagnostics found;
  for (std::size_t s = 0; s < ctx.scopes.size(); ++s) {
    const Scope &scope = ctx.scopes[s];
    const ViewGroups &groups = ViewsOf(ctx, s);
    const auto sizes = StaticByteSizes(scope);
    for (const std::size_t index : groups.forced) {
      const NodeProto &node = (*scope.nodes)[index];
      const std::string input = Text(node.input(0));
      const std::string output = Text(node.output(0));
      const auto producer = groups.producer.find(input);
      const bool single_reader =
          groups.readers.count(input) > 0 && groups.readers.at(input).size() == 1;
      const bool avoidable = producer != groups.producer.end() && single_reader &&
                             groups.kept.count(input) == 0 && groups.external.count(input) == 0;
      ModelDiagnostic d = MakeDiagnostic("view.forced_copy", Severity::kWarning, scope,
                                         "view output is kept (declared, retained or function "
                                         "output) and needs its own buffer");
      SetNode(d, node, index);
      d.values = {output};
      if (avoidable) {
        d.suggestion = "no reordering helps; a rewrite that lets the producer of '" + input +
                       "' write '" + output + "' directly would avoid the copy";
        d.gain_copies = 1;
        const auto size = sizes.find(output);
        if (size != sizes.end())
          d.gain_bytes = size->second;
      } else {
        d.suggestion = "neither another order nor a rewrite avoids it: '" + input +
                       "' is still needed by another reader or is not produced by a node";
      }
      found.push_back(std::move(d));
    }
  }
  return found;
}

Diagnostics CheckViewInplaceConflict(DiagnosticContext &ctx) {
  Diagnostics found;
  for (std::size_t s = 0; s < ctx.scopes.size(); ++s) {
    const Scope &scope = ctx.scopes[s];
    const ViewGroups &groups = ViewsOf(ctx, s);
    std::size_t index = 0;
    for (const auto &node : *scope.nodes) {
      const auto reuse = ParseReuse(node);
      std::unordered_map<std::string, std::string> alias_reads;
      if (!reuse.empty())
        for (const auto &input : scope.references[index])
          if (const auto root = groups.root_of.find(input); root != groups.root_of.end())
            alias_reads.try_emplace(root->second, input);
      std::unordered_set<long long> seen_outputs;
      for (const ReuseEntry &entry : reuse) {
        if (entry.output_index < 0 ||
            static_cast<std::size_t>(entry.output_index) >= node.output().size() ||
            !seen_outputs.insert(entry.output_index).second || entry.input_index < 0 ||
            static_cast<std::size_t>(entry.input_index) >= node.input().size())
          continue;
        const auto output = Text(node.output(static_cast<std::size_t>(entry.output_index)));
        if (output.empty() || groups.shape_tagged.contains(output))
          continue;
        const std::string value = Text(node.input(static_cast<std::size_t>(entry.input_index)));
        const auto known = groups.root_of.find(value);
        const std::string root = known == groups.root_of.end() ? value : known->second;
        const auto last = groups.last_group_use.find(root);
        if (last == groups.last_group_use.end())
          continue;
        const bool view_donor = known != groups.root_of.end();
        const auto alias = alias_reads.find(root);
        const bool same_node = alias != alias_reads.end();
        if (!view_donor && !same_node && last->second.index <= index)
          continue;
        const std::string reason = view_donor  ? "the donor is itself a view"
                                   : same_node ? "the node also reads a view of the donor"
                                               : "'" + last->second.member + "' is needed later";
        ModelDiagnostic d =
            MakeDiagnostic("view.inplace_conflict", Severity::kWarning, scope,
                           "the plan drops in-place reuse of '" + value + "': " + reason);
        SetNode(d, node, index);
        AppendKey(d.match_identity, output);
        d.values = {value};
        if (!view_donor)
          d.values.push_back(same_node ? alias->second : last->second.member);
        d.suggestion = view_donor || same_node
                           ? "reordering cannot resolve this conflict"
                           : "schedule the remaining uses before this node if dependencies allow";
        found.push_back(std::move(d));
      }
      ++index;
    }
  }
  return found;
}

Diagnostics CheckViewLifetimeExtension(DiagnosticContext &ctx) {
  Diagnostics found;
  for (std::size_t s = 0; s < ctx.scopes.size(); ++s) {
    const Scope &scope = ctx.scopes[s];
    const ViewGroups &groups = ViewsOf(ctx, s);
    const auto sizes = StaticByteSizes(scope);
    std::vector<std::string> roots;
    for (const auto &entry : groups.views)
      roots.push_back(entry.first);
    std::sort(roots.begin(), roots.end());
    for (const auto &root : roots) {
      if (groups.kept.count(root) > 0 || groups.external.count(root) > 0)
        continue;
      const std::size_t root_last = LastReader(groups, root);
      std::size_t group_last = root_last;
      std::string last_view = root;
      for (const auto &view : groups.views.at(root)) {
        const std::size_t last = LastReader(groups, view);
        if (last > group_last) {
          group_last = last;
          last_view = view;
        }
      }
      if (group_last <= root_last + kLifetimeExtensionThreshold)
        continue;
      ModelDiagnostic d = MakeDiagnostic(
          "view.lifetime_extension", Severity::kInfo, scope,
          "the buffer of '" + root + "' stays alive " + std::to_string(group_last - root_last) +
              " nodes after its last direct use because of the view '" + last_view + "'");
      d.values = {root, last_view};
      const auto size = sizes.find(root);
      if (size != sizes.end()) {
        d.gain_bytes = size->second;
        d.message += " (" + std::to_string(size->second) + " bytes held)";
      }
      d.suggestion = "move the readers of '" + last_view + "' closer to its producer";
      found.push_back(std::move(d));
    }
  }
  return found;
}

Diagnostics CheckViewShapeReaderExtension(DiagnosticContext &ctx) {
  Diagnostics found;
  for (std::size_t s = 0; s < ctx.scopes.size(); ++s) {
    const Scope &scope = ctx.scopes[s];
    const ViewGroups &groups = ViewsOf(ctx, s);
    const auto is_shape_reader = [&](std::size_t position) {
      if (position >= scope.nodes->size())
        return false;
      const NodeProto &node = (*scope.nodes)[position];
      return IsDefaultDomain(Text(node.domain())) &&
             (node.op_type() == "Shape" || node.op_type() == "Size");
    };
    std::vector<std::string> roots;
    for (const auto &entry : groups.views)
      roots.push_back(entry.first);
    std::sort(roots.begin(), roots.end());
    for (const auto &root : roots) {
      std::vector<std::string> members = groups.views.at(root);
      members.push_back(root);
      std::size_t other_last = 0;
      for (const auto &member : members) {
        const auto readers = groups.readers.find(member);
        if (readers == groups.readers.end())
          continue;
        for (const std::size_t position : readers->second)
          if (!is_shape_reader(position))
            other_last = std::max(other_last, position);
      }
      for (const auto &member : groups.views.at(root)) {
        const auto readers = groups.readers.find(member);
        if (readers == groups.readers.end())
          continue;
        for (const std::size_t position : readers->second) {
          if (!is_shape_reader(position) || position <= other_last)
            continue;
          const NodeProto &node = (*scope.nodes)[position];
          ModelDiagnostic d = MakeDiagnostic(
              "view.shape_reader_extension", Severity::kInfo, scope,
              "'" + Text(node.op_type()) + "' reads the view '" + member +
                  "' after every other reader of its alias group and extends the buffer of '" +
                  root + "'");
          SetNode(d, node, position);
          d.values = {member, root};
          d.suggestion = "move '" + d.node + "' right after the producer of '" + member + "'";
          d.gain_copies = 0;
          found.push_back(std::move(d));
        }
      }
    }
  }
  return found;
}

// ── duplicate.* ──────────────────────────────────────────────────────────

struct TensorPayload {
  runtime::Tensor numeric;
  unsigned tail_mask = 0xff;

  std::string_view Bytes() const {
    if (numeric.size_bytes() == 0)
      return {};
    return {reinterpret_cast<const char *>(numeric.bytes()), numeric.size_bytes()};
  }

  std::string_view Prefix() const {
    const auto bytes = Bytes();
    return tail_mask == 0xff ? bytes : bytes.substr(0, bytes.size() - 1);
  }

  unsigned Tail() const {
    return tail_mask == 0xff ? 0 : static_cast<unsigned char>(Bytes().back()) & tail_mask;
  }
};

std::optional<TensorPayload> ReadPayload(const TensorProto &tensor) {
  if (tensor.data_type() == TensorProto::STRING)
    return TensorPayload{};
  if (FixedBitWidth(tensor.data_type()) == 0)
    return std::nullopt;
  // The runtime borrows raw storage and validates typed counts before allocating conversion bytes.
  try {
    TensorPayload result{runtime::TensorFromProto(tensor)};
    const auto bits = FixedBitWidth(tensor.data_type());
    if (bits % 8 != 0 && result.numeric.size_bytes() != 0) {
      unsigned remainder = bits % 8;
      for (const int64_t dim : tensor.dims())
        remainder = (remainder * (dim % 8)) % 8;
      if (remainder != 0)
        result.tail_mask = (1u << remainder) - 1;
    }
    return result;
  } catch (const std::invalid_argument &) {
    return std::nullopt;
  }
}

std::size_t HashTensor(const TensorProto &tensor, const TensorPayload &payload) {
  std::size_t h = std::hash<int64_t>()(static_cast<int64_t>(tensor.data_type()));
  for (const int64_t dim : tensor.dims().values())
    h = h * 1000003u + std::hash<int64_t>()(dim);
  if (tensor.data_type() == TensorProto::STRING) {
    for (const auto &value : tensor.string_data())
      h = h * 1000003u + std::hash<std::string_view>()(value.sv());
  } else {
    h = h * 1000003u + std::hash<std::string_view>()(payload.Prefix());
    h = h * 1000003u + payload.Tail();
  }
  return h;
}

bool SameTensor(const TensorProto &lhs, const TensorProto &rhs, const TensorPayload &right) {
  if (lhs.data_type() != rhs.data_type() || lhs.dims().values() != rhs.dims().values())
    return false;
  if (lhs.data_type() == TensorProto::STRING)
    return lhs.string_data().values() == rhs.string_data().values();
  const auto left = ReadPayload(lhs);
  return left && left->Prefix() == right.Prefix() && left->Tail() == right.Tail();
}

struct TensorSource {
  const TensorProto *tensor;
  const Scope *scope;
  bool initializer;
  std::string name;
  const NodeProto *node;
  std::size_t node_index;
};

// Emits the diagnostics about tensors with identical content: initializers
// against initializers and Constant nodes against initializers or Constants.
Diagnostics CheckTensorDuplicates(DiagnosticContext &ctx, bool want_initializers) {
  Diagnostics found;
  std::vector<TensorSource> sources;
  std::deque<TensorProto> normalized;
  std::size_t external = 0, deferred = 0, invalid = 0;
  for (const Scope &scope : ctx.scopes) {
    if (scope.initializers == nullptr)
      continue;
    std::unordered_set<std::string> overridable;
    for (const auto &input : *scope.inputs)
      overridable.insert(Text(input.name()));
    for (const auto &initializer : *scope.initializers)
      if (!overridable.contains(Text(initializer.name())))
        sources.push_back({&initializer, &scope, true, Text(initializer.name()), nullptr, 0});
  }
  if (!want_initializers)
    for (const Scope &scope : ctx.scopes) {
      std::size_t index = 0;
      for (const auto &node : *scope.nodes) {
        const auto *attribute = compute::ConstantValueAttribute(node);
        if (attribute != nullptr) {
          const TensorProto *tensor;
          if (attribute->type() == AttributeProto::TENSOR) {
            tensor = &attribute->t();
          } else {
            auto value = compute::ConstantTensor(node);
            if (!value) {
              ++index;
              continue;
            }
            normalized.push_back(std::move(*value));
            tensor = &normalized.back();
          }
          sources.push_back({tensor, &scope, false, Text(node.output(0)), &node, index});
        }
        ++index;
      }
    }
  std::unordered_map<std::size_t, std::vector<std::size_t>> buckets;
  for (std::size_t i = 0; i < sources.size(); ++i) {
    const TensorProto &tensor = *sources[i].tensor;
    if (tensor.HasDeferredWeight() && !tensor.has_raw_data()) {
      ++deferred;
      continue;
    }
    if (HasUnavailableTensorData(tensor)) {
      ++external;
      continue;
    }
    const auto payload = ReadPayload(tensor);
    if (!payload) {
      ++invalid;
      continue;
    }
    auto &bucket = buckets[HashTensor(tensor, *payload)];
    std::size_t representative = sources.size();
    for (const std::size_t candidate : bucket)
      if (SameTensor(*sources[candidate].tensor, tensor, *payload)) {
        representative = candidate;
        break;
      }
    if (representative == sources.size()) {
      bucket.push_back(i);
      continue;
    }
    const TensorSource &first = sources[representative];
    const TensorSource &dup = sources[i];
    const bool both_initializers = first.initializer && dup.initializer;
    if (both_initializers != want_initializers)
      continue;
    const int64_t bytes = DiagnosticContext::TensorBytes(tensor);
    if (both_initializers) {
      ModelDiagnostic d =
          MakeDiagnostic("duplicate.initializer", Severity::kWarning, *dup.scope,
                         "initializer '" + dup.name + "' has the same content as '" + first.name +
                             "' (" + std::to_string(bytes) + " bytes wasted)");
      d.values = {dup.name, first.name};
      d.suggestion = "deduplicate initializers (RemoveDuplicateInitializers)";
      d.gain_bytes = bytes;
      found.push_back(std::move(d));
    } else {
      const std::string &kind_a = dup.initializer ? "initializer" : "Constant";
      const std::string &kind_b = first.initializer ? "initializer" : "Constant";
      ModelDiagnostic d = MakeDiagnostic("duplicate.constant", Severity::kInfo, *dup.scope,
                                         kind_a + " '" + dup.name + "' has the same value as " +
                                             kind_b + " '" + first.name + "'");
      if (dup.node != nullptr)
        SetNode(d, *dup.node, dup.node_index);
      d.values = {dup.name, first.name};
      d.suggestion =
          "share one initializer (ConstantToInitializerPattern, RemoveDuplicateInitializers)";
      d.gain_bytes = bytes;
      found.push_back(std::move(d));
    }
  }
  const char *check = want_initializers ? "duplicate.initializer" : "duplicate.constant";
  if (external > 0)
    ctx.Skip(check, "external data not loaded for " + std::to_string(external) + " tensor(s)");
  if (deferred > 0)
    ctx.Skip(check, "deferred data not loaded for " + std::to_string(deferred) + " tensor(s)");
  if (invalid > 0)
    ctx.Skip(check, "unreadable tensor payload for " + std::to_string(invalid) + " tensor(s)");
  return found;
}

Diagnostics CheckDuplicateInitializer(DiagnosticContext &ctx) {
  return CheckTensorDuplicates(ctx, true);
}

Diagnostics CheckDuplicateConstant(DiagnosticContext &ctx) {
  return CheckTensorDuplicates(ctx, false);
}

std::unordered_set<const NodeProto *> NondeterministicNodes(const ModelProto &model) {
  using Key = std::tuple<std::string, std::string, std::string>;
  std::map<Key, std::vector<const NodeProto *>> function_callers;
  for (const auto &function : model.functions())
    function_callers.try_emplace(Key{function.domain(), function.name(), function.overload()});
  std::unordered_set<const NodeProto *> result;
  std::vector<const NodeProto *> pending;
  const auto mark = [&](const NodeProto *node) {
    if (result.insert(node).second)
      pending.push_back(node);
  };
  struct Owner {
    const NodeProto *node = nullptr;
    const std::vector<const NodeProto *> *callers = nullptr;
  };
  std::unordered_map<const NodeProto *, Owner> owners;
  const auto collect_nodes = [&](auto &self, const auto &nodes, Owner owner) -> void {
    for (const auto &node : nodes) {
      owners.emplace(&node, owner);
      if (const auto callers =
              function_callers.find(Key{node.domain(), node.op_type(), node.overload()});
          callers != function_callers.end()) {
        callers->second.push_back(&node);
      } else {
        const auto domain = NormaliseDomain(node.domain());
        if ((domain == kDefaultOnnxDomain && node.op_type() == "Dropout") ||
            compute::IsNonDeterministicOp(domain, node.op_type()))
          mark(&node);
      }
      for (const auto &attribute : node.attribute()) {
        if (!attribute.ref_attr_name().empty() && (attribute.type() == AttributeProto::GRAPH ||
                                                   attribute.type() == AttributeProto::GRAPHS))
          mark(&node);
        if (attribute.has_g())
          self(self, attribute.g().node(), Owner{&node});
        for (const auto &graph : attribute.graphs())
          self(self, graph.node(), Owner{&node});
      }
    }
  };
  if (model.has_graph())
    collect_nodes(collect_nodes, model.graph().node(), {});
  for (const auto &function : model.functions()) {
    const Owner owner{nullptr, &function_callers.at(
                                   Key{function.domain(), function.name(), function.overload()})};
    collect_nodes(collect_nodes, function.node(), owner);
    for (const auto &attribute : function.attribute_proto()) {
      if (attribute.has_g())
        collect_nodes(collect_nodes, attribute.g().node(), owner);
      for (const auto &graph : attribute.graphs())
        collect_nodes(collect_nodes, graph.node(), owner);
    }
  }
  std::unordered_set<const std::vector<const NodeProto *> *> propagated;
  for (std::size_t i = 0; i < pending.size(); ++i) {
    const auto &owner = owners.at(pending[i]);
    if (owner.node != nullptr)
      mark(owner.node);
    if (owner.callers != nullptr && propagated.insert(owner.callers).second)
      for (const auto *caller : *owner.callers)
        mark(caller);
  }
  return result;
}

bool SameAttributes(const NodeProto &left, const NodeProto &right) {
  if (left.attribute().size() != right.attribute().size())
    return false;
  std::vector<bool> matched(right.attribute().size(), false);
  for (const auto &attribute : left.attribute()) {
    std::size_t index = 0;
    for (; index < right.attribute().size(); ++index)
      if (!matched[index] && attribute.Equals(right.attribute(index))) {
        matched[index] = true;
        break;
      }
    if (index == right.attribute().size())
      return false;
  }
  return true;
}

Diagnostics CheckDuplicateNode(DiagnosticContext &ctx) {
  Diagnostics found;
  const auto nondeterministic = NondeterministicNodes(ctx.model);
  for (const Scope &scope : ctx.scopes) {
    std::unordered_map<std::string, std::vector<std::size_t>> buckets;
    // Output of a duplicate -> the matching output of the surviving node.
    std::unordered_map<std::string, std::string> survivor;
    std::size_t index = 0;
    for (const auto &node : *scope.nodes) {
      const std::size_t position = index++;
      if (HasDeferredOrUnloadedTensorData(node)) {
        ctx.Skip("duplicate.node", "some nodes contain unavailable tensor data");
        continue;
      }
      if (node.output().empty() || nondeterministic.contains(&node))
        continue;
      std::string key;
      const auto append = [&](std::string_view field) { AppendKey(key, field); };
      append(node.op_type().sv());
      append(IsDefaultDomain(Text(node.domain())) ? std::string_view{} : node.domain().sv());
      append(node.overload().sv());
      append(std::to_string(node.output().size()));
      for (const auto &output : node.output())
        key += output.empty() ? '0' : '1';
      append(std::to_string(node.input().size()));
      for (const auto &input : node.input()) {
        const std::string name = Text(input);
        const auto renamed = survivor.find(name);
        append(renamed == survivor.end() ? name : renamed->second);
      }
      // Reuse the order-independent attribute hashes without using Signature's input delimiters.
      append(node.Signature({}));
      auto &bucket = buckets[key];
      const NodeProto *match = nullptr;
      std::size_t match_position = 0;
      for (const std::size_t candidate : bucket)
        if (SameAttributes((*scope.nodes)[candidate], node)) {
          match = &(*scope.nodes)[candidate];
          match_position = candidate;
          break;
        }
      if (match == nullptr) {
        bucket.push_back(position);
        continue;
      }
      for (std::size_t o = 0; o < node.output().size(); ++o)
        if (!node.output(o).empty() && !match->output(o).empty())
          survivor[Text(node.output(o))] = Text(match->output(o));
      ModelDiagnostic d = MakeDiagnostic("duplicate.node", Severity::kWarning, scope,
                                         "node computes the same value as '" +
                                             NodeLabel(*match, match_position) + "'");
      SetNode(d, node, position);
      for (const auto &output : node.output())
        d.values.push_back(Text(output));
      d.suggestion = "remove duplicated nodes (RemoveDuplicateNodes)";
      found.push_back(std::move(d));
    }
  }
  return found;
}

Diagnostics CheckDuplicateFunction(DiagnosticContext &ctx) {
  Diagnostics found;
  std::unordered_map<std::string, std::string> seen;
  for (const auto &function : ctx.model.functions()) {
    if (HasDeferredOrUnloadedTensorData(function)) {
      ctx.Skip("duplicate.function", "some functions contain unavailable tensor data");
      continue;
    }
    FunctionProto copy = utils::CopyWithSharedTensorStorage(function);
    copy.clear_name();
    std::string bytes;
    copy.SerializeToString(bytes);
    const std::string name = Text(function.name());
    const auto inserted = seen.emplace(std::move(bytes), name);
    if (inserted.second)
      continue;
    Scope scope;
    scope.path = {"function:" + name};
    scope.identity = "function:";
    AppendKey(scope.identity, function.domain().sv());
    AppendKey(scope.identity, function.name().sv());
    AppendKey(scope.identity, function.overload().sv());
    ModelDiagnostic d = MakeDiagnostic("duplicate.function", Severity::kWarning, scope,
                                       "function '" + name + "' is structurally identical to '" +
                                           inserted.first->second + "'");
    d.values = {name, inserted.first->second};
    d.suggestion = "keep one function and update the call sites";
    found.push_back(std::move(d));
  }
  return found;
}

bool DifferentDimension(const TensorShapeProto::Dimension &left,
                        const TensorShapeProto::Dimension &right) {
  return left.has_dim_value() && right.has_dim_value() && left.dim_value() != right.dim_value();
}

template <typename T> bool ConflictingTensorTypes(const T &left, const T &right) {
  if (left.elem_type() != TensorProto::UNDEFINED && right.elem_type() != TensorProto::UNDEFINED &&
      left.elem_type() != right.elem_type())
    return true;
  if (!left.has_shape() || !right.has_shape())
    return false;
  const auto &a = left.shape().dim();
  const auto &b = right.shape().dim();
  return a.size() != b.size() ||
         !std::equal(a.begin(), a.end(), b.begin(),
                     [](const auto &x, const auto &y) { return !DifferentDimension(x, y); });
}

bool ConflictingTypes(const TypeProto &left, const TypeProto &right) {
  const auto kind = left.value_case();
  if (kind == TypeProto::VALUE_NOT_SET || right.value_case() == TypeProto::VALUE_NOT_SET)
    return false;
  if (kind != right.value_case())
    return true;
  switch (kind) {
  case TypeProto::kTensorType:
    return ConflictingTensorTypes(left.tensor_type(), right.tensor_type());
  case TypeProto::kSparseTensorType:
    return ConflictingTensorTypes(left.sparse_tensor_type(), right.sparse_tensor_type());
  case TypeProto::kSequenceType:
    return ConflictingTypes(left.sequence_type().elem_type(), right.sequence_type().elem_type());
  case TypeProto::kOptionalType:
    return ConflictingTypes(left.optional_type().elem_type(), right.optional_type().elem_type());
  case TypeProto::kMapType: {
    const auto &a = left.map_type();
    const auto &b = right.map_type();
    return (a.key_type() != TensorProto::UNDEFINED && b.key_type() != TensorProto::UNDEFINED &&
            a.key_type() != b.key_type()) ||
           ConflictingTypes(a.value_type(), b.value_type());
  }
  case TypeProto::kOpaqueType: {
    const auto &a = left.opaque_type();
    const auto &b = right.opaque_type();
    return (!a.domain().empty() && !b.domain().empty() &&
            NormaliseDomain(a.domain()) != NormaliseDomain(b.domain())) ||
           (!a.name().empty() && !b.name().empty() && a.name() != b.name());
  }
  case TypeProto::kViewType:
    return DifferentDimension(left.view_type().num_rows(), right.view_type().num_rows());
  case TypeProto::kChartType: {
    const auto &a = left.chart_type();
    const auto &b = right.chart_type();
    return (!a.type().empty() && !b.type().empty() && a.type() != b.type()) ||
           (a.has_view() && b.has_view() &&
            DifferentDimension(a.view().num_rows(), b.view().num_rows()));
  }
  case TypeProto::kStructType: {
    const auto &a = left.struct_type();
    const auto &b = right.struct_type();
    return a.has_type_id() && b.has_type_id() && a.type_id() != b.type_id();
  }
  default:
    return false;
  }
}

Diagnostics CheckDuplicateMetadata(DiagnosticContext &ctx) {
  Diagnostics found;
  for (const Scope &scope : ctx.scopes) {
    if (scope.value_info != nullptr) {
      std::unordered_map<std::string, std::vector<const ValueInfoProto *>> declared;
      if (scope.inputs != nullptr)
        for (const auto &value : *scope.inputs)
          declared[Text(value.name())].push_back(&value);
      if (scope.outputs != nullptr)
        for (const auto &value : *scope.outputs)
          declared[Text(value.name())].push_back(&value);
      for (const auto &value : *scope.value_info) {
        const std::string name = Text(value.name());
        auto &previous = declared[name];
        const bool repeated = !previous.empty();
        const bool conflict =
            value.has_type() &&
            std::any_of(previous.begin(), previous.end(), [&](const auto *other) {
              return other->has_type() && ConflictingTypes(other->type(), value.type());
            });
        previous.push_back(&value);
        if (!repeated)
          continue;
        ModelDiagnostic d = MakeDiagnostic(
            "duplicate.metadata", conflict ? Severity::kError : Severity::kInfo, scope,
            conflict ? "'" + name + "' is declared several times with conflicting types"
                     : "'" + name + "' is declared several times with compatible types");
        d.values = {name};
        d.suggestion = conflict ? "correct the conflicting declarations"
                                : "consolidate declarations without dropping type information";
        found.push_back(std::move(d));
      }
    }
    // Stale analysis metadata must match the current node inputs and outputs.
    std::unordered_set<std::string> defined = ExternalNames(scope);
    for (const auto &node : *scope.nodes)
      for (const auto &output : node.output())
        defined.insert(Text(output));
    std::size_t index = 0;
    for (const auto &node : *scope.nodes) {
      for (const ReuseEntry &entry : ParseReuse(node)) {
        if (entry.input_index >= 0 && entry.output_index >= 0 &&
            static_cast<std::size_t>(entry.input_index) < node.input().size() &&
            static_cast<std::size_t>(entry.output_index) < node.output().size())
          continue;
        ModelDiagnostic d =
            MakeDiagnostic("duplicate.metadata", Severity::kWarning, scope,
                           "stale '" + std::string(compute::kInPlaceReuseMetadataKey) +
                               "': it refers to an input or output the node does not have");
        SetNode(d, node, index);
        d.suggestion = "recompute the analysis metadata (fillshape --inplace-info)";
        found.push_back(std::move(d));
      }
      for (const auto &name : compute::ReadLifetimeNames(node, compute::kReleaseAfterMetadataKey)) {
        if (defined.count(name) > 0)
          continue;
        ModelDiagnostic d =
            MakeDiagnostic("duplicate.metadata", Severity::kWarning, scope,
                           "stale '" + std::string(compute::kReleaseAfterMetadataKey) + "': '" +
                               name + "' is not a value of this graph");
        SetNode(d, node, index);
        d.values = {name};
        d.suggestion = "recompute the analysis metadata (fillshape --release-info)";
        found.push_back(std::move(d));
      }
      ++index;
    }
  }
  return found;
}

Diagnostics CheckDuplicateSubgraph(DiagnosticContext &ctx) {
  Diagnostics found;
  ctx.Skip("duplicate.subgraph", "repeated layers are not factored by this check; evaluate "
                                 "RepeatedLayerPattern through --patterns");
  std::unordered_map<std::string, std::string> seen;
  for (const Scope &scope : ctx.scopes) {
    std::size_t index = 0;
    for (const auto &node : *scope.nodes) {
      const std::size_t position = index++;
      std::vector<const GraphProto *> bodies;
      for (const auto &attribute : node.attribute()) {
        if (attribute.has_g())
          bodies.push_back(&attribute.g());
      }
      if (bodies.empty())
        continue;
      std::vector<std::optional<std::string>> keys;
      for (const GraphProto *body : bodies) {
        if (HasDeferredOrUnloadedTensorData(*body)) {
          ctx.Skip("duplicate.subgraph", "some subgraphs contain unavailable tensor data");
          keys.push_back(std::nullopt);
          continue;
        }
        GraphProto copy = utils::CopyWithSharedTensorStorage(*body);
        copy.clear_name();
        std::string bytes;
        copy.SerializeToString(bytes);
        keys.push_back(std::move(bytes));
      }
      if (Text(node.op_type()) == "If" && keys.size() == 2 && keys[0] && keys[0] == keys[1]) {
        ModelDiagnostic d = MakeDiagnostic("duplicate.subgraph", Severity::kWarning, scope,
                                           "the then and else branches are identical");
        SetNode(d, node, position);
        d.suggestion = "replace the If by its branch (IfIdenticalBranchesPattern)";
        found.push_back(std::move(d));
        continue;
      }
      for (std::size_t b = 0; b < keys.size(); ++b) {
        if (!keys[b] || keys[b]->empty())
          continue;
        const std::string label = NodeLabel(node, position);
        const auto inserted = seen.emplace(*keys[b], label);
        if (inserted.second || inserted.first->second == label)
          continue;
        ModelDiagnostic d =
            MakeDiagnostic("duplicate.subgraph", Severity::kInfo, scope,
                           "subgraph is identical to the one of '" + inserted.first->second + "'");
        SetNode(d, node, position);
        d.suggestion = "factor the repeated subgraph into a local function";
        found.push_back(std::move(d));
      }
    }
  }
  return found;
}

// ── dead code ────────────────────────────────────────────────────────────

struct Liveness {
  std::vector<bool> live_node;
  std::unordered_set<std::string> live_values;
};

Liveness ComputeLiveness(const Scope &scope) {
  Liveness result;
  const auto &nodes = *scope.nodes;
  result.live_node.assign(nodes.size(), false);
  result.live_values = OutputNames(scope);
  if (scope.extended_initializers != nullptr)
    result.live_values.merge(GraphBuilder::ViewNamesAndReferences(*scope.extended_initializers));
  for (std::size_t i = nodes.size(); i-- > 0;) {
    const NodeProto &node = nodes[i];
    bool live = false;
    for (const auto &output : node.output())
      if (!output.empty() && result.live_values.count(Text(output)) > 0)
        live = true;
    if (!live)
      continue;
    result.live_node[i] = true;
    for (const auto &name : scope.references[i])
      result.live_values.insert(name);
  }
  return result;
}

Diagnostics CheckDeadNode(DiagnosticContext &ctx) {
  Diagnostics found;
  for (const Scope &scope : ctx.scopes) {
    const Liveness liveness = ComputeLiveness(scope);
    std::size_t index = 0;
    for (const auto &node : *scope.nodes) {
      const std::size_t position = index++;
      if (liveness.live_node[position])
        continue;
      ModelDiagnostic d = MakeDiagnostic("dead.node", Severity::kWarning, scope,
                                         "no output of the node reaches a graph output");
      SetNode(d, node, position);
      for (const auto &output : node.output())
        d.values.push_back(Text(output));
      d.suggestion = "remove unused nodes (RemoveUnusedNodes)";
      found.push_back(std::move(d));
    }
  }
  return found;
}

Diagnostics CheckDeadInitializer(DiagnosticContext &ctx) {
  Diagnostics found;
  for (const Scope &scope : ctx.scopes) {
    if (scope.initializers == nullptr)
      continue;
    const Liveness liveness = ComputeLiveness(scope);
    for (const auto &initializer : *scope.initializers) {
      const std::string name = Text(initializer.name());
      if (liveness.live_values.count(name) > 0)
        continue;
      ModelDiagnostic d = MakeDiagnostic("dead.initializer", Severity::kWarning, scope,
                                         "initializer '" + name + "' is never read");
      d.values = {name};
      d.gain_bytes = DiagnosticContext::TensorBytes(initializer);
      d.suggestion = "remove the initializer";
      found.push_back(std::move(d));
    }
  }
  return found;
}

Diagnostics CheckUnusedOutput(DiagnosticContext &ctx) {
  Diagnostics found;
  for (std::size_t s = 0; s < ctx.scopes.size(); ++s) {
    const Scope &scope = ctx.scopes[s];
    const Liveness liveness = ComputeLiveness(scope);
    std::size_t index = 0;
    for (const auto &node : *scope.nodes) {
      const std::size_t position = index++;
      if (!liveness.live_node[position])
        continue;
      for (const auto &output : node.output()) {
        if (output.empty() || liveness.live_values.count(Text(output)) > 0)
          continue;
        ModelDiagnostic d = MakeDiagnostic("unused.output", Severity::kInfo, scope,
                                           "output '" + Text(output) + "' is never read");
        SetNode(d, node, position);
        d.values = {Text(output)};
        d.suggestion = "leave the output name empty when the operator allows it";
        found.push_back(std::move(d));
      }
    }
  }
  return found;
}

// ── pattern.* ────────────────────────────────────────────────────────────

DiagnosticContext::PatternAnalysis &AnalysePatterns(DiagnosticContext &ctx) {
  auto &analysis = ctx.pattern_analysis;
  if (analysis.done)
    return analysis;
  analysis.done = true;
  std::vector<std::shared_ptr<PatternOptimization>> patterns;
  if (ctx.options.patterns.empty()) {
    for (auto &pattern : CreateRegisteredPatterns(ctx.options.device))
      patterns.push_back(std::move(pattern));
  } else {
    const auto registered = RegisteredPatternNames();
    for (const auto &name : ctx.options.patterns) {
      if (std::find(registered.begin(), registered.end(), name) == registered.end()) {
        analysis.failure = "unknown pattern '" + name + "'";
        return analysis;
      }
      patterns.push_back(CreateRegisteredPattern(name));
    }
  }
  try {
    analysis.report = GraphGraph::InspectPatterns(ctx.model, std::move(patterns), ctx.schema_lookup,
                                                  ctx.options.device);
    analysis.ok = true;
  } catch (const BuilderError &error) {
    analysis.failure = error.what();
  }
  return analysis;
}

Diagnostics CheckPatternApplicable(DiagnosticContext &ctx) {
  Diagnostics found;
  const auto &analysis = AnalysePatterns(ctx);
  if (!analysis.ok) {
    ctx.Skip("pattern.applicable", "pattern analysis failed: " + analysis.failure);
    return found;
  }
  Scope root;
  root.path = ctx.scopes.empty() ? std::vector<std::string>{"main"} : ctx.scopes.front().path;
  root.identity = "model:";
  for (const auto &stats : analysis.report.patterns) {
    if (stats.matches == 0)
      continue;
    ModelDiagnostic d = MakeDiagnostic("pattern.applicable", Severity::kWarning, root,
                                       "pattern '" + stats.pattern_name + "' matches " +
                                           std::to_string(stats.matches) +
                                           " time(s) but the model is not rewritten");
    d.suggestion = "apply pattern " + stats.pattern_name;
    AppendKey(d.match_identity, stats.pattern_name);
    d.matches = static_cast<int64_t>(stats.matches);
    found.push_back(std::move(d));
  }
  return found;
}

std::string BaseName(const std::string &path) {
  const std::size_t slash = path.find_last_of("/\\");
  return slash == std::string::npos ? path : path.substr(slash + 1);
}

Diagnostics CheckPatternNearMiss(DiagnosticContext &ctx) {
  Diagnostics found;
  const auto &analysis = AnalysePatterns(ctx);
  if (!analysis.ok) {
    ctx.Skip("pattern.near_miss", "pattern analysis failed: " + analysis.failure);
    return found;
  }
  Scope root;
  root.path = ctx.scopes.empty() ? std::vector<std::string>{"main"} : ctx.scopes.front().path;
  root.identity = "model:";
  for (const auto &stats : analysis.report.patterns) {
    std::vector<const PatternNoMatchStatistics *> misses;
    for (const auto &miss : stats.no_matches)
      misses.push_back(&miss);
    std::stable_sort(misses.begin(), misses.end(),
                     [](const auto *a, const auto *b) { return a->occurrences > b->occurrences; });
    if (misses.size() > 3)
      misses.resize(3);
    for (const auto *miss : misses) {
      ModelDiagnostic d = MakeDiagnostic(
          "pattern.near_miss", Severity::kInfo, root,
          "pattern '" + stats.pattern_name + "' fails on one condition: " + miss->reason + " (" +
              BaseName(miss->source_file) + ":" + std::to_string(miss->source_line) + ", " +
              std::to_string(miss->occurrences) + " occurrence(s))");
      d.suggestion = "extend pattern " + stats.pattern_name + " if this case should match";
      AppendKey(d.match_identity, stats.pattern_name);
      AppendKey(d.match_identity, miss->source_file);
      AppendKey(d.match_identity, std::to_string(miss->source_line));
      AppendKey(d.match_identity, miss->reason);
      found.push_back(std::move(d));
    }
  }
  return found;
}

// ── registry ─────────────────────────────────────────────────────────────

struct CheckEntry {
  const char *name;
  Diagnostics (*run)(DiagnosticContext &);
  // Reason why the check cannot be evaluated; used when `run` is null.
  const char *unavailable;
};

const std::vector<CheckEntry> &CheckTable() {
  static const std::vector<CheckEntry> table = {
      {"view.forced_copy", CheckViewForcedCopy, nullptr},
      {"view.inplace_conflict", CheckViewInplaceConflict, nullptr},
      {"view.lifetime_extension", CheckViewLifetimeExtension, nullptr},
      {"view.shape_reader_extension", CheckViewShapeReaderExtension, nullptr},
      {"duplicate.initializer", CheckDuplicateInitializer, nullptr},
      {"duplicate.node", CheckDuplicateNode, nullptr},
      {"duplicate.constant", CheckDuplicateConstant, nullptr},
      {"duplicate.function", CheckDuplicateFunction, nullptr},
      {"duplicate.metadata", CheckDuplicateMetadata, nullptr},
      {"duplicate.subgraph", CheckDuplicateSubgraph, nullptr},
      {"pattern.applicable", CheckPatternApplicable, nullptr},
      {"pattern.cheaper", nullptr,
       "no per-node cost model (FLOPs, bytes) is registered; kernels without an estimator report "
       "unknown"},
      {"pattern.near_miss", CheckPatternNearMiss, nullptr},
      {"pattern.order", nullptr,
       "requires the per-node cost model to compare conflicting patterns"},
      {"dead.node", CheckDeadNode, nullptr},
      {"dead.initializer", CheckDeadInitializer, nullptr},
      {"unused.output", CheckUnusedOutput, nullptr},
      {"kernel.missing", nullptr, "kernel availability per device is not evaluated"},
      {"shape.unknown", nullptr, "unknown-shape analysis is not evaluated"},
      {"cast.cancel", nullptr, "Cast chains are evaluated through the CastCast patterns"},
      {"fp16.fp32_initializer", nullptr, "mixed-precision initializer analysis is not evaluated"},
  };
  return table;
}

bool GlobMatch(std::string_view pattern, std::string_view text) {
  const auto star = pattern.find('*');
  if (star == std::string_view::npos)
    return text == pattern;
  if (!text.starts_with(pattern.substr(0, star)))
    return false;
  text.remove_prefix(star);
  const auto last = pattern.rfind('*');
  const auto suffix = pattern.substr(last + 1);
  if (!text.ends_with(suffix))
    return false;
  text.remove_suffix(suffix.size());
  pattern = pattern.substr(star + 1, last > star ? last - star - 1 : 0);
  while (!pattern.empty()) {
    const auto separator = pattern.find('*');
    const auto part = pattern.substr(0, separator);
    const auto position = text.find(part);
    if (position == std::string_view::npos)
      return false;
    text.remove_prefix(position + part.size());
    if (separator == std::string_view::npos)
      break;
    pattern.remove_prefix(separator + 1);
  }
  return true;
}

bool MatchesAny(const std::set<std::string> &globs, const std::string &name) {
  return std::any_of(globs.begin(), globs.end(),
                     [&](const std::string &glob) { return GlobMatch(glob, name); });
}

bool IsSelected(const ModelDiagnosticOptions &options, const std::string &name) {
  return (options.checks.empty() || MatchesAny(options.checks, name)) &&
         !MatchesAny(options.skip_checks, name);
}

} // namespace

std::vector<std::string> RegisteredDiagnosticChecks() {
  std::vector<std::string> names;
  for (const auto &entry : CheckTable())
    names.push_back(entry.name);
  return names;
}

ModelDiagnosticReport DiagnoseModel(const ModelProto &model, const ModelDiagnosticOptions &options,
                                    GraphBuilder::SchemaLookupFn schema_lookup) {
  DiagnosticContext ctx(model, options, std::move(schema_lookup));
  ctx.Build();
  ModelDiagnosticReport report;
  report.options = options;
  for (const auto &entry : CheckTable()) {
    if (!IsSelected(options, entry.name))
      continue;
    if (entry.run == nullptr) {
      ctx.Skip(entry.name, entry.unavailable);
      continue;
    }
    const auto start = std::chrono::steady_clock::now();
    Diagnostics found = entry.run(ctx);
    const auto elapsed = std::chrono::steady_clock::now() - start;
    report.check_time_ns[entry.name] =
        std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    for (auto &d : found)
      report.diagnostics.push_back(std::move(d));
  }
  report.model = ctx.summary;
  report.skipped = ctx.skipped;
  return report;
}

// ── report ───────────────────────────────────────────────────────────────

namespace {

std::string JsonString(const std::string &value) {
  std::string out = "\"";
  for (const unsigned char c : value) {
    switch (c) {
    case '"':
      out += "\\\"";
      break;
    case '\\':
      out += "\\\\";
      break;
    case '\n':
      out += "\\n";
      break;
    case '\r':
      out += "\\r";
      break;
    case '\t':
      out += "\\t";
      break;
    default:
      if (c < 0x20) {
        char buffer[8];
        std::snprintf(buffer, sizeof(buffer), "\\u%04x", c);
        out += buffer;
      } else {
        out += static_cast<char>(c);
      }
    }
  }
  return out + "\"";
}

std::string JsonStrings(const std::vector<std::string> &values) {
  std::string out = "[";
  for (std::size_t i = 0; i < values.size(); ++i)
    out += (i ? ", " : "") + JsonString(values[i]);
  return out + "]";
}

std::string HtmlEscape(const std::string &value) {
  std::string out;
  for (const char c : value) {
    switch (c) {
    case '&':
      out += "&amp;";
      break;
    case '<':
      out += "&lt;";
      break;
    case '>':
      out += "&gt;";
      break;
    case '"':
      out += "&quot;";
      break;
    default:
      out += c;
    }
  }
  return out;
}

std::string Join(const std::vector<std::string> &values, const char *separator) {
  std::string out;
  for (std::size_t i = 0; i < values.size(); ++i)
    out += (i ? separator : "") + values[i];
  return out;
}

std::string DeviceLabel(symbolic::Device device) {
  return device == symbolic::Device::kCPU ? "cpu" : symbolic::DeviceName(device);
}

std::string Location(const ModelDiagnostic &d) {
  std::string out = Join(d.graph_path, "/");
  if (!d.node.empty())
    out += ": " + d.node + (d.op_type.empty() ? "" : " (" + d.op_type + ")");
  return out;
}

std::string Gain(const ModelDiagnostic &d) {
  std::string out;
  if (d.gain_bytes > 0)
    out += std::to_string(d.gain_bytes) + " bytes";
  if (d.gain_copies > 0)
    out += (out.empty() ? "" : ", ") + std::to_string(d.gain_copies) + " copy avoided";
  return out;
}

std::string ActionLabel(const DiagnosticAction &action) {
  std::string out = action.suggestion;
  std::vector<std::string> details;
  if (action.matches > 0)
    details.push_back(std::to_string(action.matches) + " matches");
  else if (action.count > 1)
    details.push_back(std::to_string(action.count) + " occurrences");
  if (action.gain_bytes > 0)
    details.push_back("-" + std::to_string(action.gain_bytes) + " bytes");
  if (action.gain_copies > 0)
    details.push_back("-" + std::to_string(action.gain_copies) + " copy");
  if (!details.empty())
    out += " (" + Join(details, ", ") + ")";
  return out;
}

int64_t AddGain(int64_t total, int64_t gain) {
  const auto max = std::numeric_limits<int64_t>::max();
  return gain > max - total ? max : total + gain;
}

// Groups the diagnostics by check, keeping the order of the check table.
std::vector<std::pair<std::string, std::vector<const ModelDiagnostic *>>>
GroupByCheck(const std::vector<ModelDiagnostic> &diagnostics) {
  std::vector<std::pair<std::string, std::vector<const ModelDiagnostic *>>> groups;
  for (const auto &entry : CheckTable()) {
    std::vector<const ModelDiagnostic *> items;
    for (const auto &d : diagnostics)
      if (d.check == entry.name)
        items.push_back(&d);
    if (!items.empty())
      groups.emplace_back(entry.name, std::move(items));
  }
  return groups;
}

std::string RenderText(const ModelDiagnosticReport &report, std::size_t max_items, bool markdown) {
  std::ostringstream out;
  const std::string h1 = markdown ? "# " : "";
  const std::string h2 = markdown ? "## " : "";
  const std::string h3 = markdown ? "### " : "";
  const std::string bullet = markdown ? "- " : "  ";
  const auto &m = report.model;
  out << h1 << "Model diagnostic" << (m.path.empty() ? "" : ": " + m.path) << "\n\n";
  out << h2 << "Header\n";
  out << bullet << "nodes: " << m.nodes << ", initializers: " << m.initializers
      << ", functions: " << m.functions << ", subgraphs: " << m.subgraphs << "\n";
  out << bullet << "initializer bytes: " << m.initializer_bytes << "\n";
  out << bullet << "device: " << DeviceLabel(report.options.device) << "\n";
  if (!report.options.dims.empty()) {
    out << bullet << "dims:";
    for (const auto &dim : report.options.dims)
      out << " " << dim.first << "=" << dim.second;
    out << "\n";
  }
  for (const auto &timing : report.check_time_ns)
    out << bullet << "time " << timing.first << ": " << timing.second / 1000 << " us\n";
  out << "\n" << h2 << "Summary\n";
  for (const auto &count : report.CountBySeverity())
    out << bullet << count.first << ": " << count.second << "\n";
  for (const auto &count : report.CountByCheck())
    out << bullet << count.first << ": " << count.second << "\n";
  out << bullet << "estimated gains are per action and may overlap\n";
  out << "\n" << h2 << "Ranking\n";
  const auto actions = report.Actions();
  if (actions.empty())
    out << bullet << "none\n";
  std::size_t rank = 0;
  for (const auto &action : actions) {
    if (max_items > 0 && rank >= max_items)
      break;
    out << (markdown ? std::to_string(++rank) + ". " : "  " + std::to_string(++rank) + ". ")
        << ActionLabel(action) << "\n";
  }
  out << "\n" << h2 << "Details\n";
  for (const auto &group : GroupByCheck(report.diagnostics)) {
    out << "\n" << h3 << group.first << " (" << group.second.size() << ")\n";
    std::size_t shown = 0;
    for (const ModelDiagnostic *d : group.second) {
      if (max_items > 0 && shown++ >= max_items) {
        out << bullet << "... " << group.second.size() - max_items << " more\n";
        break;
      }
      out << bullet << "[" << SeverityName(d->severity) << "] " << Location(*d) << ": "
          << d->message << "\n";
      if (!d->values.empty())
        out << bullet << "  values: " << Join(d->values, ", ") << "\n";
      if (!d->suggestion.empty())
        out << bullet << "  suggestion: " << d->suggestion << "\n";
      if (!Gain(*d).empty())
        out << bullet << "  gain: " << Gain(*d) << "\n";
    }
  }
  out << "\n" << h2 << "Skipped\n";
  if (report.skipped.empty())
    out << bullet << "none\n";
  for (const auto &skipped : report.skipped)
    out << bullet << skipped.check << ": " << skipped.reason << "\n";
  return out.str();
}

} // namespace

std::map<std::string, int64_t> ModelDiagnosticReport::CountBySeverity() const {
  std::map<std::string, int64_t> counts = {{"error", 0}, {"warning", 0}, {"info", 0}};
  for (const auto &d : diagnostics)
    ++counts[SeverityName(d.severity)];
  return counts;
}

std::map<std::string, int64_t> ModelDiagnosticReport::CountByCheck() const {
  std::map<std::string, int64_t> counts;
  for (const auto &d : diagnostics)
    ++counts[d.check];
  return counts;
}

bool ModelDiagnosticReport::Reaches(ModelDiagnostic::Severity severity) const {
  return std::any_of(diagnostics.begin(), diagnostics.end(),
                     [&](const ModelDiagnostic &d) { return d.severity >= severity; });
}

void ModelDiagnosticReport::FilterMinSeverity(ModelDiagnostic::Severity severity) {
  diagnostics.erase(std::remove_if(diagnostics.begin(), diagnostics.end(),
                                   [&](const ModelDiagnostic &d) { return d.severity < severity; }),
                    diagnostics.end());
}

std::vector<DiagnosticAction> ModelDiagnosticReport::Actions() const {
  std::vector<DiagnosticAction> actions;
  std::map<std::pair<std::string, std::string>, std::size_t> index;
  for (const auto &d : diagnostics) {
    if (d.suggestion.empty())
      continue;
    const auto key = std::make_pair(d.check, d.suggestion);
    auto found = index.find(key);
    if (found == index.end()) {
      found = index.emplace(key, actions.size()).first;
      DiagnosticAction action;
      action.check = d.check;
      action.suggestion = d.suggestion;
      actions.push_back(std::move(action));
    }
    DiagnosticAction &action = actions[found->second];
    ++action.count;
    action.matches += d.matches;
    action.gain_bytes = AddGain(action.gain_bytes, d.gain_bytes);
    action.gain_copies = AddGain(action.gain_copies, d.gain_copies);
  }
  std::stable_sort(actions.begin(), actions.end(),
                   [](const DiagnosticAction &a, const DiagnosticAction &b) {
                     if (a.gain_bytes != b.gain_bytes)
                       return a.gain_bytes > b.gain_bytes;
                     if (a.gain_copies != b.gain_copies)
                       return a.gain_copies > b.gain_copies;
                     if (a.matches != b.matches)
                       return a.matches > b.matches;
                     return a.count > b.count;
                   });
  return actions;
}

std::string ModelDiagnosticReport::ToText(std::size_t max_items) const {
  return RenderText(*this, max_items, false);
}

std::string ModelDiagnosticReport::ToMarkdown(std::size_t max_items) const {
  return RenderText(*this, max_items, true);
}

std::string ModelDiagnosticReport::ToJson() const {
  std::ostringstream out;
  out << "{\n  \"schema_version\": " << kModelDiagnosticSchemaVersion << ",\n";
  out << "  \"model\": {\"path\": " << JsonString(model.path) << ", \"nodes\": " << model.nodes
      << ", \"initializers\": " << model.initializers << ", \"functions\": " << model.functions
      << ", \"subgraphs\": " << model.subgraphs
      << ", \"initializer_bytes\": " << model.initializer_bytes << ", \"opsets\": {";
  bool first = true;
  for (const auto &opset : model.opsets) {
    out << (first ? "" : ", ") << JsonString(opset.first) << ": " << opset.second;
    first = false;
  }
  out << "}},\n";
  out << "  \"options\": {\"device\": " << JsonString(DeviceLabel(options.device))
      << ", \"patterns\": " << JsonStrings(options.patterns) << ", \"checks\": "
      << JsonStrings(std::vector<std::string>(options.checks.begin(), options.checks.end()))
      << ", \"dims\": {";
  first = true;
  for (const auto &dim : options.dims) {
    out << (first ? "" : ", ") << JsonString(dim.first) << ": " << dim.second;
    first = false;
  }
  out << "}},\n";
  out << "  \"check_time_ns\": {";
  first = true;
  for (const auto &timing : check_time_ns) {
    out << (first ? "" : ", ") << JsonString(timing.first) << ": " << timing.second;
    first = false;
  }
  out << "},\n";
  out << "  \"summary\": {\"by_severity\": {";
  first = true;
  for (const auto &count : CountBySeverity()) {
    out << (first ? "" : ", ") << JsonString(count.first) << ": " << count.second;
    first = false;
  }
  out << "}, \"by_check\": {";
  first = true;
  for (const auto &count : CountByCheck()) {
    out << (first ? "" : ", ") << JsonString(count.first) << ": " << count.second;
    first = false;
  }
  out << "}, \"gains_are_additive\": false},\n";
  out << "  \"actions\": [";
  first = true;
  for (const auto &action : Actions()) {
    out << (first ? "\n    " : ",\n    ") << "{\"check\": " << JsonString(action.check)
        << ", \"suggestion\": " << JsonString(action.suggestion) << ", \"count\": " << action.count
        << ", \"matches\": " << action.matches << ", \"gain\": {\"bytes\": " << action.gain_bytes
        << ", \"copies_avoided\": " << action.gain_copies << "}}";
    first = false;
  }
  out << (first ? "" : "\n  ") << "],\n";
  out << "  \"diagnostics\": [";
  first = true;
  for (const auto &d : diagnostics) {
    out << (first ? "\n    " : ",\n    ") << "{\"check\": " << JsonString(d.check)
        << ", \"severity\": " << JsonString(SeverityName(d.severity))
        << ", \"graph_path\": " << JsonStrings(d.graph_path) << ", \"node\": " << JsonString(d.node)
        << ", \"op_type\": " << JsonString(d.op_type) << ", \"values\": " << JsonStrings(d.values)
        << ", \"message\": " << JsonString(d.message)
        << ", \"suggestion\": " << JsonString(d.suggestion) << ", \"matches\": " << d.matches
        << ", \"gain\": {\"bytes\": " << d.gain_bytes << ", \"copies_avoided\": " << d.gain_copies
        << "}}";
    first = false;
  }
  out << (first ? "" : "\n  ") << "],\n";
  out << "  \"skipped\": [";
  first = true;
  for (const auto &entry : skipped) {
    out << (first ? "" : ", ") << "{\"check\": " << JsonString(entry.check)
        << ", \"reason\": " << JsonString(entry.reason) << "}";
    first = false;
  }
  out << "]\n}\n";
  return out.str();
}

std::string ModelDiagnosticReport::ToHtml(std::size_t max_items) const {
  std::ostringstream out;
  out << "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>Model diagnostic</title>\n"
         "<style>body{font-family:sans-serif;margin:2em}table{border-collapse:collapse}"
         "th,td{border:1px solid #ccc;padding:4px 8px;text-align:left}th{cursor:pointer;"
         "background:#eee}.error{color:#b00}.warning{color:#a60}</style>\n"
         "<script>function sortTable(t,c){var r=Array.from(t.tBodies[0].rows);var a=t.dataset.asc"
         "!=c;r.sort(function(x,y){var u=x.cells[c].textContent,v=y.cells[c].textContent;var n="
         "parseFloat(u)-parseFloat(v);return(isNaN(n)?u.localeCompare(v):n)*(a?1:-1)});t.dataset"
         ".asc=a?c:'';r.forEach(function(e){t.tBodies[0].appendChild(e)})}</script>\n"
         "</head><body>\n";
  out << "<h1>Model diagnostic" << (model.path.empty() ? "" : ": " + HtmlEscape(model.path))
      << "</h1>\n";
  out << "<h2>Header</h2><ul><li>nodes: " << model.nodes << ", initializers: " << model.initializers
      << ", functions: " << model.functions << ", subgraphs: " << model.subgraphs
      << "</li><li>device: " << HtmlEscape(DeviceLabel(options.device)) << "</li></ul>\n";
  out << "<h2>Summary</h2><ul>";
  for (const auto &count : CountBySeverity())
    out << "<li>" << count.first << ": " << count.second << "</li>";
  out << "<li>estimated gains are per action and may overlap</li></ul>\n";
  out << "<h2>Ranking</h2><ol>";
  std::size_t rank = 0;
  for (const auto &action : Actions()) {
    if (max_items > 0 && rank++ >= max_items)
      break;
    out << "<li>" << HtmlEscape(ActionLabel(action)) << "</li>";
  }
  out << "</ol>\n<h2>Details</h2>\n";
  for (const auto &group : GroupByCheck(diagnostics)) {
    out << "<h3>" << group.first << " (" << group.second.size()
        << ")</h3>\n<table onclick=\"\"><thead><tr>";
    const char *columns[] = {"severity", "location", "values", "message", "suggestion", "gain"};
    for (int c = 0; c < 6; ++c)
      out << "<th onclick=\"sortTable(this.closest('table')," << c << ")\">" << columns[c]
          << "</th>";
    out << "</tr></thead><tbody>\n";
    std::size_t shown = 0;
    for (const ModelDiagnostic *d : group.second) {
      if (max_items > 0 && shown++ >= max_items)
        break;
      out << "<tr><td class=\"" << SeverityName(d->severity) << "\">" << SeverityName(d->severity)
          << "</td><td>" << HtmlEscape(Location(*d)) << "</td><td>"
          << HtmlEscape(Join(d->values, ", ")) << "</td><td>" << HtmlEscape(d->message)
          << "</td><td>" << HtmlEscape(d->suggestion) << "</td><td>" << HtmlEscape(Gain(*d))
          << "</td></tr>\n";
    }
    out << "</tbody></table>\n";
  }
  out << "<h2>Skipped</h2><ul>";
  for (const auto &entry : skipped)
    out << "<li>" << HtmlEscape(entry.check) << ": " << HtmlEscape(entry.reason) << "</li>";
  out << "</ul>\n</body></html>\n";
  return out.str();
}

} // namespace ONNX_LIGHT_NAMESPACE::core::builder
