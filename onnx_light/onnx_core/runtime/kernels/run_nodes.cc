// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/runtime/kernels/run_nodes.h"
#include "onnx_core/runtime/quantization.h"

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "onnx_core/compute/inplace_reuse.h"
#include "onnx_core/runtime/kernels/controlflow/include_controlflow_kernels.h"
#include "onnx_core/runtime/kernels/kernel_dispatch_table.h"
#include "onnx_core/runtime/kernels/node_helpers.h"
#include "onnx_core/runtime/kernels/run_nodes_internal.h"
#include "onnx_core/runtime/runtime_session.h"
#include "onnx_core/shapes/shapes_context.h"
#include "onnx_light_helpers.h"
#include "onnx_light_logger.h"
#include "onnx_proto/onnx_helper.h"
#include "onnx_proto/onnx_verify.h"

namespace ONNX_LIGHT_NAMESPACE::core::runtime {

namespace {

std::unordered_set<std::string>
CapturedImmutableInputs(const GraphProto &graph,
                        const std::unordered_set<std::string> &immutable_inputs) {
  auto captured = immutable_inputs;
  for (const auto &input : graph.input())
    captured.erase(input.name());
  for (const auto &initializer : graph.initializer())
    captured.erase(initializer.name());
  for (const auto &node : graph.node())
    for (const auto &output : node.output())
      captured.erase(output);
  return captured;
}

int64_t ParseInt64Scalar(const Tensor &t, const std::string &where) {
  EXT_ENFORCE_INVALID(!(t.data_type != DataType::INT64 || t.element_count() != 1),
                      "RunNode: ", where, " must be an INT64 scalar.");
  return t.AsInt64()[0];
}

bool ParseBoolScalar(const Tensor &t, const std::string &where) {
  EXT_ENFORCE_INVALID(!(t.data_type != DataType::BOOL || t.element_count() != 1),
                      "RunNode: ", where, " must be a BOOL scalar.");
  return t.AsBool()[0] != 0;
}

class ScopedNodeValueSlots {
public:
  ScopedNodeValueSlots(RuntimeContext &rt, const std::vector<uint32_t> *inputs,
                       const std::vector<uint32_t> *outputs)
      : rt_(rt), inputs_(rt.current_input_slots()), outputs_(rt.current_output_slots()),
        session_(rt.dispatch_session()), roles_(rt.prepared_output_roles()) {
    rt_.SetCurrentNodeValueSlots(inputs, outputs);
    rt_.SetPreparedOutputRoles(nullptr);
  }

  ~ScopedNodeValueSlots() {
    rt_.SetCurrentNodeValueSlots(inputs_, outputs_, session_);
    rt_.SetPreparedOutputRoles(roles_);
  }

  ScopedNodeValueSlots(const ScopedNodeValueSlots &) = delete;
  ScopedNodeValueSlots &operator=(const ScopedNodeValueSlots &) = delete;

private:
  RuntimeContext &rt_;
  const std::vector<uint32_t> *inputs_;
  const std::vector<uint32_t> *outputs_;
  const RuntimeSession *session_;
  const std::vector<bool> *roles_;
};

class ScopedNestedSessionState {
public:
  ScopedNestedSessionState(RuntimeContext &rt, std::optional<std::string> attr_name)
      : rt_(rt), node_index_(rt.current_node_index()),
        subgraph_node_index_(rt.current_subgraph_node_index()),
        subgraph_attr_name_(rt.current_subgraph_attr_name()),
        release_intermediates_(rt.release_intermediates()), input_slots_(rt.current_input_slots()),
        output_slots_(rt.current_output_slots()), dispatch_session_(rt.dispatch_session()),
        output_slot_io_roles_(rt.prepared_output_roles()), allocator_(rt.allocator()),
        execution_allocator_(rt.execution_allocator()) {
    if (attr_name.has_value()) {
      rt_.set_current_subgraph(node_index_, *attr_name);
    }
    rt_.set_release_intermediates(true);
  }

  ~ScopedNestedSessionState() {
    rt_.set_release_intermediates(release_intermediates_);
    rt_.set_current_node_index(node_index_);
    rt_.set_current_subgraph(subgraph_node_index_, subgraph_attr_name_);
    rt_.SetCurrentNodeValueSlots(input_slots_, output_slots_, dispatch_session_);
    rt_.SetPreparedOutputRoles(output_slot_io_roles_);
    RawBufferAllocator *allocator =
        rt_.execution_allocator() == execution_allocator_ ? allocator_ : rt_.execution_allocator();
    if (allocator != nullptr)
      rt_.SetActiveAllocator(allocator);
  }

private:
  RuntimeContext &rt_;
  int64_t node_index_;
  int64_t subgraph_node_index_;
  std::string subgraph_attr_name_;
  bool release_intermediates_;
  const std::vector<uint32_t> *input_slots_;
  const std::vector<uint32_t> *output_slots_;
  const RuntimeSession *dispatch_session_;
  const std::vector<bool> *output_slot_io_roles_;
  RawBufferAllocator *allocator_;
  RawBufferAllocator *execution_allocator_;
};

class ScopedRuntimeValues {
public:
  ScopedRuntimeValues(RuntimeContext &rt, RuntimeContext &local_values)
      : rt_(rt), local_values_(local_values) {
    rt_.SwapValues(local_values_);
  }
  ~ScopedRuntimeValues() { Restore(); }

  ScopedRuntimeValues(const ScopedRuntimeValues &) = delete;
  ScopedRuntimeValues &operator=(const ScopedRuntimeValues &) = delete;

  void Restore() noexcept {
    if (!active_)
      return;
    rt_.SwapValues(local_values_);
    local_values_.ResetInvocation();
    active_ = false;
  }

private:
  RuntimeContext &rt_;
  RuntimeContext &local_values_;
  bool active_ = true;
};

class ScopedRuntimeBindings {
public:
  explicit ScopedRuntimeBindings(RuntimeContext &rt) : rt_(rt) {}
  ~ScopedRuntimeBindings() { Restore(); }

  ScopedRuntimeBindings(const ScopedRuntimeBindings &) = delete;
  ScopedRuntimeBindings &operator=(const ScopedRuntimeBindings &) = delete;

  void Restore() {
    for (auto &[slot, value] : saved_) {
      rt_.Remove(slot);
      rt_.RestoreSlot(slot, std::move(value));
    }
    saved_.clear();
  }

  void Shadow(uint32_t slot) {
    if (slot == RuntimeContext::kMissingSlot)
      return;
    auto [saved, inserted] = saved_.try_emplace(slot);
    if (inserted)
      saved->second = rt_.TakeSlot(slot);
  }

  void Bind(uint32_t slot, const Tensor &tensor) {
    if (rt_.Find<Tensor>(slot) == &tensor) {
      return;
    }
    Tensor view = tensor.BorrowView();
    Shadow(slot);
    rt_.Put(slot, std::move(view), RuntimeEventKind::kInput);
  }

  void Bind(uint32_t slot, Sequence &&sequence) {
    Shadow(slot);
    rt_.PutSequence(slot, std::move(sequence));
  }

  void Bind(uint32_t slot, const RuntimeValue &value) {
    Shadow(slot);
    rt_.PutValue(slot, value.BorrowView(), RuntimeEventKind::kInput);
  }

  void Bind(uint32_t slot, Map &&map) {
    Shadow(slot);
    rt_.PutMap(slot, std::move(map));
  }

private:
  RuntimeContext &rt_;
  std::unordered_map<uint32_t, RuntimeContext::SlotValue> saved_;
};

template <class T> T TakeOutput(RuntimeContext &rt, uint32_t slot, const char *description) {
  EXT_ENFORCE_INVALID(rt.Find<T>(slot) != nullptr, "RunNode: ", description, " '",
                      rt.ValueName(slot), "' was not produced.");
  return std::get<T>(rt.TakeSlot(slot));
}

Tensor CopySubgraphTensor(const Tensor &tensor) {
  return tensor.is_device_resident() ? tensor.BorrowView() : tensor.ToOwned();
}

int64_t CheckedMulInt64(int64_t a, int64_t b, const std::string &where) {
  EXT_ENFORCE_INVALID(!(a < 0 || b < 0), "RunNode: ", where, " encountered a negative dimension (",
                      a, ", ", b, ").");
  EXT_ENFORCE_INVALID(!(a != 0 && b > std::numeric_limits<int64_t>::max() / a), "RunNode: ", where,
                      " overflows INT64 shape arithmetic.");
  return a * b;
}

} // namespace

namespace {

// Builds the canonical "<domain>:<op_type>:<overload>" key used to
// look up model-local FunctionProto definitions in
// ``RuntimeContext::functions``. The default ONNX domain (empty
// ``NodeProto::domain``) is normalised to ``ai.onnx``.
std::string FunctionLookupKey(const std::string &domain, const std::string &op_type,
                              const std::string &overload) {
  return ONNX_LIGHT_NAMESPACE::NormaliseDomain(domain) + ":" + op_type + ":" + overload;
}

template <class NameCollection> std::string FormatNameList(const NameCollection &names) {
  std::ostringstream oss;
  for (size_t i = 0; i < names.size(); ++i) {
    if (i > 0) {
      oss << ", ";
    }
    oss << names[i];
  }
  return oss.str();
}

} // namespace

int64_t ResolveAxis(int64_t axis, size_t rank, const std::string &op_name) {
  int64_t a = axis;
  const int64_t r = static_cast<int64_t>(rank);
  if (a < 0) {
    a += r;
  }
  EXT_ENFORCE_INVALID(!(a < 0 || a >= r), "RunNode: op '", op_name, "' axis is out of range.");
  return a;
}

Tensor MakeInt64Scalar(int64_t v, RawBufferAllocator *allocator) {
  return Tensor::FromInt64({}, {v}, allocator);
}

Tensor MakeBoolScalar(bool v, RawBufferAllocator *allocator) {
  return Tensor::FromBool({}, {static_cast<uint8_t>(v ? 1 : 0)}, allocator);
}

Tensor SliceTensorAlongAxis(const Tensor &t, int64_t axis, int64_t index,
                            const std::string &op_name) {
  EXT_ENFORCE_INVALID(!(t.shape.empty()), "RunNode: op '", op_name,
                      "' cannot slice a rank-0 scan input.");
  const int64_t dim = t.shape[static_cast<size_t>(axis)];
  EXT_ENFORCE_INVALID(!(index < 0 || index >= dim), "RunNode: op '", op_name,
                      "' scan index is out of range.");
  std::vector<int64_t> out_shape;
  out_shape.reserve(t.shape.size() - 1);
  for (size_t i = 0; i < t.shape.size(); ++i) {
    if (static_cast<int64_t>(i) != axis) {
      out_shape.push_back(t.shape[i]);
    }
  }

  const int64_t outer = t.shape.product(0, static_cast<size_t>(axis), op_name);
  const int64_t inner = t.shape.product(static_cast<size_t>(axis) + 1, t.shape.size(), op_name);
  const size_t elem_bytes = t.element_size();
  const int64_t elements_per_slice = CheckedMulInt64(outer, inner, op_name);
  EXT_ENFORCE_INVALID(!(inner > 0 && static_cast<uint64_t>(inner) >
                                         std::numeric_limits<size_t>::max() / elem_bytes),
                      "RunNode: op '", op_name, "' exceeds addressable buffer size.");
  const size_t inner_bytes = static_cast<size_t>(inner) * elem_bytes;
  EXT_ENFORCE_INVALID(
      !(elements_per_slice > 0 && static_cast<uint64_t>(elements_per_slice) >
                                      std::numeric_limits<size_t>::max() / elem_bytes),
      "RunNode: op '", op_name, "' exceeds addressable buffer size.");
  const size_t out_n_bytes = static_cast<size_t>(elements_per_slice) * elem_bytes;
  Tensor out = MakeOutputTensor(t.data_type, out_shape, out_n_bytes,
                                t.has_allocation() ? t.allocation_owner() : nullptr);

  for (int64_t o = 0; o < outer; ++o) {
    const size_t src_offset = static_cast<size_t>((o * dim + index) * inner) * elem_bytes;
    const size_t dst_offset = static_cast<size_t>(o * inner) * elem_bytes;
    if (inner_bytes > 0) {
      std::memcpy(out.mutable_bytes() + dst_offset, t.bytes() + src_offset, inner_bytes);
    }
  }

  return out;
}

SubgraphSession::SubgraphSession(const GraphProto &graph, const OpsetImports *opset_imports,
                                 std::shared_ptr<ValueStore> value_store,
                                 std::unordered_set<std::string> immutable_inputs,
                                 const FunctionMap *model_functions, const DimRanges &outer_ranges)
    : RuntimeSession(graph, opset_imports, 0, std::move(value_store), std::move(immutable_inputs),
                     model_functions, outer_ranges) {
  SetNestedExecution();
  input_names_.reserve(graph.input().size());
  for (const auto &input : graph.input())
    input_names_.push_back(input.name());
  const auto &outs = graph.output();
  output_names_.reserve(outs.size());
  for (size_t i = 0; i < outs.size(); ++i) {
    const std::string out_name = outs[i].name();
    EXT_ENFORCE_INVALID(!(out_name.empty()), "RunNode: a subgraph output has an empty name.");
    output_names_.push_back(out_name);
  }
  for (const NodeProto &node : graph.node()) {
    for (const std::string &name : node.output()) {
      if (!name.empty())
        local_names_.push_back(name);
    }
  }
  for (const auto &initializer : graph.initializer())
    local_names_.push_back(initializer.name());
  for (const auto &initializer : graph.extended_initializer()) {
    if (initializer.has_value())
      local_names_.push_back(initializer.name());
  }
  std::unordered_set<std::string> locals(local_names_.begin(), local_names_.end());
  std::unordered_set<std::string> seen;
  take_outputs_.resize(output_names_.size());
  for (size_t i = output_names_.size(); i > 0; --i) {
    const auto &name = output_names_[i - 1];
    take_outputs_[i - 1] = locals.contains(name) && seen.insert(name).second;
  }
}

void SubgraphSession::RunChild(std::vector<RuntimeContext::SlotValue> inputs, RuntimeContext &rt,
                               const std::function<void()> &consume_outputs,
                               const std::string &attr_name) {
  EXT_ENFORCE_INVALID(inputs.size() <= input_names_.size(), "RunNode: subgraph '", attr_name,
                      "' received ", inputs.size(), " input(s), but declares only ",
                      input_names_.size(), ".");
  ScopedNestedSessionState nested_state(rt, attr_name);
  ScopedRuntimeBindings scoped_bindings(rt);
  BindInvocationSlots(rt);
  if (binding_directory_identity_ != rt.value_directory_identity()) {
    input_slots_.clear();
    for (const auto &name : input_names_)
      input_slots_.push_back(InvocationSlot(name));
    local_slots_.clear();
    for (const auto &name : local_names_)
      local_slots_.push_back(InvocationSlot(name));
    binding_directory_identity_ = rt.value_directory_identity();
  }
  for (auto slot : local_slots_)
    scoped_bindings.Shadow(slot);
  for (auto slot : input_slots_)
    scoped_bindings.Shadow(slot);
  for (size_t i = 0; i < inputs.size(); ++i) {
    auto &input = inputs[i];
    if (auto *tensor = std::get_if<Tensor>(&input)) {
      scoped_bindings.Bind(input_slots_[i], *tensor);
    } else if (auto *sequence = std::get_if<Sequence>(&input)) {
      scoped_bindings.Bind(input_slots_[i], std::move(*sequence));
    } else {
      EXT_ENFORCE_INVALID(std::holds_alternative<std::monostate>(input), "RunNode: subgraph '",
                          attr_name, "' input ", i, " must be a tensor or a sequence.");
    }
  }
  RuntimeSession::Run(rt);
  consume_outputs();
}

void SubgraphSession::RunChild(Tensors inputs, RuntimeContext &rt,
                               const std::function<void()> &consume_outputs,
                               const std::string &attr_name) {
  std::vector<RuntimeContext::SlotValue> values;
  values.reserve(inputs.size());
  for (auto &tensor : inputs)
    values.emplace_back(std::move(tensor));
  RunChild(std::move(values), rt, consume_outputs, attr_name);
}

void SubgraphSession::RouteOutputsToCaller(const RuntimeContext &rt, size_t first_output,
                                           size_t count) {
  std::vector<bool> io_outputs;
  if (rt.io_allocator() != nullptr && !rt.device_arena()) {
    const std::vector<bool> &roles = rt.output_slot_io_roles();
    for (size_t i = 0; i < count && i < roles.size() && first_output + i < output_names_.size();
         ++i) {
      if (roles[i] && take_outputs_[first_output + i]) {
        io_outputs.resize(output_names_.size());
        io_outputs[first_output + i] = true;
      }
    }
  }
  RouteNestedOutputsToIO(std::move(io_outputs));
}

Tensors SubgraphSession::Run(Tensors inputs, RuntimeContext &rt, const std::string &attr_name) {
  Tensors outputs;
  outputs.reserve(output_names_.size());
  RunChild(
      std::move(inputs), rt,
      [&]() {
        for (size_t i = 0; i < output_names_.size(); ++i) {
          const auto slot = ChildOutputSlot(i);
          if (!CanTakeOutput(i)) {
            outputs.push_back(CopySubgraphTensor(rt.GetTensor(slot)));
          } else {
            Tensor output = TakeOutput<Tensor>(rt, slot, "subgraph output");
            // Borrowed outputs may alias bindings that RunChild destroys before returning.
            outputs.push_back(output.is_borrowed() ||
                                      output.data_type == static_cast<int32_t>(DataType::STRING)
                                  ? output.ToOwned()
                                  : std::move(output));
          }
        }
      },
      attr_name);
  return outputs;
}

namespace {

void PropagateOutputsToCaller(const NodeProto &node, Tensors &&outputs, RuntimeContext &rt) {
  EXT_ENFORCE_INVALID(outputs.size() == static_cast<std::size_t>(node.output_size()),
                      "RunNode: op '", node.op_type(), "' produced ", outputs.size(),
                      " output(s), node declares ", node.output_size(), ".");
  for (size_t i = 0; i < outputs.size(); ++i) {
    const std::string caller_name = node.output(i);
    if (caller_name.empty()) {
      continue;
    }
    Tensor t = std::move(outputs[i]);
    rt.Put(OutputValueSlot(node, i, rt), std::move(t), RuntimeEventKind::kOutput);
  }
}

void RunIfNode(const NodeProto &node, RuntimeContext &rt, SubgraphSession &then_session,
               SubgraphSession &else_session) {
  RequireInputCount(node, 1);

  const Tensor &cond = GetInput(node, 0, rt);
  EXT_ENFORCE_INVALID(cond.data_type == DataType::BOOL, "RunNode: If input 'cond' must be BOOL.");
  EXT_ENFORCE_INVALID(cond.element_count() == 1,
                      "RunNode: If input 'cond' must contain a single element.");

  const GraphProto &then_branch = GetRequiredGraphAttribute(node, "then_branch");
  const GraphProto &else_branch = GetRequiredGraphAttribute(node, "else_branch");
  EXT_ENFORCE_INVALID(
      then_branch.output_size() == else_branch.output_size(),
      "RunNode: If 'then_branch' and 'else_branch' must declare the same number of outputs.");
  EXT_ENFORCE_INVALID(node.output_size() == then_branch.output_size(),
                      "RunNode: If node output count does not match branch output count.");

  const bool taken = cond.bytes()[0] != 0;
  const GraphProto &branch = taken ? then_branch : else_branch;
  const std::string branch_attr = taken ? "then_branch" : "else_branch";
  SubgraphSession &session = taken ? then_session : else_session;
  std::vector<RuntimeContext::SlotValue> results(branch.output_size());
  session.RunChild(
      Tensors{}, rt,
      [&]() {
        for (int i = 0; i < branch.output_size(); ++i) {
          const auto slot = session.ChildOutputSlot(i);
          const bool take = session.CanTakeOutput(i);
          if (node.output(i).empty())
            continue;
          if (const auto *sequence = rt.Find<Sequence>(slot)) {
            results[i] = take ? TakeOutput<Sequence>(rt, slot, "If sequence output")
                              : CopySequencePreservingDeviceStorage(*sequence);
          } else if (const auto *value = rt.Find<RuntimeValue>(slot)) {
            results[i] = take ? TakeOutput<RuntimeValue>(rt, slot, "If runtime value output")
                              : value->CopyPreservingDeviceStorage();
          } else if (const auto *map = rt.Find<Map>(slot)) {
            results[i] = take ? TakeOutput<Map>(rt, slot, "If map output")
                              : Map(CopySubgraphTensor(map->keys), CopySubgraphTensor(map->values));
          } else {
            Tensor tensor = take ? TakeOutput<Tensor>(rt, slot, "If subgraph output")
                                 : CopyTensorPreservingDeviceStorage(rt.GetTensor(slot));
            // Persistent outputs can retain initializer storage from the model.
            if (tensor.is_borrowed() && tensor.borrowed_owner().use_count() == 0 &&
                !(tensor.is_initializer_view() && rt.retains_output(OutputValueSlot(node, i, rt))))
              tensor = tensor.ToOwned();
            results[i] = std::move(tensor);
          }
        }
      },
      branch_attr);
  for (int i = 0; i < node.output_size(); ++i) {
    if (node.output(i).empty())
      continue;
    const auto slot = OutputValueSlot(node, i, rt);
    auto &result = results[i];
    if (auto *tensor = std::get_if<Tensor>(&result))
      rt.Put(slot, std::move(*tensor), RuntimeEventKind::kOutput);
    else if (auto *sequence = std::get_if<Sequence>(&result))
      rt.PutSequence(slot, std::move(*sequence));
    else if (auto *value = std::get_if<RuntimeValue>(&result))
      rt.PutValue(slot, std::move(*value));
    else if (auto *map = std::get_if<Map>(&result))
      rt.PutMap(slot, std::move(*map));
  }
}

// Runs ``body`` as a Loop iteration body where loop-carried state may
// contain sequence-typed values in addition to tensors. Used by
// :func:`RunLoopNode` to support the ``test_cc_loop13_seq``-style case
// (``SequenceEmpty`` -> ``Loop`` with a sequence-typed loop-carried
// state). The orchestration is performed directly here because
// :class:`Loop` only operates on tensor state.
void RunLoopWithSequenceState(const NodeProto &node, const GraphProto &body, const Tensor &m_tensor,
                              const Tensor &cond_tensor, const std::vector<bool> &is_seq_state,
                              Tensors tensor_state, Sequences sequence_state, std::size_t k,
                              RuntimeContext &rt, SubgraphSession &body_session) {
  const std::size_t n = is_seq_state.size();

  int64_t max_trip = std::numeric_limits<int64_t>::max();
  if (m_tensor.data_type != DataType::UNDEFINED) {
    max_trip = ParseInt64Scalar(m_tensor, "Loop input 'M'");
    EXT_ENFORCE_INVALID(!(max_trip < 0), "RunNode: Loop input 'M' must be non-negative.");
  }
  bool cond_value = true;
  if (cond_tensor.data_type != DataType::UNDEFINED) {
    cond_value = ParseBoolScalar(cond_tensor, "Loop input 'cond'");
  }

  std::vector<Tensors> scan_values(k);
  int64_t trip_count = 0;
  for (int64_t iter = 0; iter < max_trip && cond_value; ++iter) {
    std::vector<RuntimeContext::SlotValue> inputs;
    inputs.reserve(2 + n);
    inputs.emplace_back(MakeInt64Scalar(iter, rt.allocator()));
    inputs.emplace_back(MakeBoolScalar(cond_value, rt.allocator()));
    for (std::size_t i = 0; i < n; ++i) {
      if (is_seq_state[i])
        inputs.emplace_back(std::move(sequence_state[i]));
      else
        inputs.emplace_back(std::move(tensor_state[i]));
    }
    body_session.RunChild(
        std::move(inputs), rt,
        [&]() {
          cond_value = ParseBoolScalar(rt.GetTensor(body_session.ChildOutputSlot(0)),
                                       "RunNode: Loop body output 'cond_out'");

          for (std::size_t i = 0; i < n; ++i) {
            const auto slot = body_session.ChildOutputSlot(1 + i);
            const bool take = body_session.CanTakeOutput(1 + i);
            if (is_seq_state[i]) {
              sequence_state[i] = take ? TakeOutput<Sequence>(rt, slot, "Loop body sequence output")
                                       : CopySequencePreservingDeviceStorage(rt.GetSequence(slot));
              for (auto &tensor : sequence_state[i].values)
                if (tensor.is_borrowed() && tensor.borrowed_owner().use_count() == 0)
                  tensor = tensor.ToOwned();
            } else {
              auto tensor = take ? TakeOutput<Tensor>(rt, slot, "Loop body tensor output")
                                 : CopyTensorPreservingDeviceStorage(rt.GetTensor(slot));
              tensor_state[i] = tensor.is_borrowed() && tensor.borrowed_owner().use_count() == 0
                                    ? tensor.ToOwned()
                                    : std::move(tensor);
            }
          }
          for (std::size_t j = 0; j < k; ++j) {
            const auto slot = body_session.ChildOutputSlot(1 + n + j);
            scan_values[j].push_back(rt.GetTensor(slot).ToOwned());
          }
        },
        "body");
    ++trip_count;
  }

  // Propagate loop-carried outputs (sequence- or tensor-typed) to caller.
  for (std::size_t i = 0; i < n; ++i) {
    const std::string &caller_name = node.output(static_cast<int>(i));
    if (caller_name.empty()) {
      continue;
    }
    if (is_seq_state[i]) {
      rt.PutSequence(OutputValueSlot(node, i, rt), std::move(sequence_state[i]));
    } else {
      Tensor t = std::move(tensor_state[i]);
      rt.Put(OutputValueSlot(node, i, rt), std::move(t), RuntimeEventKind::kOutput);
    }
  }

  // Stack scan outputs along a new leading axis and propagate to caller.
  for (std::size_t j = 0; j < k; ++j) {
    const std::string &caller_name = node.output(static_cast<int>(n + j));
    if (caller_name.empty()) {
      continue;
    }
    const auto &row = scan_values[j];
    int32_t dtype = static_cast<int32_t>(DataType::UNDEFINED);
    std::vector<int64_t> base_shape;
    std::size_t elem_bytes = 0;
    if (!row.empty()) {
      const Tensor &first = row[0];
      dtype = first.data_type;
      base_shape = first.shape;
      elem_bytes = first.element_count() == 0 ? 0 : first.size_bytes() / first.element_count();
    }
    std::vector<int64_t> stacked_shape;
    stacked_shape.reserve(base_shape.size() + 1);
    stacked_shape.push_back(trip_count);
    stacked_shape.insert(stacked_shape.end(), base_shape.begin(), base_shape.end());

    RawByteBuffer stacked_data;
    if (trip_count > 0 && elem_bytes > 0 && row[0].size_bytes() > 0) {
      stacked_data.reserve(static_cast<std::size_t>(trip_count) * row[0].size_bytes());
      for (int64_t t = 0; t < trip_count; ++t) {
        const Tensor &it = row[static_cast<std::size_t>(t)];
        stacked_data.insert(stacked_data.end(), it.bytes(), it.bytes() + it.size_bytes());
      }
    }
    Tensor stacked = Tensor::FromRawBytes(dtype, std::move(stacked_shape), std::move(stacked_data));

    // When the loop runs zero iterations the kernel has no template to seed
    // dtype/shape from. Patch using the body's declared output value-info so
    // the downstream pipeline (ReferenceEvaluator, numpy conversion, ...)
    // sees a well-typed empty tensor of the expected element type and
    // per-iteration trailing shape.
    if (stacked.data_type == static_cast<int32_t>(DataType::UNDEFINED)) {
      const auto &vi = body.output(static_cast<int>(1 + n + j));
      if (vi.has_type() && vi.type().has_tensor_type()) {
        const auto &tt = vi.type().tensor_type();
        stacked.data_type = static_cast<int32_t>(tt.elem_type());
        std::vector<int64_t> per_iter_shape;
        if (tt.has_shape()) {
          per_iter_shape.reserve(tt.shape().dim().size());
          for (std::size_t d = 0; d < tt.shape().dim().size(); ++d) {
            const auto &dim = tt.shape().dim()[d];
            per_iter_shape.push_back(dim.has_dim_value() ? static_cast<int64_t>(dim.dim_value())
                                                         : 0);
          }
        }
        stacked.shape.assign(1, 0);
        stacked.shape.insert(stacked.shape.end(), per_iter_shape.begin(), per_iter_shape.end());
      }
    }
    rt.Put(OutputValueSlot(node, n + j, rt), std::move(stacked), RuntimeEventKind::kOutput);
  }
}

void RunLoopNode(const NodeProto &node, RuntimeContext &rt, SubgraphSession &body_session,
                 const KernelContext &kernel_context) {
  EXT_ENFORCE_INVALID(!(node.input_size() < 2),
                      "RunNode: op 'Loop' expects at least 2 inputs (M, cond).");
  const GraphProto &body = GetRequiredGraphAttribute(node, "body");

  Tensor m_tensor;
  if (!node.input(0).empty()) {
    m_tensor = GetInput(node, 0, rt).BorrowView();
  }
  Tensor cond_tensor;
  if (!node.input(1).empty()) {
    cond_tensor = GetInput(node, 1, rt).BorrowView();
  }

  // Classify each loop-carried input as either sequence-typed (looked up
  // in a sequence slot) or tensor-typed. When
  // any state slot is sequence-typed we route through a dispatcher-local
  // orchestrator since :class:`Loop` only operates on tensors.
  const std::size_t n_inputs = static_cast<std::size_t>(node.input_size() - 2);
  std::vector<bool> is_seq_state(n_inputs, false);
  Tensors tensor_state(n_inputs);
  Sequences sequence_state(n_inputs);
  bool any_sequence_state = false;
  for (std::size_t i = 0; i < n_inputs; ++i) {
    const int idx = static_cast<int>(2 + i);
    EXT_ENFORCE_INVALID(
        !(node.input(idx).empty()),
        "RunNode: Loop does not support empty placeholders in loop-carried inputs.");
    if (const auto *sequence = rt.Find<Sequence>(InputValueSlot(node, idx, rt))) {
      is_seq_state[i] = true;
      Tensors views;
      const Sequence &source = *sequence;
      views.reserve(source.values.size());
      for (const Tensor &tensor : source.values)
        views.push_back(tensor.ToOwned());
      sequence_state[i] = Sequence(source.elem_type, std::move(views));
      any_sequence_state = true;
    } else {
      tensor_state[i] = GetInput(node, idx, rt).BorrowView();
    }
  }

  EXT_ENFORCE_INVALID(!(body.input_size() < static_cast<int>(2 + n_inputs)),
                      "RunNode: Loop body graph does not declare enough inputs.");
  EXT_ENFORCE_INVALID(!(body.output_size() < static_cast<int>(1 + n_inputs)),
                      "RunNode: Loop body graph does not declare enough outputs.");
  const std::size_t k = body.output_size() - 1 - n_inputs;
  EXT_ENFORCE_INVALID(!(node.output_size() != static_cast<int>(n_inputs + k)),
                      "RunNode: Loop node output count does not match body outputs.");

  if (any_sequence_state) {
    RunLoopWithSequenceState(node, body, m_tensor, cond_tensor, is_seq_state,
                             std::move(tensor_state), std::move(sequence_state), k, rt,
                             body_session);
    return;
  }

  Tensors v_initial = std::move(tensor_state);

  Loop loop_kernel(kernel_context);
  Tensors outputs = loop_kernel(rt, body, body_session, m_tensor, cond_tensor, v_initial);
  PropagateOutputsToCaller(node, std::move(outputs), rt);
}

void RunScanNode(const NodeProto &node, RuntimeContext &rt, SubgraphSession &body_session,
                 int64_t opset_version) {
  const GraphProto &body = GetRequiredGraphAttribute(node, "body");
  const int64_t num_scan_inputs = GetAttributeIntOrDefault(node, "num_scan_inputs", 1);
  EXT_ENFORCE_INVALID(!(num_scan_inputs <= 0),
                      "RunNode: Scan attribute 'num_scan_inputs' must be positive.");

  // Scan-8 (opset versions [1, 8]) prepends an optional ``sequence_lens``
  // input and wraps every state / scan input/output in an outer batch
  // dimension. We detect it from the model's default-domain opset version
  // and, when active, skip the leading ``sequence_lens`` slot, run the
  // Scan-9+ kernel once per batch element, and stack the per-batch
  // outputs along a new leading axis.
  const bool is_scan8 = opset_version >= 1 && opset_version <= 8;
  const int scan8_offset = is_scan8 ? 1 : 0;

  EXT_ENFORCE_INVALID(
      !(node.input_size() < num_scan_inputs + scan8_offset),
      "RunNode: Scan does not have enough inputs for the declared num_scan_inputs.");

  const size_t n = static_cast<size_t>(node.input_size() - num_scan_inputs - scan8_offset);
  const size_t m = static_cast<size_t>(num_scan_inputs);
  EXT_ENFORCE_INVALID(!(body.input_size() < static_cast<int>(n + m)),
                      "RunNode: Scan body graph does not declare enough inputs.");
  EXT_ENFORCE_INVALID(!(body.output_size() < static_cast<int>(n)),
                      "RunNode: Scan body graph does not declare enough outputs.");
  const size_t k = body.output_size() - n;
  EXT_ENFORCE_INVALID(!(node.output_size() != static_cast<int>(n + k)),
                      "RunNode: Scan node output count does not match body outputs.");

  if (is_scan8 && !node.input(0).empty()) {
    // Per-batch sequence lengths are not yet supported; the only
    // exercised form (e.g. backend test ``test_scan_sum``) passes an
    // empty placeholder, meaning "use the full sequence length for
    // every batch element".
    EXT_THROW_INVALID(
        "RunNode: Scan opset 8 with a non-empty 'sequence_lens' input is not supported.");
  }

  Tensors initial_state;
  initial_state.reserve(n);
  for (size_t i = 0; i < n; ++i) {
    const int idx = static_cast<int>(scan8_offset + i);
    EXT_ENFORCE_INVALID(!(node.input(idx).empty()),
                        "RunNode: Scan does not support empty placeholders in state inputs.");
    initial_state.push_back(GetInput(node, idx, rt).BorrowView());
  }

  Tensors scan_inputs;
  scan_inputs.reserve(m);
  for (size_t i = 0; i < m; ++i) {
    const int idx = static_cast<int>(scan8_offset + n + i);
    EXT_ENFORCE_INVALID(!(node.input(idx).empty()),
                        "RunNode: Scan does not support empty placeholders in scan inputs.");
    scan_inputs.push_back(GetInput(node, idx, rt).BorrowView());
  }

  // Scan-8 attribute ``directions`` was split into
  // ``scan_input_directions`` / ``scan_output_directions`` (the latter
  // defaulting to all-forward) in Scan-9; ``scan_*_axes`` did not exist
  // (the scan axis was always 1 of the batched tensor, i.e. axis 0 of
  // each per-batch slice).
  std::vector<int64_t> scan_input_axes;
  std::vector<int64_t> scan_input_directions;
  std::vector<int64_t> scan_output_axes;
  std::vector<int64_t> scan_output_directions;
  if (is_scan8) {
    scan_input_directions = GetAttributeIntsOrDefault(node, "directions", {});
  } else {
    scan_input_axes = GetAttributeIntsOrDefault(node, "scan_input_axes", {});
    scan_input_directions = GetAttributeIntsOrDefault(node, "scan_input_directions", {});
    scan_output_axes = GetAttributeIntsOrDefault(node, "scan_output_axes", {});
    scan_output_directions = GetAttributeIntsOrDefault(node, "scan_output_directions", {});
  }

  // The Scan kernel now owns the iteration loop (including the body
  // subgraph evaluation): RunScanNode is reduced to validating the node
  // shape and forwarding inputs / attributes to the kernel.
  Scan scan_kernel(rt.kernel_ctx());
  if (!is_scan8) {
    Tensors outputs =
        scan_kernel(rt, body, body_session, initial_state, scan_inputs, scan_input_axes,
                    scan_input_directions, scan_output_axes, scan_output_directions);
    PropagateOutputsToCaller(node, std::move(outputs), rt);
    return;
  }

  // Scan-8: every state / scan input has a leading batch dim ``B`` and
  // all inputs must agree on it. Run the Scan-9 kernel once per batch
  // index on the batch-stripped slices and stack the resulting per-
  // batch outputs along a new leading axis.
  int64_t batch = -1;
  auto check_batch = [&](const Tensor &t) {
    EXT_ENFORCE_INVALID(!(t.shape.empty()),
                        "RunNode: Scan opset 8 requires inputs to have a leading batch dimension.");
    const int64_t b = t.shape[0];
    if (batch < 0) {
      batch = b;
    } else if (batch != b) {
      EXT_THROW_INVALID("RunNode: Scan opset 8 inputs must agree on the leading batch dimension.");
    }
  };
  for (const auto &t : initial_state) {
    check_batch(t);
  }
  for (const auto &t : scan_inputs) {
    check_batch(t);
  }
  if (batch < 0) {
    batch = 0;
  }

  // Slot ``o`` of ``per_output`` collects the per-batch tensors for the
  // ``o``-th Scan-9 output, in batch order; reusing the stacking-only
  // overload of ``Scan`` then concatenates them along a fresh
  // leading axis to recover the batch dimension.
  std::vector<Tensors> per_output(n + k);
  for (int64_t b = 0; b < batch; ++b) {
    Tensors batch_state;
    batch_state.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      batch_state.push_back(SliceTensorAlongAxis(initial_state[i], 0, b, "Scan"));
    }
    Tensors batch_scan;
    batch_scan.reserve(m);
    for (size_t i = 0; i < m; ++i) {
      batch_scan.push_back(SliceTensorAlongAxis(scan_inputs[i], 0, b, "Scan"));
    }
    Tensors batch_outputs =
        scan_kernel(rt, body, body_session, batch_state, batch_scan, /*scan_input_axes=*/{},
                    scan_input_directions, /*scan_output_axes=*/{},
                    /*scan_output_directions=*/{});
    EXT_ENFORCE_INVALID(
        batch_outputs.size() == n + k,
        "RunNode: Scan opset 8 inner Scan-9 call produced an unexpected output count.");
    for (size_t o = 0; o < n + k; ++o) {
      per_output[o].push_back(std::move(batch_outputs[o]));
    }
  }

  // Stack each output column along a new leading axis (default axis 0).
  Tensors outputs = scan_kernel(rt, batch, /*initial_state=*/{}, /*final_state=*/{}, per_output,
                                /*scan_output_axes=*/{},
                                /*scan_output_directions=*/{});
  PropagateOutputsToCaller(node, std::move(outputs), rt);
}

void RunSequenceMapNode(const NodeProto &node, RuntimeContext &rt, SubgraphSession &body_session) {
  // ai.onnx::SequenceMap (since opset 17): applies a sub-graph (``body``)
  // to each element of the first input sequence. Additional inputs are
  // either further sequences (which must have the same length as the
  // first one and are iterated element-wise) or tensors (which are
  // broadcast unchanged to every iteration). The body produces ``M``
  // tensors per iteration which are assembled into ``M`` output
  // sequences via :cpp:class:`kernel::SequenceMap`.
  EXT_ENFORCE_INVALID(!(node.input_size() < 1),
                      "RunNode: SequenceMap expects at least 1 input (the input sequence).");
  const GraphProto &body = GetRequiredGraphAttribute(node, "body");

  // The first input must always be a sequence; its length sets ``N``.
  const Sequence &input_sequence = GetInputSequence(node, 0, rt);
  const std::size_t n = input_sequence.size();

  // Classify every additional input as either a sequence input (must
  // have length ``N``) or a broadcast tensor input.
  const std::size_t num_additional = static_cast<std::size_t>(node.input_size() - 1);
  std::vector<const Sequence *> additional_sequences(num_additional, nullptr);
  std::vector<const Tensor *> additional_tensors(num_additional, nullptr);
  for (std::size_t k = 0; k < num_additional; ++k) {
    const int idx = static_cast<int>(1 + k);
    const std::string name = node.input(idx);
    EXT_ENFORCE_INVALID(
        !(name.empty()),
        "RunNode: SequenceMap does not support empty placeholders in additional inputs.");
    if (const auto *sequence = rt.Find<Sequence>(InputValueSlot(node, idx, rt))) {
      const Sequence &seq = *sequence;
      EXT_ENFORCE_INVALID(seq.size() == n, "RunNode: SequenceMap additional sequence input '", name,
                          "' has length ", seq.size(), ", expected ", n,
                          " (matching the first input sequence length).");
      additional_sequences[k] = &seq;
    } else {
      additional_tensors[k] = &GetInput(node, idx, rt);
    }
  }

  // ``body`` must declare one input per SequenceMap input.
  EXT_ENFORCE_INVALID(!(static_cast<std::size_t>(body.input_size()) != 1u + num_additional),
                      "RunNode: SequenceMap body graph declares ", body.input_size(),
                      " input(s), expected ", 1u + num_additional, ".");

  const std::size_t m = static_cast<std::size_t>(body.output_size());
  EXT_ENFORCE_INVALID(m != 0u, "RunNode: SequenceMap body graph must declare at least 1 output.");
  EXT_ENFORCE_INVALID(!(static_cast<std::size_t>(node.output_size()) != m),
                      "RunNode: SequenceMap node declares ", node.output_size(),
                      " output(s), but the body graph produces ", m, ".");

  // ``body_outputs_per_iter[k][i]`` = body output ``k`` for iteration ``i``.
  std::vector<Tensors> body_outputs_per_iter(m);
  for (std::size_t k = 0; k < m; ++k) {
    body_outputs_per_iter[k].reserve(n);
  }

  // The body's kernels were resolved once (when this kernel was built during
  // node resolution) and are cached in ``body_session``; reused here for every
  // iteration and across repeated invocations of this node.

  for (std::size_t i = 0; i < n; ++i) {
    Tensors inputs;
    inputs.reserve(1u + num_additional);
    inputs.push_back(input_sequence.values[i].BorrowView());
    for (std::size_t k = 0; k < num_additional; ++k) {
      inputs.push_back(additional_sequences[k] != nullptr
                           ? additional_sequences[k]->values[i].BorrowView()
                           : additional_tensors[k]->BorrowView());
    }

    Tensors iter_outputs = body_session.Run(std::move(inputs), rt, "body");
    EXT_ENFORCE_INVALID(iter_outputs.size() == m, "RunNode: SequenceMap body produced ",
                        iter_outputs.size(), " output(s) at iteration ", i, ", expected ", m, ".");
    for (std::size_t k = 0; k < m; ++k) {
      body_outputs_per_iter[k].push_back(std::move(iter_outputs[k]));
    }
  }

  // The final packaging step ("stack the per-iteration body outputs
  // into M output sequences") is implemented by
  // ``onnx_kernels::kernel::SequenceMap``, which must stay in
  // ``onnx_kernels`` (only control-flow kernels move alongside the
  // runtime engine). It is invoked here through the registered
  // :cpp:func:`GetSequenceMapPackFn` callback instead of being called
  // directly so this translation unit (part of ``onnx_core``) never
  // includes an ``onnx_kernels`` kernel header.
  const SequenceMapPackFn &pack_fn = GetSequenceMapPackFn();
  EXT_ENFORCE_INVALID(static_cast<bool>(pack_fn),
                      "RunNode: SequenceMap: no SequenceMap packing function has been "
                      "registered; call onnx_kernels::RegisterKernelFunctions() before "
                      "running a model that uses SequenceMap.");
  Sequences outputs = pack_fn(rt, input_sequence, body_outputs_per_iter);
  EXT_ENFORCE_INVALID(outputs.size() == m,
                      "RunNode: kernel::SequenceMap returned an unexpected number of "
                      "output sequences.");
  for (std::size_t k = 0; k < m; ++k) {
    SetOutputSequence(node, static_cast<int>(k), std::move(outputs[k]), rt);
  }
}

// Replaces every attribute of ``node`` (and recursively in any
// sub-graph attribute) carrying a non-empty ``ref_attr_name`` with the
// corresponding entry from ``attr_map``. When the call-site does not
// supply a value for a referenced attribute, the referenced attribute
// is removed -- matching the ONNX function-inliner semantics.
//
// The local attribute name declared inside the function body is
// preserved; only the attribute's value is taken from the call-site.
void BindRefAttributes(NodeProto &node,
                       const std::unordered_map<std::string, const AttributeProto *> &attr_map) {
  auto &attributes = node.attribute();
  for (auto it = attributes.begin(); it != attributes.end();) {
    AttributeProto &attr = *it;
    if (!attr.ref_attr_name().empty()) {
      auto found = attr_map.find(attr.ref_attr_name());
      if (found != attr_map.end()) {
        const std::string local_name = attr.name();
        attr.CopyFrom(*found->second);
        attr.set_name(local_name);
        ++it;
      } else {
        it = attributes.erase(it);
      }
    } else {
      // Recurse into any sub-graph attributes so that nested nodes
      // also receive the bound attribute values.
      if (attr.has_g()) {
        GraphProto &gp = attr.ref_g();
        for (size_t i = 0; i < gp.node().size(); ++i) {
          BindRefAttributes(gp.ref_node()[i], attr_map);
        }
      }
      auto &gs = attr.graphs();
      for (size_t gi = 0; gi < gs.size(); ++gi) {
        GraphProto &gp = gs[gi];
        for (size_t i = 0; i < gp.node().size(); ++i) {
          BindRefAttributes(gp.ref_node()[i], attr_map);
        }
      }
      ++it;
    }
  }
}

} // namespace

namespace detail {

FunctionMap ModelFunctions(const ModelProto &model) {
  FunctionMap result;
  for (const FunctionProto &function : model.functions()) {
    const std::string key =
        FunctionLookupKey(function.domain(), function.name(), function.overload());
    EXT_ENFORCE_INVALID(result.emplace(key, &function).second,
                        "RuntimeSession: duplicate model-local function '", key, "'.");
  }
  return result;
}

FunctionProto BindFunctionAttributes(const FunctionProto &function, const NodeProto &call) {
  std::unordered_map<std::string, const AttributeProto *> attributes;
  for (const AttributeProto &attribute : function.attribute_proto())
    attributes[attribute.name()] = &attribute;
  for (const AttributeProto &attribute : call.attribute())
    attributes[attribute.name()] = &attribute;
  FunctionProto bound;
  bound.CopyFrom(function);
  for (NodeProto &node : bound.ref_node())
    BindRefAttributes(node, attributes);
  return bound;
}

namespace {

// Kernel that dispatches a node to a model-local ``FunctionProto`` body.
// The bound function (with resolved attribute references) is computed once at
// construction time, and the execution plan + per-node kernel instances are
// resolved on the first ``Run`` and reused across all subsequent calls.
// RuntimeSession requires callers to serialize runs on the same session; this
// kernel's reusable local value context relies on that guarantee.
class ModelLocalFunctionKernel : public KernelBase {
public:
  ModelLocalFunctionKernel(const NodeProto &node, const FunctionProto &func,
                           const KernelContext &kernel_context,
                           const OpsetImports *inherited_opset_imports,
                           std::shared_ptr<ValueStore> value_store,
                           const std::unordered_set<std::string> &immutable_inputs,
                           const FunctionMap *model_functions)
      : KernelBase(kernel_context), func_(func), inherited_opset_imports_(inherited_opset_imports),
        value_store_(std::move(value_store)), model_functions_(model_functions) {
    set_node(node);
    for (size_t i = 0;
         i < static_cast<size_t>(func.input_size()) && i < static_cast<size_t>(node.input_size());
         ++i)
      if (immutable_inputs.contains(node.input(i)) && !func.input(i).empty())
        immutable_inputs_.insert(func.input(i));
    // Pre-bind attribute references at construction time (the call-site
    // node and function body are both fixed for this kernel's lifetime).
    bound_func_ = BindFunctionAttributes(func_, node);
    ValueSlotResolver resolver(local_values_);
    for (const auto &name : func_.input())
      formal_input_slots_.push_back(resolver.Bind(name));
    for (const auto &name : func_.output())
      formal_output_slots_.push_back(resolver.Bind(name));
    std::unordered_set<uint32_t> seen;
    last_formal_outputs_.resize(formal_output_slots_.size());
    for (size_t i = formal_output_slots_.size(); i > 0; --i)
      last_formal_outputs_[i - 1] = seen.insert(formal_output_slots_[i - 1]).second;
  }

  void Run(RuntimeContext &rt) override {
    const std::string op_type = node_->op_type();
    EXT_ENFORCE_INVALID(
        !(static_cast<int>(node_->input_size()) != static_cast<int>(func_.input_size())),
        "RunNode: call to model-local function '", op_type, "' expects ", func_.input_size(),
        " input(s), got ", node_->input_size(), ".");
    EXT_ENFORCE_INVALID(
        !(static_cast<int>(node_->output_size()) != static_cast<int>(func_.output_size())),
        "RunNode: call to model-local function '", op_type, "' expects ", func_.output_size(),
        " output(s), got ", node_->output_size(), ".");

    ScopedNestedSessionState nested_state(rt, std::nullopt);
    auto formal_info = [&](const std::string &name) -> const ValueInfoProto * {
      for (const ValueInfoProto &value : func_.value_info())
        if (value.name() == name)
          return &value;
      return nullptr;
    };

    std::unordered_map<std::string, int64_t> dimensions;
    auto check_tensor = [&](const Tensor &tensor, const ValueInfoProto &formal) {
      if (!formal.has_type() || formal.type().value_case() == TypeProto::VALUE_NOT_SET)
        return;
      EXT_ENFORCE_INVALID(formal.type().has_tensor_type(),
                          "Function: tensor supplied for a non-tensor formal.");
      const auto &type = formal.type().tensor_type();
      EXT_ENFORCE_INVALID(type.elem_type() == DataType::UNDEFINED ||
                              type.elem_type() == tensor.data_type,
                          "Function: incompatible tensor dtype.");
      if (!type.has_shape())
        return;
      EXT_ENFORCE_INVALID(type.shape().dim().size() == tensor.shape.size(),
                          "Function: incompatible tensor rank.");
      for (size_t d = 0; d < tensor.shape.size(); ++d) {
        const auto &dim = type.shape().dim(d);
        EXT_ENFORCE_INVALID(!dim.has_dim_value() || dim.dim_value() == tensor.shape[d],
                            "Function: incompatible tensor dimension.");
        if (dim.has_dim_param() && !dim.dim_param().empty()) {
          const auto [found, inserted] = dimensions.emplace(dim.dim_param(), tensor.shape[d]);
          EXT_ENFORCE_INVALID(inserted || found->second == tensor.shape[d],
                              "Function: inconsistent symbolic tensor dimension.");
        }
      }
    };
    auto check_sequence = [&](const Sequence &sequence, const ValueInfoProto &formal) {
      if (!formal.has_type() || formal.type().value_case() == TypeProto::VALUE_NOT_SET)
        return;
      EXT_ENFORCE_INVALID(formal.type().has_sequence_type(),
                          "Function: sequence supplied for a non-sequence formal.");
      ValueInfoProto element;
      element.ref_type() = formal.type().sequence_type().elem_type();
      for (const auto &tensor : sequence.values)
        check_tensor(tensor, element);
      if (element.type().has_tensor_type())
        EXT_ENFORCE_INVALID(element.type().tensor_type().elem_type() == DataType::UNDEFINED ||
                                element.type().tensor_type().elem_type() == sequence.elem_type,
                            "Function: incompatible sequence element dtype.");
    };
    auto check_map = [&](const Map &map, const ValueInfoProto &formal) {
      if (!formal.has_type() || formal.type().value_case() == TypeProto::VALUE_NOT_SET)
        return;
      EXT_ENFORCE_INVALID(formal.type().has_map_type(),
                          "Function: map supplied for a non-map formal.");
      const auto &type = formal.type().map_type();
      EXT_ENFORCE_INVALID(type.key_type() == map.key_type && type.value_type().has_tensor_type() &&
                              type.value_type().tensor_type().elem_type() == map.value_type,
                          "Function: incompatible map types.");
      EXT_ENFORCE_INVALID(map.keys.shape.size() == 1 && map.values.shape.size() == 1 &&
                              map.keys.shape[0] == map.values.shape[0] &&
                              map.keys.data_type == map.key_type &&
                              map.values.data_type == map.value_type,
                          "Function: malformed map storage.");
      ValueInfoProto values;
      *values.mutable_type() = type.value_type();
      // Each map entry is scalar; the 1-D tensor holds all entries.
      Tensor scalar;
      scalar.data_type = map.value_type;
      check_tensor(scalar, values);
    };
    auto check_runtime_value = [&](const auto &self, const RuntimeValue &value,
                                   const TypeProto &type, size_t depth = 0) -> void {
      EXT_ENFORCE_INVALID(depth <= RuntimeValue::kMaxDepth,
                          "Function: maximum structured value depth exceeded.");
      if (type.value_case() == TypeProto::VALUE_NOT_SET)
        return;
      if (value.kind == RuntimeValue::Kind::kSequence) {
        EXT_ENFORCE_INVALID(type.has_sequence_type() && type.sequence_type().has_elem_type(),
                            "Function: sequence value supplied for a non-sequence formal.");
        for (const RuntimeValue &element : value.elements)
          self(self, element, type.sequence_type().elem_type(), depth + 1);
        return;
      }
      if (value.kind == RuntimeValue::Kind::kTensor) {
        ValueInfoProto formal;
        *formal.mutable_type() = type;
        check_tensor(value.tensor, formal);
        return;
      }
      if (value.kind == RuntimeValue::Kind::kView) {
        EXT_ENFORCE_INVALID(type.has_view_type(),
                            "Function: view runtime value supplied for a non-view formal.");
        rt.struct_type_catalogue().ValidateView(value.View());
        shapes::ValidateViewAgainstType(value.View(), type.view_type(), dimensions, "Function");
        return;
      }
      if (value.kind == RuntimeValue::Kind::kChart) {
        EXT_ENFORCE_INVALID(type.has_chart_type(),
                            "Function: chart runtime value supplied for a non-chart formal.");
        rt.struct_type_catalogue().ValidateChart(value.Chart());
        shapes::ValidateChartAgainstType(value.Chart(), type.chart_type(), dimensions, "Function");
        return;
      }
      if (value.kind == RuntimeValue::Kind::kEncoded) {
        const EncodedValueProto &encoded = value.Encoded();
        const StructTypeCatalogue &catalogue = rt.struct_type_catalogue();
        catalogue.ValidateEncodedValue(encoded);
        if (type.has_tensor_type() && encoded.has_logical_type() &&
            encoded.logical_type().has_tensor_type() &&
            (type.tensor_type().elem_type() == DataType::UNDEFINED ||
             encoded.logical_type().tensor_type().elem_type() == type.tensor_type().elem_type()) &&
            encoded.logical_type().tensor_type().has_shape()) {
          Tensor descriptor;
          descriptor.data_type = encoded.logical_type().tensor_type().elem_type();
          for (const auto &dimension : encoded.logical_type().tensor_type().shape().dim()) {
            EXT_ENFORCE_INVALID(dimension.has_dim_value() && dimension.dim_value() >= 0,
                                "Function: encoded runtime value has a non-concrete shape.");
            descriptor.shape.push_back(dimension.dim_value());
          }
          ValueInfoProto formal;
          *formal.mutable_type() = type;
          check_tensor(descriptor, formal);
          return;
        }
        EXT_ENFORCE_INVALID(type.has_struct_type() && encoded.has_struct_type(),
                            "Function: encoded runtime value is incompatible with its formal.");
        const StructTypeProto &declared = catalogue.Resolve(type.struct_type());
        const StructTypeProto &actual = catalogue.Resolve(encoded.struct_type());
        EXT_ENFORCE_INVALID(CompatiblePersistentStructTypes(catalogue, actual, declared),
                            "Function: encoded structured runtime value has an incompatible type.");
        return;
      }
      EXT_ENFORCE_INVALID(value.kind == RuntimeValue::Kind::kStruct && type.has_struct_type(),
                          "Function: structured runtime value is incompatible with its formal.");
      const StructTypeCatalogue &catalogue = rt.struct_type_catalogue();
      if (value.HasPagedCacheStructure()) {
        catalogue.ValidatePagedCache(value.ToPagedCache("", catalogue), true, &type);
        return;
      }
      const StructTypeProto &declared = catalogue.Resolve(type.struct_type());
      EXT_ENFORCE_INVALID(declared.has_structure(),
                          "Function: structured runtime values require named fields.");
      size_t expected = 0;
      for (const auto &field : declared.structure().field()) {
        if (!field.has_type())
          continue;
        ++expected;
        const auto found = value.fields.find(field.name());
        EXT_ENFORCE_INVALID(found != value.fields.end(), "Function: missing structured field '",
                            field.name(), "'.");
        self(self, found->second, field.type(), depth + 1);
      }
      EXT_ENFORCE_INVALID(value.fields.size() == expected,
                          "Function: structured runtime value has unexpected fields.");
    };
    std::vector<std::pair<uint32_t, Tensor>> tensor_bindings;
    std::vector<std::pair<uint32_t, RuntimeValue>> value_bindings;
    std::vector<std::pair<uint32_t, Sequence>> sequence_bindings;
    std::vector<std::pair<uint32_t, Map>> map_bindings;
    for (size_t i = 0; i < static_cast<std::size_t>(func_.input_size()); ++i) {
      const std::string caller_name = node_->input(i);
      const std::string param_name = func_.input(i);
      if (caller_name.empty() || param_name.empty()) {
        continue;
      }
      const auto caller_slot = InputValueSlot(*node_, i, rt);
      const auto param_slot = formal_input_slots_[i];
      const ValueInfoProto *formal = formal_info(param_name);
      if (const auto *value = rt.Find<RuntimeValue>(caller_slot)) {
        if (formal != nullptr && formal->has_type())
          check_runtime_value(check_runtime_value, *value, formal->type());
        value_bindings.emplace_back(param_slot, value->BorrowView());
        continue;
      }
      if (const auto *sequence = rt.Find<Sequence>(caller_slot); formal && sequence) {
        check_sequence(*sequence, *formal);
        Tensors views;
        for (const auto &tensor : sequence->values)
          views.push_back(tensor.BorrowView());
        sequence_bindings.emplace_back(param_slot, Sequence(sequence->elem_type, std::move(views)));
        continue;
      }
      if (const auto *map = rt.Find<Map>(caller_slot); formal && map) {
        check_map(*map, *formal);
        Map view(map->keys.BorrowView(), map->values.BorrowView());
        view.key_type = map->key_type;
        view.value_type = map->value_type;
        map_bindings.emplace_back(param_slot, std::move(view));
        continue;
      }
      const auto *tensor = rt.Find<Tensor>(caller_slot);
      EXT_ENFORCE_INVALID(tensor != nullptr, "RunNode: input '", caller_name,
                          "' of call to model-local function '", op_type,
                          "' is missing from the context.");
      if (formal != nullptr)
        check_tensor(*tensor, *formal);
      tensor_bindings.emplace_back(param_slot, tensor->BorrowView());
    }

    const std::vector<bool> *caller_roles = &rt.output_slot_io_roles();
    std::vector<uint32_t> caller_output_slots;
    caller_output_slots.reserve(node_->output_size());
    for (int i = 0; i < node_->output_size(); ++i)
      caller_output_slots.push_back(node_->output(i).empty() ? RuntimeContext::kMissingSlot
                                                             : OutputValueSlot(*node_, i, rt));
    ScopedRuntimeValues value_scope(rt, local_values_);
    ScopedRuntimeBindings bindings(rt);
    for (const auto &[name, tensor] : tensor_bindings)
      bindings.Bind(name, tensor);
    for (const auto &[name, value] : value_bindings)
      bindings.Bind(name, value);
    for (auto &[name, sequence] : sequence_bindings)
      bindings.Bind(name, std::move(sequence));
    for (auto &[slot, map] : map_bindings)
      bindings.Bind(slot, std::move(map));

    // Resolve kernels once on first run, reuse on subsequent calls.
    if (!session_) {
      session_ = std::make_unique<RuntimeSession>(
          bound_func_, inherited_opset_imports_,
          RuntimeSessionOptions{.value_store = value_store_, .immutable_inputs = immutable_inputs_},
          model_functions_);
    }
    // Let the body producers of formal outputs bound to declared caller outputs
    // allocate in the caller's I/O arena, so no migration copy is needed.
    std::vector<bool> io_outputs;
    if (rt.io_allocator() != nullptr && !rt.device_arena()) {
      const std::vector<bool> &roles = *caller_roles;
      for (size_t i = 0; i < roles.size() && i < last_formal_outputs_.size(); ++i) {
        if (roles[i] && last_formal_outputs_[i]) {
          io_outputs.resize(last_formal_outputs_.size());
          io_outputs[i] = true;
        }
      }
    }
    session_->RouteNestedOutputsToIO(std::move(io_outputs));
    session_->Run(rt);

    // Propagate formal outputs back to the caller's value maps.
    std::vector<std::pair<uint32_t, Tensor>> output_tensors;
    std::vector<std::pair<uint32_t, RuntimeValue>> output_values;
    std::vector<std::pair<uint32_t, Sequence>> output_sequences;
    std::vector<std::pair<uint32_t, Map>> output_maps;
    for (size_t i = 0; i < static_cast<std::size_t>(func_.output_size()); ++i) {
      const std::string caller_name = node_->output(i);
      const std::string param_name = func_.output(i);
      const auto param_slot = formal_output_slots_[i];
      const auto caller_slot = caller_output_slots[i];
      const bool last_output = last_formal_outputs_[i];
      const ValueInfoProto *formal = formal_info(param_name);
      if (caller_name.empty()) {
        if (last_output)
          rt.Remove(param_slot);
        continue;
      }
      if (const auto *value = rt.Find<RuntimeValue>(param_slot)) {
        if (formal != nullptr && formal->has_type())
          check_runtime_value(check_runtime_value, *value, formal->type());
        RuntimeValue result =
            last_output ? TakeOutput<RuntimeValue>(rt, param_slot, "function runtime value output")
                        : value->DeepCopy();
        if (formal != nullptr)
          result = std::move(result).Retain(rt.struct_type_catalogue());
        output_values.emplace_back(caller_slot, std::move(result));
        continue;
      }
      if (formal != nullptr && rt.HasSequence(param_slot)) {
        Sequence result = last_output
                              ? TakeOutput<Sequence>(rt, param_slot, "function sequence output")
                              : rt.GetSequence(param_slot);
        check_sequence(result, *formal);
        for (auto &tensor : result.values)
          if (tensor.is_borrowed())
            tensor = tensor.ToOwned();
        output_sequences.emplace_back(caller_slot, std::move(result));
        continue;
      }
      if (formal != nullptr && rt.HasMap(param_slot)) {
        Map result = last_output ? TakeOutput<Map>(rt, param_slot, "function map output")
                                 : rt.GetMap(param_slot);
        check_map(result, *formal);
        if (result.keys.is_borrowed())
          result.keys = result.keys.ToOwned();
        if (result.values.is_borrowed())
          result.values = result.values.ToOwned();
        output_maps.emplace_back(caller_slot, std::move(result));
        continue;
      }
      Tensor result = last_output
                          ? TakeOutput<Tensor>(rt, param_slot, "model-local function output")
                          : rt.GetTensor(param_slot).ToOwned();
      if (formal != nullptr)
        check_tensor(result, *formal);
      if (formal != nullptr && result.is_borrowed())
        result = result.ToOwned();
      output_tensors.emplace_back(caller_slot, std::move(result));
    }
    bindings.Restore();
    value_scope.Restore();
    for (auto &[name, result] : output_values) {
      rt.Remove(name);
      rt.PutValue(name, std::move(result));
    }
    for (auto &[name, result] : output_sequences) {
      rt.Remove(name);
      rt.PutSequence(name, std::move(result));
    }
    for (auto &[name, result] : output_maps) {
      rt.Remove(name);
      rt.PutMap(name, std::move(result));
    }
    for (auto &[name, result] : output_tensors) {
      rt.Remove(name);
      rt.Put(name, std::move(result), RuntimeEventKind::kOutput);
    }
  }

private:
  const FunctionProto &func_;
  FunctionProto bound_func_;
  const OpsetImports *inherited_opset_imports_;
  std::shared_ptr<ValueStore> value_store_;
  const FunctionMap *model_functions_;
  std::unordered_set<std::string> immutable_inputs_;
  std::unique_ptr<RuntimeSession> session_;
  // Keeps the function's slot directory reusable, but never retains invocation values.
  RuntimeContext local_values_;
  std::vector<uint32_t> formal_input_slots_;
  std::vector<uint32_t> formal_output_slots_;
  std::vector<bool> last_formal_outputs_;
};

// Control-flow kernels: each owns the subgraph session(s) built once during
// kernel initialization so every run reuses the already-resolved body kernels.
class IfKernel : public KernelBase {
public:
  IfKernel(const NodeProto &node, std::shared_ptr<SubgraphSession> then_session,
           std::shared_ptr<SubgraphSession> else_session, const KernelContext &kernel_context)
      : KernelBase(kernel_context), then_session_(std::move(then_session)),
        else_session_(std::move(else_session)) {
    set_node(node);
  }
  void Run(RuntimeContext &rt) override { RunIfNode(*node_, rt, *then_session_, *else_session_); }

private:
  std::shared_ptr<SubgraphSession> then_session_;
  std::shared_ptr<SubgraphSession> else_session_;
};

class LoopKernel : public KernelBase {
public:
  LoopKernel(const NodeProto &node, std::shared_ptr<SubgraphSession> body_session,
             const KernelContext &kernel_context)
      : KernelBase(kernel_context), body_session_(std::move(body_session)) {
    set_node(node);
  }
  void Run(RuntimeContext &rt) override { RunLoopNode(*node_, rt, *body_session_, ctx_); }

private:
  std::shared_ptr<SubgraphSession> body_session_;
};

class ScanKernel : public KernelBase {
public:
  ScanKernel(const NodeProto &node, std::shared_ptr<SubgraphSession> body_session,
             const KernelContext &kernel_context)
      : KernelBase(kernel_context), body_session_(std::move(body_session)) {
    set_node(node);
  }
  void Run(RuntimeContext &rt) override {
    RunScanNode(*node_, rt, *body_session_, ctx_.opset.version);
  }

private:
  std::shared_ptr<SubgraphSession> body_session_;
};

class SequenceMapKernel : public KernelBase {
public:
  SequenceMapKernel(const NodeProto &node, std::shared_ptr<SubgraphSession> body_session,
                    const KernelContext &kernel_context)
      : KernelBase(kernel_context), body_session_(std::move(body_session)) {
    set_node(node);
  }
  void Run(RuntimeContext &rt) override { RunSequenceMapNode(*node_, rt, *body_session_); }

private:
  std::shared_ptr<SubgraphSession> body_session_;
};

} // namespace

bool HasRegisteredNodeKernel(const NodeProto &node, symbolic::Device device,
                             const CustomKernelMap *context_kernels) {
  const std::string domain = NormaliseDomain(node.domain());
  if (domain == kDefaultOnnxDomain && (node.op_type() == "If" || node.op_type() == "Loop" ||
                                       node.op_type() == "Scan" || node.op_type() == "SequenceMap"))
    return true;
  const std::string key = domain + ":" + node.op_type();
  const std::string device_key = key + symbolic::DeviceKeySuffix(device);
  return (context_kernels != nullptr && context_kernels->contains(device_key)) ||
         GlobalCustomKernels().contains(key) || FindKernelFn(key, device) != nullptr;
}

const FunctionProto *FindModelLocalFunction(const NodeProto &node, const std::string &domain,
                                            const std::string &op_type,
                                            const FunctionMap *model_functions,
                                            const FunctionMap &context_functions) {
  const std::string key = FunctionLookupKey(domain, op_type, node.overload());
  for (const FunctionMap *scope : {model_functions, &context_functions}) {
    if (scope == nullptr)
      continue;
    const auto found = scope->find(key);
    if (found != scope->end()) {
      EXT_ENFORCE_INVALID(found->second != nullptr, "RunNode: null function definition for '", key,
                          "'.");
      return found->second;
    }
  }
  return nullptr;
}

// Resolves how ``node`` must be dispatched, building and returning the
// ready-to-invoke kernel instance (without any progress printing or event
// logging). This is the "kernel initialization" step: the (domain, op_type)
// resolution against the model-local function registry, the control-flow
// handlers, the user-registered custom kernels and the static
// :cpp:func:`KernelDispatchTable` is performed once here so that a caller
// (e.g. :cpp:class:`RuntimeSession`) can prepare every node's kernel instance
// up front and then invoke it repeatedly without redoing the lookup.
//
// Resolution precedence mirrors the historical inline logic of
// :cpp:func:`RunNode`: control-flow operators, then per-context custom kernels,
// then global custom kernels, then the dispatch table, then model-local functions.
// An unsupported ``(domain, op_type)`` is rejected here (at resolution
// time) with the same diagnostic previously emitted at run time.
std::unique_ptr<KernelBase>
ResolveNodeKernelDefault(const NodeProto &node, RuntimeContext &rt, const std::string &domain,
                         const std::string &op_type, const KernelContext &kernel_context,
                         const OpsetImports *opset_imports, std::shared_ptr<ValueStore> value_store,
                         const std::unordered_set<std::string> &immutable_inputs,
                         const FunctionMap *model_functions, bool allow_function_calls,
                         const DimRanges &outer_ranges) {
  if (value_store == nullptr) {
    value_store = rt.value_store_owner();
  }
  if (domain == kDefaultOnnxDomain && op_type == "If") {
    const GraphProto &then_branch = GetRequiredGraphAttribute(node, "then_branch");
    const GraphProto &else_branch = GetRequiredGraphAttribute(node, "else_branch");
    // Resolving the branches' kernels is the expensive part of dispatching
    // an ``If`` node, so build both branch sessions once here (during
    // kernel initialization) and hand them to the kernel so every subsequent
    // invocation of this node reuses them instead of re-resolving the
    // selected branch's kernels from scratch.
    auto then_session = std::make_shared<SubgraphSession>(
        then_branch, opset_imports, value_store,
        CapturedImmutableInputs(then_branch, immutable_inputs), model_functions, outer_ranges);
    auto else_session = std::make_shared<SubgraphSession>(
        else_branch, opset_imports, value_store,
        CapturedImmutableInputs(else_branch, immutable_inputs), model_functions, outer_ranges);
    return std::make_unique<IfKernel>(node, std::move(then_session), std::move(else_session),
                                      kernel_context);
  }
  if (domain == kDefaultOnnxDomain && op_type == "Loop") {
    const GraphProto &body = GetRequiredGraphAttribute(node, "body");
    // Built once here so the body's kernels are resolved a single time and
    // reused across every iteration of every invocation of this node.
    auto body_session = std::make_shared<SubgraphSession>(
        body, opset_imports, std::move(value_store),
        CapturedImmutableInputs(body, immutable_inputs), model_functions, outer_ranges);
    return std::make_unique<LoopKernel>(node, std::move(body_session), kernel_context);
  }
  if (domain == kDefaultOnnxDomain && op_type == "Scan") {
    const GraphProto &body = GetRequiredGraphAttribute(node, "body");
    auto body_session = std::make_shared<SubgraphSession>(
        body, opset_imports, std::move(value_store),
        CapturedImmutableInputs(body, immutable_inputs), model_functions, outer_ranges);
    return std::make_unique<ScanKernel>(node, std::move(body_session), kernel_context);
  }
  if (domain == kDefaultOnnxDomain && op_type == "SequenceMap") {
    const GraphProto &body = GetRequiredGraphAttribute(node, "body");
    auto body_session = std::make_shared<SubgraphSession>(
        body, opset_imports, std::move(value_store),
        CapturedImmutableInputs(body, immutable_inputs), model_functions, outer_ranges);
    return std::make_unique<SequenceMapKernel>(node, std::move(body_session), kernel_context);
  }

  const std::string key = domain + ":" + op_type;
  const symbolic::Device device = rt.device();
  const std::string device_suffix = symbolic::DeviceKeySuffix(device);
  // User-registered custom kernels take precedence over built-in
  // kernel dispatch table entries so callers can override (or
  // extend) the runtime with their own implementations. Per-context
  // registrations (:cpp:func:`RuntimeContext::RegisterCustomKernel`) are
  // consulted first, so a context can override a globally registered
  // kernel of the same ``(domain, op_type)``.
  auto ckit = rt.custom_kernels().find(key + device_suffix);
  if (ckit != rt.custom_kernels().end()) {
    NodeKernelFn fn = ckit->second;
    return fn(node, rt, kernel_context);
  }
  // Process-wide (global) custom kernels apply to every RuntimeContext, so a
  // caller can install a kernel once (:cpp:func:`RegisterGlobalCustomKernel`)
  // instead of registering it on each context. They still override the
  // built-in :cpp:func:`KernelDispatchTable` below.
  const auto &global_custom = GlobalCustomKernels();
  auto gckit = global_custom.find(key);
  if (gckit != global_custom.end()) {
    NodeKernelFn fn = gckit->second;
    return fn(node, rt, kernel_context);
  }
  // Only explicitly registered device-agnostic factories may handle a GPU
  // node without an exact device entry. Never look up the CPU entry for it.
  if (const NodeKernelFn *factory = FindKernelFn(key, device)) {
    NodeKernelFn fn = *factory;
    return fn(node, rt, kernel_context);
  }
  if (const auto *function =
          FindModelLocalFunction(node, domain, op_type, model_functions, rt.functions())) {
    EXT_ENFORCE_INVALID(allow_function_calls,
                        "RuntimeExecutor: model-local function calls are not supported.");
    return std::make_unique<ModelLocalFunctionKernel>(node, *function, kernel_context,
                                                      opset_imports, std::move(value_store),
                                                      immutable_inputs, model_functions);
  }
  if (device_suffix.empty())
    EXT_THROW_INVALID("RunNode: unsupported op_type '", op_type, "' in domain '", domain, "'.");
  EXT_THROW_INVALID("RunNode: unsupported op_type '", op_type, "' in domain '", domain,
                    "' on device '", symbolic::DeviceName(device), "'.");
}

// Emits the ReferenceEvaluator verbose progress line for one dispatch.
// Uses ``verbose_override`` when it is non-negative; otherwise uses
// ``rt.verbose()``. The format is
// ``[ReferenceEvaluator] #<node_index> Domain::OpType(inputs) -> (outputs)``.
// Prints nothing when the effective verbosity is ``<= 0``.
void PrintNodeProgress(const RuntimeContext &rt, const NodeProto &node, const std::string &domain,
                       const std::string &op_type, int verbose_override) {
  // onnx_light_helpers::Logger uses destination "1" to mean stdout.
  constexpr const char *kStdoutLoggerDestination = "1";
  const int effective_verbose = verbose_override >= 0 ? verbose_override : rt.verbose();
  if (effective_verbose <= 0) {
    return;
  }
  std::ostringstream oss;
  oss << "[ReferenceEvaluator] ";
  if (rt.current_subgraph_node_index() >= 0) {
    oss << rt.current_subgraph_attr_name() << "@" << rt.current_subgraph_node_index() << "/";
  }
  if (rt.current_node_index() >= 0) {
    oss << "#" << rt.current_node_index() << " ";
  }
  if (domain != kDefaultOnnxDomain) {
    oss << domain << "::";
  }
  oss << op_type << "(" << FormatNameList(node.input()) << ") -> (" << FormatNameList(node.output())
      << ")";
  const char *log_destination = std::getenv("ONNX_LIGHT_LOG");
  // Logger("") resolves its destination from ONNX_LIGHT_LOG.
  // If no destination is configured, force stdout with destination "1".
  const bool has_configured_destination = log_destination != nullptr && log_destination[0] != '\0';
  onnx_light_helpers::Logger logger(has_configured_destination ? "" : kStdoutLoggerDestination);
  logger.log(oss.str());
}

} // namespace detail

void RunNode(const NodeProto &node, RuntimeContext &rt) {
  ValueSlotResolver resolver(rt, node.input_size() + node.output_size());
  std::vector<uint32_t> input_slots;
  input_slots.reserve(node.input_size());
  for (const auto &name : node.input()) {
    const auto slot = resolver.Bind(name);
    rt.ValidateStoredValueDevices(slot);
    input_slots.push_back(slot);
  }
  std::vector<uint32_t> output_slots;
  output_slots.reserve(node.output_size());
  for (const auto &name : node.output()) {
    output_slots.push_back(resolver.Bind(name));
  }
  const ScopedNodeValueSlots slot_scope(rt, &input_slots, &output_slots);
  const std::string &domain = ONNX_LIGHT_NAMESPACE::NormaliseDispatchDomain(node);
  const std::string &op_type = node.op_type().value();
  std::unique_ptr<KernelBase> resolved =
      detail::ResolveNodeKernelDefault(node, rt, domain, op_type, rt.kernel_ctx());

  detail::PrintNodeProgress(rt, node, domain, op_type);

  // Measures the dispatch only when event logging is active.
  NodeDispatchProfiler profiler(rt);
  resolved->Run(rt);
  // No execution plan keeps the input of a view alive outside a session.
  if (domain == kDefaultOnnxDomain &&
      (op_type == "Identity" || op_type == "Reshape" || op_type == "Flatten" ||
       op_type == "Squeeze" || op_type == "Unsqueeze"))
    OwnViewOutput(node, rt);
  for (auto slot : output_slots)
    rt.ValidateStoredValueDevices(slot);
  profiler.Record(node, domain, op_type);
}

void RegisterModelFunctions(const ModelProto &model, RuntimeContext &rt) {
  EXT_ENFORCE_INVALID(model.has_graph(),
                      "RegisterModelFunctions: the ModelProto does not contain a graph.");
  StructTypeCatalogue catalogue;
  catalogue.Build(model);
  rt.set_struct_type_catalogue(catalogue);
  rt.set_quantization_parameters(QuantizationParameterCatalogue::Build(model));
  rt.GetExecutionPlan(model);
  // Register every model-local function so that nodes referring to
  // them by (domain, op_type, overload) are dispatched to
  // ``ModelLocalFunctionKernel`` rather than rejected as unsupported
  // ops.
  for (const auto &[key, function] : detail::ModelFunctions(model))
    rt.functions()[key] = function;
}

Tensors RunModel(const ModelProto &model, NamedTensors inputs, int verbose) {
  EXT_ENFORCE_INVALID(model.has_graph(), "RunModel: the ModelProto does not contain a graph.");
  const GraphProto &graph = model.graph();

  RuntimeContext rt(RuntimeContextOptions{.verbose = verbose});
  RuntimeSession session(model, verbose);
  // Seed the external inputs (keyed by tensor name), then the graph's
  // initializers for any name an input did not already supply.
  for (auto &[name, input] : inputs) {
    auto slot = session.FindInvocationSlot(rt, name);
    if (slot == RuntimeContext::kMissingSlot)
      slot = BindValueSlot(rt, name);
    rt.Set(slot, std::move(input), RuntimeEventKind::kInput);
  }
  session.Run(rt);

  // Collect the graph's declared outputs in declaration order. ``Run`` already
  // detached borrowed graph outputs from the model, so the stored tensors own
  // their bytes and can be moved out safely.
  Tensors outputs;
  const auto &declared_outputs = graph.output();
  outputs.reserve(declared_outputs.size());
  for (size_t i = 0; i < declared_outputs.size(); ++i) {
    const std::string &name = declared_outputs[i].name();
    const auto slot = session.FindInvocationSlot(rt, name);
    EXT_ENFORCE_INVALID(rt.Has(slot), "RunModel: graph output '", name,
                        "' was not produced by the model.");
    Tensor output = std::move(rt.GetTensor(slot));
    outputs.push_back(output.ToOwned());
  }
  return outputs;
}

} // namespace ONNX_LIGHT_NAMESPACE::core::runtime
