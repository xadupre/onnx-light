// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/test_case.h"
#include "onnx_core/runtime/kernels/random.h"
#include "onnx_extensions/backend_test/cases/sequence/include_sequence_cases.h"
#include "onnx_extensions/kernels/kernels/sequence/include_sequence_kernels.h"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test {

namespace {

// IR version used by the manually-built models below.
constexpr int64_t kDefaultIrVersion = 13;

// Builds and registers one SequenceAt test case.
//
// The model graph contains two nodes:
//   1. ``SequenceConstruct`` that bundles ``inputs`` into a tensor sequence.
//   2. ``SequenceAt`` that selects the element at ``position``.
//
// The expected output tensor is computed with the reference kernels.
void RegisterSequenceAtCase(const std::string &name, const NamedTensors &inputs, int64_t position,
                            const OpsetId &opset, std::vector<TestCase> &registry) {
  TestCase lazy_case(name, name);
  lazy_case.rtol = 1e-3;
  lazy_case.atol = 1e-7;
  lazy_case.build = [opset, inputs, position, name](bool) -> BuiltCase {
    const KernelContext ctx_1{opset};
    const onnx_kernels::kernel::SequenceConstruct kernel_1{ctx_1};
    const KernelContext ctx_2{opset};
    const onnx_kernels::kernel::SequenceAt kernel_2{ctx_2};

    // Compute expected output with the reference kernel.
    Tensors input_values;
    for (const auto &[input_name, t] : inputs) {
      input_values.push_back(t);
    }
    const Sequence seq = kernel_1.AsSequence(input_values);
    Tensor position_tensor = Tensor::FromInt64({}, {position});
    Tensor expected = kernel_2(seq, position_tensor);

    TestCase tc(name, name);
    tc.rtol = 1e-3;
    tc.atol = 1e-7;

    ModelProto &model = tc.emplace_model();
    model.set_ir_version(kDefaultIrVersion);
    model.set_producer_name("backend-test");
    OperatorSetIdProto proto;
    proto.set_domain(opset.domain);
    proto.set_version(opset.version);
    model.add_opset_import(proto);

    GraphProto *graph = model.add_graph();
    graph->set_name(name);

    // Node 1: SequenceConstruct <inputs…> → input_seq.
    NodeProto *seq_node = graph->add_node();
    seq_node->set_op_type("SequenceConstruct");
    for (const auto &[input_name, t] : inputs) {
      seq_node->add_input(input_name);
    }
    seq_node->add_output("input_seq");

    // Node 2: SequenceAt input_seq, position → output_tensor.
    NodeProto *at_node = graph->add_node();
    at_node->set_op_type("SequenceAt");
    at_node->add_input("input_seq");
    at_node->add_input("position");
    at_node->add_output("output_tensor");

    // Graph inputs: the individual tensors and the position scalar.
    for (const auto &[input_name, t] : inputs) {
      FillValueInfo(input_name, t, *graph->add_input());
    }
    FillValueInfo("position", position_tensor, *graph->add_input());

    // Graph output: the selected tensor.
    FillValueInfo("output_tensor", expected, *graph->add_output());

    // DataSet: feed the original tensors and the position.
    DataSet ds;
    for (const auto &[input_name, t] : inputs) {
      ds.inputs.push_back(t);
      ds.input_names.push_back(input_name);
    }
    ds.inputs.push_back(position_tensor);
    ds.input_names.push_back("position");
    ds.outputs.push_back(expected);
    tc.data_sets().emplace_back(std::move(ds));

    return tc.take_materialized();
  };
  registry.emplace_back(std::move(lazy_case));
}

} // namespace

// ---------------------------------------------------------------------------
// SequenceAt — returns the tensor at a given position in a tensor sequence
// (since opset 11 in the ai.onnx domain).
//
// Three cases are registered, each using three FLOAT tensors of shape [2, 3]:
//   * ``test_cc_sequence_at_pos0``: selects the first element.
//   * ``test_cc_sequence_at_pos2``: selects the last (third) element.
//   * ``test_cc_sequence_at_neg``:  selects element at position -2
//                                   (same as index 1 for n=3).
// ---------------------------------------------------------------------------
void RegisterSequenceAtCases(std::vector<TestCase> &registry, TestMode mode) {
  const OpsetId opset = DefaultOpset(11);

  if (mode == TestMode::BENCHMARK) {
    const std::vector<int64_t> big_shape = {512, 512};
    NamedTensors inputs;
    inputs.reserve(8);
    for (int i = 0; i < 8; ++i) {
      inputs.emplace_back("t" + std::to_string(i),
                          Tensor::FromFloat(big_shape, Randn<float>(big_shape, 2001 + i)));
    }
    RegisterSequenceAtCase("test_cc_sequence_at_benchmark", inputs, /*position=*/3, opset,
                           registry);
    return;
  }

  const std::vector<int64_t> elem_shape = {2, 3};
  Tensor a = Tensor::FromFloat(elem_shape, {-1.0f, 0.0f, 1.5f, -2.25f, 3.5f, -4.75f});
  Tensor b = Tensor::FromFloat(elem_shape, {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f});
  Tensor c = Tensor::FromFloat(elem_shape, {6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 11.0f});

  // Case 1: position 0 → selects a.
  RegisterSequenceAtCase("test_cc_sequence_at_pos0", {{"a", a}, {"b", b}, {"c", c}}, /*position=*/0,
                         opset, registry);

  // Case 2: position 2 → selects c.
  RegisterSequenceAtCase("test_cc_sequence_at_pos2", {{"a", a}, {"b", b}, {"c", c}}, /*position=*/2,
                         opset, registry);

  // Case 3: position -2 → index 1 for n=3, selects b.
  RegisterSequenceAtCase("test_cc_sequence_at_neg", {{"a", a}, {"b", b}, {"c", c}}, /*position=*/-2,
                         opset, registry);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test
