// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_op/operator_sets_controlflow.h"
#include "onnx_op/operator_sets_controlflow_doc.h"

#include <limits>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::onnx_op::controlflow {

namespace {

std::vector<TensorType> ControlFlowTypesIr14() {
  const auto tensors = AllTensorTypesIr14();
  auto types = tensors;
  for (const auto type : tensors) {
    types.push_back(onnx_proto::SeqTypeOf(type));
  }
  // Optional sequences retain the IRv4 subset and add only the two FP6 types.
  for (const auto type : ConcatTypesVer13()) {
    types.push_back(onnx_proto::OptSeqTypeOf(type));
  }
  for (const auto type : tensors) {
    types.push_back(onnx_proto::OptTypeOf(type));
  }
  types.insert(types.end(), {TensorType::kOptSeqFloat6e2m3, TensorType::kOptSeqFloat6e3m2});
  return types;
}

constexpr const char *kControlFlowTypesIr14Description =
    "All Tensor, Sequence(Tensor), Optional(Tensor), and Optional(Sequence(Tensor)) types up to "
    "IRv14.";

std::vector<TensorType> IfTypes(int since_version) {
  if (since_version == 30) {
    return ControlFlowTypesIr14();
  }
  if (since_version == 13) {
    std::vector<TensorType> types = AllTensorTypes();
    const std::vector<TensorType> seq_types = AllTensorSequenceTypes();
    types.insert(types.end(), seq_types.begin(), seq_types.end());
    return types;
  }
  if (since_version == 11 || since_version == 1) {
    return AllTensorTypes();
  }
  throw SchemaError("Unsupported If since_version: " + std::to_string(since_version));
}

std::string IfTypeConstraintDescription(int since_version) {
  if (since_version == 30) {
    return kControlFlowTypesIr14Description;
  }
  return since_version == 13 ? "All Tensor and Sequence types" : "All Tensor types";
}

LightOpSchema MakeIfSchema(int since_version) {
  return LightOpSchema(
             "If", kOnnxDomain, since_version, MakeIfDoc(),
             {
                 {"cond", "Condition for the if. The tensor must contain a single element.", "B"},
             },
             {
                 {"outputs", MakeIfOutputDescription(since_version), "V"},
             },
             {
                 {"V", IfTypes(since_version), IfTypeConstraintDescription(since_version)},
                 {"B", {TensorType::kBool}, "Only bool"},
             },
             {
                 AttributeParam{"then_branch", MakeIfThenBranchAttributeDescription(),
                                AttributeType::GRAPH,
                                /*required=*/true, std::monostate{}},
                 AttributeParam{"else_branch", MakeIfElseBranchAttributeDescription(),
                                AttributeType::GRAPH,
                                /*required=*/true, std::monostate{}},
             })
      .set_min_output(1)
      .set_max_output(std::numeric_limits<int>::max())
      .set_node_determinism(LightOpSchema::NodeDeterminism::NonDeterministic);
}

std::vector<TensorType> LoopTypes(int since_version) {
  if (since_version == 30) {
    return ControlFlowTypesIr14();
  }
  if (since_version >= 13) {
    std::vector<TensorType> types = AllTensorTypes();
    const std::vector<TensorType> seq_types = AllTensorSequenceTypes();
    types.insert(types.end(), seq_types.begin(), seq_types.end());
    return types;
  }
  if (since_version == 11 || since_version == 1) {
    return AllTensorTypes();
  }
  throw SchemaError("Unsupported Loop since_version: " + std::to_string(since_version));
}

std::string LoopTypeConstraintDescription(int since_version) {
  if (since_version == 30) {
    return kControlFlowTypesIr14Description;
  }
  return since_version >= 13 ? "All Tensor and Sequence types" : "All Tensor types";
}

LightOpSchema MakeLoopSchema(int since_version) {
  return LightOpSchema(
             "Loop", kOnnxDomain, since_version, MakeLoopDoc(since_version),
             {
                 {"M",
                  "A maximum trip-count for the loop specified at runtime. Optional. "
                  "Pass empty string to skip.",
                  "I"},
                 {"cond", "A boolean termination condition. Optional. Pass empty string to skip.",
                  "B"},
                 {"v_initial",
                  "The initial values of any loop-carried dependencies (values that "
                  "change across loop iterations)",
                  "V"},
             },
             {
                 {"v_final_and_scan_outputs", MakeLoopOutputDescription(since_version), "V"},
             },
             {
                 {"V", LoopTypes(since_version), LoopTypeConstraintDescription(since_version)},
                 {"I", {TensorType::kInt64}, "tensor of int64, which should be a scalar."},
                 {"B", {TensorType::kBool}, "tensor of bool, which should be a scalar."},
             },
             {
                 AttributeParam{"body", MakeLoopBodyAttributeDescription(), AttributeType::GRAPH,
                                /*required=*/true, std::monostate{}},
             })
      .set_min_output(1)
      .set_max_output(std::numeric_limits<int>::max())
      .set_node_determinism(LightOpSchema::NodeDeterminism::NonDeterministic);
}

LightOpSchema MakeScanSchema(int since_version) {
  std::vector<FormalParameter> inputs;
  if (since_version == 8) {
    inputs.push_back({"sequence_lens",
                      "Optional tensor specifying lengths of the sequences in a batch. "
                      "If this input is not specified, all sequences are assumed to be of "
                      "the maximum sequence length (the dimension of the sequence axis of "
                      "the scan_input tensors).",
                      "I"});
  }
  inputs.push_back({"initial_state_and_scan_inputs",
                    "Initial values of the loop's N state variables followed by M scan_inputs",
                    "V"});

  std::vector<TypeConstraintParam> type_constraints;
  if (since_version == 8) {
    type_constraints.push_back({"I", {TensorType::kInt64}, "Int64 tensor"});
  }
  if (since_version == 30) {
    type_constraints.push_back({"V", AllTensorTypesIr14(), "All Tensor types up to IRv14."});
  } else {
    type_constraints.push_back({"V", AllTensorTypes(), "All Tensor types"});
  }

  std::vector<AttributeParam> attributes;
  attributes.push_back(AttributeParam{"body", MakeScanBodyAttributeDescription(),
                                      AttributeType::GRAPH,
                                      /*required=*/true, std::monostate{}});
  attributes.push_back(AttributeParam{
      "num_scan_inputs", MakeScanNumScanInputsAttributeDescription(), AttributeType::INT,
      /*required=*/true, std::monostate{}});
  if (since_version == 8) {
    attributes.push_back(AttributeParam{"directions", MakeScanDirectionsAttributeDescription(),
                                        AttributeType::INTS,
                                        /*required=*/false, std::monostate{}});
  } else {
    attributes.push_back(AttributeParam{
        "scan_input_directions", MakeScanInputDirectionsAttributeDescription(), AttributeType::INTS,
        /*required=*/false, std::monostate{}});
    attributes.push_back(AttributeParam{"scan_output_directions",
                                        MakeScanOutputDirectionsAttributeDescription(),
                                        AttributeType::INTS,
                                        /*required=*/false, std::monostate{}});
    attributes.push_back(AttributeParam{"scan_input_axes", MakeScanInputAxesAttributeDescription(),
                                        AttributeType::INTS,
                                        /*required=*/false, std::monostate{}});
    attributes.push_back(AttributeParam{
        "scan_output_axes", MakeScanOutputAxesAttributeDescription(), AttributeType::INTS,
        /*required=*/false, std::monostate{}});
  }

  return LightOpSchema(
             "Scan", kOnnxDomain, since_version, MakeScanDoc(since_version), std::move(inputs),
             {
                 {"final_state_and_scan_outputs",
                  "Final values of the loop's N state variables followed by K scan_outputs", "V"},
             },
             std::move(type_constraints), std::move(attributes))
      .set_min_output(1)
      .set_max_output(std::numeric_limits<int>::max())
      .set_node_determinism(LightOpSchema::NodeDeterminism::NonDeterministic);
}

} // namespace

std::vector<LightOpSchema> GetAllOnnxOpControlflowSchemasWithHistory(const std::string &op_type,
                                                                     bool init_doc) {
  static const std::map<std::string, SchemaBuilder> builders = {
      {"If",
       [] {
         return std::vector<LightOpSchema>{
             MakeIfSchema(30),
             MakeIfSchema(13),
             MakeIfSchema(11),
             MakeIfSchema(1),
         };
       }},
      {"Loop",
       [] {
         return std::vector<LightOpSchema>{
             MakeLoopSchema(30),
             MakeLoopSchema(13),
             MakeLoopSchema(11),
             MakeLoopSchema(1),
         };
       }},
      {"Scan",
       [] {
         return std::vector<LightOpSchema>{
             MakeScanSchema(30),
             MakeScanSchema(11),
             MakeScanSchema(9),
             MakeScanSchema(8),
         };
       }},
  };
  return CollectSchemasFromBuilders(builders, op_type, init_doc);
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_op::controlflow
