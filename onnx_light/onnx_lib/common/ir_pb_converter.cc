// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// ATTENTION: The code in this file is highly EXPERIMENTAL.
// Adventurous users should note that the APIs will probably change.

#include "onnx_lib/common/ir_pb_converter.h"

#include <memory>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE {

// Part 1: convert ONNX Protobuf to IR
static std::unique_ptr<Graph> graphProtoToGraph(const GraphProto &gp, bool nested,
                                                int64_t ir_version = IR_VERSION);

static Tensor tensorProtoToTensor(const TensorProto &tp) {
  Tensor ret;

  ret.sizes().reserve(tp.dims().size());
  for (int i = 0; i < static_cast<int>(tp.dims().size()); i++) {
    ret.sizes().push_back(static_cast<int64_t>(tp.dims()[i]));
  }

  ret.elem_type() = tp.data_type();
  switch (tp.data_type()) {
  case TensorProto::DataType::FLOAT:
  case TensorProto::DataType::COMPLEX64: {
    ret.floats().reserve(tp.float_data().size());
    for (int i = 0; i < static_cast<int>(tp.float_data().size()); i++) {
      ret.floats().push_back(tp.float_data()[i]);
    }
    break;
  }
  case TensorProto::DataType::FLOAT16:
  case TensorProto::DataType::BFLOAT16:
  case TensorProto::DataType::BOOL:
  case TensorProto::DataType::UINT2:
  case TensorProto::DataType::INT2:
  case TensorProto::DataType::UINT4:
  case TensorProto::DataType::INT4:
  case TensorProto::DataType::INT8:
  case TensorProto::DataType::INT16:
  case TensorProto::DataType::INT32:
  case TensorProto::DataType::UINT8:
  case TensorProto::DataType::UINT16:
  case TensorProto::DataType::FLOAT8E4M3FN:
  case TensorProto::DataType::FLOAT8E4M3FNUZ:
  case TensorProto::DataType::FLOAT8E5M2:
  case TensorProto::DataType::FLOAT8E5M2FNUZ:
  case TensorProto::DataType::FLOAT8E8M0:
  case TensorProto::DataType::FLOAT6E2M3:
  case TensorProto::DataType::FLOAT6E3M2:
  case TensorProto::DataType::FLOAT4E2M1: {
    ret.int32s().reserve(tp.int32_data().size());
    for (int i = 0; i < static_cast<int>(tp.int32_data().size()); i++) {
      ret.int32s().push_back(tp.int32_data()[i]);
    }
    break;
  }
  case TensorProto::DataType::INT64:
  case TensorProto::DataType::TIMESTAMP:
  case TensorProto::DataType::DURATION: {
    ret.int64s().reserve(tp.int64_data().size());
    for (int i = 0; i < static_cast<int>(tp.int64_data().size()); i++) {
      ret.int64s().push_back(tp.int64_data()[i]);
    }
    break;
  }
  case TensorProto::DataType::UINT32:
  case TensorProto::DataType::UINT64: {
    ret.uint64s().reserve(tp.uint64_data().size());
    for (int i = 0; i < static_cast<int>(tp.uint64_data().size()); i++) {
      ret.uint64s().push_back(tp.uint64_data()[i]);
    }
    break;
  }
  case TensorProto::DataType::DOUBLE:
  case TensorProto::DataType::COMPLEX128: {
    ret.doubles().reserve(tp.double_data().size());
    for (int i = 0; i < static_cast<int>(tp.double_data().size()); i++) {
      ret.doubles().push_back(tp.double_data()[i]);
    }
    break;
  }
  case TensorProto::DataType::STRING: {
    ret.strings().reserve(tp.string_data().size());
    for (int i = 0; i < static_cast<int>(tp.string_data().size()); i++) {
      ret.strings().push_back(tp.string_data()[i]);
    }
    break;
  }
  case TensorProto::DataType::UNDEFINED:
    [[fallthrough]];
  default:
    fail_convert("Unknown tensor data type");
  }

  // The only way to know if we should be using raw_data or
  // <type>_data is to look at which of them is size zero.
  if (tp.has_raw_data()) {
    {
      const utils::ByteSpan &_rd = tp.ref_raw_data();
      ret.set_raw_data(std::string(reinterpret_cast<const char *>(_rd.data()), _rd.size()));
    }
  }

  if (tp.has_name()) {
    ret.setName(tp.name());
  }
  if (tp.has_segment()) {
    ret.set_segment_begin_and_end(tp.segment().begin(), tp.segment().end());
  }

  for (int i = 0; i < static_cast<int>(tp.external_data().size()); i++) {
    ret.external_data().emplace_back(tp.external_data()[i].key(), tp.external_data()[i].value());
  }
  if (tp.has_data_location()) {
    ret.data_location() = tp.data_location();
  }
  return ret;
}

static void convertAttribute(const AttributeProto &ap, Node &n,
                             const int64_t ir_version = IR_VERSION) {
  Symbol sym = Symbol(ap.name());
  if (ap.has_ref_attr_name()) {
    n.ref_(sym, ap);
    return;
  }
  switch (ap.type()) {
  case AttributeProto::AttributeType::FLOAT:
    n.f_(sym, ap.f());
    break;
  case AttributeProto::AttributeType::FLOATS: {
    std::vector<double> floats;
    floats.reserve(ap.floats().size());
    for (int i = 0; i < static_cast<int>(ap.floats().size()); i++) {
      floats.push_back(ap.floats()[i]);
    }
    n.fs_(sym, std::move(floats));
    break;
  }
  case AttributeProto::AttributeType::INT:
    n.i_(sym, ap.i());
    break;
  case AttributeProto::AttributeType::INTS: {
    std::vector<int64_t> ints;
    ints.reserve(ap.ints().size());
    for (int i = 0; i < static_cast<int>(ap.ints().size()); i++) {
      ints.push_back(ap.ints()[i]);
    }
    n.is_(sym, std::move(ints));
    break;
  }
  case AttributeProto::AttributeType::STRING:
    n.s_(sym, ap.s());
    break;
  case AttributeProto::AttributeType::STRINGS: {
    std::vector<std::string> strings;
    strings.reserve(ap.strings().size());
    for (int i = 0; i < static_cast<int>(ap.strings().size()); i++) {
      strings.push_back(ap.strings()[i]);
    }
    n.ss_(sym, std::move(strings));
    break;
  }
  case AttributeProto::AttributeType::TENSOR:
    n.t_(sym, tensorProtoToTensor(ap.t()));
    break;
  case AttributeProto::AttributeType::TENSORS: {
    std::vector<Tensor> tensors;
    tensors.reserve(ap.tensors().size());
    for (int i = 0; i < static_cast<int>(ap.tensors().size()); i++) {
      tensors.emplace_back(tensorProtoToTensor(ap.tensors()[i]));
    }
    n.ts_(sym, std::move(tensors));
    break;
  }
  case AttributeProto::AttributeType::TYPE_PROTO:
    n.tp_(sym, ap.tp());
    break;
  case AttributeProto::AttributeType::TYPE_PROTOS: {
    std::vector<TypeProto> types;
    types.reserve(ap.type_protos().size());
    for (int i = 0; i < static_cast<int>(ap.type_protos().size()); i++) {
      types.push_back(ap.type_protos()[i]);
    }
    n.tps_(sym, std::move(types));
    break;
  }
  case AttributeProto::AttributeType::GRAPH:
    n.g_(sym, graphProtoToGraph(ap.g(), true, ir_version));
    break;
  case AttributeProto::AttributeType::GRAPHS: {
    std::vector<std::shared_ptr<Graph>> graphs;
    graphs.reserve(ap.graphs().size());
    for (int i = 0; i < static_cast<int>(ap.graphs().size()); i++) {
      graphs.push_back(graphProtoToGraph(ap.graphs()[i], true, ir_version));
    }
    n.gs_(sym, std::move(graphs));
    break;
  }
  case AttributeProto::AttributeType::SPARSE_TENSOR:
  case AttributeProto::AttributeType::SPARSE_TENSORS:
    fail_convert("Sparse tensors not supported.");
    break;
  case AttributeProto::AttributeType::UNDEFINED:
    fail_convert("Unknown tensor data type");
    break;
  }
}

static void convertAttributes(const NodeProto &np, Node &n, const int64_t ir_version = IR_VERSION) {
  for (int i = 0; i < static_cast<int>(np.attribute().size()); i++) {
    convertAttribute(np.attribute()[i], n, ir_version);
  }
}

static std::vector<Dimension> tensorShapeProtoToDimensions(const TensorShapeProto &tsp) {
  std::vector<Dimension> dims;
  dims.reserve(tsp.dim().size());
  for (int i = 0; i < static_cast<int>(tsp.dim().size()); i++) {
    if (tsp.dim()[i].has_dim_value()) {
      dims.emplace_back(tsp.dim()[i].dim_value());
    } else if (tsp.dim()[i].has_dim_param()) {
      dims.emplace_back(tsp.dim()[i].dim_param());
    } else {
      // a dimension that has neither dim_value nor dim_param set
      // represents an unknown dimension unrelated to other unknown dimensions.
      dims.emplace_back();
    }
  }
  return dims;
}

// Creates a placeholder kCaptured Value for a name not yet defined in the graph.
// Used for values captured from an enclosing scope in nested (subgraph) contexts.
// Returns the newly-inserted Value pointer.
static Value *createDummyValue(const std::unique_ptr<Graph> &g, const std::string &name,
                               std::unordered_map<std::string, Value *> &value_by_name_of) {
  auto *undef = g->create(kCaptured, 1);
  g->appendNode(undef);
  Value *v = undef->outputs()[0];
  v->setUniqueName(name);
  value_by_name_of[name] = v;
  return v;
}

std::unique_ptr<Graph> graphProtoToGraph(const GraphProto &gp, bool nested,
                                         const int64_t ir_version) {
  // The internal IR only represents dense initializers. Reject even unused
  // sparse initializers rather than silently dropping them during export.
  if (!gp.sparse_initializer().empty()) {
    fail_convert("Sparse initializers are not supported by the version converter.");
  }
  auto g = std::make_unique<Graph>();

  if (gp.has_name()) {
    g->setName(gp.name());
  }
  if (gp.has_doc_string()) {
    g->setDocString(gp.doc_string());
  }
  g->setMetadataProps({gp.metadata_props().begin(), gp.metadata_props().end()});

  // Values are created (as in `new Value(..)`) by the Node that
  // outputs them. Therefore we initialize the Nodes and Values in
  // several stages.
  //
  // 1) add all input (to the graph) Values, owned by the sentinel Param node
  // 2) add all Nodes and their output Values, but don't initialize inputs
  // 3) initialize inputs of all Nodes
  // 4) initialize inputs of the Return sentinel node
  // 5) fill in type info for graph outputs, and register them as outputs
  // 6) fill in type info for Values from the value_info list in the graph

  // In ONNX proto land, Values are just strings. We are going to make
  // objects out of them, and equal strings must be mapped to the same
  // Value object.
  std::unordered_map<std::string, Value *> value_by_name_of;

  // We initialize Node inputs in a separate pass from the Nodes
  // themselves. To do so, we need to have access to the names of the
  // inputs.
  std::unordered_map<Node *, std::vector<std::string>> inputs_by_node;

  {
    // ONNX represents optional arguments in two ways
    //  - they are simply not provided
    //  - OR the empty string is passed as the input name
    // This is to handle that second case, which needs a dummy node to
    // be representable in the graph IR.
    auto *n = g->create(kUndefined, 1);
    g->appendNode(n);
    n->outputs()[0]->setUniqueName("");
    value_by_name_of[""] = n->outputs()[0];
  }

  for (int i = 0; i < static_cast<int>(gp.input().size()); i++) {
    const auto &vip = gp.input()[i];
    auto *v = g->addInput();
    const auto &tensor_type = vip.type().tensor_type();
    if (tensor_type.has_elem_type()) {
      v->setElemType(tensor_type.elem_type());
    }
    if (tensor_type.has_shape()) {
      v->setSizes(tensorShapeProtoToDimensions(tensor_type.shape()));
    }
    if (!vip.type().has_tensor_type()) {
      v->type() = std::make_unique<TypeProto>(vip.type());
    }
    if (vip.has_doc_string()) {
      v->setDocString(vip.doc_string());
    }
    v->setUniqueName(vip.name());
    value_by_name_of[vip.name()] = v;
  }

  // initializers should be added before all nodes,
  // otherwise getNextUnique() may conflicts with an existing initializer name.
  for (int i = 0; i < static_cast<int>(gp.initializer().size()); ++i) {
    auto init = tensorProtoToTensor(gp.initializer()[i]);
    // If ir_version >= 4, initializer does not have to be included in input
    // Create a Value from initializer by addInitializerNode if name does not exist in input
    // and save it into value_by_name_of for later use (node input)
    if (ir_version >= 4 && value_by_name_of.count(init.name()) == 0) {
      value_by_name_of[init.name()] = g->addInitializerAndCreateValue(init);
    } else {
      // If ir_version < 4 or the initializer exists in input
      // Simply add initializer without creating new value
      // which means it will prioritize input value over initializer value if both exist
      g->addInitializer(init);
    }
  }

  for (int i = 0; i < static_cast<int>(gp.node().size()); i++) {
    const auto &np = gp.node()[i];
    const auto kind = Symbol(np.op_type());
    if (kind == kCaptured && np.output().size() != 1) {
      fail_convert("Captured node must have exactly one output.");
    }
    auto *n = g->create(kind, /* num_outputs = */ np.output().size());
    n->setMetadataProps({np.metadata_props().begin(), np.metadata_props().end()});
    g->appendNode(n);
    for (int j = 0; j < static_cast<int>(np.output().size()); j++) {
      auto *out = n->outputs()[j];
      // we don't know the real type here, so that's done in a later pass
      out->setElemType(TensorProto::DataType::UNDEFINED);
      out->setUniqueName(np.output()[j]);
      value_by_name_of[np.output()[j]] = out;
    }
    convertAttributes(np, *n, ir_version);
    std::vector<std::string> inputs;
    inputs.reserve(np.input().size());
    for (int j = 0; j < static_cast<int>(np.input().size()); j++) {
      inputs.push_back(np.input()[j]);
    }
    inputs_by_node[n] = inputs;
    if (np.has_doc_string()) {
      n->setDocString(np.doc_string());
    }
    if (np.has_name()) {
      n->setName(np.name());
    }
    if (np.has_domain()) {
      n->setDomain(np.domain());
    }
    if (np.has_overload()) {
      n->setOverload(np.overload());
    }
  }

  for (auto *n : g->nodes()) {
    auto search = inputs_by_node.find(n);
    if (search == inputs_by_node.end()) {
      continue;
    }
    for (const auto &input : search->second) {
      if (!value_by_name_of.count(input) && nested) {
        // Undefined reference to an input in a nested block. This may be a
        // captured value. Create a dummy node that we ignore later.
        createDummyValue(g, input, value_by_name_of);
      }

      if (!value_by_name_of.count(input)) {
        fail_convert("Input ", input, " is undefined!");
      }
      n->addInput(value_by_name_of.at(input));
    }
  }

  for (int i = 0; i < static_cast<int>(gp.output().size()); i++) {
    const auto &output = gp.output()[i];
    const std::string output_name = output.name();
    auto it = value_by_name_of.find(output_name);
    Value *output_value = nullptr;
    if (it != value_by_name_of.end()) {
      output_value = it->second;
    } else if (nested) {
      // Undefined reference: a value captured from an enclosing scope.
      output_value = createDummyValue(g, output_name, value_by_name_of);
    } else {
      fail_convert("Output ", output_name, " is undefined!");
    }
    const auto &output_tensor_type = output.type().tensor_type();
    if (output_tensor_type.has_elem_type()) {
      output_value->setElemType(output_tensor_type.elem_type());
    }
    if (output_tensor_type.has_shape()) {
      output_value->setSizes(tensorShapeProtoToDimensions(output_tensor_type.shape()));
    }
    if (!output.type().has_tensor_type()) {
      output_value->type() = std::make_unique<TypeProto>(output.type());
    }
    if (output.has_doc_string()) {
      output_value->setDocString(output.doc_string());
    }
    g->registerOutput(output_value);
  }

  for (int i = 0; i < static_cast<int>(gp.value_info().size()); i++) {
    const auto &tensor_type = gp.value_info()[i].type().tensor_type();
    auto it = value_by_name_of.find(gp.value_info()[i].name());
    if (it == value_by_name_of.end()) {
      // Ideally the model should not have a value_info whose name does not exist in the graph
      // (unused); simply skip it
      continue;
    }
    Value *v = it->second;
    if (tensor_type.has_elem_type()) {
      v->setElemType(tensor_type.elem_type());
    }
    if (tensor_type.has_shape()) {
      v->setSizes(tensorShapeProtoToDimensions(tensor_type.shape()));
    }
    if (!gp.value_info()[i].type().has_tensor_type()) {
      v->type() = std::make_unique<TypeProto>(gp.value_info()[i].type());
    }
    if (gp.value_info()[i].has_doc_string()) {
      v->setDocString(gp.value_info()[i].doc_string());
    }
  }

  return g;
}

std::unique_ptr<Graph> ImportModelProto(const ModelProto &mp) {
  if (!mp.has_ir_version()) {
    return nullptr;
  }
  if (mp.ir_version() <= 1) {
    // ir_version=1 is not supported and ir_version=0 is illegal
    return nullptr;
  }

  std::unique_ptr<Graph> g(graphProtoToGraph(mp.graph(), false, mp.ir_version()));
  for (int i = 0; i < static_cast<int>(mp.opset_import().size()); i++) {
    OpSetID new_opset_version(mp.opset_import()[i].domain(), mp.opset_import()[i].version());
    g->forSelfAndEachSubGraph([&new_opset_version](Graph *graph) {
      graph->opset_versions_mutable().emplace_back(new_opset_version);
    });
  }
  return g;
}

// Part 2: convert IR to ONNX Protobuf
static std::string value_name(const Value &n) { return n.uniqueName(); }

static void encodeGraph(GraphProto &p_g, const std::shared_ptr<Graph> &g);

static void encodeTensor(TensorProto &p, const Tensor &tensor) {
  if (tensor.hasName()) {
    p.set_name(tensor.name());
  }
  if (tensor.is_segment()) {
    TensorProto::Segment segment;
    segment.set_begin(tensor.segment_begin());
    segment.set_end(tensor.segment_end());
    p.ref_segment().CopyFrom(segment);
  }
  for (auto d : tensor.sizes()) {
    p.dims().push_back(static_cast<uint64_t>(d));
  }
  p.set_data_type(tensor.elem_type());
  switch (tensor.elem_type()) {
  case TensorProto::DataType::FLOAT:
  case TensorProto::DataType::COMPLEX64: {
    for (float x : tensor.floats()) {
      p.float_data().push_back(float(x));
    }
    break;
  }
  case TensorProto::DataType::FLOAT16:
  case TensorProto::DataType::BFLOAT16:
  case TensorProto::DataType::FLOAT8E4M3FN:
  case TensorProto::DataType::FLOAT8E4M3FNUZ:
  case TensorProto::DataType::FLOAT8E5M2:
  case TensorProto::DataType::FLOAT8E5M2FNUZ:
  case TensorProto::DataType::FLOAT8E8M0:
  case TensorProto::DataType::FLOAT4E2M1:
  case TensorProto::DataType::BOOL:
  case TensorProto::DataType::UINT2:
  case TensorProto::DataType::INT2:
  case TensorProto::DataType::INT4:
  case TensorProto::DataType::UINT4:
  case TensorProto::DataType::INT8:
  case TensorProto::DataType::INT16:
  case TensorProto::DataType::INT32:
  case TensorProto::DataType::UINT8:
  case TensorProto::DataType::UINT16:
  case TensorProto::DataType::FLOAT6E2M3:
  case TensorProto::DataType::FLOAT6E3M2: {
    for (int32_t x : tensor.int32s()) {
      p.int32_data().push_back(int32_t(x));
    }
    break;
  }
  case TensorProto::DataType::INT64:
  case TensorProto::DataType::TIMESTAMP:
  case TensorProto::DataType::DURATION: {
    for (int64_t x : tensor.int64s()) {
      p.int64_data().push_back(int64_t(x));
    }
    break;
  }
  case TensorProto::DataType::UINT32:
  case TensorProto::DataType::UINT64: {
    for (uint64_t x : tensor.uint64s()) {
      p.uint64_data().push_back(uint64_t(x));
    }
    break;
  }
  case TensorProto::DataType::DOUBLE:
  case TensorProto::DataType::COMPLEX128: {
    for (double x : tensor.doubles()) {
      p.double_data().push_back(double(x));
    }
    break;
  }
  case TensorProto::DataType::STRING: {
    for (const std::string &x : tensor.strings()) {
      p.string_data().push_back(utils::String(x));
    }
    break;
  }
  case TensorProto::DataType::UNDEFINED:
    [[fallthrough]];
  default:
    fail_convert("Unknown tensor data type");
  }
  if (tensor.is_raw_data()) {
    {
      const std::string &_raw_s = tensor.raw();
      p.ref_raw_data() =
          std::vector<uint8_t>(reinterpret_cast<const uint8_t *>(_raw_s.data()),
                               reinterpret_cast<const uint8_t *>(_raw_s.data()) + _raw_s.size());
    }
  }
  if (!tensor.external_data().empty()) {
    for (const auto &[key, value] : tensor.external_data()) {
      auto *external_data = p.add_external_data();
      external_data->set_key(key);
      external_data->set_value(value);
    }
  }
  if (tensor.has_data_location()) {
    p.ref_data_location() = tensor.data_location();
  }
}

static void addAttribute(NodeProto &n_p, const Node &n, Symbol name) {
  auto *attr = n_p.add_attribute();
  attr->set_name(name.toString());
  switch (n.kindOf(name)) {
  case AttributeKind::f: {
    attr->set_f(static_cast<float>(n.f(name)));
    attr->set_type(AttributeProto::AttributeType::FLOAT);
  } break;
  case AttributeKind::fs: {
    attr->set_type(AttributeProto::AttributeType::FLOATS);
    for (const auto &v : n.fs(name))
      attr->floats().push_back(static_cast<float>(v));
  } break;
  case AttributeKind::i: {
    attr->set_type(AttributeProto::AttributeType::INT);
    attr->set_i(n.i(name));
  } break;
  case AttributeKind::is: {
    attr->set_type(AttributeProto::AttributeType::INTS);
    for (const auto &v : n.is(name))
      attr->ints().push_back(int64_t(v));
  } break;
  case AttributeKind::s: {
    attr->set_type(AttributeProto::AttributeType::STRING);
    attr->set_s(n.s(name));
  } break;
  case AttributeKind::ss: {
    attr->set_type(AttributeProto::AttributeType::STRINGS);
    for (const auto &v : n.ss(name))
      attr->strings().push_back(utils::String(v));
  } break;
  case AttributeKind::t: {
    attr->set_type(AttributeProto::AttributeType::TENSOR);
    auto *t = attr->add_t();
    encodeTensor(*t, n.t(name));
  } break;
  case AttributeKind::ts: {
    attr->set_type(AttributeProto::AttributeType::TENSORS);
    for (const auto &v : n.ts(name)) {
      auto *t = attr->add_tensors();
      encodeTensor(*t, v);
    }
  } break;
  case AttributeKind::g: {
    attr->set_type(AttributeProto::AttributeType::GRAPH);
    auto *g = attr->add_g();
    encodeGraph(*g, n.g(name));
  } break;
  case AttributeKind::gs: {
    attr->set_type(AttributeProto::AttributeType::GRAPHS);
    for (const auto &v : n.gs(name)) {
      auto *g = attr->add_graphs();
      encodeGraph(*g, v);
    }
  } break;
  case AttributeKind::tp: {
    attr->set_type(AttributeProto::AttributeType::TYPE_PROTO);
    auto *tp = attr->add_tp();
    tp->CopyFrom(n.tp(name));
  } break;
  case AttributeKind::tps: {
    attr->set_type(AttributeProto::AttributeType::TYPE_PROTOS);
    for (const auto &v : n.tps(name)) {
      auto *tp = attr->add_type_protos();
      tp->CopyFrom(v);
    }
  } break;
  case AttributeKind::ref:
    attr->CopyFrom(n.ref(name));
    break;
  }
}

static void encodeTypeProtoTensorType(TypeProto::Tensor &tensor_type, const Value &n) {
  if (n.elemType() != 0) {
    tensor_type.set_elem_type(n.elemType());
  }
  if (n.has_sizes()) {
    TensorShapeProto *shape = tensor_type.add_shape();
    for (const Dimension &d : n.sizes()) {
      auto *dim = shape->add_dim();
      if (!d.is_unknown) {
        if (d.is_int) {
          dim->set_dim_value(d.dim);
        } else {
          dim->set_dim_param(d.param);
        }
      }
    }
  }
}

static void encodeValueInfo(ValueInfoProto &v, Value &n) {
  v.set_name(value_name(n));
  if (n.elemType() != 0 || n.has_sizes()) {
    TypeProto *t = v.add_type();
    TypeProto::Tensor *tensor_type = t->add_tensor_type();
    encodeTypeProtoTensorType(*tensor_type, n);
  } else if (n.type()) {
    v.add_type()->CopyFrom(*n.type());
  }
  if (n.has_doc_string()) {
    v.set_doc_string(n.docString());
  }
}

static void encodeGraph(GraphProto &p_g, const std::shared_ptr<Graph> &g) {
  for (const auto &prop : g->metadataProps()) {
    p_g.add_metadata_props()->CopyFrom(prop);
  }
  if (g->has_name()) {
    p_g.set_name(g->name());
  }

  if (g->has_doc_string()) {
    p_g.set_doc_string(g->docString());
  }

  for (auto *input : g->inputs()) {
    ValueInfoProto *v = p_g.add_input();
    encodeValueInfo(*v, *input);
  }
  for (auto *output : g->outputs()) {
    ValueInfoProto *v = p_g.add_output();
    encodeValueInfo(*v, *output);
  }

  std::unordered_set<Value *> graph_outputs(g->outputs().begin(), g->outputs().end());

  for (auto *node : g->nodes()) {
    if (node->kind() == kUndefined || node->kind() == kCaptured) {
      // Undefined nodes are used to represent optional inputs that are not
      // provided.
      continue;
    }
    auto *p_n = p_g.add_node();
    for (const auto &prop : node->metadataProps()) {
      p_n->add_metadata_props()->CopyFrom(prop);
    }
    for (auto *input : node->inputs()) {
      if (input->node()->kind() == kUndefined) {
        p_n->input().push_back(utils::String(""));
      } else {
        p_n->input().push_back(utils::String(value_name(*input)));
      }
    }
    for (auto *output : node->outputs()) {
      p_n->output().push_back(utils::String(value_name(*output)));
      // only save it if
      //  - it has actual information worth saving
      //  - it's not already saved in the graph outputs value info
      if (graph_outputs.find(output) != graph_outputs.end()) {
        continue;
      }
      if (output->elemType() == TensorProto::DataType::UNDEFINED && !output->has_sizes() &&
          (output->type() == nullptr || !output->type()->has_type()) && !output->has_doc_string()) {
        continue;
      }
      ValueInfoProto *v = p_g.add_value_info();
      encodeValueInfo(*v, *output);
    }
    p_n->set_op_type(node->kind().toString());
    for (auto attr_name : node->attributeNames()) {
      addAttribute(*p_n, *node, attr_name);
    }
    if (node->has_doc_string()) {
      p_n->set_doc_string(node->docString());
    }
    if (node->has_name()) {
      p_n->set_name(node->name());
    }
    if (node->has_domain()) {
      p_n->set_domain(node->domain());
    }
    if (node->has_overload()) {
      p_n->set_overload(node->overload());
    }
  }

  auto num_initializers = g->initializers().size();
  for (unsigned int i = 0; i < num_initializers; i++) {
    auto *p = p_g.add_initializer();
    p->set_name(g->initializer_names()[i]);
    encodeTensor(*p, g->initializers()[i]);
  }
}

void ExportModelProto(ModelProto *p_m, const std::shared_ptr<Graph> &g) {
  GraphProto *p_g = p_m->add_graph();
  encodeGraph(*p_g, g);
  // Add new opset_versions
  p_m->clr_opset_import();
  for (const OpSetID &opset : g->opset_versions_mutable()) {
    OperatorSetIdProto *opset_version_output = p_m->add_opset_import();
    opset_version_output->set_domain(opset.domain());
    opset_version_output->set_version(opset.version());
  }
}

ModelProto PrepareOutput(const ModelProto &mp_in) {
  ModelProto mp_out{};

  if (mp_in.has_ir_version()) {
    mp_out.set_ir_version(mp_in.ir_version());
  }
  if (mp_in.has_producer_name()) {
    mp_out.set_producer_name(mp_in.producer_name());
  }
  if (mp_in.has_producer_version()) {
    mp_out.set_producer_version(mp_in.producer_version());
  }
  if (mp_in.has_domain()) {
    mp_out.set_domain(mp_in.domain());
  }
  if (mp_in.has_model_version()) {
    mp_out.set_model_version(mp_in.model_version());
  }
  if (mp_in.has_doc_string()) {
    mp_out.set_doc_string(mp_in.doc_string());
  }
  for (int i = 0; i < static_cast<int>(mp_in.opset_import().size()); i++) {
    const auto &oi_in = mp_in.opset_import()[i];
    auto *oi_out = mp_out.add_opset_import();
    if (oi_in.has_domain()) {
      oi_out->set_domain(oi_in.domain());
    }
    if (oi_in.has_version()) {
      oi_out->set_version(oi_in.version());
    }
  }
  for (int i = 0; i < static_cast<int>(mp_in.metadata_props().size()); i++) {
    const auto &pp_in = mp_in.metadata_props()[i];
    auto *pp_out = mp_out.add_metadata_props();
    if (pp_in.has_key()) {
      pp_out->set_key(pp_in.key());
    }
    if (pp_in.has_value()) {
      pp_out->set_value(pp_in.value());
    }
  }

  mp_out.functions().extend(mp_in.functions());
  return mp_out;
}

void assertNonNull(const std::shared_ptr<Graph> &g) {
  ONNX_ASSERTM(g.get() != nullptr,
               "Warning: onnx version converter is unable to parse input model. "
               "(The IR version of the ONNX model may be too old.)")
}

} // namespace ONNX_LIGHT_NAMESPACE
