#include "onnx_verify.h"
#include <gtest/gtest.h>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;

namespace {

ModelProto MakeValidModel() {
  ModelProto model;
  model.add_opset("", 18);
  GraphProto &graph = *model.add_graph();
  graph.set_name("g");

  ValueInfoProto *input = graph.add_input();
  input->set_name("x");
  input->ref_type().ref_tensor_type().set_elem_type(TensorProto::FLOAT);
  input->ref_type().ref_tensor_type().ref_shape().ref_dim();

  ValueInfoProto *output = graph.add_output();
  output->set_name("y");
  output->ref_type().ref_tensor_type().set_elem_type(TensorProto::FLOAT);
  output->ref_type().ref_tensor_type().ref_shape().ref_dim();

  NodeProto *node = graph.add_node();
  node->set_op_type("Identity");
  node->add_input("x");
  node->add_output("y");
  return model;
}

FunctionProto MakeValidFunction() {
  FunctionProto function;
  function.set_name("f");
  function.add_opset("", 18);
  function.add_input("a");
  function.add_output("b");
  auto *node = function.add_node();
  node->set_op_type("Identity");
  node->add_input("a");
  node->add_output("b");
  return function;
}

ModelProto MakePersistentModel() {
  ModelProto model = MakeValidModel();
  auto *binding = model.mutable_graph()->add_persistent_bindings();
  binding->set_input_name("x");
  binding->set_output_name("y");
  return model;
}

GraphProto MakeCapturingGraph() {
  GraphProto graph = MakeValidModel().graph();
  graph.clear_input();
  return graph;
}

GraphProto *AddNestedGraph(NodeProto &node, bool repeated) {
  auto *attribute = node.add_attribute();
  attribute->set_name(repeated ? "bodies" : "body");
  attribute->set_type(repeated ? AttributeProto::GRAPHS : AttributeProto::GRAPH);
  return repeated ? attribute->add_graphs() : attribute->mutable_g();
}

void ExpectPersistentBindingError(const GraphProto &graph, const std::string &message) {
  try {
    VerifyPersistentBindings(nullptr, graph);
    FAIL() << "Invalid persistent binding was accepted.";
  } catch (const std::invalid_argument &error) {
    EXPECT_NE(std::string(error.what()).find(message), std::string::npos) << error.what();
  }
}

void ExpectModelVerificationError(const ModelProto &model, const std::string &message) {
  try {
    VerifyModel(model);
    FAIL() << "Invalid model was accepted.";
  } catch (const std::invalid_argument &error) {
    EXPECT_NE(std::string(error.what()).find(message), std::string::npos) << error.what();
  }
}

TensorProto MakeCodes(const std::vector<int64_t> &dims, const std::vector<int32_t> &codes) {
  TensorProto tensor;
  tensor.set_data_type(TensorProto::INT32);
  for (int64_t dim : dims)
    tensor.add_dims(dim);
  for (int32_t code : codes)
    tensor.add_int32_data(code);
  return tensor;
}

/** Returns a table with two integer columns and one categorical column of three rows. */
ViewProto MakeView() {
  ViewProto view;
  view.set_name("table");
  view.set_num_rows(3);
  auto *block = view.add_blocks();
  block->add_column_names("a");
  block->add_column_names("b");
  block->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::INT32);
  *block->mutable_tensor() = MakeCodes({2, 3}, {1, 2, 3, 4, 5, 6});
  block = view.add_blocks();
  block->add_column_names("c");
  block->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::STRING);
  *block->mutable_tensor() = MakeCodes({1, 3}, {0, -1, 1});
  auto *dictionary = block->mutable_dictionary();
  dictionary->set_data_type(TensorProto::STRING);
  dictionary->add_dims(2);
  dictionary->add_string_data("x");
  dictionary->add_string_data("y");
  return view;
}

void ExpectViewError(const ViewProto &view, const std::string &message) {
  try {
    StructTypeCatalogue().ValidateView(view);
    FAIL() << "Invalid view was accepted, expected: " << message;
  } catch (const std::invalid_argument &error) {
    EXPECT_NE(std::string(error.what()).find(message), std::string::npos) << error.what();
  }
}

} // namespace

TEST(onnx_verify, VerifyModel_Valid) {
  ModelProto model = MakeValidModel();
  EXPECT_NO_THROW(VerifyModel(model));
}

TEST(onnx_verify, PagedCacheRejectsEncodedLogicalDimensionsWithSymbolicAlternatives) {
  ModelProto model = MakeValidModel();
  auto *cache = model.mutable_graph()->add_extended_initializer()->mutable_paged_cache();
  cache->set_name("cache");
  auto *block = cache->add_blocks();
  block->set_start(0);
  block->set_length(1);
  auto *encoded = block->mutable_encoded_key();
  encoded->mutable_affine()->set_storage_type(TensorProto::INT8);
  auto *scale = encoded->mutable_affine()->mutable_scale();
  scale->set_data_type(TensorProto::FLOAT);
  scale->add_float_data(1.f);
  auto *tensor = encoded->mutable_logical_type()->mutable_tensor_type();
  tensor->set_elem_type(TensorProto::FLOAT);
  for (int64_t dim : {1, 1, 2, 2})
    tensor->mutable_shape()->add_dim()->set_dim_value(dim);
  encoded->set_raw_data(std::string(4, '\0'));
  auto *value = block->mutable_value();
  value->set_data_type(TensorProto::FLOAT);
  for (int64_t dim : {1, 1, 2, 2})
    value->add_dims(dim);
  for (float element : {1.f, 2.f, 3.f, 4.f})
    value->add_float_data(element);
  EXPECT_NO_THROW(VerifyModel(model));
  tensor->mutable_shape()->mutable_dim(0)->set_dim_param("N");
  EXPECT_THROW(VerifyModel(model), std::invalid_argument);
}

TEST(onnx_verify, ViewColumns) {
  ViewProto view = MakeView();
  for (const char *name : {"c", "a", "b"})
    view.add_column_order(name);
  view.add_index_columns("c");
  EXPECT_NO_THROW(StructTypeCatalogue().ValidateView(view));

  auto invalid = view;
  invalid.mutable_blocks(1)->ref_column_names()[0] = "a";
  ExpectViewError(invalid, "duplicated column names");
  invalid = view;
  invalid.mutable_blocks(1)->ref_column_names()[0] = "";
  ExpectViewError(invalid, "column without a name");
  invalid = view;
  invalid.add_blocks();
  ExpectViewError(invalid, "without any column");
  invalid = view;
  invalid.ref_column_order()[0] = "a";
  ExpectViewError(invalid, "column_order");
  invalid = view;
  invalid.add_index_columns("c");
  ExpectViewError(invalid, "index_columns");
  invalid = view;
  invalid.ref_index_columns()[0] = "missing";
  ExpectViewError(invalid, "index_columns");
}

TEST(onnx_verify, ViewShapesAndPayloads) {
  ViewProto view = MakeView();
  view.set_num_rows(-1);
  EXPECT_NO_THROW(StructTypeCatalogue().ValidateView(view));
  view.set_num_rows(4);
  ExpectViewError(view, "different numbers of rows");
  view.set_num_rows(-2);
  ExpectViewError(view, "num_rows");

  view = MakeView();
  *view.mutable_blocks(0)->mutable_tensor() = MakeCodes({3, 2}, {1, 2, 3, 4, 5, 6});
  ExpectViewError(view, "number of columns, number of rows");
  *view.mutable_blocks(0)->mutable_tensor() = MakeCodes({6}, {1, 2, 3, 4, 5, 6});
  ExpectViewError(view, "number of columns, number of rows");
  *view.mutable_blocks(0)->mutable_tensor() = MakeCodes({2, 3}, {1, 2, 3, 4, 5});
  EXPECT_THROW(StructTypeCatalogue().ValidateView(view), std::invalid_argument);

  view = MakeView();
  view.mutable_blocks(0)->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  ExpectViewError(view, "type of the block");
  view.mutable_blocks(0)->clear_type();
  ExpectViewError(view, "neither a tensor nor a structure");

  // A block without data declares a schema.
  view = MakeView();
  view.mutable_blocks(0)->clear_tensor();
  EXPECT_NO_THROW(StructTypeCatalogue().ValidateView(view));
}

TEST(onnx_verify, ViewExternalTensors) {
  // INT32 data and a BOOL mask, both of shape [2, 3].
  for (const bool mask : {false, true}) {
    const auto check = [&](const std::string &location, const std::string &offset,
                           const std::string &length, const std::string &message) {
      ViewProto view = MakeView();
      auto *block = view.mutable_blocks(0);
      auto *tensor = mask ? block->mutable_validity() : block->mutable_tensor();
      *tensor = MakeCodes({2, 3}, {});
      if (mask)
        tensor->set_data_type(TensorProto::BOOL);
      tensor->set_data_location(TensorProto::EXTERNAL);
      const std::vector<std::pair<std::string, std::string>> entries = {
          {"location", location}, {"offset", offset}, {"length", length}};
      for (const auto &[key, value] : entries) {
        if (value.empty())
          continue;
        auto *entry = tensor->add_external_data();
        entry->set_key(key);
        entry->set_value(value);
      }
      if (message.empty())
        EXPECT_NO_THROW(StructTypeCatalogue().ValidateView(view));
      else
        ExpectViewError(view, message);
    };
    const std::string bytes = mask ? "6" : "24";
    check("weights.bin", "", "", "");
    check("weights.bin", "8", bytes, "");
    check("../weights.bin", "", "", "'location'");
    check("..\\weights.bin", "", "", "'location'");
    check("/weights.bin", "", "", "'location'");
    check("C:/weights.bin", "", "", "'location'");
    check("weights.bin", "-1", "", "'offset'");
    check("weights.bin", "", "-1", "'length' is not");
    check("weights.bin", "", mask ? "5" : "23", "'length' is too small");
    check("weights.bin", "9223372036854775807", "", "addressable file range");
  }
}

TEST(onnx_verify, ViewValidityAndDictionary) {
  ViewProto view = MakeView();
  auto *validity = view.mutable_blocks(0)->mutable_validity();
  *validity = MakeCodes({2, 3}, {1, 0, 1, 1, 1, 0});
  ExpectViewError(view, "neither BOOL nor UINT8");
  validity->set_data_type(TensorProto::BOOL);
  EXPECT_NO_THROW(StructTypeCatalogue().ValidateView(view));
  *validity = MakeCodes({1, 3}, {1, 0, 1});
  validity->set_data_type(TensorProto::UINT8);
  ExpectViewError(view, "number of columns, number of rows");

  for (int32_t code : {-2, 2}) {
    view = MakeView();
    *view.mutable_blocks(1)->mutable_tensor() = MakeCodes({1, 3}, {0, code, 1});
    ExpectViewError(view, "outside its dictionary");
  }
  auto *raw = view.mutable_blocks(1)->mutable_tensor();
  raw->clear_int32_data();
  raw->set_raw_data(std::string("\0\0\0\0\xff\xff\xff\xff\1\0\0\0", 12));
  EXPECT_NO_THROW(StructTypeCatalogue().ValidateView(view));
  raw->set_raw_data(std::string("\0\0\0\0\xff\xff\xff\xff\2\0\0\0", 12));
  ExpectViewError(view, "outside its dictionary");

  view = MakeView();
  *view.mutable_blocks(0)->mutable_dictionary() = view.blocks(1).dictionary();
  ExpectViewError(view, "which is not STRING");
}

TEST(onnx_verify, ViewRejectsEncodedDictionaryCodes) {
  EncodedValueProto codes;
  codes.set_name("codes");
  codes.mutable_affine()->set_storage_type(TensorProto::INT8);
  auto *type = codes.mutable_logical_type()->mutable_tensor_type();
  type->set_elem_type(TensorProto::INT32);
  type->mutable_shape()->add_dim()->set_dim_value(1);
  type->mutable_shape()->add_dim()->set_dim_value(3);
  codes.set_raw_data(std::string("\0\1\5", 3));

  ViewProto view = MakeView();
  view.mutable_blocks(1)->set_encoded_value(codes);
  ExpectViewError(view, "codes must be dense");

  GraphProto graph;
  *graph.add_extended_initializer()->mutable_encoded_value() = codes;
  view.mutable_blocks(1)->set_initializer("codes");
  try {
    StructTypeCatalogue().ValidateView(view, true, &graph);
    FAIL() << "Encoded codes were accepted.";
  } catch (const std::invalid_argument &error) {
    EXPECT_NE(std::string(error.what()).find("codes must be dense"), std::string::npos)
        << error.what();
  }
}

TEST(onnx_verify, ViewColumnIndex) {
  ViewProto view = MakeView();
  view.add_index_columns("c");
  // One row per data column, one unnamed level.
  auto *levels = view.mutable_column_index();
  auto *block = levels->add_blocks();
  block->add_column_names("");
  block->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::INT32);
  *block->mutable_tensor() = MakeCodes({1, 2}, {2024, 2025});
  EXPECT_NO_THROW(StructTypeCatalogue().ValidateView(view));
  *block->mutable_tensor() = MakeCodes({1, 3}, {2024, 2025, 2026});
  ExpectViewError(view, "every data column");
  *block->mutable_tensor() = MakeCodes({1, 2}, {2024, 2025});
  levels->mutable_column_index();
  ExpectViewError(view, "cannot have an index itself");
}

TEST(onnx_verify, ViewsAndChartsInGraphs) {
  ModelProto model = MakeValidModel();
  auto &graph = *model.mutable_graph();
  auto &view = *graph.add_extended_initializer()->mutable_view();
  view = MakeView();
  view.mutable_blocks(0)->set_initializer("codes");
  ExpectModelVerificationError(model, "'codes'");
  *graph.add_initializer() = MakeCodes({2, 3}, {1, 2, 3, 4, 5, 6});
  graph.mutable_initializer(0)->set_name("codes");
  EXPECT_NO_THROW(VerifyModel(model));

  auto &chart = *graph.add_extended_initializer()->mutable_chart();
  chart.set_name("plot");
  *chart.mutable_view() = MakeView();
  ExpectModelVerificationError(model, "'type'");
  chart.set_type("line");
  EXPECT_NO_THROW(VerifyModel(model));
  chart.set_name("table");
  EXPECT_THROW(VerifyModel(model), std::invalid_argument);
  chart.set_name("x");
  ExpectModelVerificationError(model, "default value of an input");
}

TEST(onnx_verify, PersistentBindings_RoundtripAndRootOnly) {
  ModelProto model = MakeValidModel();
  auto *binding = model.mutable_graph()->add_persistent_bindings();
  binding->set_input_name("x");
  binding->set_output_name("y");
  EXPECT_NO_THROW(VerifyModel(model));
  ModelProto restored;
  ASSERT_TRUE(restored.ParseFromString(model.SerializeAsString()));
  ASSERT_EQ(restored.graph().persistent_bindings_size(), 1);
  EXPECT_EQ(restored.graph().persistent_bindings(0).input_name(), "x");
  EXPECT_NO_THROW(VerifyModel(restored));
  EXPECT_THROW(VerifyPersistentBindings(nullptr, restored.graph(), false), std::invalid_argument);
  restored.mutable_graph()->add_persistent_bindings(*binding);
  EXPECT_THROW(VerifyModel(restored), std::invalid_argument);
}

TEST(onnx_verify, PersistentBindings_FixedShapesAndNames) {
  ModelProto model = MakeValidModel();
  auto *binding = model.mutable_graph()->add_persistent_bindings();
  binding->set_input_name("missing");
  binding->set_output_name("y");
  EXPECT_THROW(VerifyModel(model), std::invalid_argument);
  binding->set_input_name("x");
  model.mutable_graph()->mutable_output(0)->mutable_type()->mutable_tensor_type()->set_elem_type(
      TensorProto::INT32);
  EXPECT_THROW(VerifyModel(model), std::invalid_argument);
  model.mutable_graph()->mutable_output(0)->mutable_type()->mutable_tensor_type()->set_elem_type(
      TensorProto::FLOAT);
  model.mutable_graph()
      ->mutable_input(0)
      ->mutable_type()
      ->mutable_tensor_type()
      ->mutable_shape()
      ->add_dim()
      ->set_dim_param("N");
  EXPECT_THROW(VerifyModel(model), std::invalid_argument);
}

TEST(onnx_verify, PersistentBindings_WholeStructureCompatibility) {
  TypeProto type;
  auto *structure = type.mutable_struct_type()->mutable_structure();
  auto *field = structure->add_field();
  field->set_name("a.b");
  auto *tensor = field->mutable_type()->mutable_tensor_type();
  tensor->set_elem_type(TensorProto::FLOAT);
  tensor->mutable_shape()->add_dim()->set_dim_value(2);
  StructTypeCatalogue catalogue;
  EXPECT_TRUE(CompatiblePersistentTypes(catalogue, type, type));
  EXPECT_TRUE(CompatiblePersistentStructTypes(catalogue, type.struct_type(), type.struct_type()));
  TypeProto different = type;
  different.mutable_struct_type()
      ->mutable_structure()
      ->mutable_field(0)
      ->mutable_type()
      ->mutable_tensor_type()
      ->set_elem_type(TensorProto::INT32);
  EXPECT_FALSE(CompatiblePersistentTypes(catalogue, type, different));
  EXPECT_FALSE(
      CompatiblePersistentStructTypes(catalogue, type.struct_type(), different.struct_type()));
}

TEST(onnx_verify, PersistentBindings_RejectsStringsInEitherEndpoint) {
  for (bool input : {false, true}) {
    ModelProto model = MakeValidModel();
    auto *value =
        input ? model.mutable_graph()->mutable_input(0) : model.mutable_graph()->mutable_output(0);
    value->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::STRING);
    auto *binding = model.mutable_graph()->add_persistent_bindings();
    binding->set_input_name("x");
    binding->set_output_name("y");
    try {
      VerifyPersistentBindings(nullptr, model.graph());
      FAIL() << "String endpoint was accepted.";
    } catch (const std::invalid_argument &error) {
      EXPECT_NE(std::string(error.what()).find("String tensors cannot be persistent"),
                std::string::npos);
    }
    model.mutable_graph()->clear_persistent_bindings();
    EXPECT_NO_THROW(VerifyModel(model));
  }
}

TEST(onnx_verify, PersistentTypes_TraversesContainerFieldsAndCatalogueDiamonds) {
  StructTypeCatalogue catalogue;
  TypeProto strings;
  strings.mutable_tensor_type()->set_elem_type(TensorProto::STRING);
  TypeProto sequence, optional, map, array, sparse;
  *sequence.mutable_sequence_type()->mutable_elem_type() = strings;
  *optional.mutable_optional_type()->mutable_elem_type() = strings;
  map.mutable_map_type()->set_key_type(TensorProto::INT64);
  *map.mutable_map_type()->mutable_value_type() = strings;
  array.mutable_struct_type()->mutable_array()->set_dimension(2);
  *array.mutable_struct_type()->mutable_array()->mutable_element_type() = strings;
  sparse.mutable_sparse_tensor_type()->set_elem_type(TensorProto::STRING);
  for (const auto &type : {strings, sequence, optional, map, array, sparse}) {
    EXPECT_NO_THROW(catalogue.ValidateType(type));
    EXPECT_THROW(ValidatePersistentType(catalogue, type), std::invalid_argument);
  }

  ModelProto model;
  auto *leaf = model.add_struct_types();
  leaf->set_type_id(1);
  auto *field = leaf->mutable_structure()->add_field();
  field->set_name("value");
  field->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  for (uint64_t id = 2; id < 20; ++id) {
    auto *parent = model.add_struct_types();
    parent->set_type_id(id);
    for (const char *name : {"left", "right"}) {
      auto *child = parent->mutable_structure()->add_field();
      child->set_name(name);
      child->mutable_type()->mutable_struct_type()->set_type_ref(id - 1);
    }
  }
  catalogue.Build(model);
  TypeProto root;
  root.mutable_struct_type()->set_type_ref(19);
  EXPECT_NO_THROW(ValidatePersistentType(catalogue, root));
  model.mutable_struct_types(0)
      ->mutable_structure()
      ->mutable_field(0)
      ->mutable_type()
      ->mutable_tensor_type()
      ->set_elem_type(TensorProto::STRING);
  catalogue.Build(model);
  EXPECT_THROW(ValidatePersistentType(catalogue, root), std::invalid_argument);
  StructTypeCatalogue empty;
  EXPECT_THROW(ValidatePersistentType(empty, root), std::invalid_argument);
}

TEST(onnx_verify, PersistentTypes_SequenceCompatibilityAndUnsupportedElements) {
  StructTypeCatalogue catalogue;
  TypeProto sequence;
  auto *tensor = sequence.mutable_sequence_type()->mutable_elem_type()->mutable_tensor_type();
  tensor->set_elem_type(TensorProto::FLOAT);
  tensor->mutable_shape()->add_dim()->set_dim_value(2);
  EXPECT_NO_THROW(ValidatePersistentType(catalogue, sequence));
  EXPECT_TRUE(CompatiblePersistentTypes(catalogue, sequence, sequence));
  TypeProto other = sequence;
  other.mutable_sequence_type()
      ->mutable_elem_type()
      ->mutable_tensor_type()
      ->mutable_shape()
      ->mutable_dim(0)
      ->set_dim_value(3);
  EXPECT_FALSE(CompatiblePersistentTypes(catalogue, sequence, other));
  other = sequence;
  other.mutable_sequence_type()->mutable_elem_type()->mutable_tensor_type()->set_elem_type(
      TensorProto::INT64);
  EXPECT_FALSE(CompatiblePersistentTypes(catalogue, sequence, other));
  EXPECT_FALSE(
      CompatiblePersistentTypes(catalogue, sequence, sequence.sequence_type().elem_type()));
  TypeProto optional, map, sparse, opaque, unset;
  *optional.mutable_optional_type()->mutable_elem_type() = sequence;
  map.mutable_map_type()->set_key_type(TensorProto::INT64);
  *map.mutable_map_type()->mutable_value_type() = sequence;
  sparse.mutable_sparse_tensor_type()->set_elem_type(TensorProto::FLOAT);
  opaque.mutable_opaque_type();
  for (const auto &type : {optional, map, sparse, opaque, unset}) {
    EXPECT_THROW(ValidatePersistentType(catalogue, type), std::invalid_argument);
    TypeProto nested;
    *nested.mutable_sequence_type()->mutable_elem_type() = type;
    EXPECT_THROW(ValidatePersistentType(catalogue, nested), std::invalid_argument);
  }
  TypeProto nested;
  auto *element = &nested;
  for (size_t i = 0; i < 65; ++i)
    element = element->mutable_sequence_type()->mutable_elem_type();
  element->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  EXPECT_THROW(ValidatePersistentType(catalogue, nested), std::invalid_argument);
}

TEST(onnx_verify, PersistentBindings_RejectsLegacyFieldPathWire) {
  for (const auto &wire : {std::string("\x1a\x05"
                                       "cache"),
                           std::string("\x22\x05"
                                       "cache")}) {
    PersistentBindingProto binding;
    EXPECT_FALSE(binding.ParseFromString(wire));
  }
}

TEST(onnx_verify, PersistentBindings_ExactNamesAndDuplicateSources) {
  ModelProto model = MakeValidModel();
  model.mutable_graph()->mutable_input(0)->set_name("state.in");
  model.mutable_graph()->mutable_output(0)->set_name("state.out");
  model.mutable_graph()->mutable_node(0)->ref_input()[0] = "state.in";
  model.mutable_graph()->mutable_node(0)->ref_output()[0] = "state.out";
  auto *binding = model.mutable_graph()->add_persistent_bindings();
  binding->set_input_name("state.in");
  binding->set_output_name("state.out");
  EXPECT_NO_THROW(VerifyModel(model));
  binding->set_input_name("state.in.cache");
  ExpectPersistentBindingError(model.graph(), "exact existing typed graph input/output name");
  binding->set_input_name("state.in");
  binding->set_output_name("state.out.cache");
  ExpectPersistentBindingError(model.graph(), "exact existing typed graph input/output name");
  binding->set_output_name("state.out");
  auto *input = model.mutable_graph()->add_input();
  input->set_name("other");
  *input->mutable_type() = model.graph().input(0).type();
  auto *second = model.mutable_graph()->add_persistent_bindings();
  second->set_input_name("other");
  second->set_output_name("state.out");
  ExpectPersistentBindingError(model.graph(), "duplicate output names");
}

TEST(onnx_verify, PersistentBindings_RejectsUnusedInput) {
  ModelProto model = MakePersistentModel();
  auto &graph = *model.mutable_graph();
  auto *ordinary = graph.add_input();
  ordinary->set_name("ordinary");
  *ordinary->mutable_type() = graph.input(0).type();
  graph.mutable_node(0)->ref_input()[0] = "ordinary";
  *graph.add_value_info() = graph.input(0);
  ExpectPersistentBindingError(
      graph, "Persistent input 'x' must be used at least once; found 0 value-uses");
  EXPECT_THROW(VerifyModel(model), std::invalid_argument);
  graph.clear_persistent_bindings();
  EXPECT_NO_THROW(VerifyModel(model));
}

TEST(onnx_verify, PersistentBindings_IgnoresMetadataAndEmptyOptionalInputs) {
  ModelProto model = MakePersistentModel();
  auto &graph = *model.mutable_graph();
  *graph.add_value_info() = graph.input(0);
  *graph.add_value_info() = graph.output(0);
  graph.mutable_node(0)->add_input("");
  EXPECT_NO_THROW(VerifyModel(model));
}

TEST(onnx_verify, PersistentBindings_AllowsMultipleConsumersIncludingReadOnly) {
  for (const char *consumer : {"Identity", "Shape"}) {
    SCOPED_TRACE(consumer);
    ModelProto model = MakePersistentModel();
    auto &graph = *model.mutable_graph();
    auto *second = graph.add_node();
    second->set_op_type(consumer);
    second->add_input("x");
    second->add_output("observed");
    EXPECT_NO_THROW(VerifyPersistentBindings(nullptr, graph));
    EXPECT_NO_THROW(VerifyModel(model));
    graph.clear_persistent_bindings();
    EXPECT_NO_THROW(VerifyModel(model));
  }
}

TEST(onnx_verify, PersistentBindings_AllowsRepeatedInputPositions) {
  ModelProto model = MakePersistentModel();
  auto *node = model.mutable_graph()->mutable_node(0);
  node->set_op_type("Add");
  node->add_input("x");
  EXPECT_NO_THROW(VerifyPersistentInputUses(model.graph()));
  EXPECT_NO_THROW(VerifyModel(model));
  node->add_input("x");
  EXPECT_NO_THROW(VerifyPersistentInputUses(model.graph()));
}

TEST(onnx_verify, PersistentBindings_ChecksEveryBoundInput) {
  ModelProto model = MakePersistentModel();
  auto &graph = *model.mutable_graph();
  auto *input = graph.add_input();
  *input = graph.input(0);
  input->set_name("other");
  auto *output = graph.add_output();
  *output = graph.output(0);
  output->set_name("next");
  auto *node = graph.add_node();
  node->set_op_type("Identity");
  node->add_input("other");
  node->add_output("next");
  auto *binding = graph.add_persistent_bindings();
  binding->set_input_name("other");
  binding->set_output_name("next");
  EXPECT_NO_THROW(VerifyModel(model));

  node->add_input("other");
  EXPECT_NO_THROW(VerifyPersistentInputUses(graph));
  node->clear_input();
  ExpectPersistentBindingError(
      graph, "Persistent input 'other' must be used at least once; found 0 value-uses");
}

TEST(onnx_verify, PersistentBindings_CountsDirectGraphOutput) {
  ModelProto model = MakePersistentModel();
  auto &graph = *model.mutable_graph();
  graph.clear_node();
  graph.mutable_output(0)->set_name("x");
  graph.mutable_persistent_bindings(0)->set_output_name("x");
  EXPECT_NO_THROW(VerifyModel(model));

  auto *node = graph.add_node();
  node->set_op_type("Identity");
  node->add_input("x");
  node->add_output("y");
  EXPECT_NO_THROW(VerifyPersistentInputUses(graph));
  EXPECT_NO_THROW(VerifyModel(model));
  graph.clear_persistent_bindings();
  EXPECT_NO_THROW(VerifyModel(model));
}

TEST(onnx_verify, PersistentBindings_CountsNestedGraphAndGraphsCaptures) {
  for (bool outer_repeated : {false, true}) {
    for (bool inner_repeated : {false, true}) {
      SCOPED_TRACE(outer_repeated);
      SCOPED_TRACE(inner_repeated);
      ModelProto model = MakePersistentModel();
      auto *node = model.mutable_graph()->mutable_node(0);
      node->set_op_type("WithSubgraph");
      node->clear_input();
      auto *outer = AddNestedGraph(*node, outer_repeated);
      *outer = MakeCapturingGraph();
      *outer->add_value_info() = model.graph().input(0);
      auto *nested = outer->mutable_node(0);
      nested->set_op_type("WithSubgraph");
      nested->clear_input();
      auto *inner = AddNestedGraph(*nested, inner_repeated);
      *inner = MakeCapturingGraph();
      *inner->add_value_info() = model.graph().input(0);
      EXPECT_NO_THROW(VerifyModel(model));

      node->add_input("x");
      EXPECT_NO_THROW(VerifyPersistentInputUses(model.graph()));
      inner->mutable_node(0)->add_input("x");
      EXPECT_NO_THROW(VerifyPersistentInputUses(model.graph()));
    }
  }
}

TEST(onnx_verify, PersistentBindings_CountsEveryBranchOutputCapture) {
  const auto expose_capture = [](GraphProto *graph) {
    auto *identity = graph->add_node();
    identity->set_op_type("Identity");
    identity->add_input("x");
    identity->add_output("captured");
    graph->add_output()->set_name("captured");
  };
  for (bool repeated : {false, true}) {
    SCOPED_TRACE(repeated);
    ModelProto model = MakePersistentModel();
    auto *node = model.mutable_graph()->mutable_node(0);
    node->clear_input();
    node->set_op_type(repeated ? "WithSubgraphs" : "If");
    if (!repeated) {
      auto *condition = model.mutable_graph()->add_input();
      condition->set_name("condition");
      auto *type = condition->mutable_type()->mutable_tensor_type();
      type->set_elem_type(TensorProto::BOOL);
      type->mutable_shape()->ref_dim();
      node->add_input("condition");
    }
    auto *first = AddNestedGraph(*node, repeated);
    first->set_name("then");
    expose_capture(first);
    EXPECT_NO_THROW(VerifyModel(model));

    GraphProto *second;
    if (repeated) {
      second = node->mutable_attribute(0)->add_graphs();
    } else {
      node->mutable_attribute(0)->set_name("then_branch");
      second = AddNestedGraph(*node, false);
      node->mutable_attribute(1)->set_name("else_branch");
    }
    second->set_name("else");
    expose_capture(second);
    EXPECT_NO_THROW(VerifyPersistentInputUses(model.graph()));
    model.mutable_graph()->clear_persistent_bindings();
    EXPECT_NO_THROW(VerifyModel(model));
  }
}

TEST(onnx_verify, PersistentBindings_RespectsLocalDefinitionsAndRestoresSiblingScope) {
  for (int definition = 0; definition < 5; ++definition) {
    SCOPED_TRACE(definition);
    ModelProto model = MakePersistentModel();
    auto *node = model.mutable_graph()->mutable_node(0);
    auto *outer = AddNestedGraph(*node, false);
    outer->set_name("shadowing");
    switch (definition) {
    case 0:
      outer->add_input()->set_name("x");
      break;
    case 1:
      outer->add_initializer()->set_name("x");
      break;
    case 2:
      outer->add_sparse_initializer()->mutable_values()->set_name("x");
      break;
    case 3:
      outer->add_extended_initializer()->mutable_encoded_value()->set_name("x");
      break;
    case 4:
      auto *producer = outer->add_node();
      producer->set_op_type("Constant");
      producer->add_output("x");
      break;
    }
    outer->add_output()->set_name("x");
    auto *nested = outer->add_node();
    nested->set_op_type("WithSubgraph");
    nested->add_output("nested");
    auto *inner = AddNestedGraph(*nested, false);
    *inner = MakeCapturingGraph();
    inner->add_input()->set_name("x");
    *AddNestedGraph(*nested, true) = MakeCapturingGraph();
    // Tests the binding counter alone; VerifyGraph separately enforces SSA and tensor validity.
    EXPECT_NO_THROW(VerifyPersistentBindings(nullptr, model.graph()));
    auto *sibling = AddNestedGraph(*node, true);
    *sibling = MakeCapturingGraph();
    EXPECT_NO_THROW(VerifyPersistentInputUses(model.graph()));
  }
}

TEST(onnx_verify, PersistentBindings_CountsFunctionCallArgumentsWithoutExpandingBodies) {
  ModelProto model = MakePersistentModel();
  model.add_opset("custom", 1);
  auto *function = model.add_functions();
  function->set_name("UseTwice");
  function->set_domain("custom");
  function->add_opset("", 18);
  function->add_input("state");
  function->add_output("result");
  auto *body = function->add_node();
  body->set_op_type("Add");
  body->add_input("state");
  body->add_input("state");
  body->add_output("result");
  auto *call = model.mutable_graph()->mutable_node(0);
  call->set_op_type("UseTwice");
  call->set_domain("custom");
  EXPECT_NO_THROW(VerifyModel(model));

  function->add_input("other");
  call->add_input("x");
  EXPECT_NO_THROW(VerifyPersistentInputUses(model.graph()));
}

TEST(onnx_verify, PersistentBindings_TypeErrorsPrecedeUseCountErrors) {
  ModelProto model = MakePersistentModel();
  model.mutable_graph()->mutable_node(0)->clear_input();
  model.mutable_graph()->mutable_output(0)->mutable_type()->mutable_tensor_type()->set_elem_type(
      TensorProto::INT32);
  ExpectPersistentBindingError(model.graph(), "compatible tensor/struct/sequence types");
  model.mutable_graph()->mutable_output(0)->mutable_type()->mutable_tensor_type()->set_elem_type(
      TensorProto::STRING);
  ExpectPersistentBindingError(model.graph(), "String tensors cannot be persistent");
}

TEST(onnx_verify, PersistentInputUses_DoesNotRequireTypeCatalogue) {
  ModelProto model = MakePersistentModel();
  auto &graph = *model.mutable_graph();
  TypeProto type;
  type.mutable_struct_type()->set_type_ref(123);
  *graph.mutable_input(0)->mutable_type() = type;
  *graph.mutable_output(0)->mutable_type() = type;
  EXPECT_NO_THROW(VerifyPersistentInputUses(graph));
  EXPECT_THROW(VerifyPersistentBindings(nullptr, graph), std::invalid_argument);

  graph.mutable_node(0)->add_input("x");
  EXPECT_NO_THROW(VerifyPersistentInputUses(graph));
  graph.mutable_node(0)->clear_input();
  EXPECT_THROW(VerifyPersistentInputUses(graph), std::invalid_argument);
}

TEST(onnx_verify, PersistentInputUses_DoesNotValidateDeclarations) {
  ModelProto model = MakePersistentModel();
  auto &graph = *model.mutable_graph();
  graph.clear_input();
  graph.clear_output();
  const auto binding = graph.persistent_bindings(0);
  graph.add_persistent_bindings(binding);
  EXPECT_NO_THROW(VerifyPersistentInputUses(graph));
  EXPECT_THROW(VerifyPersistentBindings(nullptr, graph), std::invalid_argument);

  graph.clear_persistent_bindings();
  graph.mutable_node(0)->add_input("x");
  EXPECT_NO_THROW(VerifyPersistentInputUses(graph));
}

TEST(onnx_verify, PersistentBindings_PartialTensorDeclarations) {
  StructTypeCatalogue catalogue;
  TypeProto unknown, symbolic, concrete;
  unknown.mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  symbolic.mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  symbolic.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_param("N");
  concrete.mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  concrete.mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(3);
  EXPECT_TRUE(CompatiblePersistentTypes(catalogue, unknown, concrete));
  EXPECT_TRUE(CompatiblePersistentTypes(catalogue, concrete, unknown));
  EXPECT_TRUE(CompatiblePersistentTypes(catalogue, symbolic, concrete));
  EXPECT_TRUE(CompatiblePersistentTypes(catalogue, concrete, symbolic));
  symbolic.mutable_tensor_type()->mutable_shape()->mutable_dim(0)->clear_dim_param();
  EXPECT_TRUE(CompatiblePersistentTypes(catalogue, symbolic, concrete));
  symbolic.mutable_tensor_type()->mutable_shape()->mutable_dim(0)->set_dim_value(4);
  EXPECT_FALSE(CompatiblePersistentTypes(catalogue, symbolic, concrete));
  symbolic.mutable_tensor_type()->clear_shape();
  symbolic.mutable_tensor_type()->set_elem_type(TensorProto::INT32);
  EXPECT_FALSE(CompatiblePersistentTypes(catalogue, symbolic, concrete));

  ModelProto model = MakeValidModel();
  *model.mutable_graph()->mutable_input(0)->mutable_type() = unknown;
  *model.mutable_graph()->mutable_output(0)->mutable_type() = concrete;
  auto *binding = model.mutable_graph()->add_persistent_bindings();
  binding->set_input_name("x");
  binding->set_output_name("y");
  EXPECT_NO_THROW(VerifyPersistentBindings(&catalogue, model.graph()));
}

TEST(onnx_verify, VerifyModel_MissingGraph) {
  ModelProto model;
  EXPECT_THROW(VerifyModel(model), std::invalid_argument);
}

TEST(onnx_verify, VerifyModel_MissingOpset) {
  ModelProto model = MakeValidModel();
  model.ref_opset_import().clear();
  EXPECT_THROW(VerifyModel(model), std::invalid_argument);
}

TEST(onnx_verify, VerifyPipeline_ModelsConfigurationAndMetadata) {
  PipelineProto pipeline;
  *pipeline.mutable_prefill() = MakeValidModel();
  *pipeline.mutable_embedding() = MakeValidModel();
  *pipeline.mutable_decode() = MakeValidModel();
  *pipeline.mutable_encoder() = MakeValidModel();
  pipeline.set_max_new_tokens(32);
  pipeline.set_temperature(0);
  pipeline.set_seed(42);
  pipeline.set_top_k(0);
  pipeline.set_top_p(1);
  pipeline.add_eos_token_ids(0);
  pipeline.add_eos_token_ids(2);
  pipeline.add_eos_token_ids(2);
  auto *metadata = pipeline.add_metadata_props();
  metadata->set_key("family");
  metadata->set_value("decoder-only");
  EXPECT_NO_THROW(VerifyPipeline(pipeline));
  pipeline.mutable_encoder()->clear_graph();
  EXPECT_THROW(VerifyPipeline(pipeline), std::invalid_argument);
  *pipeline.mutable_encoder() = MakeValidModel();

  pipeline.add_eos_token_ids(-1);
  EXPECT_THROW(VerifyPipeline(pipeline), std::invalid_argument);
  pipeline.ref_eos_token_ids().clear();
  pipeline.set_top_p(0);
  EXPECT_THROW(VerifyPipeline(pipeline), std::invalid_argument);
  pipeline.set_top_p(1);
  pipeline.add_metadata_props(*metadata);
  EXPECT_THROW(VerifyPipeline(pipeline), std::invalid_argument);
}

TEST(onnx_verify, VerifyPipeline_EncoderConnections) {
  PipelineProto pipeline;
  auto &encoder = *pipeline.mutable_encoder();
  encoder = MakeValidModel();
  auto &encoder_graph = *encoder.mutable_graph();
  auto *encoder_shape =
      encoder_graph.mutable_output(0)->mutable_type()->mutable_tensor_type()->mutable_shape();
  encoder_shape->add_dim();
  encoder_shape->add_dim()->set_dim_value(4);
  *encoder_graph.mutable_input(0)->mutable_type() = encoder_graph.output(0).type();
  encoder_graph.add_output(encoder_graph.input(0));

  auto &prefill = *pipeline.mutable_prefill();
  prefill = MakeValidModel();
  auto &graph = *prefill.mutable_graph();
  graph.mutable_input(0)->set_name("y");
  *graph.mutable_node(0)->mutable_input(0) = "y";
  graph.mutable_output(0)->set_name("logits");
  *graph.mutable_node(0)->mutable_output(0) = "logits";
  auto *input = graph.mutable_input(0)->mutable_type()->mutable_tensor_type();
  input->mutable_shape()->add_dim()->set_dim_param("batch");
  input->mutable_shape()->add_dim()->set_dim_value(4);
  *graph.mutable_output(0)->mutable_type() = graph.input(0).type();
  EXPECT_NO_THROW(VerifyPipeline(pipeline));
  auto &decode = *pipeline.mutable_decode();
  decode = prefill;
  EXPECT_NO_THROW(VerifyPipeline(pipeline));

  for (auto *model : {&prefill, &decode}) {
    SCOPED_TRACE(model == &prefill ? "prefill" : "decode");
    auto &type = *model->mutable_graph()->mutable_input(0)->mutable_type()->mutable_tensor_type();
    type.set_elem_type(TensorProto::INT64);
    EXPECT_THROW(VerifyPipeline(pipeline), std::invalid_argument);
    type.set_elem_type(TensorProto::FLOAT);

    auto &shape = *type.mutable_shape();
    shape.add_dim()->set_dim_value(1);
    EXPECT_THROW(VerifyPipeline(pipeline), std::invalid_argument);
    shape.mutable_dim()->RemoveLast();

    shape.mutable_dim(1)->set_dim_value(5);
    EXPECT_THROW(VerifyPipeline(pipeline), std::invalid_argument);
    shape.mutable_dim(1)->set_dim_value(4);
    EXPECT_NO_THROW(VerifyPipeline(pipeline));
  }
}

TEST(onnx_verify, VerifyPipeline_RequiresValidPrefill) {
  PipelineProto pipeline;
  EXPECT_THROW(VerifyPipeline(pipeline), std::invalid_argument);
  pipeline.mutable_prefill();
  EXPECT_THROW(VerifyPipeline(pipeline), std::invalid_argument);
  *pipeline.mutable_prefill() = MakeValidModel();
  EXPECT_NO_THROW(VerifyPipeline(pipeline));
  pipeline.mutable_decode();
  EXPECT_THROW(VerifyPipeline(pipeline), std::invalid_argument);
}

TEST(onnx_verify, VerifyGraph_NotTopologicallySorted) {
  ModelProto model = MakeValidModel();
  GraphProto &graph = model.ref_graph();
  NodeProto *bad = graph.add_node();
  bad->set_op_type("Identity");
  bad->add_input("not_yet_defined");
  bad->add_output("z");
  EXPECT_THROW(VerifyGraph(graph), std::invalid_argument);
}

TEST(onnx_verify, VerifyGraph_DuplicateOutput_SSA) {
  ModelProto model = MakeValidModel();
  GraphProto &graph = model.ref_graph();
  NodeProto *node = graph.add_node();
  node->set_op_type("Identity");
  node->add_input("x");
  node->add_output("y"); // "y" already produced by the first node.
  EXPECT_THROW(VerifyGraph(graph), std::invalid_argument);
}

TEST(onnx_verify, VerifyGraph_UnproducedOutput) {
  ModelProto model = MakeValidModel();
  GraphProto &graph = model.ref_graph();
  ValueInfoProto *extra_output = graph.add_output();
  extra_output->set_name("never_produced");
  extra_output->ref_type().ref_tensor_type().set_elem_type(TensorProto::FLOAT);
  extra_output->ref_type().ref_tensor_type().ref_shape().ref_dim();
  EXPECT_THROW(VerifyGraph(graph), std::invalid_argument);
}

TEST(onnx_verify, VerifyModel_RejectsSubgraphInitializerShadowing) {
  for (int initializer_kind = 0; initializer_kind < 4; ++initializer_kind) {
    SCOPED_TRACE(initializer_kind);
    ModelProto model = MakeValidModel();
    GraphProto *subgraph = AddNestedGraph(*model.mutable_graph()->mutable_node(0), false);
    subgraph->set_name("nested");
    switch (initializer_kind) {
    case 0:
      subgraph->add_initializer()->set_name("x");
      break;
    case 1:
      subgraph->add_sparse_initializer()->mutable_values()->set_name("x");
      break;
    case 2:
      subgraph->add_extended_initializer()->mutable_encoded_value()->set_name("x");
      break;
    case 3:
      subgraph->add_extended_initializer()->mutable_paged_cache()->set_name("x");
      break;
    }
    ExpectModelVerificationError(model,
                                 "initializer 'x' shadows a value from an outer graph scope");
  }
}

TEST(onnx_verify, VerifyNode_EmptyOpType) {
  NodeProto node;
  node.add_input("x");
  node.add_output("y");
  EXPECT_THROW(VerifyNode(node, false, {}), std::invalid_argument);
}

TEST(onnx_verify, VerifyNode_NoInputNoOutput) {
  NodeProto node;
  node.set_op_type("Identity");
  EXPECT_THROW(VerifyNode(node, false, {}), std::invalid_argument);
}

TEST(onnx_verify, VerifyNode_DuplicateAttribute) {
  NodeProto node;
  node.set_op_type("Cast");
  node.add_input("x");
  node.add_output("y");
  AttributeProto *a1 = node.add_attribute();
  a1->set_name("to");
  a1->set_type(AttributeProto::INT);
  a1->set_i(1);
  AttributeProto *a2 = node.add_attribute();
  a2->set_name("to");
  a2->set_type(AttributeProto::INT);
  a2->set_i(2);
  EXPECT_THROW(VerifyNode(node, false, {"x"}), std::invalid_argument);
}

TEST(onnx_verify, VerifyTensor_Valid) {
  TensorProto tensor;
  tensor.set_name("w");
  tensor.set_data_type(TensorProto::FLOAT);
  tensor.ref_dims().push_back(2);
  tensor.ref_raw_data().push_back(0);
  tensor.ref_raw_data().push_back(0);
  tensor.ref_raw_data().push_back(0);
  tensor.ref_raw_data().push_back(0);
  tensor.ref_raw_data().push_back(0);
  tensor.ref_raw_data().push_back(0);
  tensor.ref_raw_data().push_back(0);
  tensor.ref_raw_data().push_back(0);
  EXPECT_NO_THROW(VerifyTensor(tensor));
}

TEST(onnx_verify, VerifyTensor_Temporal) {
  for (auto type : {TensorProto::TIMESTAMP, TensorProto::DURATION}) {
    TensorProto tensor;
    tensor.set_name("time");
    tensor.set_data_type(type);
    tensor.add_dims(1);
    tensor.add_int64_data(-1);
    EXPECT_NO_THROW(VerifyTensor(tensor));
    tensor.clear_int64_data();
    tensor.add_int32_data(-1);
    EXPECT_THROW(VerifyTensor(tensor), std::invalid_argument);
    tensor.clear_int32_data();
    tensor.set_raw_data(std::string(8, '\0'));
    EXPECT_NO_THROW(VerifyTensor(tensor));
    tensor.set_raw_data(std::string(7, '\0'));
    EXPECT_THROW(VerifyTensor(tensor), std::invalid_argument);
  }
}

TEST(onnx_verify, VerifyTensor_UndefinedDataType) {
  TensorProto tensor;
  tensor.set_name("w");
  EXPECT_THROW(VerifyTensor(tensor), std::invalid_argument);
}

TEST(onnx_verify, VerifyTensor_UnknownDataType) {
  for (int dtype : {-1, 999}) {
    SCOPED_TRACE(dtype);
    TensorProto tensor;
    tensor.set_name("t");
    tensor.set_data_type(dtype);
    tensor.add_dims(1);
    tensor.set_raw_data(std::string(1, '\0'));
    EXPECT_THROW(VerifyTensor(tensor), std::invalid_argument);

    tensor.clear_raw_data();
    tensor.ref_dims()[0] = 0;
    EXPECT_THROW(VerifyTensor(tensor), std::invalid_argument);

    tensor.ref_dims()[0] = 1;
    tensor.set_data_location(TensorProto::EXTERNAL);
    auto *location = tensor.add_external_data();
    location->set_key("location");
    location->set_value("#in-memory");
    EXPECT_THROW(VerifyTensor(tensor), std::invalid_argument);
  }
}

TEST(onnx_verify, VerifyTensor_ZeroElementsWithData) {
  TensorProto tensor;
  tensor.set_name("w");
  tensor.set_data_type(TensorProto::FLOAT);
  tensor.ref_dims().push_back(0);
  tensor.ref_raw_data().push_back(1);
  EXPECT_THROW(VerifyTensor(tensor), std::invalid_argument);
}

// Non-packed int32_data-stored types require one int32 entry per element.
TEST(onnx_verify, VerifyTensor_UnpackedInt32DataTooSmall) {
  for (TensorProto::DataType dtype :
       {TensorProto::BOOL, TensorProto::INT8, TensorProto::UINT8, TensorProto::INT16,
        TensorProto::UINT16, TensorProto::FLOAT16, TensorProto::BFLOAT16, TensorProto::FLOAT8E4M3FN,
        TensorProto::FLOAT8E4M3FNUZ, TensorProto::FLOAT8E5M2, TensorProto::FLOAT8E5M2FNUZ,
        TensorProto::FLOAT8E8M0}) {
    // 4 int32_data entries for a 32-element tensor: the 4-bit packed formula
    // ceil(32/8) = 4 would accept this, but these types need nelem=32 entries.
    TensorProto t;
    t.set_name("w");
    t.set_data_type(dtype);
    t.add_dims(32);
    for (int i = 0; i < 4; ++i) {
      t.add_int32_data(0);
    }
    EXPECT_THROW(VerifyTensor(t), std::invalid_argument);

    TensorProto ok;
    ok.set_name("w");
    ok.set_data_type(dtype);
    ok.add_dims(32);
    for (int i = 0; i < 32; ++i) {
      ok.add_int32_data(0);
    }
    EXPECT_NO_THROW(VerifyTensor(ok));
  }
}

// Packed 4-bit types need ceil(nelem/8) int32 entries.
TEST(onnx_verify, VerifyTensor_Packed4BitInt32DataTooSmall) {
  for (TensorProto::DataType dtype :
       {TensorProto::INT4, TensorProto::UINT4, TensorProto::FLOAT4E2M1}) {
    TensorProto t;
    t.set_name("w");
    t.set_data_type(dtype);
    t.add_dims(10); // ceil(10/8) = 2
    t.add_int32_data(0);
    EXPECT_THROW(VerifyTensor(t), std::invalid_argument);

    TensorProto ok;
    ok.set_name("w");
    ok.set_data_type(dtype);
    ok.add_dims(10);
    ok.add_int32_data(0);
    ok.add_int32_data(0);
    EXPECT_NO_THROW(VerifyTensor(ok));
  }
}

// Packed 2-bit types need ceil(nelem/16) int32 entries.
TEST(onnx_verify, VerifyTensor_Packed2BitInt32DataTooSmall) {
  for (TensorProto::DataType dtype : {TensorProto::INT2, TensorProto::UINT2}) {
    TensorProto t;
    t.set_name("w");
    t.set_data_type(dtype);
    t.add_dims(20); // ceil(20/16) = 2
    t.add_int32_data(0);
    EXPECT_THROW(VerifyTensor(t), std::invalid_argument);

    TensorProto ok;
    ok.set_name("w");
    ok.set_data_type(dtype);
    ok.add_dims(20);
    ok.add_int32_data(0);
    ok.add_int32_data(0);
    EXPECT_NO_THROW(VerifyTensor(ok));
  }
}

TEST(onnx_verify, VerifyTensor_PackedInt32DataSizeDoesNotOverflow) {
  for (TensorProto::DataType dtype :
       {TensorProto::INT4, TensorProto::UINT4, TensorProto::FLOAT4E2M1, TensorProto::INT2,
        TensorProto::UINT2}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    const int64_t padding = dtype == TensorProto::INT2 || dtype == TensorProto::UINT2 ? 15 : 7;
    const int64_t limit = std::numeric_limits<int64_t>::max() - padding;
    for (const int64_t nelem : {limit, limit + 1, std::numeric_limits<int64_t>::max()}) {
      SCOPED_TRACE(nelem);
      TensorProto tensor;
      tensor.set_name("w");
      tensor.set_data_type(dtype);
      tensor.add_dims(nelem);
      tensor.add_int32_data(0);
      try {
        VerifyTensor(tensor);
        FAIL() << "Expected invalid packed tensor to be rejected";
      } catch (const std::invalid_argument &error) {
        const char *message =
            nelem > limit ? "too large for packed-element rounding" : "int32_data size";
        EXPECT_NE(std::string(error.what()).find(message), std::string::npos);
      }
    }
  }
}

TEST(onnx_verify, VerifyTensor_PackedRawDataSizeDoesNotOverflow) {
  for (TensorProto::DataType dtype :
       {TensorProto::INT4, TensorProto::UINT4, TensorProto::FLOAT4E2M1, TensorProto::INT2,
        TensorProto::UINT2}) {
    SCOPED_TRACE(static_cast<int>(dtype));
    const int64_t padding = dtype == TensorProto::INT2 || dtype == TensorProto::UINT2 ? 3 : 1;
    const int64_t limit = std::numeric_limits<int64_t>::max() - padding;
    for (const int64_t nelem : {limit, limit + 1, std::numeric_limits<int64_t>::max()}) {
      SCOPED_TRACE(nelem);
      TensorProto tensor;
      tensor.set_name("w");
      tensor.set_data_type(dtype);
      tensor.add_dims(nelem);
      tensor.ref_raw_data().push_back(0);
      try {
        VerifyTensor(tensor);
        FAIL() << "Expected invalid packed tensor to be rejected";
      } catch (const std::invalid_argument &error) {
        const char *message =
            nelem > limit ? "too large for packed-element rounding" : "raw_data size";
        EXPECT_NE(std::string(error.what()).find(message), std::string::npos);
      }
    }
  }
}

TEST(onnx_verify, VerifyAttribute_RefAttrNameOutsideFunction) {
  AttributeProto attr;
  attr.set_name("alpha");
  attr.set_ref_attr_name("alpha");
  EXPECT_THROW(VerifyAttribute(attr, /*in_function_body=*/false, {}), std::invalid_argument);
  EXPECT_NO_THROW(VerifyAttribute(attr, /*in_function_body=*/true, {}));
}

TEST(onnx_verify, VerifyAttribute_TypeMismatch) {
  AttributeProto attr;
  attr.set_name("alpha");
  attr.set_type(AttributeProto::FLOAT);
  // 'f' is not set even though type says FLOAT.
  EXPECT_THROW(VerifyAttribute(attr, false, {}), std::invalid_argument);
}

TEST(onnx_verify, VerifyFunction_Valid) {
  const FunctionProto function = MakeValidFunction();
  EXPECT_NO_THROW(VerifyFunction(function));
}

TEST(onnx_verify, VerifyFunction_OpsetImports) {
  auto function = MakeValidFunction();
  function.mutable_node(0)->set_domain("ai.onnx");
  EXPECT_NO_THROW(VerifyFunction(function));
  function.clear_opset_import();
  EXPECT_THROW(VerifyFunction(function), std::invalid_argument);

  for (int version : {-1, 0}) {
    function = MakeValidFunction();
    function.ref_opset_import()[0].set_version(version);
    EXPECT_THROW(VerifyFunction(function), std::invalid_argument);
  }
  for (const std::string domain : {"", "ai.onnx"}) {
    function = MakeValidFunction();
    function.add_opset(domain, 18);
    EXPECT_THROW(VerifyFunction(function), std::invalid_argument);
  }
}

TEST(onnx_verify, VerifyFunction_AttributeReferences) {
  auto function = MakeValidFunction();
  auto *reference = function.mutable_node(0)->add_attribute();
  reference->set_name("alpha");
  reference->set_type(AttributeProto::FLOAT);
  reference->set_ref_attr_name("scale");
  EXPECT_THROW(VerifyFunction(function), std::invalid_argument);
  function.add_attribute("scale");
  EXPECT_NO_THROW(VerifyFunction(function));

  function.clear_attribute();
  auto *fallback = function.add_attribute_proto();
  fallback->set_name("scale");
  fallback->set_type(AttributeProto::FLOAT);
  fallback->set_f(1.0f);
  EXPECT_NO_THROW(VerifyFunction(function));

  auto *second = function.mutable_node(0)->add_attribute();
  second->set_name("beta");
  second->set_type(AttributeProto::INT);
  second->set_ref_attr_name("scale");
  EXPECT_THROW(VerifyFunction(function), std::invalid_argument);
  second->set_type(AttributeProto::FLOAT);
  EXPECT_NO_THROW(VerifyFunction(function));
}

TEST(onnx_verify, VerifyFunction_NestedImportsAndAttributeReferences) {
  for (bool repeated : {false, true}) {
    SCOPED_TRACE(repeated);
    auto function = MakeValidFunction();
    auto *graph = AddNestedGraph(*function.mutable_node(0), repeated);
    graph->set_name("nested");
    auto *nested = graph->add_node();
    nested->set_op_type("Identity");
    nested->set_domain("custom");
    nested->add_input("a");
    nested->add_output("inner");
    graph->add_output()->set_name("inner");
    EXPECT_THROW(VerifyFunction(function), std::invalid_argument);
    function.add_opset("custom", 1);
    EXPECT_NO_THROW(VerifyFunction(function));

    auto *reference = nested->add_attribute();
    reference->set_name("alpha");
    reference->set_type(AttributeProto::FLOAT);
    reference->set_ref_attr_name("scale");
    EXPECT_THROW(VerifyFunction(function), std::invalid_argument);
    function.add_attribute("scale");
    EXPECT_NO_THROW(VerifyFunction(function));

    auto *outer = function.mutable_node(0)->add_attribute();
    outer->set_name("alpha");
    outer->set_type(AttributeProto::INT);
    outer->set_ref_attr_name("scale");
    EXPECT_THROW(VerifyFunction(function), std::invalid_argument);
    outer->set_type(AttributeProto::FLOAT);
    EXPECT_NO_THROW(VerifyFunction(function));
  }
}

TEST(onnx_verify, VerifyFunction_UnproducedOutput) {
  FunctionProto function;
  function.set_name("f");
  function.add_input("a");
  function.add_output("never_produced");
  EXPECT_THROW(VerifyFunction(function), std::invalid_argument);
}

TEST(onnx_verify, VerifyGraph_SubgraphClosureOverOuterScope) {
  // A control-flow body subgraph may legally reference names already defined
  // in the enclosing graph's scope.
  GraphProto outer;
  outer.set_name("outer");
  std::unordered_set<std::string> outer_scope{"x"};

  GraphProto body;
  body.set_name("body");
  NodeProto *node = body.add_node();
  node->set_op_type("Identity");
  node->add_input("x"); // Defined in outer_scope, not in body.
  node->add_output("y");
  ValueInfoProto *body_output = body.add_output();
  body_output->set_name("y");

  EXPECT_NO_THROW(
      VerifyGraph(body, /*is_main_graph=*/false, /*in_function_body=*/false, &outer_scope));
}

TEST(onnx_verify, VerifyGraph_SubgraphOutputMustBeLocallyDefined) {
  std::unordered_set<std::string> outer_scope{"x"};
  GraphProto body;
  body.set_name("body");
  body.add_output()->set_name("x");

  EXPECT_THROW(VerifyGraph(body, /*is_main_graph=*/false, /*in_function_body=*/false, &outer_scope),
               std::invalid_argument);
}

TEST(onnx_verify, ViewTypeRoundTripAndSchema) {
  TypeProto type;
  ViewTypeProto &view = type.ref_view_type();
  view.ref_num_rows().set_dim_param("N");
  ViewBlockProto &block = *view.add_blocks();
  block.add_column_names("a");
  block.add_column_names("b");
  block.ref_type().ref_tensor_type().set_elem_type(TensorProto::FLOAT);
  view.add_column_order("b");
  view.add_column_order("a");
  TypeProto loaded;
  ASSERT_TRUE(loaded.ParseFromString(type.SerializeAsString()));
  std::string difference;
  EXPECT_TRUE(loaded.Equals(type, &difference)) << difference;
  EXPECT_EQ(loaded.value_case(), TypeProto::kViewType);
  EXPECT_EQ(loaded.view_type().num_rows().dim_param(), "N");
  EXPECT_NO_THROW(StructTypeCatalogue().ValidateType(type));
  TypeProto unknown;
  unknown.ref_view_type();
  EXPECT_NO_THROW(StructTypeCatalogue().ValidateType(unknown));

  TypeProto with_data = type;
  with_data.ref_view_type().mutable_blocks(0)->set_initializer("x");
  EXPECT_THROW(StructTypeCatalogue().ValidateType(with_data), std::invalid_argument);
  TypeProto negative = type;
  negative.ref_view_type().ref_num_rows().set_dim_value(-1);
  EXPECT_THROW(StructTypeCatalogue().ValidateType(negative), std::invalid_argument);
  TypeProto order = type;
  order.ref_view_type().clear_column_order();
  order.ref_view_type().add_column_order("a");
  EXPECT_THROW(StructTypeCatalogue().ValidateType(order), std::invalid_argument);
  TypeProto duplicated = type;
  duplicated.ref_view_type().mutable_blocks(0)->add_column_names("a");
  EXPECT_THROW(StructTypeCatalogue().ValidateType(duplicated), std::invalid_argument);
}

TEST(onnx_verify, ChartTypeRoundTripAndSchema) {
  TypeProto type;
  ChartTypeProto &chart = type.ref_chart_type();
  chart.set_type("hist");
  ViewTypeProto &view = chart.ref_view();
  view.ref_num_rows().set_dim_param("N");
  ViewBlockProto &block = *view.add_blocks();
  block.add_column_names("a");
  block.ref_type().ref_tensor_type().set_elem_type(TensorProto::FLOAT);
  TypeProto loaded;
  ASSERT_TRUE(loaded.ParseFromString(type.SerializeAsString()));
  std::string difference;
  EXPECT_TRUE(loaded.Equals(type, &difference)) << difference;
  EXPECT_EQ(loaded.value_case(), TypeProto::kChartType);
  EXPECT_EQ(loaded.chart_type().type(), "hist");
  EXPECT_EQ(loaded.chart_type().view().num_rows().dim_param(), "N");
  EXPECT_NO_THROW(StructTypeCatalogue().ValidateType(type));
  TypeProto unknown;
  unknown.ref_chart_type();
  EXPECT_NO_THROW(StructTypeCatalogue().ValidateType(unknown));

  TypeProto duplicated = type;
  duplicated.ref_chart_type().ref_view().mutable_blocks(0)->add_column_names("a");
  EXPECT_THROW(StructTypeCatalogue().ValidateType(duplicated), std::invalid_argument);
}
