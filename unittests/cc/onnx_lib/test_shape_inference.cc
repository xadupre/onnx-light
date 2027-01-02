#include "onnx.h"
#include "onnx_lib/checker.h"
#include "onnx_lib/common/file_utils.h"
#include "onnx_lib/common/string_utils.h"
#include "onnx_lib/defs/function.h"
#include "onnx_lib/defs/shape_inference.h"
#include "onnx_lib/shape_inference/implementation.h"
#include "onnx_lib/version_converter/convert.h"
#include "onnx_manipulations/parser.h"
#include "onnx_op/operator_sets.h"
#include "onnx_proto/onnx_helper.h"
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <initializer_list>
#include <limits>
#include <stdexcept>
#include <tuple>

using namespace ONNX_LIGHT_NAMESPACE;

namespace {

ModelProto InputTypeInferenceModel(const std::string &op_type, int64_t version,
                                   bool custom_producer) {
  const bool ml = op_type != "RegexFullMatch";
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  model.add_opset_import()->set_version(ml ? 21 : version);
  if (ml) {
    auto *opset = model.add_opset_import();
    opset->set_domain("ai.onnx.ml");
    opset->set_version(version);
  }
  auto *graph = model.mutable_graph();
  graph->set_name("input_type_inference");
  auto *input = graph->add_input();
  input->set_name(custom_producer ? "x" : "t");
  if (custom_producer) {
    auto *type = input->mutable_type()->mutable_tensor_type();
    type->set_elem_type(TensorProto::FLOAT);
    type->mutable_shape()->add_dim()->set_dim_value(2);
    type->mutable_shape()->add_dim()->set_dim_value(3);
    auto *opset = model.add_opset_import();
    opset->set_domain("custom.domain");
    opset->set_version(1);
    auto *producer = graph->add_node();
    producer->set_op_type("Custom");
    producer->set_domain("custom.domain");
    producer->add_input("x");
    producer->add_output("t");
  }
  auto *node = graph->add_node();
  node->set_op_type(op_type);
  node->set_domain(ml ? "ai.onnx.ml" : "");
  node->add_input("t");
  node->add_output("y");
  graph->add_output()->set_name("y");
  if (op_type == "RegexFullMatch") {
    AddAttribute<std::string>(*node, "pattern", "a.*");
  } else if (op_type == "DictVectorizer") {
    AddAttribute<std::vector<std::string>>(*node, "string_vocabulary", {"a"});
  } else if (op_type == "LabelEncoder" && version >= 2) {
    AddAttribute<std::vector<std::string>>(*node, "keys_strings", {"a"});
    AddAttribute<std::vector<int64_t>>(*node, "values_int64s", {1});
  } else if (op_type == "TreeEnsemble") {
    for (const char *name : {"nodes_featureids", "nodes_truenodeids", "nodes_falsenodeids",
                             "leaf_targetids", "tree_roots"}) {
      AddAttribute<std::vector<int64_t>>(*node, name, {0});
    }
    AddAttribute<std::vector<int64_t>>(*node, "nodes_trueleafs", {1});
    AddAttribute<std::vector<int64_t>>(*node, "nodes_falseleafs", {1});
    AddAttribute<int64_t>(*node, "n_targets", 1);
    for (const char *name : {"nodes_splits", "nodes_modes", "leaf_weights"}) {
      auto *attr = node->add_attribute();
      attr->set_name(name);
      attr->set_type(AttributeProto::TENSOR);
      auto *tensor = attr->mutable_t();
      tensor->add_dims(1);
      if (std::string(name) == "nodes_modes") {
        tensor->set_data_type(TensorProto::UINT8);
        tensor->add_int32_data(0);
      } else {
        tensor->set_data_type(TensorProto::FLOAT);
        tensor->add_float_data(0.5f);
      }
    }
  }
  return model;
}

ModelProto DequantizePackedShapeModel(const std::string &format, const std::vector<int64_t> &shape,
                                      const std::vector<int64_t> &input_shape,
                                      int64_t dtype = TensorProto::FLOAT) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  model.add_opset_import()->set_version(29);
  auto *graph = model.mutable_graph();
  graph->set_name("dequantize_packed");
  auto *input = graph->add_input();
  input->set_name("x");
  auto *type = input->mutable_type()->mutable_tensor_type();
  type->set_elem_type(TensorProto::UINT8);
  for (const auto dim : input_shape) {
    auto *dimension = type->mutable_shape()->add_dim();
    if (dim >= 0)
      dimension->set_dim_value(dim);
    else
      dimension->set_dim_param("bytes");
  }
  if (input_shape.empty())
    type->mutable_shape();
  graph->add_output()->set_name("y");
  auto *node = graph->add_node();
  node->set_op_type("DequantizePacked");
  node->add_input("x");
  node->add_output("y");
  AddAttribute<std::string>(*node, "format", format);
  AddAttribute<std::vector<int64_t>>(*node, "shape", shape);
  AddAttribute<int64_t>(*node, "output_dtype", dtype);
  return model;
}

} // namespace

TEST(onnx_shape_inference, InputOfUnknownType) {
  RegisterAllOnnxOperatorSchemas();
  const std::vector<std::tuple<std::string, int64_t, int>> cases{
      {"RegexFullMatch", 20, TensorProto::BOOL},
#ifdef ONNX_ML
      {"DictVectorizer", 1, TensorProto::UNDEFINED}, {"LabelEncoder", 1, TensorProto::UNDEFINED},
      {"LabelEncoder", 2, TensorProto::INT64},       {"LabelEncoder", 4, TensorProto::INT64},
      {"TreeEnsemble", 5, TensorProto::FLOAT},
#endif
  };
  for (const auto &[op_type, version, expected_type] : cases) {
    SCOPED_TRACE(op_type + "-" + std::to_string(version));
    for (bool custom_producer : {false, true}) {
      SCOPED_TRACE(custom_producer);
      auto model = InputTypeInferenceModel(op_type, version, custom_producer);
      ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                   ShapeInferenceOptions(true, 1, false)));
      const auto &output = model.graph().output(0).type().tensor_type();
      EXPECT_EQ(output.elem_type(), expected_type);
      if (op_type == "TreeEnsemble") {
        ASSERT_EQ(output.shape().dim_size(), 2u);
        EXPECT_FALSE(output.shape().dim(0).has_dim_value());
        EXPECT_EQ(output.shape().dim(1).dim_value(), 1);
      } else {
        EXPECT_FALSE(output.has_shape());
      }
    }
  }
}

TEST(onnx_shape_inference, TypedInputWithoutShape) {
  RegisterAllOnnxOperatorSchemas();
  const std::vector<std::tuple<std::string, int64_t, int>> cases{
      {"RegexFullMatch", 20, TensorProto::BOOL},
#ifdef ONNX_ML
      {"LabelEncoder", 2, TensorProto::INT64},
      {"LabelEncoder", 4, TensorProto::INT64},
#endif
  };
  for (const auto &[op_type, version, expected_type] : cases) {
    SCOPED_TRACE(op_type + "-" + std::to_string(version));
    for (bool has_shape : {false, true}) {
      auto model = InputTypeInferenceModel(op_type, version, false);
      auto *input = model.mutable_graph()->mutable_input(0)->mutable_type()->mutable_tensor_type();
      input->set_elem_type(TensorProto::STRING);
      if (has_shape)
        input->mutable_shape()->add_dim()->set_dim_value(3);
      ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                   ShapeInferenceOptions(true, 1, false)));
      const auto &output = model.graph().output(0).type().tensor_type();
      EXPECT_EQ(output.elem_type(), expected_type);
      EXPECT_EQ(output.has_shape(), has_shape);
      if (has_shape) {
        ASSERT_EQ(output.shape().dim_size(), 1u);
        EXPECT_EQ(output.shape().dim(0).dim_value(), 3);
      }
    }
  }
}

#ifdef ONNX_ML
TEST(onnx_shape_inference, KnownInputTypeStillValidated) {
  RegisterAllOnnxOperatorSchemas();
  for (const auto &[op_type, version] : std::vector<std::pair<std::string, int64_t>>{
           {"LabelEncoder", 2}, {"LabelEncoder", 4}, {"TreeEnsemble", 5}}) {
    SCOPED_TRACE(op_type + "-" + std::to_string(version));
    auto model = InputTypeInferenceModel(op_type, version, false);
    model.mutable_graph()->mutable_input(0)->mutable_type()->mutable_tensor_type()->set_elem_type(
        TensorProto::INT64);
    EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                              ShapeInferenceOptions(true, 1, false)),
                 InferenceError);
  }
}

TEST(onnx_shape_inference, UnknownInputTypeStillValidatesAttributes) {
  RegisterAllOnnxOperatorSchemas();
  for (const auto &[op_type, version] : std::vector<std::pair<std::string, int64_t>>{
           {"LabelEncoder", 2}, {"LabelEncoder", 4}, {"TreeEnsemble", 5}}) {
    SCOPED_TRACE(op_type + "-" + std::to_string(version));
    auto model = InputTypeInferenceModel(op_type, version, false);
    model.mutable_graph()->mutable_node(0)->mutable_attribute()->RemoveLast();
    EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                              ShapeInferenceOptions(true, 1, false)),
                 InferenceError);
  }
}
#endif

TEST(onnx_shape_inference, DequantizePackedProfiles) {
  RegisterAllOnnxOperatorSchemas();
  const std::vector<std::tuple<std::string, int64_t, int64_t>> profiles{
      {"q4_0", 32, 18},     {"q4_1", 32, 20},    {"q5_0", 32, 22},     {"q5_1", 32, 24},
      {"q8_0", 32, 34},     {"q8_1", 32, 36},    {"q2_k", 256, 84},    {"q3_k", 256, 110},
      {"q4_k", 256, 144},   {"q5_k", 256, 176},  {"q6_k", 256, 210},   {"q8_k", 256, 292},
      {"iq2_xxs", 256, 66}, {"iq2_xs", 256, 74}, {"iq3_xxs", 256, 98}, {"iq1_s", 256, 50},
      {"iq4_nl", 32, 18},   {"iq3_s", 256, 110}, {"iq2_s", 256, 82},   {"iq4_xs", 256, 136},
      {"iq1_m", 256, 56},   {"tq1_0", 256, 54},  {"tq2_0", 256, 66},   {"mxfp4", 32, 17},
      {"nvfp4", 64, 36},    {"q1_0", 128, 18},   {"q2_0", 64, 18}};
  for (const auto &[format, elements, bytes] : profiles) {
    SCOPED_TRACE(format);
    for (const auto dtype :
         {TensorProto::FLOAT, TensorProto::FLOAT16, TensorProto::BFLOAT16, TensorProto::DOUBLE}) {
      for (const int64_t length : {4 * bytes, int64_t{-1}}) {
        auto model =
            DequantizePackedShapeModel("gguf:" + format, {2, 2 * elements}, {length}, dtype);
        ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                     ShapeInferenceOptions(true, 1, false)));
        const auto &output = model.graph().output(0).type().tensor_type();
        EXPECT_EQ(output.elem_type(), dtype);
        ASSERT_EQ(output.shape().dim_size(), 2u);
        EXPECT_EQ(output.shape().dim(0).dim_value(), 2);
        EXPECT_EQ(output.shape().dim(1).dim_value(), 2 * elements);
        EXPECT_NO_THROW(checker::check_model(model, true));
      }
    }
  }
}

TEST(onnx_shape_inference, DequantizePackedEmptyAndDefault) {
  RegisterAllOnnxOperatorSchemas();
  for (const auto &dims : std::vector<std::vector<int64_t>>{
           {0, 32}, {2, 0}, {std::numeric_limits<int64_t>::max(), 2, 0}}) {
    auto model = DequantizePackedShapeModel("gguf:q4_0", dims, {0});
    model.mutable_graph()->mutable_node(0)->mutable_attribute()->RemoveLast();
    ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                 ShapeInferenceOptions(true, 1, false)));
    const auto &output = model.graph().output(0).type().tensor_type();
    EXPECT_EQ(output.elem_type(), TensorProto::FLOAT);
    ASSERT_EQ(output.shape().dim_size(), dims.size());
    for (size_t i = 0; i < dims.size(); ++i)
      EXPECT_EQ(output.shape().dim(i).dim_value(), dims[i]);
  }
}

TEST(onnx_shape_inference, DequantizePackedBeforeIntroductionFails) {
  RegisterAllOnnxOperatorSchemas();
  auto model = DequantizePackedShapeModel("gguf:q4_0", {32}, {18});
  ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                               ShapeInferenceOptions(true, 1, false)));
  EXPECT_NO_THROW(version_conversion::ConvertVersion(model, 29));
  EXPECT_THROW(version_conversion::ConvertVersion(model, 28), std::runtime_error);
  model.mutable_opset_import(0)->set_version(28);
  EXPECT_THROW(checker::check_model(model, true), checker::ValidationError);
}

TEST(onnx_shape_inference, DequantizePackedInvalidMetadata) {
  RegisterAllOnnxOperatorSchemas();
  std::vector<ModelProto> invalid{
      DequantizePackedShapeModel("gguf:Q4_0", {32}, {18}),
      DequantizePackedShapeModel("gguf:q4_0;block=32", {32}, {18}),
      DequantizePackedShapeModel("gguf:unknown", {32}, {18}),
      DequantizePackedShapeModel("gguf:q4_0", {}, {18}),
      DequantizePackedShapeModel("gguf:q4_0", {-1, 32}, {18}),
      DequantizePackedShapeModel("gguf:q4_0", {31}, {18}),
      DequantizePackedShapeModel("gguf:q4_0", {0, 31}, {0}),
      DequantizePackedShapeModel("gguf:q4_0", {32}, {}),
      DequantizePackedShapeModel("gguf:q4_0", {32}, {1, 18}),
      DequantizePackedShapeModel("gguf:q4_0", {32}, {17}),
      DequantizePackedShapeModel("gguf:q4_0", {32}, {19}),
      DequantizePackedShapeModel("gguf:q4_0", {0, 32}, {18}),
      DequantizePackedShapeModel("gguf:q4_0", {32}, {18}, TensorProto::INT32),
      DequantizePackedShapeModel("gguf:q4_0", {32}, {18}, int64_t{1} << 32),
      DequantizePackedShapeModel("gguf:q4_0", {std::numeric_limits<int64_t>::max(), 32}, {-1})};
  for (size_t attribute = 0; attribute < 2; ++attribute) {
    auto missing = DequantizePackedShapeModel("gguf:q4_0", {32}, {18});
    auto *attributes = missing.mutable_graph()->mutable_node(0)->mutable_attribute();
    attributes->erase(attributes->begin() + attribute);
    invalid.push_back(std::move(missing));
  }
  auto wrong_type = DequantizePackedShapeModel("gguf:q4_0", {32}, {18});
  wrong_type.mutable_graph()
      ->mutable_input(0)
      ->mutable_type()
      ->mutable_tensor_type()
      ->set_elem_type(TensorProto::INT8);
  invalid.push_back(std::move(wrong_type));
  for (size_t i = 0; i < invalid.size(); ++i) {
    SCOPED_TRACE(i);
    EXPECT_THROW(shape_inference::InferShapes(invalid[i], OpSchemaRegistry::Instance(),
                                              ShapeInferenceOptions(true, 1, false)),
                 InferenceError);
  }
}

TEST(onnx_shape_inference, EinsumScalarOperands) {
  RegisterAllOnnxOperatorSchemas();
  const std::vector<std::pair<std::string, std::vector<std::vector<int64_t>>>> cases{
      {"->", {{}}},
      {",->", {{}, {}}},
      {",,->", {{}, {}, {}}},
      {",ij->ij", {{}, {3, 3}}},
      {"ij,->ij", {{3, 3}, {}}},
      {",ij,", {{}, {3, 3}, {}}}};
  for (const auto &[equation, shapes] : cases) {
    SCOPED_TRACE(equation);
    ModelProto model;
    model.set_ir_version(IR_VERSION);
    model.add_opset_import()->set_version(12);
    auto *graph = model.mutable_graph();
    graph->set_name("einsum_scalars");
    auto *node = graph->add_node();
    node->set_op_type("Einsum");
    node->add_output("z");
    AddAttribute<std::string>(*node, "equation", equation);
    bool has_array = false;
    for (size_t i = 0; i < shapes.size(); ++i) {
      const auto name = "x" + std::to_string(i);
      node->add_input(name);
      auto *input = graph->add_input();
      input->set_name(name);
      auto *type = input->mutable_type()->mutable_tensor_type();
      type->set_elem_type(TensorProto::FLOAT);
      auto *shape = type->mutable_shape();
      for (const auto dim : shapes[i])
        shape->add_dim()->set_dim_value(dim);
      has_array |= !shapes[i].empty();
    }
    graph->add_output()->set_name("z");
    ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                 ShapeInferenceOptions(true, 1, false)));
    const auto &output = graph->output(0).type().tensor_type();
    EXPECT_EQ(output.elem_type(), TensorProto::FLOAT);
    ASSERT_TRUE(output.has_shape());
    ASSERT_EQ(output.shape().dim_size(), has_array ? 2u : 0u);
    for (const auto &dim : output.shape().dim())
      EXPECT_EQ(dim.dim_value(), 3);
    ASSERT_NO_THROW(checker::check_model(model, true));
    node->add_input("x0");
    EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                              ShapeInferenceOptions(true, 1, false)),
                 InferenceError);
  }
}

namespace {

// Includes the early schemas excluded by upstream's all_versions_for (> 5).
std::vector<int> HistoricalShapeVersions(const std::string &op, int early_opset = 0) {
  RegisterAllOnnxOperatorSchemas();
  std::vector<int> versions;
  if (early_opset != 0) {
    versions.push_back(early_opset);
  }
  for (const auto &schema : OpSchemaRegistry::get_all_schemas_with_history()) {
    if (schema.domain().empty() && schema.Name() == op && schema.SinceVersion() > 5) {
      versions.push_back(schema.SinceVersion());
    }
  }
  std::sort(versions.begin(), versions.end());
  versions.erase(std::unique(versions.begin(), versions.end()), versions.end());
  return versions;
}

// -1 denotes an unknown dimension; -2 denotes the symbolic dimension "a".
void SetHistoricalShape(TypeProto &type, int dtype, const std::vector<int64_t> &dims) {
  auto *tensor = type.mutable_tensor_type();
  tensor->set_elem_type(dtype);
  auto *shape = tensor->mutable_shape();
  for (const int64_t value : dims) {
    auto *dim = shape->add_dim();
    if (value == -2) {
      dim->set_dim_param("a");
    } else if (value >= 0) {
      dim->set_dim_value(value);
    }
  }
}

ModelProto HistoricalShapeModel(int version, int dtype, const std::vector<int64_t> &dims) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  model.add_opset_import()->set_version(version);
  auto *graph = model.mutable_graph();
  graph->set_name("historical_shape");
  auto *input = graph->add_input();
  input->set_name("X");
  SetHistoricalShape(*input->mutable_type(), dtype, dims);
  graph->add_output()->set_name("Y");
  return model;
}

void CheckHistoricalShape(ModelProto &model, const std::vector<int64_t> &expected,
                          int dtype = TensorProto::FLOAT) {
  ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                               ShapeInferenceOptions(true, 1, false)));
  for (const auto &output : model.graph().output()) {
    const auto &tensor = output.type().tensor_type();
    EXPECT_EQ(tensor.elem_type(),
              output.name() == "Indices" ? static_cast<int>(TensorProto::INT64) : dtype);
    ASSERT_TRUE(tensor.has_shape());
    ASSERT_EQ(tensor.shape().dim_size(), expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
      SCOPED_TRACE(i);
      const auto &dim = tensor.shape().dim(static_cast<int>(i));
      if (expected[i] == -2) {
        EXPECT_EQ(dim.dim_param(), "a");
        EXPECT_FALSE(dim.has_dim_value());
      } else if (expected[i] == -1) {
        EXPECT_FALSE(dim.has_dim_value());
        EXPECT_NE(dim.dim_param(), "a");
      } else {
        EXPECT_TRUE(dim.has_dim_value());
        EXPECT_EQ(dim.dim_value(), expected[i]);
      }
    }
  }
  ASSERT_NO_THROW(checker::check_model(model, true));
}

ModelProto MakeIntegerRangeModel(int version, int dtype, bool raw, int64_t start, int64_t limit,
                                 int64_t delta) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  model.add_opset_import()->set_version(version);
  auto *graph = model.mutable_graph();
  graph->set_name("range");
  auto *node = graph->add_node();
  node->set_op_type("Range");
  const std::vector<std::pair<std::string, int64_t>> inputs = {
      {"start", start}, {"limit", limit}, {"delta", delta}};
  for (const auto &[name, value] : inputs) {
    node->add_input(name);
    auto *tensor = graph->add_initializer();
    tensor->set_name(name);
    tensor->set_data_type(dtype);
    if (raw) {
      const size_t width = dtype == TensorProto::INT32 ? sizeof(int32_t) : sizeof(int64_t);
      std::string bytes(width, '\0');
      for (size_t i = 0; i < width; ++i) {
        bytes[i] = static_cast<char>((static_cast<uint64_t>(value) >> (8 * i)) & 0xff);
      }
      tensor->set_raw_data(bytes);
    } else if (dtype == TensorProto::INT32) {
      tensor->add_int32_data(static_cast<int32_t>(value));
    } else {
      tensor->add_int64_data(value);
    }
  }
  node->add_output("output");
  graph->add_output()->set_name("output");
  return model;
}

} // namespace

TEST(onnx_shape_inference, HistoricalSliceAttributes) {
  RegisterAllOnnxOperatorSchemas();
  auto model = HistoricalShapeModel(9, TensorProto::FLOAT, {3, 6, 2});
  auto &node = *model.mutable_graph()->add_node();
  node = MakeNode("Slice", {"X"}, {"Y"});
  AddAttribute<std::vector<int64_t>>(node, "starts", {1, 0});
  AddAttribute<std::vector<int64_t>>(node, "ends", {2, 2});
  AddAttribute<std::vector<int64_t>>(node, "axes", {0, 2});
  CheckHistoricalShape(model, {1, 6, 2});
}

TEST(onnx_shape_inference, HistoricalSliceInputs) {
  struct SliceCase {
    const char *name;
    std::vector<int64_t> shape, starts, ends, axes, steps, expected;
    int dtype = TensorProto::FLOAT;
    int index_dtype = TensorProto::INT64;
    bool constant_bounds = true;
    bool raw_starts = false;
    bool dynamic_optional_inputs = false;
  };
  const std::vector<SliceCase> cases{
      {"unknown_bounds",
       {3, 2, -2},
       {0},
       {0},
       {},
       {},
       {-1, -1, -1},
       TensorProto::FLOAT,
       TensorProto::INT64,
       false},
      {"raw_starts",
       {3, 2},
       {1, 0},
       {2, 2},
       {},
       {},
       {1, 2},
       TensorProto::FLOAT,
       TensorProto::INT64,
       true,
       true},
      {"dim_params", {1, -2, 1}, {0, 0, 0}, {1, 1, 1}, {}, {}, {1, -1, 1}},
      {"steps_without_axes",
       {5, 6, 7},
       {1, 0, 0},
       {2, 6, 6},
       {},
       {1, 4, 3},
       {1, 2, 2},
       TensorProto::FLOAT,
       TensorProto::INT64,
       true,
       false,
       true},
      {"axes_without_steps",
       {3, 6, 2},
       {1, 0},
       {2, 2},
       {0, 2},
       {},
       {1, 6, 2},
       TensorProto::FLOAT,
       TensorProto::INT64,
       true,
       false,
       true},
      {"unsorted_axes", {3, 2}, {1, 0}, {2, 2}, {1, 0}, {}, {2, 1}},
      {"giant_end", {3, 2}, {1, 0}, {200, 22000}, {0, 1}, {}, {2, 2}},
      {"giant_step", {3, 2}, {1, 0}, {200, 200}, {0, 1}, {1, 200}, {2, 1}},
      {"negative_end", {3, 2}, {1, 0}, {200, -1}, {0, 1}, {}, {2, 1}},
      {"negative_start", {3, 2}, {1, -2}, {200, 3}, {0, 1}, {}, {2, 2}},
      {"negative_step", {3, 4}, {1, 4}, {200, 0}, {0, 1}, {1, -1}, {2, 3}},
      {"variable_copy", {-2, 2}, {1}, {200}, {1}, {}, {-2, 1}},
      {"int32_indices",
       {3, 2},
       {1, 0},
       {200, 22000},
       {0, 1},
       {},
       {2, 2},
       TensorProto::DOUBLE,
       TensorProto::INT32},
      {"empty_positive_step", {0, 6}, {0}, {0}, {0}, {1}, {0, 6}},
      {"empty_negative_step", {0, 6}, {1}, {0}, {0}, {-1}, {0, 6}},
  };
  const auto versions = HistoricalShapeVersions("Slice");
  ASSERT_FALSE(versions.empty());
  for (const int version : versions) {
    if (version < 10) {
      continue;
    }
    SCOPED_TRACE(version);
    for (const auto &test : cases) {
      SCOPED_TRACE(test.name);
      auto model = HistoricalShapeModel(version, test.dtype, test.shape);
      auto *graph = model.mutable_graph();
      auto node = MakeNode("Slice", {"X"}, {"Y"});
      const auto add_indices = [&](const char *name, const std::vector<int64_t> &values,
                                   bool constant, bool raw = false) {
        node.add_input(name);
        auto *input = graph->add_input();
        if (values.empty() && !constant) {
          // Mirrors upstream's rank-unknown optional inputs produced by Reshape.
          const std::string seed = std::string("SEED_") + name;
          const std::string shape_name = std::string("UNKNOWN_SHAPE_") + name;
          input->set_name(seed);
          SetHistoricalShape(*input->mutable_type(), test.index_dtype, {});
          auto *shape_input = graph->add_input();
          shape_input->set_name(shape_name);
          SetHistoricalShape(*shape_input->mutable_type(), TensorProto::INT64, {-1});
          *graph->add_node() = MakeNode("Reshape", {seed, shape_name}, {name});
          return;
        }
        input->set_name(name);
        SetHistoricalShape(*input->mutable_type(), test.index_dtype,
                           {static_cast<int64_t>(values.size())});
        if (!constant) {
          return;
        }
        auto *tensor = graph->add_initializer();
        tensor->set_name(name);
        tensor->set_data_type(test.index_dtype);
        tensor->add_dims(static_cast<int64_t>(values.size()));
        for (const int64_t value : values) {
          if (raw) {
            // ONNX raw tensor storage is little-endian, regardless of the host.
            for (int byte = 0; byte < 8; ++byte) {
              tensor->mutable_raw_data()->push_back(
                  static_cast<uint8_t>((static_cast<uint64_t>(value) >> (8 * byte)) & 0xff));
            }
          } else if (test.index_dtype == TensorProto::INT32) {
            tensor->add_int32_data(static_cast<int32_t>(value));
          } else {
            tensor->add_int64_data(value);
          }
        }
      };
      add_indices("starts", test.starts, test.constant_bounds, test.raw_starts);
      add_indices("ends", test.ends, test.constant_bounds);
      if (!test.axes.empty()) {
        add_indices("axes", test.axes, true);
      } else if (test.dynamic_optional_inputs) {
        add_indices("axes", {}, false);
      } else if (!test.steps.empty()) {
        node.add_input("");
      }
      if (!test.steps.empty()) {
        add_indices("steps", test.steps, true);
      } else if (test.dynamic_optional_inputs) {
        add_indices("steps", {}, false);
      }
      *graph->add_node() = std::move(node);
      auto expected = test.expected;
      if (version == 10 && std::string(test.name) == "dim_params") {
        expected[1] = -2;
      }
      CheckHistoricalShape(model, expected, test.dtype);
    }
  }
}

TEST(onnx_shape_inference, RangeIntegerBoundaries) {
  RegisterAllOnnxOperatorSchemas();
  for (const int version : {11, 27}) {
    for (const int dtype : {TensorProto::INT32, TensorProto::INT64}) {
      const int64_t low = dtype == TensorProto::INT32 ? std::numeric_limits<int32_t>::min()
                                                      : std::numeric_limits<int64_t>::min();
      const int64_t high = dtype == TensorProto::INT32 ? std::numeric_limits<int32_t>::max()
                                                       : std::numeric_limits<int64_t>::max();
      const std::vector<std::tuple<int64_t, int64_t, int64_t, int64_t>> cases = {
          {low, high, high, 3},  {high, low, -high, 3},   {high, low, low, 2},
          {0, low, low, 1},      {low, low + 3, 1, 3},    {high - 3, high, 1, 3},
          {low + 3, low, -1, 3}, {high, high - 3, -1, 3}, {low, high, -1, 0},
          {high, low, 1, 0},     {low, low, 1, 0},        {high, high, -1, 0},
          {0, high, 1, high},    {high, 0, -1, high}};
      for (const bool raw : {false, true}) {
        for (const auto &[start, limit, delta, expected] : cases) {
          SCOPED_TRACE(::testing::Message() << version << " " << dtype << " " << raw << " " << start
                                            << " " << limit << " " << delta);
          auto model = MakeIntegerRangeModel(version, dtype, raw, start, limit, delta);
          ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                       ShapeInferenceOptions(false, 1, false)));
          const auto &tensor = model.graph().output(0).type().tensor_type();
          EXPECT_EQ(tensor.elem_type(), dtype);
          ASSERT_EQ(tensor.shape().dim_size(), 1);
          ASSERT_TRUE(tensor.shape().dim(0).has_dim_value());
          EXPECT_EQ(tensor.shape().dim(0).dim_value(), expected);
        }
      }
    }
  }
}

TEST(onnx_shape_inference, RangeInt64ExactCeil) {
  RegisterAllOnnxOperatorSchemas();
  for (const int version : {11, 27}) {
    for (const bool raw : {false, true}) {
      for (const int64_t sign : {-1, 1}) {
        auto model =
            MakeIntegerRangeModel(version, TensorProto::INT64, raw, 0,
                                  sign * ((int64_t{1} << 60) + 1), sign * (int64_t{1} << 60));
        ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                     ShapeInferenceOptions(false, 1, false)));
        EXPECT_EQ(model.graph().output(0).type().tensor_type().shape().dim(0).dim_value(), 2);
      }
    }
  }
}

TEST(onnx_shape_inference, RangeIntegerInvalidLength) {
  RegisterAllOnnxOperatorSchemas();
  for (const int version : {11, 27}) {
    for (const int dtype : {TensorProto::INT32, TensorProto::INT64}) {
      const int64_t low = dtype == TensorProto::INT32 ? std::numeric_limits<int32_t>::min()
                                                      : std::numeric_limits<int64_t>::min();
      const int64_t high = dtype == TensorProto::INT32 ? std::numeric_limits<int32_t>::max()
                                                       : std::numeric_limits<int64_t>::max();
      std::vector<std::tuple<int64_t, int64_t, int64_t>> cases = {{0, 1, 0}, {1, 0, 0}, {0, 0, 0}};
      if (dtype == TensorProto::INT64) {
        cases.emplace_back(low, high, 1);
        cases.emplace_back(high, low, -1);
        cases.emplace_back(low, high, 2);
      }
      for (const bool raw : {false, true}) {
        for (const auto &[start, limit, delta] : cases) {
          SCOPED_TRACE(::testing::Message() << version << " " << dtype << " " << raw << " " << start
                                            << " " << limit << " " << delta);
          auto model = MakeIntegerRangeModel(version, dtype, raw, start, limit, delta);
          EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                    ShapeInferenceOptions(false, 1, false)),
                       InferenceError);
        }
      }
    }
  }
}

TEST(onnx_shape_inference, HistoricalPooling) {
  struct PoolCase {
    const char *name;
    std::vector<int64_t> shape, kernel, expected, pads = {}, strides = {}, dilations = {};
    const char *auto_pad = "";
    int ceil_mode = -1;
    bool indices = false;
  };
  const std::vector<PoolCase> common{
      {"default", {5, 3, 4, 4}, {2, 2}, {5, 3, 3, 3}},
      {"3d", {5, 3, 4, 4, 4}, {2, 2, 2}, {5, 3, 3, 3, 3}},
      {"padding", {5, 3, 4, 4}, {2, 2}, {5, 3, 6, 6}, {1, 1, 2, 2}},
      {"padding_stride", {5, 3, 4, 4}, {2, 2}, {5, 3, 3, 3}, {1, 1, 2, 2}, {2, 2}},
      {"dilations", {5, 3, 4, 4}, {2, 2}, {5, 3, 2, 2}, {}, {}, {2, 2}},
      {"same_upper_stride_dilation",
       {5, 3, 4, 4},
       {2, 2},
       {5, 3, 2, 2},
       {},
       {2, 2},
       {2, 3},
       "SAME_UPPER"},
  };
  const std::vector<PoolCase> max_only{
      {"indices", {5, 3, 4, 4}, {2, 2}, {5, 3, 3, 3}, {}, {}, {}, "", -1, true},
      {"floor", {32, 288, 35, 35}, {2, 2}, {32, 288, 17, 17}, {}, {2, 2}, {}, "", 0},
      {"ceil", {32, 288, 35, 35}, {2, 2}, {32, 288, 18, 18}, {}, {2, 2}, {}, "", 1},
      {"same_upper_stride", {5, 3, 4, 4}, {2, 2}, {5, 3, 2, 2}, {}, {2, 2}, {}, "SAME_UPPER"},
      {"same_upper_stride_one", {5, 3, 4, 4}, {2, 2}, {5, 3, 4, 4}, {}, {1, 1}, {}, "SAME_UPPER"},
      {"same_lower_stride", {5, 3, 9, 9}, {2, 2}, {5, 3, 5, 5}, {}, {2, 2}, {}, "SAME_LOWER"},
      {"same_lower_stride_dilation",
       {5, 3, 9, 9},
       {2, 2},
       {5, 3, 5, 5},
       {},
       {2, 2},
       {2, 3},
       "SAME_LOWER"},
      {"same_lower_big_stride", {5, 3, 4, 4}, {2, 2}, {5, 3, 1, 1}, {}, {4, 4}, {}, "SAME_LOWER"},
  };
  const PoolCase ceil_drop{"ceil_drop", {1, 1, 4, 4}, {3, 3}, {1, 1, 2, 2}, {}, {2, 2}, {}, "", 1};
  const PoolCase average_auto{"auto_pads", {30, 4, 7, 6, 4}, {4, 3, 2}, {30, 4, 4, 3, 4},
                              {},          {2, 2, 1},        {},        "SAME_UPPER"};
  for (const auto *op : {"MaxPool", "AveragePool", "LpPool"}) {
    SCOPED_TRACE(op);
    const std::string name(op);
    auto cases = common;
    if (name == "MaxPool") {
      cases.insert(cases.end(), max_only.begin(), max_only.end());
    }
    if (name != "LpPool") {
      cases.push_back(ceil_drop);
    }
    if (name == "AveragePool") {
      cases.push_back(average_auto);
    }
    const int early_opset = name == "MaxPool" ? 7 : name == "AveragePool" ? 6 : 10;
    const int dilation_opset = name == "MaxPool" ? 10 : name == "AveragePool" ? 19 : 18;
    const auto versions = HistoricalShapeVersions(op, early_opset);
    ASSERT_FALSE(versions.empty());
    for (const int version : versions) {
      SCOPED_TRACE(version);
      for (const auto &test : cases) {
        if ((!test.dilations.empty() && version < dilation_opset) ||
            (test.ceil_mode >= 0 && version < 10) || (test.indices && version < 8)) {
          continue;
        }
        SCOPED_TRACE(test.name);
        auto model = HistoricalShapeModel(version, TensorProto::FLOAT, test.shape);
        auto *graph = model.mutable_graph();
        auto &node = *graph->add_node();
        node = MakeNode(op, {"X"}, {"Y"});
        AddAttribute<std::vector<int64_t>>(node, "kernel_shape", test.kernel);
        for (const auto &[attr, values] :
             std::vector<std::pair<const char *, std::vector<int64_t>>>{
                 {"pads", test.pads}, {"strides", test.strides}, {"dilations", test.dilations}}) {
          if (!values.empty()) {
            AddAttribute<std::vector<int64_t>>(node, attr, values);
          }
        }
        if (test.auto_pad[0] != '\0') {
          AddAttribute<std::string>(node, "auto_pad", test.auto_pad);
        }
        if (test.ceil_mode >= 0) {
          AddAttribute<int64_t>(node, "ceil_mode", test.ceil_mode);
        }
        if (test.indices) {
          node.add_output("Indices");
          graph->add_output()->set_name("Indices");
        }
        CheckHistoricalShape(model, test.expected);
      }
    }
  }
}

TEST(onnx_shape_inference, RangeFloatingPointUnchanged) {
  RegisterAllOnnxOperatorSchemas();
  for (const int version : {11, 27}) {
    for (const std::string dtype : {"float", "double"}) {
      for (const std::string delta : {"2", "-2"}) {
        ModelProto model;
        const std::string text =
            "<ir_version: 12, opset_import: [\"\" : " + std::to_string(version) +
            "]> graph () => (" + dtype + "[] output) <" + dtype + " start = {1}, " + dtype +
            " limit = {6}, " + dtype + " delta = {" + delta +
            "}> { output = Range (start, limit, delta) }";
        OnnxParser parser(text);
        const auto status = parser.Parse(model);
        ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
        ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                     ShapeInferenceOptions(false, 1, false)));
        EXPECT_EQ(model.graph().output(0).type().tensor_type().shape().dim(0).dim_value(),
                  delta == "2" ? 3 : 0);
      }
    }
  }
}

TEST(onnx_shape_inference, MeanVarianceNormalizationFunctionTypes) {
  RegisterAllOnnxOperatorSchemas();
  for (const int schema_version : {13, 29}) {
    const auto *schema = OpSchemaRegistry::Schema("MeanVarianceNormalization", schema_version, "");
    ASSERT_NE(schema, nullptr);
    EXPECT_EQ(schema->GetNodeDeterminism(), OpSchema::NodeDeterminism::Deterministic);
    NodeProto untyped_node;
    untyped_node.add_input("X");
    FunctionBodyBuildContextImpl untyped_context(untyped_node);
    FunctionProto untyped_function;
    for (const int opset : {13, 17, 18, 21, 29}) {
      EXPECT_FALSE(schema->BuildContextDependentFunction(untyped_context, untyped_function, opset));
      for (const auto dtype :
           {TensorProto::FLOAT, TensorProto::DOUBLE, TensorProto::FLOAT16, TensorProto::BFLOAT16}) {
        for (const bool explicit_axes : {false, true}) {
          SCOPED_TRACE(opset);
          SCOPED_TRACE(dtype);
          SCOPED_TRACE(explicit_axes);
          ModelProto model;
          model.set_ir_version(IR_VERSION);
          model.add_opset_import()->set_version(opset);
          auto *graph = model.mutable_graph();
          graph->set_name("mvn");
          auto *input = graph->add_input();
          input->set_name("X");
          auto *tensor_type = input->mutable_type()->mutable_tensor_type();
          tensor_type->set_elem_type(dtype);
          for (const int64_t dim : {2, 3, 4, 5}) {
            tensor_type->mutable_shape()->add_dim()->set_dim_value(dim);
          }
          const TypeProto input_type = input->type();
          auto *output = graph->add_output();
          output->set_name("Y");
          output->mutable_type()->CopyFrom(input_type);
          NodeProto node;
          node.set_op_type("MeanVarianceNormalization");
          node.add_input("X");
          node.add_output("Y");
          if (explicit_axes) {
            AddAttribute<std::vector<int64_t>>(node, "axes", {0, 2});
          }
          FunctionProto function;
          FunctionBodyBuildContextImpl context(node, std::vector<TypeProto>{input_type});
          ASSERT_TRUE(schema->BuildContextDependentFunction(context, function, opset));
          FunctionExpandHelper(node, function, *graph);
          graph->mutable_output(0)->clear_type();
          ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                       ShapeInferenceOptions(true, 1, false)));
          EXPECT_TRUE(graph->output(0).type().Equals(input_type));
          ASSERT_NO_THROW(checker::check_model(model, true));
        }
      }
    }
  }
}

TEST(onnx_shape_inference, MeanVarianceNormalizationUnexpandedNode) {
  RegisterAllOnnxOperatorSchemas();
  for (const int opset : {13, 18, 29}) {
    SCOPED_TRACE(opset);
    ModelProto model;
    model.set_ir_version(IR_VERSION);
    model.add_opset_import()->set_version(opset);
    auto *graph = model.mutable_graph();
    graph->set_name("mvn_unexpanded");
    auto *input = graph->add_input();
    input->set_name("X");
    auto *input_type = input->mutable_type()->mutable_tensor_type();
    input_type->set_elem_type(TensorProto::FLOAT);
    for (const int64_t dim : {2, 3, 4, 5}) {
      input_type->mutable_shape()->add_dim()->set_dim_value(dim);
    }
    auto *output = graph->add_output();
    output->set_name("Y");
    auto &node = *graph->add_node();
    node.set_op_type("MeanVarianceNormalization");
    node.add_input("X");
    node.add_output("Y");

    ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                 ShapeInferenceOptions(true, 1, false)));
    EXPECT_TRUE(graph->output(0).type().Equals(input->type()));
    ASSERT_NO_THROW(checker::check_model(model, true));

    ModelProto invalid_model = model;
    auto &axes = *invalid_model.mutable_graph()->mutable_node(0)->add_attribute();
    axes.set_name("axes");
    axes.set_type(AttributeProto::INTS);
    axes.add_ints(4);
    EXPECT_THROW(checker::check_model(invalid_model, true), InferenceError);
  }
}

namespace {

template <class Type> void CreateDims(Type &proto, int num_dims) {
  auto &shape = proto.ref_shape();
  shape.ref_dim().clear();
  for (int i = 0; i < num_dims; ++i) {
    shape.add_dim();
  }
}

template <class Type> void SetDimValues(Type &proto, const std::vector<int64_t> &values) {
  auto &dims = proto.ref_shape().ref_dim();
  ASSERT_EQ(dims.size(), values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    if (values[i] != -1) {
      dims[i].set_dim_value(values[i]);
    }
  }
}

template <class Type>
void SetDimParams(Type &proto, const std::vector<const std::string *> &values) {
  auto &dims = proto.ref_shape().ref_dim();
  ASSERT_EQ(dims.size(), values.size());
  for (size_t i = 0; i < values.size(); ++i) {
    if (values[i] != nullptr) {
      dims[i].set_dim_param(*values[i]);
    }
  }
}

void MergeDimensionInfo(const TensorShapeProto::Dimension &source,
                        TensorShapeProto::Dimension &target, size_t index) {
  if (source.has_dim_value()) {
    if (target.has_dim_value() && target.ref_dim_value() != source.ref_dim_value()) {
      throw std::runtime_error("Mismatch between dimension values at index " +
                               std::to_string(index));
    }
    target.set_dim_value(source.ref_dim_value());
    return;
  }
  if (!source.has_dim_param()) {
    return;
  }
  if (!target.has_dim_value() && !target.has_dim_param()) {
    target.set_dim_param(source.ref_dim_param());
  }
}

template <class Type> void MergeInShapeInfo(const Type &source, Type &target) {
  if (!source.has_shape()) {
    return;
  }
  if (!target.has_shape()) {
    target.ref_shape() = source.ref_shape();
    return;
  }
  const auto &source_dims = source.ref_shape().ref_dim();
  auto &target_dims = target.ref_shape().ref_dim();
  if (source_dims.size() != target_dims.size()) {
    throw std::runtime_error("Mismatch between number of inferred and declared dimensions");
  }
  for (size_t i = 0; i < source_dims.size(); ++i) {
    MergeDimensionInfo(source_dims[i], target_dims[i], i);
  }
}

void DoInferencingTest(bool use_scan_opset8) {
  RegisterAllOnnxOperatorSchemas();
  GraphProto subgraph;
  OnnxParser parser(R"ONNX(
  scan_body (float[2] loop_state_in, float[2] scan_in) => (float[] loop_state_out, float[] scan_out) {
    [loop_state_identity] loop_state_out = Identity(loop_state_in)
    [scan_in_out_identity] scan_out = Identity(scan_in)
  }
  )ONNX");
  auto status = parser.Parse(subgraph);
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  ASSERT_TRUE(parser.EndOfInput()) << "Extra unparsed input unexpected.";

  TypeProto simple_tensor = subgraph.input(0).type();
  TypeProto simple_tensor_no_shape = subgraph.output(0).type();
  EXPECT_FALSE(simple_tensor_no_shape.tensor_type().has_shape());

  const std::unordered_map<std::string, int> opset_imports{{ONNX_DOMAIN, 8}};
  const std::unordered_map<std::string, TypeProto *> outer_scope_value_types;
  shape_inference::SymbolTableImpl symbol_table;
  symbol_table.addFromGraph(subgraph);
  shape_inference::GraphInferenceContext graph_context(outer_scope_value_types, opset_imports,
                                                       &symbol_table);
  shape_inference::GraphInferencerImpl graph_inferencer(subgraph, graph_context);
  auto output = graph_inferencer.doInferencing({&simple_tensor, &simple_tensor}, {});
  ASSERT_EQ(output.size(), 2U);

  auto check_type = [](const TypeProto &type, const TypeProto &expected) {
    ASSERT_TRUE(type.has_tensor_type());
    const auto &tensor = type.tensor_type();
    const auto &expected_tensor = expected.tensor_type();
    EXPECT_EQ(tensor.elem_type(), expected_tensor.elem_type());
    ASSERT_TRUE(tensor.has_shape());
    ASSERT_EQ(tensor.shape().dim_size(), expected_tensor.shape().dim_size());
    for (int i = 0; i < tensor.shape().dim_size(); ++i) {
      EXPECT_EQ(tensor.shape().dim(i).dim_value(), expected_tensor.shape().dim(i).dim_value());
    }
  };
  ASSERT_NE(output[0], nullptr);
  ASSERT_NE(output[1], nullptr);
  check_type(*output[0], simple_tensor);
  check_type(*output[1], simple_tensor);

  NodeProto scan;
  scan.set_op_type("Scan");
  auto *num_scan_inputs = scan.add_attribute();
  num_scan_inputs->set_name("num_scan_inputs");
  num_scan_inputs->set_type(AttributeProto::INT);
  num_scan_inputs->set_i(1);
  auto *body = scan.add_attribute();
  body->set_name("body");
  body->set_type(AttributeProto::GRAPH);
  *body->mutable_g() = subgraph;
  if (use_scan_opset8) {
    *scan.add_input() = "";
  }
  *scan.add_input() = "loop_state_start";
  *scan.add_input() = "scan_op_in";
  *scan.add_output() = "loop_state_final";
  *scan.add_output() = "scan_op_out";

  TypeProto loop_state_tensor = simple_tensor_no_shape;
  auto *shape = loop_state_tensor.mutable_tensor_type()->mutable_shape();
  if (use_scan_opset8) {
    shape->add_dim()->set_dim_value(1); // batch size
  }
  shape->add_dim()->set_dim_value(2); // input size

  TypeProto scan_tensor = simple_tensor_no_shape;
  shape = scan_tensor.mutable_tensor_type()->mutable_shape();
  if (use_scan_opset8) {
    shape->add_dim()->set_dim_value(1); // batch size
  }
  shape->add_dim()->set_dim_value(1); // sequence length
  shape->add_dim()->set_dim_value(2); // input size

  const std::unordered_map<std::string, TypeProto *> value_types{
      {"loop_state_start", &loop_state_tensor}, {"scan_op_in", &scan_tensor}};
  ShapeInferenceOptions options{false, 0, false};
  shape_inference::InferenceContextImpl context(scan, value_types, {}, {}, options, nullptr,
                                                &graph_context);
  const auto *schema = OpSchemaRegistry::Schema("Scan", use_scan_opset8 ? 8 : 9, ONNX_DOMAIN);
  ASSERT_NE(schema, nullptr);
  schema->GetTypeAndShapeInferenceFunction()(context);
  ASSERT_EQ(context.getNumOutputs(), 2U);
  check_type(*context.getOutputType(0), loop_state_tensor);
  check_type(*context.getOutputType(1), scan_tensor);
}

} // namespace

TEST(GraphInferencerImplTest, Scan8BasicTest) { DoInferencingTest(true); }

TEST(GraphInferencerImplTest, Scan9BasicTest) { DoInferencingTest(false); }

TEST(onnx_shape_inference, mergeShapeInfo_HasShape) {
  TypeProto::Tensor source_tensor;
  TypeProto::Tensor target_tensor;
  CreateDims(source_tensor, 1);
  SetDimValues(source_tensor, {1});
  MergeInShapeInfo(source_tensor, target_tensor);
  ASSERT_EQ(target_tensor.ref_shape().ref_dim().size(), 1u);
  EXPECT_EQ(target_tensor.ref_shape().ref_dim()[0].ref_dim_value(), 1);

  TypeProto::SparseTensor source_sparse;
  TypeProto::SparseTensor target_sparse;
  CreateDims(source_sparse, 1);
  SetDimValues(source_sparse, {1});
  MergeInShapeInfo(source_sparse, target_sparse);
  ASSERT_EQ(target_sparse.ref_shape().ref_dim().size(), 1u);
  EXPECT_EQ(target_sparse.ref_shape().ref_dim()[0].ref_dim_value(), 1);
}

TEST(onnx_shape_inference, mergeShapeInfo_PreferValueOverParam) {
  const std::string param = "A";
  TypeProto::Tensor source;
  TypeProto::Tensor target;
  CreateDims(source, 1);
  SetDimValues(source, {1});
  CreateDims(target, 1);
  SetDimParams(target, {&param});
  MergeInShapeInfo(source, target);
  ASSERT_EQ(target.ref_shape().ref_dim().size(), 1u);
  EXPECT_TRUE(target.ref_shape().ref_dim()[0].has_dim_value());
  EXPECT_EQ(target.ref_shape().ref_dim()[0].ref_dim_value(), 1);
}

TEST(onnx_shape_inference, mergeShapeInfo_SourceParamCopiedWhenTargetUnknown) {
  const std::string param = "A";
  TypeProto::Tensor source;
  TypeProto::Tensor target;
  CreateDims(source, 1);
  SetDimParams(source, {&param});
  CreateDims(target, 1);
  MergeInShapeInfo(source, target);
  ASSERT_EQ(target.ref_shape().ref_dim().size(), 1u);
  EXPECT_EQ(target.ref_shape().ref_dim()[0].ref_dim_param(), "A");
}

TEST(onnx_shape_inference, mergeShapeInfo_CombineShapes) {
  TypeProto::Tensor source;
  TypeProto::Tensor target;
  CreateDims(source, 2);
  SetDimValues(source, {-1, 2});
  CreateDims(target, 2);
  SetDimValues(target, {1, -1});
  MergeInShapeInfo(source, target);
  ASSERT_EQ(target.ref_shape().ref_dim().size(), 2u);
  EXPECT_EQ(target.ref_shape().ref_dim()[0].ref_dim_value(), 1);
  EXPECT_EQ(target.ref_shape().ref_dim()[1].ref_dim_value(), 2);
}

TEST(onnx_shape_inference, mergeShapeInfo_Mismatches) {
  TypeProto::Tensor rank_source;
  TypeProto::Tensor rank_target;
  CreateDims(rank_source, 2);
  SetDimValues(rank_source, {-1, 2});
  CreateDims(rank_target, 3);
  SetDimValues(rank_target, {1, -1, 1});
  EXPECT_THROW(MergeInShapeInfo(rank_source, rank_target), std::runtime_error);

  TypeProto::Tensor source;
  TypeProto::Tensor target;
  CreateDims(source, 2);
  SetDimValues(source, {2, 2});
  CreateDims(target, 2);
  SetDimValues(target, {2, 1});
  EXPECT_THROW(MergeInShapeInfo(source, target), std::runtime_error);

  const std::string param_a = "A";
  const std::string param_b = "B";
  TypeProto::SparseTensor source_sparse;
  TypeProto::SparseTensor target_sparse;
  CreateDims(source_sparse, 1);
  SetDimParams(source_sparse, {&param_a});
  CreateDims(target_sparse, 1);
  SetDimParams(target_sparse, {&param_b});
  MergeInShapeInfo(source_sparse, target_sparse);
  ASSERT_EQ(target_sparse.ref_shape().ref_dim().size(), 1u);
  EXPECT_EQ(target_sparse.ref_shape().ref_dim()[0].ref_dim_param(), "B");
}

TEST(onnx_shape_inference, UnionTypeInfo_MapOfOptionalTensors) {
  const auto make_map = [](int64_t second_dim) {
    TypeProto type;
    auto *map = type.mutable_map_type();
    map->set_key_type(TensorProto::INT64);
    auto *tensor = map->mutable_value_type()
                       ->mutable_optional_type()
                       ->mutable_elem_type()
                       ->mutable_tensor_type();
    tensor->set_elem_type(TensorProto::FLOAT);
    tensor->mutable_shape()->add_dim()->set_dim_value(2);
    tensor->mutable_shape()->add_dim()->set_dim_value(second_dim);
    return type;
  };
  const auto source = make_map(3);
  auto target = make_map(4);
  UnionTypeInfo(source, target);

  ASSERT_TRUE(target.has_map_type());
  const auto &map = target.map_type();
  EXPECT_EQ(map.key_type(), TensorProto::INT64);
  ASSERT_TRUE(map.value_type().has_optional_type());
  const auto &elem_type = map.value_type().optional_type().elem_type();
  ASSERT_TRUE(elem_type.has_tensor_type());
  const auto &tensor = elem_type.tensor_type();
  EXPECT_EQ(tensor.elem_type(), TensorProto::FLOAT);
  const auto &shape = tensor.shape();
  ASSERT_EQ(shape.dim_size(), 2);
  EXPECT_TRUE(shape.dim(0).has_dim_value());
  EXPECT_EQ(shape.dim(0).dim_value(), 2);
  EXPECT_FALSE(shape.dim(1).has_dim_value());
  EXPECT_FALSE(shape.dim(1).has_dim_param());

  auto different_key = make_map(4);
  different_key.mutable_map_type()->set_key_type(TensorProto::STRING);
  EXPECT_THROW(UnionTypeInfo(source, different_key), InferenceError);

  TypeProto missing_value;
  missing_value.mutable_map_type()->set_key_type(TensorProto::INT64);
  EXPECT_THROW(UnionTypeInfo(missing_value, target), InferenceError);
  EXPECT_THROW(UnionTypeInfo(source, missing_value), InferenceError);

  TypeProto missing_element;
  auto *missing_element_map = missing_element.mutable_map_type();
  missing_element_map->set_key_type(TensorProto::INT64);
  missing_element_map->mutable_value_type()->mutable_optional_type();
  EXPECT_THROW(UnionTypeInfo(missing_element, target), InferenceError);
  EXPECT_THROW(UnionTypeInfo(source, missing_element), InferenceError);
}

TEST(onnx_shape_inference, InferFunctionOutputTypes_Basic) {
  // Create a simple function: Y = Add(X, W)
  FunctionProto function;
  auto *opset = function.add_opset_import();
  opset->set_domain("");
  opset->set_version(14);
  function.set_name("test_add_function");
  function.set_domain("");
  *function.add_input() = "X";
  *function.add_input() = "W";
  *function.add_output() = "Y";

  // Add a single Add node
  NodeProto *add_node = function.add_node();
  add_node->set_op_type("Add");
  *add_node->add_input() = "X";
  *add_node->add_input() = "W";
  *add_node->add_output() = "Y";

  // Create input types: two float tensors with shape [3, 4]
  utils::RepeatedProtoField<TypeProto> input_types;
  input_types.resize(2);
  for (int i = 0; i < 2; ++i) {
    TypeProto::Tensor *tensor = input_types[i].add_tensor_type();
    tensor->set_elem_type(1); // FLOAT
    TensorShapeProto *shape = tensor->add_shape();
    shape->add_dim()->set_dim_value(3);
    shape->add_dim()->set_dim_value(4);
  }

  // No attributes for this simple function
  std::vector<AttributeProto> attributes;

  // Infer output types
  auto output_types = shape_inference::InferFunctionOutputTypes(function, input_types, attributes);

  // Verify results
  ASSERT_EQ(output_types.size(), 1);
  EXPECT_TRUE(output_types[0].has_tensor_type());
  EXPECT_EQ(output_types[0].ref_tensor_type().ref_elem_type(), 1); // FLOAT
  EXPECT_TRUE(output_types[0].ref_tensor_type().has_shape());
  EXPECT_EQ(output_types[0].ref_tensor_type().ref_shape().ref_dim().size(), 2);
  EXPECT_EQ(output_types[0].ref_tensor_type().ref_shape().ref_dim()[0].ref_dim_value(), 3);
  EXPECT_EQ(output_types[0].ref_tensor_type().ref_shape().ref_dim()[1].ref_dim_value(), 4);
}

TEST(onnx_shape_inference, InferFunctionOutputTypes_MultipleOutputs) {
  // Create a function with multiple outputs: Y1, Y2 = Split(X)
  FunctionProto function;
  auto *opset = function.add_opset_import();
  opset->set_domain("");
  opset->set_version(14);
  function.set_name("test_split_function");
  function.set_domain("");
  *function.add_input() = "X";
  *function.add_output() = "Y1";
  *function.add_output() = "Y2";

  // Add a Split node
  NodeProto *split_node = function.add_node();
  split_node->set_op_type("Split");
  *split_node->add_input() = "X";
  *split_node->add_output() = "Y1";
  *split_node->add_output() = "Y2";

  // Add axis attribute
  AttributeProto *axis_attr = split_node->add_attribute();
  axis_attr->set_name("axis");
  axis_attr->set_type(AttributeProto::AttributeType::INT);
  axis_attr->set_i(0);

  // Create input type: float tensor with shape [4, 3]
  utils::RepeatedProtoField<TypeProto> input_types;
  input_types.resize(1);
  TypeProto::Tensor *tensor = input_types[0].add_tensor_type();
  tensor->set_elem_type(1); // FLOAT
  TensorShapeProto *shape = tensor->add_shape();
  shape->add_dim()->set_dim_value(4);
  shape->add_dim()->set_dim_value(3);

  std::vector<AttributeProto> attributes;

  // Infer output types
  auto output_types = shape_inference::InferFunctionOutputTypes(function, input_types, attributes);

  // Verify results - should have two outputs
  ASSERT_EQ(output_types.size(), 2);
  for (int i = 0; i < 2; ++i) {
    EXPECT_TRUE(output_types[i].has_tensor_type());
    EXPECT_EQ(output_types[i].ref_tensor_type().ref_elem_type(), 1); // FLOAT
  }
}

TEST(onnx_shape_inference, InferFunctionOutputTypes_WithAttributes) {
  // Create a function that uses an attribute: Y = Pad(X)
  FunctionProto function;
  auto *opset = function.add_opset_import();
  opset->set_domain("");
  opset->set_version(14);
  function.set_name("test_pad_function");
  function.set_domain("");
  *function.add_input() = "X";
  *function.add_output() = "Y";
  *function.add_attribute() = "pads";

  // Add a Pad node that references the function attribute
  NodeProto *pad_node = function.add_node();
  pad_node->set_op_type("Constant");
  *pad_node->add_output() = "pads_value";
  AttributeProto *value_attr = pad_node->add_attribute();
  value_attr->set_name("value");
  value_attr->set_ref_attr_name("pads");

  NodeProto *pad_node2 = function.add_node();
  pad_node2->set_op_type("Pad");
  *pad_node2->add_input() = "X";
  *pad_node2->add_input() = "pads_value";
  *pad_node2->add_output() = "Y";

  // Create input type
  utils::RepeatedProtoField<TypeProto> input_types;
  input_types.resize(1);
  TypeProto::Tensor *tensor = input_types[0].add_tensor_type();
  tensor->set_elem_type(1); // FLOAT
  TensorShapeProto *shape = tensor->add_shape();
  shape->add_dim()->set_dim_value(2);
  shape->add_dim()->set_dim_value(3);

  // Create attribute value
  std::vector<AttributeProto> attributes(1);
  attributes[0].set_name("pads");
  attributes[0].set_type(AttributeProto::AttributeType::TENSOR);
  TensorProto *pads_tensor = attributes[0].add_t();
  pads_tensor->set_data_type(TensorProto::DataType::INT64);
  pads_tensor->ref_dims().push_back(4);
  pads_tensor->add_int64_data(0);
  pads_tensor->add_int64_data(0);
  pads_tensor->add_int64_data(1);
  pads_tensor->add_int64_data(1);

  // Infer output types
  auto output_types = shape_inference::InferFunctionOutputTypes(function, input_types, attributes);

  // Verify results
  ASSERT_EQ(output_types.size(), 1);
  EXPECT_TRUE(output_types[0].has_tensor_type());
  EXPECT_EQ(output_types[0].ref_tensor_type().ref_elem_type(), 1); // FLOAT
}

TEST(onnx_shape_inference, InferFunctionOutputTypes_MissingOptionalInput) {
  // Create a function with an optional input
  FunctionProto function;
  auto *opset = function.add_opset_import();
  opset->set_domain("");
  opset->set_version(14);
  function.set_name("test_optional_function");
  function.set_domain("");
  *function.add_input() = "X";
  *function.add_input() = "Y"; // optional
  *function.add_output() = "Z";

  // Add an Identity node
  NodeProto *identity_node = function.add_node();
  identity_node->set_op_type("Identity");
  *identity_node->add_input() = "X";
  *identity_node->add_output() = "Z";

  // Create input types with second input missing (VALUE_NOT_SET)
  utils::RepeatedProtoField<TypeProto> input_types;
  input_types.resize(2);
  TypeProto::Tensor *tensor = input_types[0].add_tensor_type();
  tensor->set_elem_type(1); // FLOAT
  TensorShapeProto *shape = tensor->add_shape();
  shape->add_dim()->set_dim_value(5);
  // input_types[1] is left as VALUE_NOT_SET to indicate missing optional parameter

  std::vector<AttributeProto> attributes;

  // Infer output types
  auto output_types = shape_inference::InferFunctionOutputTypes(function, input_types, attributes);

  // Verify results
  ASSERT_EQ(output_types.size(), 1);
  EXPECT_TRUE(output_types[0].has_tensor_type());
  EXPECT_EQ(output_types[0].ref_tensor_type().ref_elem_type(), 1); // FLOAT
  EXPECT_TRUE(output_types[0].ref_tensor_type().has_shape());
  EXPECT_EQ(output_types[0].ref_tensor_type().ref_shape().ref_dim().size(), 1);
  EXPECT_EQ(output_types[0].ref_tensor_type().ref_shape().ref_dim()[0].ref_dim_value(), 5);
}

TEST(onnx_shape_inference, InferShapesImpl_ModelGraph) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  auto *opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(14);

  GraphProto *graph = model.mutable_graph();
  graph->set_name("infer_shapes_impl_graph");

  ValueInfoProto *input = graph->add_input();
  input->set_name("X");
  TypeProto::Tensor *input_tensor = input->mutable_type()->mutable_tensor_type();
  input_tensor->set_elem_type(TensorProto::FLOAT);
  TensorShapeProto *input_shape = input_tensor->mutable_shape();
  input_shape->add_dim()->set_dim_value(2);
  input_shape->add_dim()->set_dim_value(3);

  ValueInfoProto *output = graph->add_output();
  output->set_name("Y");
  TypeProto::Tensor *output_tensor = output->mutable_type()->mutable_tensor_type();
  output_tensor->set_elem_type(TensorProto::FLOAT);

  NodeProto *add_node = graph->add_node();
  add_node->set_op_type("Add");
  *add_node->add_input() = "X";
  *add_node->add_input() = "X";
  *add_node->add_output() = "Y";

  shape_inference::InferShapes(model);

  const auto &inferred_output = model.ref_graph().ref_output()[0];
  ASSERT_TRUE(inferred_output.has_type());
  ASSERT_TRUE(inferred_output.ref_type().has_tensor_type());
  ASSERT_EQ(inferred_output.ref_type().ref_tensor_type().elem_type(), TensorProto::FLOAT);
  ASSERT_TRUE(inferred_output.ref_type().ref_tensor_type().has_shape());
  const auto &dims = inferred_output.ref_type().ref_tensor_type().ref_shape().ref_dim();
  constexpr size_t kExpectedDims = 2U;
  constexpr int64_t kExpectedDim0 = 2;
  constexpr int64_t kExpectedDim1 = 3;
  ASSERT_EQ(dims.size(), kExpectedDims);
  EXPECT_EQ(dims[0].ref_dim_value(), kExpectedDim0);
  EXPECT_EQ(dims[1].ref_dim_value(), kExpectedDim1);
}

TEST(onnx_shape_inference, InferShapesFromPathSavesInferredModel) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  model.add_opset_import()->set_version(14);
  GraphProto *graph = model.mutable_graph();
  graph->set_name("infer_shapes_from_path");
  ValueInfoProto *input = graph->add_input();
  input->set_name("X");
  input->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  input->mutable_type()->mutable_tensor_type()->mutable_shape()->add_dim()->set_dim_value(2);
  ValueInfoProto *output = graph->add_output();
  output->set_name("Y");
  output->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  NodeProto *node = graph->add_node();
  node->set_op_type("Identity");
  *node->add_input() = "X";
  *node->add_output() = "Y";

  const auto input_path = std::filesystem::current_path() / "onnx_light_infer_shapes_input.onnx";
  const auto output_path = std::filesystem::current_path() / "onnx_light_infer_shapes_output.onnx";
  std::string serialized;
  ASSERT_TRUE(model.SerializeToString(serialized));
  {
    std::ofstream file(input_path, std::ios::binary);
    file.write(serialized.data(), static_cast<std::streamsize>(serialized.size()));
  }

  shape_inference::InferShapes(input_path.string(), output_path.string());
  ModelProto inferred;
  LoadProtoFromPath(output_path.string(), inferred);
  ASSERT_EQ(inferred.graph().output_size(), 1);
  EXPECT_EQ(inferred.graph().output(0).type().tensor_type().shape().dim(0).dim_value(), 2);
  std::filesystem::remove(input_path);
  std::filesystem::remove(output_path);
}

TEST(onnx_shape_inference, OptionalOpsInferIr14SequenceTypesAtOpset28) {
  ModelProto model;
  model.set_ir_version(14);
  auto *opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(28);

  GraphProto *graph = model.mutable_graph();
  graph->set_name("optional_ir14_sequence");
  ValueInfoProto *input = graph->add_input();
  input->set_name("sequence_input");
  auto *element_tensor =
      input->mutable_type()->mutable_sequence_type()->mutable_elem_type()->mutable_tensor_type();
  element_tensor->set_elem_type(TensorProto::FLOAT6E2M3);
  element_tensor->mutable_shape()->add_dim()->set_dim_value(2);
  element_tensor->mutable_shape()->add_dim()->set_dim_value(3);

  graph->add_output()->set_name("has_element");
  graph->add_output()->set_name("sequence_output");

  NodeProto *optional = graph->add_node();
  optional->set_op_type("Optional");
  *optional->add_input() = "sequence_input";
  *optional->add_output() = "optional_value";
  NodeProto *has_element = graph->add_node();
  has_element->set_op_type("OptionalHasElement");
  *has_element->add_input() = "optional_value";
  *has_element->add_output() = "has_element";
  NodeProto *get_element = graph->add_node();
  get_element->set_op_type("OptionalGetElement");
  *get_element->add_input() = "optional_value";
  *get_element->add_output() = "sequence_output";

  shape_inference::InferShapes(model);

  const auto &outputs = model.ref_graph().ref_output();
  ASSERT_EQ(outputs.size(), 2u);
  ASSERT_TRUE(outputs[0].ref_type().has_tensor_type());
  EXPECT_EQ(outputs[0].ref_type().ref_tensor_type().ref_elem_type(), TensorProto::BOOL);
  ASSERT_TRUE(outputs[1].ref_type().has_sequence_type());
  const auto &inferred_element = outputs[1].ref_type().ref_sequence_type().ref_elem_type();
  ASSERT_TRUE(inferred_element.has_tensor_type());
  EXPECT_EQ(inferred_element.ref_tensor_type().ref_elem_type(), TensorProto::FLOAT6E2M3);
  ASSERT_EQ(inferred_element.ref_tensor_type().ref_shape().ref_dim().size(), 2u);
}

TEST(onnx_shape_inference, SliceInputDimensions) {
  for (const int64_t version : {10, 11, 13}) {
    for (const int64_t dimension :
         {int64_t{-1}, int64_t{-5}, std::numeric_limits<int64_t>::min(), int64_t{0}, int64_t{6}}) {
      for (const int64_t step : {1, -1}) {
        SCOPED_TRACE(MakeString("version=", version, ", dimension=", dimension, ", step=", step));
        ModelProto model;
        const auto status = OnnxParser::Parse(model, R"ONNX(
          <ir_version: 8, opset_import: [ "" : 13 ]>
          slice_graph (float[3, 6] X) => (float[] Y)
          <int64[1] starts = {0}, int64[1] ends = {1},
           int64[1] axes = {1}, int64[1] steps = {1}>
          {
            Y = Slice(X, starts, ends, axes, steps)
          }
        )ONNX");
        ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
        model.mutable_opset_import(0)->set_version(version);
        auto *graph = model.mutable_graph();
        graph->mutable_input(0)
            ->mutable_type()
            ->mutable_tensor_type()
            ->mutable_shape()
            ->mutable_dim(1)
            ->set_dim_value(dimension);
        graph->mutable_initializer(0)->ref_int64_data()[0] = step > 0 ? 0 : 1;
        graph->mutable_initializer(1)->ref_int64_data()[0] = step > 0 ? 1 : 0;
        graph->mutable_initializer(3)->ref_int64_data()[0] = step;

        if (dimension < 0) {
          EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                    ShapeInferenceOptions(false, 1, false)),
                       InferenceError);
          EXPECT_NO_THROW(shape_inference::InferShapes(model));
        } else {
          ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                       ShapeInferenceOptions(false, 1, false)));
          const auto &shape = graph->output(0).type().tensor_type().shape();
          ASSERT_EQ(shape.dim_size(), 2);
          EXPECT_EQ(shape.dim(0).dim_value(), 3);
          EXPECT_EQ(shape.dim(1).dim_value(), dimension == 0 ? 0 : 1);
        }
      }
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_DFTDynamicLengthDoesNotReuseInputAxis) {
  for (const bool dynamic_length : {false, true}) {
    SCOPED_TRACE(dynamic_length);
    ModelProto model;
    const auto status = OnnxParser::Parse(model, R"ONNX(
      <ir_version: 10, opset_import: [ "" : 20 ]>
      dft_graph (float[batch, signal_length, 1] X, int64 length) => (float[] Y) {
        Y = DFT(X)
      }
    )ONNX");
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    if (dynamic_length) {
      model.mutable_graph()->mutable_node(0)->add_input("length");
    }

    shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                 ShapeInferenceOptions(false, 1, false));

    const auto &shape = model.graph().output(0).type().tensor_type().shape();
    ASSERT_EQ(shape.dim_size(), 3);
    EXPECT_EQ(shape.dim(0).dim_param(), "batch");
    EXPECT_FALSE(shape.dim(1).has_dim_value());
    if (dynamic_length) {
      EXPECT_NE(shape.dim(1).dim_param(), "signal_length");
    } else {
      EXPECT_EQ(shape.dim(1).dim_param(), "signal_length");
    }
    EXPECT_EQ(shape.dim(2).dim_value(), 2);
  }
}

TEST(onnx_shape_inference, InferShapesImpl_DFTOnesidedLengths) {
  for (const int64_t version : {17, 20}) {
    for (const int64_t length :
         {int64_t{1}, int64_t{5}, int64_t{6}, std::numeric_limits<int64_t>::max()}) {
      for (const bool explicit_length : {false, true}) {
        SCOPED_TRACE(MakeString("version=", version, ", length=", length,
                                ", explicit_length=", explicit_length));
        ModelProto model;
        model.set_ir_version(IR_VERSION);
        model.add_opset_import()->set_version(version);
        auto *graph = model.mutable_graph();
        graph->set_name("dft_graph");
        auto *input = graph->add_input();
        input->set_name("X");
        auto *input_type = input->mutable_type()->mutable_tensor_type();
        input_type->set_elem_type(TensorProto::FLOAT);
        auto *input_shape = input_type->mutable_shape();
        input_shape->add_dim()->set_dim_value(2);
        input_shape->add_dim()->set_dim_value(explicit_length ? 8 : length);
        input_shape->add_dim()->set_dim_value(1);
        auto *output = graph->add_output();
        output->set_name("Y");
        auto *node = graph->add_node();
        node->set_op_type("DFT");
        *node->add_input() = "X";
        if (explicit_length) {
          auto *dft_length = graph->add_initializer();
          dft_length->set_name("dft_length");
          dft_length->set_data_type(TensorProto::INT64);
          dft_length->add_int64_data(length);
          *node->add_input() = "dft_length";
        }
        *node->add_output() = "Y";
        auto *onesided = node->add_attribute();
        onesided->set_name("onesided");
        onesided->set_type(AttributeProto::INT);
        onesided->set_i(1);

        shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                     ShapeInferenceOptions(false, 1, false));

        const auto &shape = graph->output(0).type().tensor_type().shape();
        ASSERT_EQ(shape.dim_size(), 3);
        EXPECT_EQ(shape.dim(0).dim_value(), 2);
        EXPECT_EQ(shape.dim(1).dim_value(), length / 2 + 1);
        EXPECT_EQ(shape.dim(2).dim_value(), 2);
      }
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_MelWeightMatrixLengths) {
  for (const int64_t length :
       {int64_t{1}, int64_t{5}, int64_t{6}, std::numeric_limits<int64_t>::max()}) {
    SCOPED_TRACE(length);
    ModelProto model;
    const auto status = OnnxParser::Parse(model, R"ONNX(
      <ir_version: 8, opset_import: [ "" : 17 ]>
      mel_graph () => (float[] Y)
      <int64 num_mel_bins = {4}, int64 dft_length = {1}, int64 sample_rate = {16000},
       float lower = {0}, float upper = {8000}>
      {
        Y = MelWeightMatrix(num_mel_bins, dft_length, sample_rate, lower, upper)
      }
    )ONNX");
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    model.mutable_graph()->mutable_initializer(1)->ref_int64_data()[0] = length;

    shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                 ShapeInferenceOptions(false, 1, false));

    const auto &shape = model.graph().output(0).type().tensor_type().shape();
    ASSERT_EQ(shape.dim_size(), 2);
    EXPECT_EQ(shape.dim(0).dim_value(), length / 2 + 1);
    EXPECT_EQ(shape.dim(1).dim_value(), 4);
  }
}

TEST(onnx_shape_inference, TfIdfVectorizerOutputDimension) {
  ModelProto model;
  const auto status = OnnxParser::Parse(model, R"ONNX(
    <ir_version: 8, opset_import: [ "" : 9 ]>
    tfidf_graph (int64[2,4] X) => (Y) {
      Y = TfIdfVectorizer<mode="TF", min_gram_length=1, max_gram_length=1,
                          max_skip_count=0, ngram_counts=[0], pool_int64s=[1,2]>(X)
    }
  )ONNX");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  constexpr int64_t limit = std::numeric_limits<int64_t>::max();
  for (const int64_t index : {int64_t{2}, limit - 1, limit}) {
    SCOPED_TRACE(index);
    ModelProto test_model = model;
    AddAttribute(*test_model.mutable_graph()->mutable_node(0), "ngram_indexes",
                 std::vector<int64_t>{index, 0});
    const ShapeInferenceOptions options(false, 1, false);
    if (index == limit) {
      EXPECT_THROW(shape_inference::InferShapes(test_model, OpSchemaRegistry::Instance(), options),
                   InferenceError);
    } else {
      ASSERT_NO_THROW(
          shape_inference::InferShapes(test_model, OpSchemaRegistry::Instance(), options));
      const auto &shape = test_model.graph().output(0).type().tensor_type().shape();
      ASSERT_EQ(shape.dim_size(), 2);
      EXPECT_EQ(shape.dim(0).dim_value(), 2);
      EXPECT_EQ(shape.dim(1).dim_value(), index + 1);
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_MatMulMovedShape) {
  for (const int64_t version : {9, 13}) {
    SCOPED_TRACE(version);
    ModelProto model;
    const auto status = OnnxParser::Parse(model, R"ONNX(
      <ir_version: 8, opset_import: [ "" : 13 ]>
      matmul_graph (float[2,1,3,4] A, float[1,5,4,6] B) => (float[] Y) {
        Y = MatMul(A, B)
      }
    )ONNX");
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    model.mutable_opset_import(0)->set_version(version);

    shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                 ShapeInferenceOptions(false, 1, false));

    const auto &shape = model.graph().output(0).type().tensor_type().shape();
    ASSERT_EQ(shape.dim_size(), 4);
    EXPECT_EQ(shape.dim(0).dim_value(), 2);
    EXPECT_EQ(shape.dim(1).dim_value(), 5);
    EXPECT_EQ(shape.dim(2).dim_value(), 3);
    EXPECT_EQ(shape.dim(3).dim_value(), 6);
  }
}

TEST(onnx_shape_inference, InferShapesImpl_ConvSamePadding) {
  for (const int64_t version : {1, 11, 22}) {
    for (const char *op_type : {"Conv", "ConvTranspose"}) {
      for (const char *auto_pad : {"SAME_UPPER", "SAME_LOWER"}) {
        for (const int64_t kernel_size : {1, 2, 3}) {
          for (const int64_t stride : {1, 2, 4}) {
            SCOPED_TRACE(MakeString("version=", version, ", op=", op_type, ", pad=", auto_pad,
                                    ", kernel=", kernel_size, ", stride=", stride));
            ModelProto model;
            model.set_ir_version(IR_VERSION);
            model.add_opset_import()->set_version(version);
            auto *graph = model.mutable_graph();
            graph->set_name("conv_graph");
            for (const char *name : {"X", "W"}) {
              auto *input = graph->add_input();
              input->set_name(name);
              auto *tensor = input->mutable_type()->mutable_tensor_type();
              tensor->set_elem_type(TensorProto::FLOAT);
              auto *shape = tensor->mutable_shape();
              shape->add_dim()->set_dim_value(1);
              shape->add_dim()->set_dim_value(1);
              shape->add_dim()->set_dim_value(std::string(name) == "X" ? 7 : kernel_size);
            }
            graph->add_output()->set_name("Y");
            auto *node = graph->add_node();
            node->set_op_type(op_type);
            *node->add_input() = "X";
            *node->add_input() = "W";
            *node->add_output() = "Y";
            auto *pad = node->add_attribute();
            pad->set_name("auto_pad");
            pad->set_type(AttributeProto::STRING);
            pad->set_s(auto_pad);
            auto *strides = node->add_attribute();
            strides->set_name("strides");
            strides->set_type(AttributeProto::INTS);
            strides->add_ints(stride);

            shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                         ShapeInferenceOptions(false, 1, false));

            const auto &shape = graph->output(0).type().tensor_type().shape();
            ASSERT_EQ(shape.dim_size(), 3);
            EXPECT_EQ(shape.dim(0).dim_value(), 1);
            EXPECT_EQ(shape.dim(1).dim_value(), 1);
            const int64_t expected = std::string(op_type) == "Conv"
                                         ? (7 + stride - 1) / stride
                                         : (7 - 1) * stride + std::min(kernel_size, stride);
            EXPECT_EQ(shape.dim(2).dim_value(), expected);
          }
        }
      }
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_STFTPartialShapeWithDynamicSignalLength) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  auto *opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(17);

  GraphProto *graph = model.mutable_graph();
  graph->set_name("stft_graph");
  ValueInfoProto *signal = graph->add_input();
  signal->set_name("signal");
  TypeProto::Tensor *signal_type = signal->mutable_type()->mutable_tensor_type();
  signal_type->set_elem_type(TensorProto::FLOAT);
  TensorShapeProto *signal_shape = signal_type->mutable_shape();
  signal_shape->add_dim()->set_dim_param("batch");
  signal_shape->add_dim()->set_dim_param("signal_length");
  signal_shape->add_dim()->set_dim_value(1);

  TensorProto *frame_step = graph->add_initializer();
  frame_step->set_name("frame_step");
  frame_step->set_data_type(TensorProto::INT64);
  frame_step->add_int64_data(2);
  TensorProto *window = graph->add_initializer();
  window->set_name("window");
  window->set_data_type(TensorProto::FLOAT);
  window->add_dims(5);

  ValueInfoProto *output = graph->add_output();
  output->set_name("output");
  output->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  NodeProto *node = graph->add_node();
  node->set_op_type("STFT");
  *node->add_input() = "signal";
  *node->add_input() = "frame_step";
  *node->add_input() = "window";
  *node->add_output() = "output";

  shape_inference::InferShapes(model);

  const auto &dims =
      model.ref_graph().ref_output()[0].ref_type().ref_tensor_type().ref_shape().ref_dim();
  ASSERT_EQ(dims.size(), 4);
  EXPECT_EQ(dims[0].ref_dim_param(), "batch");
  EXPECT_FALSE(dims[1].has_dim_value());
  EXPECT_EQ(dims[2].ref_dim_value(), 3);
  EXPECT_EQ(dims[3].ref_dim_value(), 2);

  // Rank-two real signals are used by ONNX Runtime exports such as Kokoro.
  ModelProto rank_two_model = model;
  auto &rank_two_graph = rank_two_model.ref_graph();
  auto &signal_dims =
      rank_two_graph.ref_input()[0].ref_type().ref_tensor_type().ref_shape().ref_dim();
  signal_dims.RemoveLast();
  for (const bool dynamic_length : {true, false}) {
    if (!dynamic_length) {
      signal_dims[1].set_dim_value(10);
    }
    rank_two_graph.ref_output()[0].ref_type().ref_tensor_type().clear_shape();
    shape_inference::InferShapes(rank_two_model);
    const auto &rank_two_dims =
        rank_two_graph.ref_output()[0].ref_type().ref_tensor_type().ref_shape().ref_dim();
    ASSERT_EQ(rank_two_dims.size(), 4);
    EXPECT_EQ(rank_two_dims[0].ref_dim_param(), "batch");
    EXPECT_EQ(rank_two_dims[1].has_dim_value(), !dynamic_length);
    if (!dynamic_length) {
      EXPECT_EQ(rank_two_dims[1].ref_dim_value(), 3);
    }
    EXPECT_EQ(rank_two_dims[2].ref_dim_value(), 3);
    EXPECT_EQ(rank_two_dims[3].ref_dim_value(), 2);
  }
}

namespace {

ModelProto MakeGroupNormalizationModel(const std::vector<int64_t> &x_shape,
                                       const std::vector<int64_t> &scale_shape,
                                       const std::vector<int64_t> &bias_shape, int64_t num_groups) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  auto *opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(21);

  GraphProto *graph = model.mutable_graph();
  graph->set_name("group_normalization_graph");
  auto add_input = [&](const char *name, const std::vector<int64_t> &shape) {
    ValueInfoProto *input = graph->add_input();
    input->set_name(name);
    TypeProto::Tensor *tensor = input->mutable_type()->mutable_tensor_type();
    tensor->set_elem_type(TensorProto::FLOAT);
    TensorShapeProto *tensor_shape = tensor->mutable_shape();
    for (const int64_t dim : shape) {
      if (dim < 0) {
        tensor_shape->add_dim();
      } else {
        tensor_shape->add_dim()->set_dim_value(dim);
      }
    }
  };
  add_input("X", x_shape);
  add_input("scale", scale_shape);
  add_input("bias", bias_shape);

  ValueInfoProto *output = graph->add_output();
  output->set_name("Y");
  output->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);

  NodeProto *node = graph->add_node();
  node->set_op_type("GroupNormalization");
  *node->add_input() = "X";
  *node->add_input() = "scale";
  *node->add_input() = "bias";
  *node->add_output() = "Y";
  auto *attribute = node->add_attribute();
  attribute->set_name("num_groups");
  attribute->set_type(AttributeProto::INT);
  attribute->set_i(num_groups);
  return model;
}

} // namespace

TEST(onnx_shape_inference, InferShapesImpl_GroupNormalization) {
  ModelProto model = MakeGroupNormalizationModel({2, 4, 0, -1}, {4}, {4}, 2);

  shape_inference::InferShapes(model);

  const auto &output = model.ref_graph().ref_output()[0].ref_type().ref_tensor_type();
  EXPECT_EQ(output.elem_type(), TensorProto::FLOAT);
  const auto &dims = output.ref_shape().ref_dim();
  ASSERT_EQ(dims.size(), 4u);
  EXPECT_EQ(dims[0].ref_dim_value(), 2);
  EXPECT_EQ(dims[1].ref_dim_value(), 4);
  EXPECT_EQ(dims[2].ref_dim_value(), 0);
  EXPECT_FALSE(dims[3].has_dim_value());
}

TEST(onnx_shape_inference, InferShapesImpl_GroupNormalizationUnknownChannel) {
  ModelProto model = MakeGroupNormalizationModel({2, -1, 3}, {-1}, {-1}, 2);

  shape_inference::InferShapes(model);

  const auto &dims =
      model.ref_graph().ref_output()[0].ref_type().ref_tensor_type().ref_shape().ref_dim();
  ASSERT_EQ(dims.size(), 3u);
  EXPECT_FALSE(dims[1].has_dim_value());
}

TEST(onnx_shape_inference, InferShapesImpl_GroupNormalizationRejectsInvalidInputs) {
  const std::vector<
      std::tuple<std::vector<int64_t>, std::vector<int64_t>, std::vector<int64_t>, int64_t>>
      invalid_inputs = {
          {{2}, {2}, {2}, 1},    {{2, 4}, {4, 1}, {4}, 2}, {{2, 4}, {3}, {4}, 2},
          {{2, 4}, {4}, {3}, 2}, {{2, 5}, {5}, {5}, 2},    {{2, 4}, {4}, {4}, 0},
      };
  for (const auto &[x_shape, scale_shape, bias_shape, num_groups] : invalid_inputs) {
    ModelProto model = MakeGroupNormalizationModel(x_shape, scale_shape, bias_shape, num_groups);
    EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                              ShapeInferenceOptions(false, 1, false)),
                 ONNX_LIGHT_NAMESPACE::InferenceError);
  }
}

TEST(onnx_shape_inference, InferShapesImpl_SplitToSequenceRejectsZeroScalarSplit) {
  for (const int64_t version : {int64_t{11}, int64_t{24}}) {
    ModelProto model;
    model.set_ir_version(IR_VERSION);
    auto *opset = model.add_opset_import();
    opset->set_domain("");
    opset->set_version(version);

    GraphProto *graph = model.mutable_graph();
    graph->set_name("split_to_sequence_zero_scalar");

    ValueInfoProto *input = graph->add_input();
    input->set_name("input");
    TypeProto::Tensor *input_tensor = input->mutable_type()->mutable_tensor_type();
    input_tensor->set_elem_type(TensorProto::FLOAT);
    input_tensor->mutable_shape()->add_dim()->set_dim_value(6);
    input_tensor->mutable_shape()->add_dim()->set_dim_value(4);

    ValueInfoProto *split = graph->add_input();
    split->set_name("split");
    TypeProto::Tensor *split_tensor = split->mutable_type()->mutable_tensor_type();
    split_tensor->set_elem_type(TensorProto::INT32);
    split_tensor->mutable_shape();

    ValueInfoProto *output = graph->add_output();
    output->set_name("output_sequence");

    TensorProto *initializer = graph->add_initializer();
    initializer->set_name("split");
    initializer->set_data_type(TensorProto::INT32);
    initializer->add_int32_data(0);

    NodeProto *node = graph->add_node();
    node->set_op_type("SplitToSequence");
    *node->add_input() = "input";
    *node->add_input() = "split";
    *node->add_output() = "output_sequence";

    EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                              ShapeInferenceOptions(false, 1, false)),
                 ONNX_LIGHT_NAMESPACE::InferenceError);
  }
}

TEST(onnx_shape_inference, InferShapesImpl_SplitToSequenceSplitSizesSumOverflow) {
  constexpr int64_t max_int64 = std::numeric_limits<int64_t>::max();
  for (const int64_t version : {11, 24}) {
    for (const bool overflow : {false, true}) {
      SCOPED_TRACE(version);
      SCOPED_TRACE(overflow);
      ModelProto model;
      OnnxParser parser(R"ONNX(
        <ir_version: 10, opset_import: ["" : 11]>
        graph (float[N,4] X) => (seq(float[]) Y) {
          Y = SplitToSequence (X, split)
        }
      )ONNX");
      const auto status = parser.Parse(model);
      ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
      model.mutable_opset_import(0)->set_version(version);
      auto *graph = model.mutable_graph();
      graph->mutable_input(0)
          ->mutable_type()
          ->mutable_tensor_type()
          ->mutable_shape()
          ->mutable_dim(0)
          ->set_dim_value(overflow ? max_int64 - 2 : max_int64);
      const std::vector<int64_t> split_sizes(overflow ? 3 : 1, max_int64);
      *graph->add_initializer() = MakeInitializer<int64_t>(
          "split", {static_cast<int64_t>(split_sizes.size())}, split_sizes);
      if (overflow) {
        EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                  ShapeInferenceOptions(false, 1, false)),
                     ONNX_LIGHT_NAMESPACE::InferenceError);
      } else {
        shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                     ShapeInferenceOptions(false, 1, false));
        const auto &tensor = graph->output(0).type().sequence_type().elem_type().tensor_type();
        ASSERT_EQ(tensor.shape().dim_size(), 2);
        EXPECT_EQ(tensor.shape().dim(0).dim_value(), max_int64);
        EXPECT_EQ(tensor.shape().dim(1).dim_value(), 4);
      }
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_SplitRejectsTooManyOutputs) {
  ModelProto model;
  OnnxParser parser(R"ONNX(
    <ir_version: 10, opset_import: ["" : 18]>
    graph (float[10] X) => (float[] Y, float[] Z, float[] A, float[] B, float[] C) {
      Y, Z, A, B, C = Split <num_outputs = 2> (X)
    }
  )ONNX");
  const auto status = parser.Parse(model);
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                            ShapeInferenceOptions(false, 1, false)),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

class TopKShapeInferenceTest : public ::testing::TestWithParam<std::tuple<int, bool>> {
protected:
  ModelProto model;

  void SetUp() override {
    RegisterAllOnnxOperatorSchemas();
    OnnxParser parser(R"ONNX(
      <ir_version: 10, opset_import: ["" : 10]>
      graph (float[3,4,5,10] X, int64[1] K) => (float[] Y, int64[] Z) {
        Y, Z = TopK <axis = 2> (X, K)
      }
    )ONNX");
    const auto status = parser.Parse(model);
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    model.mutable_opset_import(0)->set_version(std::get<0>(GetParam()));
    if (!std::get<1>(GetParam())) {
      model.mutable_graph()
          ->mutable_input(0)
          ->mutable_type()
          ->mutable_tensor_type()
          ->mutable_shape()
          ->mutable_dim(2)
          ->clear_dim_value();
    }
  }

  TensorProto *AddK(int64_t value) {
    model.mutable_graph()->mutable_input()->resize(1);
    auto *k = model.mutable_graph()->add_initializer();
    k->set_name("K");
    k->set_data_type(TensorProto::INT64);
    k->add_dims(1);
    k->add_int64_data(value);
    return k;
  }

  void Infer() {
    shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                 ShapeInferenceOptions(false, 1, false));
  }
};

TEST_P(TopKShapeInferenceTest, RejectsInvalidKShape) {
  auto *k = AddK(2);
  k->clear_dims();
  EXPECT_THROW(Infer(), InferenceError);
  k->add_dims(2);
  k->add_int64_data(1);
  EXPECT_THROW(Infer(), InferenceError);
}

TEST_P(TopKShapeInferenceTest, RejectsInvalidKType) {
  auto *k = AddK(2);
  k->set_data_type(TensorProto::FLOAT);
  k->clear_int64_data();
  k->add_float_data(2.0f);
  EXPECT_THROW(Infer(), InferenceError);
}

TEST_P(TopKShapeInferenceTest, InfersPositiveK) {
  AddK(2);
  ASSERT_NO_THROW(Infer());
  for (const auto &output : model.graph().output()) {
    const auto &shape = output.type().tensor_type().shape();
    ASSERT_EQ(shape.dim_size(), 4);
    if (std::get<1>(GetParam())) {
      EXPECT_EQ(shape.dim(0).dim_value(), 3);
      EXPECT_EQ(shape.dim(1).dim_value(), 4);
      EXPECT_EQ(shape.dim(2).dim_value(), 2);
      EXPECT_EQ(shape.dim(3).dim_value(), 10);
    } else {
      EXPECT_FALSE(shape.dim(2).has_dim_value());
    }
  }
}

TEST_P(TopKShapeInferenceTest, InfersRankWithDynamicK) {
  ASSERT_NO_THROW(Infer());
  for (const auto &output : model.graph().output()) {
    const auto &shape = output.type().tensor_type().shape();
    ASSERT_EQ(shape.dim_size(), 4);
    EXPECT_FALSE(shape.dim(2).has_dim_value());
  }
}

INSTANTIATE_TEST_SUITE_P(TopK, TopKShapeInferenceTest,
                         ::testing::Combine(::testing::Values(10, 11, 24), ::testing::Bool()));

namespace {

// Ports the historical schema coverage from onnx/onnx#8711.
std::vector<int> HistoricalShapeInferenceVersions(const char *op_type, int min_opset = 6) {
  std::vector<int> versions;
  if (min_opset <= 10 &&
      (std::string(op_type) == "Conv" || std::string(op_type) == "ConvTranspose")) {
    versions.push_back(10); // Exercises schema version 1.
  }
  // Parameter discovery must not initialize the global registry before test fixtures run.
  for (const auto &schema : onnx_op::GetAllOnnxOpSchemasWithHistory(op_type, false)) {
    if (schema.domain() == core::schema::kOnnxDomain && schema.since_version() >= min_opset) {
      versions.push_back(schema.since_version());
    }
  }
  std::sort(versions.begin(), versions.end());
  versions.erase(std::unique(versions.begin(), versions.end()), versions.end());
  return versions;
}

struct HistoricalShapeCase {
  const char *name;
  const char *graph;
  bool has_shape = true;
};

class HistoricalShapeInferenceTest : public ::testing::TestWithParam<int> {
protected:
  void SetUp() override { RegisterAllOnnxOperatorSchemas(); }

  void Parse(const char *graph, ModelProto &model) {
    const std::string text = std::string("<ir_version: 10, opset_import: [\"\" : 10]> ") + graph;
    OnnxParser parser(text);
    const auto status = parser.Parse(model);
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    model.mutable_opset_import(0)->set_version(GetParam());
  }

  void Infer(ModelProto &model) {
    shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                 ShapeInferenceOptions(true, 1, false));
  }

  void CheckShapes(std::initializer_list<HistoricalShapeCase> cases) {
    for (const auto &test_case : cases) {
      SCOPED_TRACE(test_case.name);
      ModelProto model;
      ASSERT_NO_FATAL_FAILURE(Parse(test_case.graph, model));
      const auto expected = model.graph().output(0).type().tensor_type();
      model.mutable_graph()->mutable_output(0)->clear_type();
      ASSERT_NO_THROW(Infer(model));
      const auto &actual = model.graph().output(0).type().tensor_type();
      EXPECT_EQ(actual.elem_type(), TensorProto::FLOAT);
      ASSERT_EQ(actual.has_shape(), test_case.has_shape);
      if (!test_case.has_shape) {
        continue;
      }
      ASSERT_EQ(actual.shape().dim_size(), expected.shape().dim_size());
      for (int i = 0; i < expected.shape().dim_size(); ++i) {
        SCOPED_TRACE(i);
        const auto &dim = expected.shape().dim(i);
        if (dim.has_dim_value()) {
          ASSERT_TRUE(actual.shape().dim(i).has_dim_value());
          EXPECT_EQ(actual.shape().dim(i).dim_value(), dim.dim_value());
        } else {
          EXPECT_FALSE(actual.shape().dim(i).has_dim_value());
        }
      }
      ASSERT_NO_THROW(checker::check_model(model, true));
    }
  }

  void CheckErrors(std::initializer_list<HistoricalShapeCase> cases) {
    for (const auto &test_case : cases) {
      SCOPED_TRACE(test_case.name);
      ModelProto model;
      ASSERT_NO_FATAL_FAILURE(Parse(test_case.graph, model));
      model.mutable_graph()->mutable_output(0)->clear_type();
      EXPECT_THROW(Infer(model), InferenceError);
    }
  }
};

class HistoricalConvShapeInferenceTest : public HistoricalShapeInferenceTest {};
class HistoricalConvTransposeShapeInferenceTest : public HistoricalShapeInferenceTest {};
class HistoricalConvTransposePaddingShapeInferenceTest : public HistoricalShapeInferenceTest {};
class HistoricalFlattenShapeInferenceTest : public HistoricalShapeInferenceTest {};
class HistoricalGemmShapeInferenceTest : public HistoricalShapeInferenceTest {};
class HistoricalGemmOptionalBiasShapeInferenceTest : public HistoricalShapeInferenceTest {};

TEST_P(HistoricalConvShapeInferenceTest, InfersShapes) {
  CheckShapes({
      {"conv", R"(g (float[3,4,5,6,7] X, float[5,4,2,4,3] W) => (float[3,5,4,1,3] Y) {
        Y = Conv <pads=[0,1,1,0,0,1], dilations=[1,2,2], strides=[1,1,2]> (X, W) })"},
      {"1d_simple", R"(g (float[30,4,5] X, float[50,4,2] W) => (float[30,50,4] Y) {
        Y = Conv <dilations=[1]> (X, W) })"},
      {"dilations",
       R"(g (float[30,4,8,8,8] X, float[50,4,3,3,3] W) => (float[30,50,6,4,2] Y) {
        Y = Conv <dilations=[1,2,3]> (X, W) })"},
      {"strides", R"(g (float[30,4,8,8,8] X, float[50,4,3,3,3] W) => (float[30,50,6,3,2] Y) {
        Y = Conv <strides=[1,2,3]> (X, W) })"},
      {"pads", R"(g (float[30,4,7,6,4] X, float[50,4,3,3,3] W) => (float[30,50,6,6,6] Y) {
        Y = Conv <pads=[1,1,2,0,1,2]> (X, W) })"},
      {"auto_pad", R"(g (float[30,4,7,6,4] X, float[50,4,4,3,2] W) => (float[30,50,7,6,4] Y) {
        Y = Conv <auto_pad="SAME_UPPER"> (X, W) })"},
      {"auto_pads",
       R"(g (float[30,4,7,6,4] X, float[50,4,4,3,2] W) => (float[30,50,4,3,4] Y) {
        Y = Conv <auto_pad="SAME_UPPER", strides=[2,2,1]> (X, W) })"},
      {"auto_pad_dilation",
       R"(g (float[30,4,65,64,63] X, float[50,4,4,3,2] W) => (float[30,50,65,64,63] Y) {
        Y = Conv <auto_pad="SAME_UPPER", dilations=[2,3,4]> (X, W) })"},
      {"group", R"(g (float[30,4,8,8,8] X, float[4,1,8,8,8] W) => (float[30,4,1,1,1] Y) {
        Y = Conv <group=4> (X, W) })"},
      {"only_one_pos", R"(g (float[30,4,5] X, float[50,4,5] W) => (float[30,50,1] Y) {
        Y = Conv <strides=[2]> (X, W) })"},
      {"partial_missing_shape",
       R"(g (float[30,4,?,6,4] X, float[50,4,3,3,3] W) => (float[30,50,?,6,6] Y) {
        Y = Conv <pads=[1,1,2,0,1,2]> (X, W) })"},
      {"partial_missing_weight_shape",
       R"(g (float[30,4,7,6,4] X, float[50,4,?,3,3] W) => (float[] Y) {
        Y = Conv <pads=[1,1,2,0,1,2]> (X, W) })",
       false},
  });
}

TEST_P(HistoricalConvTransposeShapeInferenceTest, InfersShapes) {
  CheckShapes({
      {"conv_transpose",
       R"(g (float[25,48,16,16] X, float[48,32,3,3] W) => (float[25,32,33,33] Y) {
        Y = ConvTranspose <strides=[2,2]> (X, W) })"},
      {"pads", R"(g (float[25,48,16,16] X, float[48,32,3,3] W) => (float[25,32,30,30] Y) {
        Y = ConvTranspose <strides=[2,2], pads=[1,1,2,2]> (X, W) })"},
      {"output_shape",
       R"(g (float[25,48,16,16] X, float[48,32,3,3] W) => (float[25,32,36,36] Y) {
        Y = ConvTranspose <strides=[2,2], pads=[1,1,2,2], output_shape=[36,36]> (X, W) })"},
      {"kernel_shape",
       R"(g (float[25,48,16,16] X, float[48,32,?,?] W) => (float[25,32,30,30] Y) {
        Y = ConvTranspose <kernel_shape=[3,3], strides=[2,2], pads=[1,1,2,2]> (X, W) })"},
      {"dilations",
       R"(g (float[25,48,16,16] X, float[48,32,3,3] W) => (float[25,32,34,34] Y) {
        Y = ConvTranspose <strides=[2,2], pads=[1,1,2,2], dilations=[3,3]> (X, W) })"},
      {"group", R"(g (float[25,48,16,16] X, float[48,32,3,3] W) => (float[25,64,30,30] Y) {
        Y = ConvTranspose <strides=[2,2], pads=[1,1,2,2], group=2> (X, W) })"},
      {"group_and_output_shape",
       R"(g (float[25,48,16,16] X, float[48,32,3,3] W) => (float[25,64,36,36] Y) {
        Y = ConvTranspose <strides=[2,2], pads=[1,1,2,2], group=2, output_shape=[36,36]> (X, W) })"},
      {"auto_pads",
       R"(g (float[25,48,16,16] X, float[48,32,3,3] W) => (float[25,32,32,32] Y) {
        Y = ConvTranspose <auto_pad="SAME_UPPER", strides=[2,2]> (X, W) })"},
  });
}

TEST_P(HistoricalConvTransposeShapeInferenceTest, RejectsInvalidInputs) {
  CheckErrors({
      {"weight_spatial_rank_mismatch",
       R"(g (float[1,1,4,4] X, float[1,1,3,3,3] W) => (float[] Y) { Y = ConvTranspose (X, W) })"},
      {"negative_dilations", R"(g (float[1,1,4,4] X, float[1,1,3,3] W) => (float[] Y) {
        Y = ConvTranspose <dilations=[-1,1]> (X, W) })"},
      {"zero_strides", R"(g (float[1,1,4,4] X, float[1,1,3,3] W) => (float[] Y) {
        Y = ConvTranspose <strides=[0,1]> (X, W) })"},
      {"negative_pads", R"(g (float[1,1,4,4] X, float[1,1,3,3] W) => (float[] Y) {
        Y = ConvTranspose <pads=[-1,0,0,0]> (X, W) })"},
      {"negative_output_padding", R"(g (float[1,1,4,4] X, float[1,1,3,3] W) => (float[] Y) {
        Y = ConvTranspose <strides=[2,2], output_padding=[-1,0]> (X, W) })"},
      {"negative_output_shape", R"(g (float[1,1,4,4] X, float[1,1,3,3] W) => (float[] Y) {
        Y = ConvTranspose <output_shape=[-1,6]> (X, W) })"},
      {"zero_kernel_shape", R"(g (float[1,1,4,4] X, float[1,1,3,3] W) => (float[] Y) {
        Y = ConvTranspose <kernel_shape=[0,3]> (X, W) })"},
      {"rank0_weight", R"(g (float[25,48,16,16] X, float W) => (float[] Y) {
        Y = ConvTranspose <strides=[2,2]> (X, W) })"},
      {"rank1_weight", R"(g (float[25,48,16,16] X, float[48] W) => (float[] Y) {
        Y = ConvTranspose <strides=[2,2]> (X, W) })"},
      {"rank2_weight", R"(g (float[25,48,16,16] X, float[48,32] W) => (float[] Y) {
        Y = ConvTranspose <strides=[2,2]> (X, W) })"},
      {"rank2_input", R"(g (float[25,48] X, float[48,32,3,3] W) => (float[] Y) {
        Y = ConvTranspose <strides=[2,2]> (X, W) })"},
      {"undersized_weight",
       R"(g (float[1,1,5] X, float[1,3] W) => (float[] Y) { Y = ConvTranspose (X, W) })"},
  });
}

TEST_P(HistoricalConvTransposePaddingShapeInferenceTest, RejectsPadsWithAutoPad) {
  CheckErrors({
      {"pads_and_auto_pad",
       R"(g (float[1,1,2,2] X, float[1,1,3,3] W, float[1] B) => (float[] Y) {
        Y = ConvTranspose <auto_pad="SAME_UPPER", strides=[1,1], pads=[0,1,1,0]> (X, W, B) })"},
  });
}

TEST_P(HistoricalConvTransposeShapeInferenceTest, RejectsOutputChannelsOverflow) {
  ModelProto model;
  ASSERT_NO_FATAL_FAILURE(Parse(R"(g (float[1,2,1] X, float[2,1,1] W) => (float[] Y) {
    Y = ConvTranspose <group=2> (X, W) })",
                                model));
  model.mutable_graph()
      ->mutable_input(1)
      ->mutable_type()
      ->mutable_tensor_type()
      ->mutable_shape()
      ->mutable_dim(1)
      ->set_dim_value(std::numeric_limits<int64_t>::max());
  model.mutable_graph()->mutable_output(0)->clear_type();
  EXPECT_THROW(Infer(model), InferenceError);
}

TEST_P(HistoricalFlattenShapeInferenceTest, InfersShapes) {
  CheckShapes({
      {"flatten", R"(g (float[2,3,4,5] X) => (float[6,20] Y) { Y = Flatten <axis=2> (X) })"},
      {"default_axis", R"(g (float[2,3,4,5] X) => (float[2,60] Y) { Y = Flatten (X) })"},
      {"zero_axis", R"(g (float[2,3,4,5] X) => (float[1,120] Y) { Y = Flatten <axis=0> (X) })"},
      {"unknown_dim", R"(g (float[2,N,4,5] X) => (float[?,20] Y) { Y = Flatten <axis=2> (X) })"},
  });
}

TEST_P(HistoricalGemmShapeInferenceTest, InfersShapes) {
  CheckShapes({
      {"gemm",
       R"(g (float[7,5] X, float[5,11] W, float[7,11] B) => (float[7,11] Y) { Y = Gemm (X, W, B) })"},
      {"transA", R"(g (float[5,7] X, float[5,11] W, float[7,11] B) => (float[7,11] Y) {
        Y = Gemm <transA=1> (X, W, B) })"},
      {"transB", R"(g (float[7,5] X, float[11,5] W, float[7,11] B) => (float[7,11] Y) {
        Y = Gemm <transB=1> (X, W, B) })"},
      {"transA_and_transB",
       R"(g (float[5,7] X, float[11,5] W, float[7,11] B) => (float[7,11] Y) {
        Y = Gemm <transA=1, transB=1> (X, W, B) })"},
  });
}

TEST_P(HistoricalGemmOptionalBiasShapeInferenceTest, InfersShapeWithoutBias) {
  CheckShapes({
      {"no_bias", R"(g (float[13,7] X, float[7,17] W) => (float[13,17] Y) { Y = Gemm (X, W) })"},
  });
}

INSTANTIATE_TEST_SUITE_P(Historical, HistoricalConvShapeInferenceTest,
                         ::testing::ValuesIn(HistoricalShapeInferenceVersions("Conv")));
INSTANTIATE_TEST_SUITE_P(Historical, HistoricalConvTransposeShapeInferenceTest,
                         ::testing::ValuesIn(HistoricalShapeInferenceVersions("ConvTranspose")));
INSTANTIATE_TEST_SUITE_P(Historical, HistoricalConvTransposePaddingShapeInferenceTest,
                         ::testing::ValuesIn(HistoricalShapeInferenceVersions("ConvTranspose",
                                                                              11)));
INSTANTIATE_TEST_SUITE_P(Historical, HistoricalFlattenShapeInferenceTest,
                         ::testing::ValuesIn(HistoricalShapeInferenceVersions("Flatten")));
INSTANTIATE_TEST_SUITE_P(Historical, HistoricalGemmShapeInferenceTest,
                         ::testing::ValuesIn(HistoricalShapeInferenceVersions("Gemm")));
INSTANTIATE_TEST_SUITE_P(Historical, HistoricalGemmOptionalBiasShapeInferenceTest,
                         ::testing::ValuesIn(HistoricalShapeInferenceVersions("Gemm", 11)));

} // namespace

TEST(onnx_shape_inference, InferShapesImpl_SplitAllowsOmittedTrailingOutputs) {
  for (const int64_t num_outputs : {2, 3}) {
    SCOPED_TRACE(num_outputs);
    ModelProto model;
    OnnxParser parser(R"ONNX(
      <ir_version: 10, opset_import: ["" : 18]>
      graph (float[10] X) => (float[] Y, float[] Z) {
        Y, Z = Split <num_outputs = 3> (X)
      }
    )ONNX");
    const auto status = parser.Parse(model);
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    model.mutable_graph()->mutable_node(0)->mutable_attribute(0)->set_i(num_outputs);
    shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                 ShapeInferenceOptions(false, 1, false));
    for (const auto &output : model.graph().output()) {
      const auto &tensor = output.type().tensor_type();
      EXPECT_EQ(tensor.elem_type(), TensorProto::FLOAT);
      ASSERT_EQ(tensor.shape().dim_size(), 1);
      EXPECT_EQ(tensor.shape().dim(0).dim_value(), num_outputs == 2 ? 5 : 4);
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_SplitToSequenceOmittedSplit) {
  for (const int64_t version : {11, 24}) {
    for (const int64_t keepdims : {0, 1}) {
      for (const bool empty_input : {false, true}) {
        SCOPED_TRACE(version);
        SCOPED_TRACE(keepdims);
        SCOPED_TRACE(empty_input);
        ModelProto model;
        OnnxParser parser(R"ONNX(
          <ir_version: 10, opset_import: ["" : 11]>
          graph (float[6,4] X) => (seq(float[]) Y) {
            Y = SplitToSequence <keepdims = 1> (X)
          }
        )ONNX");
        const auto status = parser.Parse(model);
        ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
        model.mutable_opset_import(0)->set_version(version);
        auto *node = model.mutable_graph()->mutable_node(0);
        node->mutable_attribute(0)->set_i(keepdims);
        if (empty_input) {
          *node->add_input() = "";
        }
        shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                     ShapeInferenceOptions(false, 1, false));
        const auto &type = model.graph().output(0).type();
        ASSERT_TRUE(type.has_sequence_type());
        const auto &tensor = type.sequence_type().elem_type().tensor_type();
        EXPECT_EQ(tensor.elem_type(), TensorProto::FLOAT);
        ASSERT_EQ(tensor.shape().dim_size(), keepdims ? 2 : 1);
        EXPECT_EQ(tensor.shape().dim(keepdims).dim_value(), 4);
        if (keepdims) {
          EXPECT_EQ(tensor.shape().dim(0).dim_value(), 1);
        }
      }
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_SequenceAtKeepsUnknownElementDimensionsIndependent) {
  RegisterAllOnnxOperatorSchemas();
  for (int64_t version : {11, 24}) {
    for (int64_t keepdims : {0, 1}) {
      SCOPED_TRACE(version);
      SCOPED_TRACE(keepdims);
      ModelProto model;
      OnnxParser parser(R"ONNX(
        <ir_version: 10, opset_import: ["" : 24]>
        graph (float[B,N,C] X) => (float[] Y0, float[] Y1) {
          seq = SplitToSequence <axis = 1, keepdims = 1> (X, step)
          Y0 = SequenceAt (seq, zero)
          Y1 = SequenceAt (seq, one)
        }
      )ONNX");
      const auto status = parser.Parse(model);
      ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
      model.mutable_opset_import(0)->set_version(version);
      auto *graph = model.mutable_graph();
      graph->mutable_node(0)->mutable_attribute(1)->set_i(keepdims);
      *graph->add_initializer() = MakeInitializer<int64_t>("step", {}, {5});
      *graph->add_initializer() = MakeInitializer<int64_t>("zero", {}, {0});
      *graph->add_initializer() = MakeInitializer<int64_t>("one", {}, {1});

      shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                   ShapeInferenceOptions(false, 1, false));

      for (const auto &output : model.graph().output()) {
        const auto &tensor = output.type().tensor_type();
        EXPECT_EQ(tensor.elem_type(), TensorProto::FLOAT);
        ASSERT_EQ(tensor.shape().dim_size(), 3);
        EXPECT_EQ(tensor.shape().dim(0).dim_param(), "B");
        EXPECT_EQ(tensor.shape().dim(2).dim_param(), "C");
        EXPECT_TRUE(tensor.shape().dim(1).has_dim_param());
        EXPECT_FALSE(tensor.shape().dim(1).dim_param().empty());
      }
      EXPECT_NE(model.graph().output(0).type().tensor_type().shape().dim(1).dim_param(),
                model.graph().output(1).type().tensor_type().shape().dim(1).dim_param());
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_AttentionCachedQkSequenceLength) {
  RegisterAllOnnxOperatorSchemas();
  const std::vector<std::tuple<std::string, std::string, int64_t>> lengths = {
      {"S", "P", -1}, {"3", "P", -1}, {"S", "2", -1}, {"3", "2", 5},
      {"0", "2", 2},  {"3", "0", 3},  {"S", "", -1},  {"3", "", 3}};
  for (int version : {23, 24, 25}) {
    for (bool packed : {false, true}) {
      for (bool present_outputs : {false, true}) {
        for (const auto &[current, past, total] : lengths) {
          SCOPED_TRACE(version);
          SCOPED_TRACE(packed);
          SCOPED_TRACE(present_outputs);
          SCOPED_TRACE(current + "+" + past);
          const std::string shape = packed ? "1," + current + ",4" : "1,1," + current + ",4";
          const std::string cache_inputs =
              past.empty()
                  ? ""
                  : ", float[1,1," + past + ",4] past_key, float[1,1," + past + ",4] past_value";
          const std::string code =
              "<ir_version: 10, opset_import: [\"\" : " + std::to_string(version) +
              "]> graph (float[" + shape + "] Q, float[" + shape + "] K, float[" + shape + "] V" +
              cache_inputs + ") => (float[] Y, " +
              (present_outputs ? "float[] present_key, float[] present_value, " : "") +
              "float[] weights) { Y, " + (present_outputs ? "present_key, present_value" : ",") +
              ", weights = Attention" + (packed ? " <q_num_heads = 1, kv_num_heads = 1>" : "") +
              " (Q, K, V" + (past.empty() ? "" : ", , past_key, past_value") + ") }";
          ModelProto model;
          OnnxParser parser(code.c_str());
          const auto status = parser.Parse(model);
          ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
          shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                       ShapeInferenceOptions(false, 1, false));
          const auto &weights = model.graph().output(present_outputs ? 3 : 1);
          const auto &dims = weights.type().tensor_type().shape();
          ASSERT_EQ(dims.dim_size(), 4);
          const auto &last = dims.dim(3);
          if (total >= 0) {
            ASSERT_TRUE(last.has_dim_value());
            EXPECT_EQ(last.dim_value(), total);
          } else if (past.empty()) {
            EXPECT_EQ(last.dim_param(), current);
          } else {
            EXPECT_FALSE(last.has_dim_value());
            EXPECT_NE(last.dim_param(), "S");
            EXPECT_NE(last.dim_param(), "P");
          }
        }
      }
    }
  }
}

static constexpr std::pair<int, const char *> space_depth_opsets[] = {
    {1, ""}, {11, ""}, {13, ""}, {21, ""}, {28, ", mode = \"DCR\""}, {28, ", mode = \"CRD\""}};

TEST(onnx_shape_inference, InferShapesImpl_SpaceDepthDivisibility) {
  const std::vector<std::tuple<std::string, std::string, int64_t>> cases = {
      {"SpaceToDepth", "1,1,7,8", 2}, {"SpaceToDepth", "1,1,8,7", 2},
      {"SpaceToDepth", "1,1,7,7", 3}, {"SpaceToDepth", "1,1,H,7", 2},
      {"SpaceToDepth", "1,1,7,W", 2}, {"DepthToSpace", "1,5,2,2", 2},
      {"DepthToSpace", "1,6,2,2", 2}, {"DepthToSpace", "1,7,2,2", 2}};
  for (const auto &[op_type, shape, blocksize] : cases) {
    for (const auto &[version, mode_attr] : space_depth_opsets) {
      SCOPED_TRACE(op_type + " " + shape + mode_attr);
      SCOPED_TRACE(version);
      ModelProto model;
      const std::string text = "<ir_version: 12, opset_import: [\"\" : " + std::to_string(version) +
                               "]> graph (float[" + shape + "] X) => (float[] Y) { Y = " + op_type +
                               " <blocksize = " + std::to_string(blocksize) + mode_attr + "> (X) }";
      OnnxParser parser(text);
      const auto status = parser.Parse(model);
      ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
      EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                ShapeInferenceOptions(false, 1, false)),
                   ONNX_LIGHT_NAMESPACE::InferenceError);
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_SpaceDepthValidDimensions) {
  const std::vector<std::tuple<std::string, std::string, int64_t, std::vector<int64_t>>> cases = {
      {"SpaceToDepth", "2,3,100,100", 10, {2, 300, 10, 10}},
      {"DepthToSpace", "2,300,10,10", 10, {2, 3, 100, 100}},
      {"SpaceToDepth", "2,3,H,W", 10, {2, 300, -1, -1}},
      {"DepthToSpace", "2,C,10,10", 10, {2, -1, 100, 100}},
      {"SpaceToDepth", "2,3,0,10", 10, {2, 300, 0, 1}},
      {"DepthToSpace", "2,0,10,10", 10, {2, 0, 100, 100}},
      {"SpaceToDepth", "2,3,7,9", 1, {2, 3, 7, 9}},
      {"DepthToSpace", "2,3,7,9", 1, {2, 3, 7, 9}}};
  for (const auto &[op_type, shape, blocksize, expected] : cases) {
    for (const auto &[version, mode_attr] : space_depth_opsets) {
      SCOPED_TRACE(op_type + " " + shape + mode_attr);
      SCOPED_TRACE(version);
      ModelProto model;
      const std::string text = "<ir_version: 12, opset_import: [\"\" : " + std::to_string(version) +
                               "]> graph (float[" + shape + "] X) => (float[] Y) { Y = " + op_type +
                               " <blocksize = " + std::to_string(blocksize) + mode_attr + "> (X) }";
      OnnxParser parser(text);
      const auto status = parser.Parse(model);
      ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
      ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                   ShapeInferenceOptions(false, 1, false)));
      const auto &tensor = model.graph().output(0).type().tensor_type();
      EXPECT_EQ(tensor.elem_type(), TensorProto::FLOAT);
      ASSERT_EQ(tensor.shape().dim_size(), 4);
      for (int dim = 0; dim < 4; ++dim) {
        if (expected[dim] == -1) {
          EXPECT_FALSE(tensor.shape().dim(dim).has_dim_value());
        } else {
          EXPECT_TRUE(tensor.shape().dim(dim).has_dim_value());
          EXPECT_EQ(tensor.shape().dim(dim).dim_value(), expected[dim]);
        }
      }
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_LayerNormalizationRejectsOutOfRangeAxis) {
  for (const int64_t axis : {int64_t{-4}, int64_t{3}, int64_t{1} << 31, int64_t{1} << 40}) {
    SCOPED_TRACE(axis);
    ModelProto model;
    OnnxParser parser(R"ONNX(
      <ir_version: 10, opset_import: ["" : 17]>
      graph (float[2,3,4] X, float[4] Scale) => (float[] Y, float[] Mean, float[] InvStdDev) {
        Y, Mean, InvStdDev = LayerNormalization <axis = -1> (X, Scale)
      }
    )ONNX");
    const auto status = parser.Parse(model);
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    model.mutable_graph()->mutable_node(0)->mutable_attribute(0)->set_i(axis);
    EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                              ShapeInferenceOptions(false, 1, false)),
                 ONNX_LIGHT_NAMESPACE::InferenceError);
  }
}

TEST(onnx_shape_inference, InferShapesImpl_LayerNormalizationValidAxis) {
  for (const int64_t axis : {-3, -1, 0, 2}) {
    SCOPED_TRACE(axis);
    ModelProto model;
    OnnxParser parser(R"ONNX(
      <ir_version: 10, opset_import: ["" : 17]>
      graph (float[2,3,4] X, float[4] Scale) => (float[] Y, float[] Mean, float[] InvStdDev) {
        Y, Mean, InvStdDev = LayerNormalization <axis = -1> (X, Scale)
      }
    )ONNX");
    const auto status = parser.Parse(model);
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    model.mutable_graph()->mutable_node(0)->mutable_attribute(0)->set_i(axis);
    shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                 ShapeInferenceOptions(false, 1, false));
    const int64_t normalized_axis = axis < 0 ? axis + 3 : axis;
    for (int output = 0; output < 3; ++output) {
      const auto &tensor = model.graph().output(output).type().tensor_type();
      EXPECT_EQ(tensor.elem_type(), TensorProto::FLOAT);
      ASSERT_EQ(tensor.shape().dim_size(), 3);
      for (int dim = 0; dim < 3; ++dim) {
        EXPECT_EQ(tensor.shape().dim(dim).dim_value(),
                  output > 0 && dim >= normalized_axis ? 1 : dim + 2);
      }
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_GatherNDRejectsNegativeBatchDims) {
  for (const int64_t version : {12, 13}) {
    for (const int64_t batch_dims : {-1, -5}) {
      SCOPED_TRACE(version);
      SCOPED_TRACE(batch_dims);
      ModelProto model;
      OnnxParser parser(R"ONNX(
        <ir_version: 10, opset_import: ["" : 13]>
        graph (float[2,2,2] X, int64[2,1] indices) => (float[] Y) {
          Y = GatherND <batch_dims = -5> (X, indices)
        }
      )ONNX");
      const auto status = parser.Parse(model);
      ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
      model.mutable_opset_import(0)->set_version(version);
      model.mutable_graph()->mutable_node(0)->mutable_attribute(0)->set_i(batch_dims);
      EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                ShapeInferenceOptions(false, 1, false)),
                   ONNX_LIGHT_NAMESPACE::InferenceError);
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_GatherNDRejectsNegativeIndicesLastDim) {
  for (const int64_t version : {11, 12, 13}) {
    for (const int64_t last_dim : {-1, -5}) {
      for (const int64_t batch_dims : {0, 1}) {
        if (version == 11 && batch_dims != 0) {
          continue;
        }
        SCOPED_TRACE(version);
        SCOPED_TRACE(last_dim);
        SCOPED_TRACE(batch_dims);
        ModelProto model;
        OnnxParser parser(R"ONNX(
          <ir_version: 10, opset_import: ["" : 13]>
          graph (float[2,2,2] X, int64[2,1] indices) => (float[] Y) {
            Y = GatherND (X, indices)
          }
        )ONNX");
        const auto status = parser.Parse(model);
        ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
        model.mutable_opset_import(0)->set_version(version);
        auto *graph = model.mutable_graph();
        graph->mutable_input(1)
            ->mutable_type()
            ->mutable_tensor_type()
            ->mutable_shape()
            ->mutable_dim(1)
            ->set_dim_value(last_dim);
        if (version >= 12) {
          AddAttribute<int64_t>(*graph->mutable_node(0), "batch_dims", batch_dims);
        }
        EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                  ShapeInferenceOptions(false, 1, false)),
                     ONNX_LIGHT_NAMESPACE::InferenceError);
      }
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_GatherNDRejectsZeroIndicesLastDim) {
  for (const int64_t version : {11, 12, 13}) {
    for (const int64_t last_dim : {0}) {
      for (const int64_t batch_dims : {0, 1}) {
        if (version == 11 && batch_dims != 0) {
          continue;
        }
        SCOPED_TRACE(version);
        SCOPED_TRACE(last_dim);
        SCOPED_TRACE(batch_dims);
        ModelProto model;
        OnnxParser parser(R"ONNX(
          <ir_version: 10, opset_import: ["" : 13]>
          graph (float[2,2,2] X, int64[2,1] indices) => (float[] Y) {
            Y = GatherND (X, indices)
          }
        )ONNX");
        const auto status = parser.Parse(model);
        ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
        model.mutable_opset_import(0)->set_version(version);
        auto *graph = model.mutable_graph();
        graph->mutable_input(1)
            ->mutable_type()
            ->mutable_tensor_type()
            ->mutable_shape()
            ->mutable_dim(1)
            ->set_dim_value(last_dim);
        if (version >= 12) {
          AddAttribute<int64_t>(*graph->mutable_node(0), "batch_dims", batch_dims);
        }
        EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                  ShapeInferenceOptions(false, 1, false)),
                     ONNX_LIGHT_NAMESPACE::InferenceError);
      }
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_GatherNDValidBatchDims) {
  for (const int64_t version : {12, 13}) {
    for (const int64_t batch_dims : {0, 1}) {
      SCOPED_TRACE(version);
      SCOPED_TRACE(batch_dims);
      ModelProto model;
      OnnxParser parser(R"ONNX(
        <ir_version: 10, opset_import: ["" : 13]>
        graph (float[2,2,2] X, int64[2,1] indices) => (float[] Y) {
          Y = GatherND <batch_dims = 0> (X, indices)
        }
      )ONNX");
      const auto status = parser.Parse(model);
      ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
      model.mutable_opset_import(0)->set_version(version);
      model.mutable_graph()->mutable_node(0)->mutable_attribute(0)->set_i(batch_dims);
      shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                   ShapeInferenceOptions(false, 1, false));
      const auto &tensor = model.graph().output(0).type().tensor_type();
      EXPECT_EQ(tensor.elem_type(), TensorProto::FLOAT);
      ASSERT_EQ(tensor.shape().dim_size(), 3 - batch_dims);
      for (const auto &dim : tensor.shape().dim()) {
        EXPECT_EQ(dim.dim_value(), 2);
      }
    }
  }
}

TEST(onnx_shape_inference, InferShapesImpl_RNNBidirectionalLayout0) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  auto *opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(22);

  GraphProto *graph = model.mutable_graph();
  graph->set_name("infer_shapes_impl_rnn_graph");

  ValueInfoProto *x = graph->add_input();
  x->set_name("X");
  TypeProto::Tensor *x_tensor = x->mutable_type()->mutable_tensor_type();
  x_tensor->set_elem_type(TensorProto::FLOAT);
  TensorShapeProto *x_shape = x_tensor->mutable_shape();
  x_shape->add_dim()->set_dim_value(4);
  x_shape->add_dim()->set_dim_value(2);
  x_shape->add_dim()->set_dim_value(3);

  ValueInfoProto *w = graph->add_input();
  w->set_name("W");
  TypeProto::Tensor *w_tensor = w->mutable_type()->mutable_tensor_type();
  w_tensor->set_elem_type(TensorProto::FLOAT);
  TensorShapeProto *w_shape = w_tensor->mutable_shape();
  w_shape->add_dim()->set_dim_value(2);
  w_shape->add_dim()->set_dim_value(5);
  w_shape->add_dim()->set_dim_value(3);

  ValueInfoProto *r = graph->add_input();
  r->set_name("R");
  TypeProto::Tensor *r_tensor = r->mutable_type()->mutable_tensor_type();
  r_tensor->set_elem_type(TensorProto::FLOAT);
  TensorShapeProto *r_shape = r_tensor->mutable_shape();
  r_shape->add_dim()->set_dim_value(2);
  r_shape->add_dim()->set_dim_value(5);
  r_shape->add_dim()->set_dim_value(5);

  ValueInfoProto *y = graph->add_output();
  y->set_name("Y");
  y->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);

  ValueInfoProto *y_h = graph->add_output();
  y_h->set_name("Y_h");
  y_h->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);

  NodeProto *rnn_node = graph->add_node();
  rnn_node->set_op_type("RNN");
  *rnn_node->add_input() = "X";
  *rnn_node->add_input() = "W";
  *rnn_node->add_input() = "R";
  *rnn_node->add_output() = "Y";
  *rnn_node->add_output() = "Y_h";

  AttributeProto *direction = rnn_node->add_attribute();
  direction->set_name("direction");
  direction->set_type(AttributeProto::STRING);
  direction->set_s("bidirectional");
  AttributeProto *hidden_size = rnn_node->add_attribute();
  hidden_size->set_name("hidden_size");
  hidden_size->set_type(AttributeProto::INT);
  hidden_size->set_i(5);

  shape_inference::InferShapes(model);

  const auto &y_dims =
      model.ref_graph().ref_output()[0].ref_type().ref_tensor_type().ref_shape().ref_dim();
  ASSERT_EQ(y_dims.size(), 4u);
  EXPECT_EQ(y_dims[0].ref_dim_value(), 4);
  EXPECT_EQ(y_dims[1].ref_dim_value(), 2);
  EXPECT_EQ(y_dims[2].ref_dim_value(), 2);
  EXPECT_EQ(y_dims[3].ref_dim_value(), 5);

  const auto &y_h_dims =
      model.ref_graph().ref_output()[1].ref_type().ref_tensor_type().ref_shape().ref_dim();
  ASSERT_EQ(y_h_dims.size(), 3u);
  EXPECT_EQ(y_h_dims[0].ref_dim_value(), 2);
  EXPECT_EQ(y_h_dims[1].ref_dim_value(), 2);
  EXPECT_EQ(y_h_dims[2].ref_dim_value(), 5);
}

TEST(GraphInferencerImplTest, OuterScopeMapLifetimeTest) {
  TypeProto outer_type;
  outer_type.mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  outer_type.mutable_tensor_type()->mutable_shape();

  auto make_subgraph = []() {
    GraphProto graph;
    auto *node = graph.add_node();
    node->set_op_type("Identity");
    node->add_input("outer");
    node->add_output("result");
    graph.add_output()->set_name("result");
    return graph;
  };
  auto infer_and_check = [](GraphProto &graph,
                            shape_inference::GraphInferenceContext &graph_context) {
    shape_inference::GraphInferencerImpl graph_inferencer(graph, graph_context);
    const auto output_types = graph_inferencer.doInferencing({}, {});
    ASSERT_EQ(output_types.size(), 1);
    ASSERT_NE(output_types[0], nullptr);
    EXPECT_EQ(output_types[0]->ref_tensor_type().ref_elem_type(), TensorProto::FLOAT);
  };

  std::unordered_map<std::string, int> opset_imports{{ONNX_DOMAIN, 25}};
  shape_inference::GraphInferenceContext::OuterScopeValueTypesMap live_outer_scope;
  shape_inference::GraphInferenceContext borrowed_context(live_outer_scope, opset_imports);
  live_outer_scope.emplace("outer", &outer_type);
  auto borrowed_graph = make_subgraph();
  infer_and_check(borrowed_graph, borrowed_context);

  auto owned_graph = make_subgraph();
  shape_inference::GraphInferenceContext owned_context(
      shape_inference::GraphInferenceContext::OuterScopeValueTypesMap{{"outer", &outer_type}},
      opset_imports);
  infer_and_check(owned_graph, owned_context);
}

TEST(onnx_shape_inference, InferShapesImpl_LSTMLayout1WithYc) {
  // Build the LSTM node and its input/output types directly, then call
  // RNNShapeInference through an InferenceContextImpl. This avoids the
  // (relatively expensive) full schema registry initialization triggered
  // by shape_inference::InferShapes(model) and keeps this test focused on
  // the LSTM-specific shape-inference logic.
  TypeProto x_type;
  TypeProto_Tensor *x_tensor = x_type.mutable_tensor_type();
  x_tensor->set_elem_type(TensorProto::FLOAT);
  TensorShapeProto *x_shape = x_tensor->mutable_shape();
  x_shape->add_dim()->set_dim_value(2);
  x_shape->add_dim()->set_dim_value(6);
  x_shape->add_dim()->set_dim_value(3);

  TypeProto w_type;
  TypeProto_Tensor *w_tensor = w_type.mutable_tensor_type();
  w_tensor->set_elem_type(TensorProto::FLOAT);
  TensorShapeProto *w_shape = w_tensor->mutable_shape();
  w_shape->add_dim()->set_dim_value(1);
  w_shape->add_dim()->set_dim_value(16);
  w_shape->add_dim()->set_dim_value(3);

  TypeProto r_type;
  TypeProto_Tensor *r_tensor = r_type.mutable_tensor_type();
  r_tensor->set_elem_type(TensorProto::FLOAT);
  TensorShapeProto *r_shape = r_tensor->mutable_shape();
  r_shape->add_dim()->set_dim_value(1);
  r_shape->add_dim()->set_dim_value(16);
  r_shape->add_dim()->set_dim_value(4);

  NodeProto lstm_node;
  lstm_node.set_op_type("LSTM");
  *lstm_node.add_input() = "X";
  *lstm_node.add_input() = "W";
  *lstm_node.add_input() = "R";
  *lstm_node.add_output() = "Y";
  *lstm_node.add_output() = "Y_h";
  *lstm_node.add_output() = "Y_c";

  AttributeProto *hidden_size = lstm_node.add_attribute();
  hidden_size->set_name("hidden_size");
  hidden_size->set_type(AttributeProto::INT);
  hidden_size->set_i(4);
  AttributeProto *layout = lstm_node.add_attribute();
  layout->set_name("layout");
  layout->set_type(AttributeProto::INT);
  layout->set_i(1);

  std::unordered_map<std::string, TypeProto *> value_types_by_name{
      {"X", &x_type}, {"W", &w_type}, {"R", &r_type}};
  std::unordered_map<std::string, const TensorProto *> input_data_by_name;
  std::unordered_map<std::string, const SparseTensorProto *> input_sparse_data_by_name;
  ShapeInferenceOptions options;
  shape_inference::InferenceContextImpl ctx(lstm_node, value_types_by_name, input_data_by_name,
                                            input_sparse_data_by_name, options);

  RNNShapeInference(ctx);

  const TypeProto *y_type_out = ctx.getOutputType(0);
  ASSERT_NE(y_type_out, nullptr);
  ASSERT_TRUE(y_type_out->has_tensor_type());
  EXPECT_EQ(y_type_out->ref_tensor_type().elem_type(), TensorProto::FLOAT);
  const auto &y_dims = y_type_out->ref_tensor_type().ref_shape().ref_dim();
  ASSERT_EQ(y_dims.size(), 4u);
  EXPECT_EQ(y_dims[0].ref_dim_value(), 2);
  EXPECT_EQ(y_dims[1].ref_dim_value(), 6);
  EXPECT_EQ(y_dims[2].ref_dim_value(), 1);
  EXPECT_EQ(y_dims[3].ref_dim_value(), 4);

  const TypeProto *y_h_type_out = ctx.getOutputType(1);
  ASSERT_NE(y_h_type_out, nullptr);
  ASSERT_TRUE(y_h_type_out->has_tensor_type());
  EXPECT_EQ(y_h_type_out->ref_tensor_type().elem_type(), TensorProto::FLOAT);
  const auto &y_h_dims = y_h_type_out->ref_tensor_type().ref_shape().ref_dim();
  ASSERT_EQ(y_h_dims.size(), 3u);
  EXPECT_EQ(y_h_dims[0].ref_dim_value(), 2);
  EXPECT_EQ(y_h_dims[1].ref_dim_value(), 1);
  EXPECT_EQ(y_h_dims[2].ref_dim_value(), 4);

  const TypeProto *y_c_type_out = ctx.getOutputType(2);
  ASSERT_NE(y_c_type_out, nullptr);
  ASSERT_TRUE(y_c_type_out->has_tensor_type());
  EXPECT_EQ(y_c_type_out->ref_tensor_type().elem_type(), TensorProto::FLOAT);
  const auto &y_c_dims = y_c_type_out->ref_tensor_type().ref_shape().ref_dim();
  ASSERT_EQ(y_c_dims.size(), 3u);
  EXPECT_EQ(y_c_dims[0].ref_dim_value(), 2);
  EXPECT_EQ(y_c_dims[1].ref_dim_value(), 1);
  EXPECT_EQ(y_c_dims[2].ref_dim_value(), 4);
}

TEST(onnx_shape_inference, InferenceContextImpl_OptionalInputsAndOutputsUseNodeProtoPresence) {
  NodeProto node;
  *node.add_input() = "X";
  *node.add_input() = "";
  *node.add_input() = "Z";
  *node.add_output() = "Y";
  *node.add_output() = "";
  *node.add_output() = "W";

  TypeProto input_type;
  input_type.mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);

  std::unordered_map<std::string, TypeProto *> value_types_by_name{{"X", &input_type},
                                                                   {"Z", &input_type}};
  std::unordered_map<std::string, const TensorProto *> input_data_by_name;
  std::unordered_map<std::string, const SparseTensorProto *> input_sparse_data_by_name;
  ShapeInferenceOptions options;
  shape_inference::InferenceContextImpl ctx(node, value_types_by_name, input_data_by_name,
                                            input_sparse_data_by_name, options);

  EXPECT_TRUE(ctx.hasInput(0));
  EXPECT_FALSE(ctx.hasInput(1));
  EXPECT_TRUE(ctx.hasInput(2));
  EXPECT_FALSE(ctx.hasInput(3));

  EXPECT_TRUE(ctx.hasOutput(0));
  EXPECT_FALSE(ctx.hasOutput(1));
  EXPECT_TRUE(ctx.hasOutput(2));
  EXPECT_FALSE(ctx.hasOutput(3));
}

TEST(onnx_shape_inference, GetValueCaseString_TensorType) {
  TypeProto type;
  type.add_tensor_type();
  EXPECT_EQ(shape_inference::GetValueCaseString(type), "tensor_type");
}

TEST(onnx_shape_inference, GetValueCaseString_SequenceType) {
  TypeProto type;
  type.add_sequence_type();
  EXPECT_EQ(shape_inference::GetValueCaseString(type), "sequence_type");
}

TEST(onnx_shape_inference, GetValueCaseString_MapType) {
  TypeProto type;
  type.add_map_type();
  EXPECT_EQ(shape_inference::GetValueCaseString(type), "map_type");
}

TEST(onnx_shape_inference, GetValueCaseString_OptionalType) {
  TypeProto type;
  type.add_optional_type();
  EXPECT_EQ(shape_inference::GetValueCaseString(type), "optional_type");
}

TEST(onnx_shape_inference, GetValueCaseString_SparseTensorType) {
  TypeProto type;
  type.add_sparse_tensor_type();
  EXPECT_EQ(shape_inference::GetValueCaseString(type), "sparse_tensor_type");
}

TEST(onnx_shape_inference, GetValueCaseString_OpaqueType) {
  TypeProto type;
  type.add_opaque_type();
  EXPECT_EQ(shape_inference::GetValueCaseString(type), "opaque_type");
}

TEST(onnx_shape_inference, GetValueCaseString_NotSet) {
  TypeProto type;
  EXPECT_EQ(shape_inference::GetValueCaseString(type), "NOT_SET");
}

TEST(onnx_shape_inference, ArrayFeatureExtractorSymbolicDimConvertsToStdString) {
  const std::string symbolic_dim = "K";
  TensorShapeProto::Dimension dim;
  dim.set_dim_param(symbolic_dim);
  std::string converted = dim.dim_param();
  EXPECT_EQ(converted, symbolic_dim);
}

TEST(onnx_shape_inference, CastMapSupportsAllCastToValues) {
  struct CastCase {
    const char *cast_to;
  };
  const CastCase test_cases[] = {
      {"TO_FLOAT"},
      {"TO_INT64"},
      {"TO_STRING"},
  };

  for (const auto &test_case : test_cases) {
    SCOPED_TRACE(test_case.cast_to);
    AttributeProto cast_to_attr;
    cast_to_attr.set_name("cast_to");
    cast_to_attr.set_type(AttributeProto::AttributeType::STRING);
    cast_to_attr.set_s(test_case.cast_to);
    const auto &cast_to = cast_to_attr.ref_s();

    EXPECT_TRUE(cast_to == test_case.cast_to);
  }
}

TEST(onnx_shape_inference, GetAttributeProtoElemTypeAndLength) {
  AttributeProto ints_attr;
  ints_attr.set_name("ints_attr");
  ints_attr.set_type(AttributeProto::AttributeType::INTS);
  ints_attr.add_ints(1);
  ints_attr.add_ints(2);
  auto [ints_elem_type, ints_length] = getAttributeProtoElemTypeAndLength(&ints_attr);
  EXPECT_EQ(ints_elem_type, TensorProto::DataType::INT64);
  EXPECT_EQ(ints_length, 2);

  AttributeProto floats_attr;
  floats_attr.set_name("floats_attr");
  floats_attr.set_type(AttributeProto::AttributeType::FLOATS);
  floats_attr.add_floats(1.5f);
  auto [floats_elem_type, floats_length] = getAttributeProtoElemTypeAndLength(&floats_attr);
  EXPECT_EQ(floats_elem_type, TensorProto::DataType::FLOAT);
  EXPECT_EQ(floats_length, 1);

  AttributeProto strings_attr;
  strings_attr.set_name("strings_attr");
  strings_attr.set_type(AttributeProto::AttributeType::STRINGS);
  *strings_attr.add_strings() = "a";
  *strings_attr.add_strings() = "b";
  *strings_attr.add_strings() = "c";
  auto [strings_elem_type, strings_length] = getAttributeProtoElemTypeAndLength(&strings_attr);
  EXPECT_EQ(strings_elem_type, TensorProto::DataType::STRING);
  EXPECT_EQ(strings_length, 3);

  AttributeProto tensor_attr;
  tensor_attr.set_name("tensor_attr");
  tensor_attr.set_type(AttributeProto::AttributeType::TENSOR);
  TensorProto *tensor = tensor_attr.mutable_t();
  tensor->set_data_type(TensorProto::DataType::INT32);
  tensor->add_dims(4);
  auto [tensor_elem_type, tensor_length] = getAttributeProtoElemTypeAndLength(&tensor_attr);
  EXPECT_EQ(tensor_elem_type, TensorProto::DataType::INT32);
  EXPECT_EQ(tensor_length, 4);

  AttributeProto empty_attr;
  auto [empty_elem_type, empty_length] = getAttributeProtoElemTypeAndLength(&empty_attr);
  EXPECT_EQ(empty_elem_type, TensorProto::DataType::UNDEFINED);
  EXPECT_EQ(empty_length, 0);
}

TEST(onnx_shape_inference, GetAttributeProtoElemTypeAndLength_RejectsNon1DTensor) {
  AttributeProto tensor_attr;
  tensor_attr.set_name("tensor_attr");
  tensor_attr.set_type(AttributeProto::AttributeType::TENSOR);
  TensorProto *tensor = tensor_attr.mutable_t();
  tensor->set_data_type(TensorProto::DataType::INT64);
  tensor->add_dims(2);
  tensor->add_dims(3);
  EXPECT_THROW(getAttributeProtoElemTypeAndLength(&tensor_attr), InferenceError);
}

namespace {

TypeProto MakeTensorTypeProto(int32_t elem_type) {
  TypeProto tp;
  tp.add_tensor_type()->set_elem_type(elem_type);
  return tp;
}

TypeProto MakeTensorTypeProtoWithShape(int32_t elem_type, const std::vector<int64_t> &dims) {
  TypeProto tp;
  auto *tensor = tp.add_tensor_type();
  tensor->set_elem_type(elem_type);
  auto *shape = tensor->add_shape();
  for (int64_t d : dims) {
    auto *dim = shape->add_dim();
    if (d >= 0) {
      dim->set_dim_value(d);
    }
  }
  return tp;
}

TypeProto MakeSparseTensorTypeProto(int32_t elem_type) {
  TypeProto tp;
  tp.add_sparse_tensor_type()->set_elem_type(elem_type);
  return tp;
}

TypeProto MakeSparseTensorTypeProtoWithShape(int32_t elem_type, const std::vector<int64_t> &dims) {
  TypeProto tp;
  auto *sparse = tp.add_sparse_tensor_type();
  sparse->set_elem_type(elem_type);
  auto *shape = sparse->add_shape();
  for (int64_t d : dims) {
    auto *dim = shape->add_dim();
    if (d >= 0) {
      dim->set_dim_value(d);
    }
  }
  return tp;
}

} // namespace

// ---- CheckTensorShapesAndTypes tests (via checkShapesAndTypes) ----

// Tensor: matching elem type and shape passes without error.
TEST(CheckTensorShapesAndTypes, Tensor_NoError_MatchingElemTypeAndShape) {
  TypeProto inferred = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3, 4});
  TypeProto existing = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3, 4});
  EXPECT_NO_THROW(shape_inference::checkShapesAndTypes(inferred, existing));
}

// Tensor: inferred elem type UNDEFINED is compatible with any existing elem type.
TEST(CheckTensorShapesAndTypes, Tensor_NoError_InferredElemTypeUndefined) {
  TypeProto inferred = MakeTensorTypeProtoWithShape(TensorProto::DataType::UNDEFINED, {3});
  TypeProto existing = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3});
  EXPECT_NO_THROW(shape_inference::checkShapesAndTypes(inferred, existing));
}

// Tensor: existing elem type UNDEFINED is compatible with any inferred elem type.
TEST(CheckTensorShapesAndTypes, Tensor_NoError_ExistingElemTypeUndefined) {
  TypeProto inferred = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3});
  TypeProto existing = MakeTensorTypeProtoWithShape(TensorProto::DataType::UNDEFINED, {3});
  EXPECT_NO_THROW(shape_inference::checkShapesAndTypes(inferred, existing));
}

// Tensor: no shape on inferred side returns without error.
TEST(CheckTensorShapesAndTypes, Tensor_NoError_InferredHasNoShape) {
  TypeProto inferred = MakeTensorTypeProto(TensorProto::DataType::FLOAT);
  TypeProto existing = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3, 4});
  EXPECT_NO_THROW(shape_inference::checkShapesAndTypes(inferred, existing));
}

// Tensor: no shape on existing side returns without error.
TEST(CheckTensorShapesAndTypes, Tensor_NoError_ExistingHasNoShape) {
  TypeProto inferred = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3, 4});
  TypeProto existing = MakeTensorTypeProto(TensorProto::DataType::FLOAT);
  EXPECT_NO_THROW(shape_inference::checkShapesAndTypes(inferred, existing));
}

// Tensor: mismatched elem types both defined throws InferenceError.
TEST(CheckTensorShapesAndTypes, Tensor_ElemTypeMismatch) {
  TypeProto inferred = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3});
  TypeProto existing = MakeTensorTypeProtoWithShape(TensorProto::DataType::DOUBLE, {3});
  EXPECT_THROW(shape_inference::checkShapesAndTypes(inferred, existing),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

// Tensor: different ranks throw InferenceError.
TEST(CheckTensorShapesAndTypes, Tensor_RankMismatch) {
  TypeProto inferred = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3, 4});
  TypeProto existing = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3, 4, 5});
  EXPECT_THROW(shape_inference::checkShapesAndTypes(inferred, existing),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

// Tensor: conflicting dim values throw InferenceError.
TEST(CheckTensorShapesAndTypes, Tensor_DimValueMismatch) {
  TypeProto inferred = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3, 4});
  TypeProto existing = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3, 5});
  EXPECT_THROW(shape_inference::checkShapesAndTypes(inferred, existing),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

// Tensor: symbolic dim on either side does not trigger a dim value conflict.
TEST(CheckTensorShapesAndTypes, Tensor_NoError_SymbolicDimVsDimValue) {
  // inferred has symbolic dim, existing has concrete dim value: no conflict
  TypeProto inferred = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {-1, 4});
  TypeProto existing = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3, 4});
  EXPECT_NO_THROW(shape_inference::checkShapesAndTypes(inferred, existing));
}

// SparseTensor: matching elem type and shape passes without error.
TEST(CheckTensorShapesAndTypes, SparseTensor_NoError_MatchingElemTypeAndShape) {
  TypeProto inferred = MakeSparseTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {10});
  TypeProto existing = MakeSparseTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {10});
  EXPECT_NO_THROW(shape_inference::checkShapesAndTypes(inferred, existing));
}

// SparseTensor: inferred elem type UNDEFINED is compatible with any existing elem type.
TEST(CheckTensorShapesAndTypes, SparseTensor_NoError_InferredElemTypeUndefined) {
  TypeProto inferred = MakeSparseTensorTypeProto(TensorProto::DataType::UNDEFINED);
  TypeProto existing = MakeSparseTensorTypeProto(TensorProto::DataType::FLOAT);
  EXPECT_NO_THROW(shape_inference::checkShapesAndTypes(inferred, existing));
}

// SparseTensor: mismatched elem types both defined throws InferenceError.
TEST(CheckTensorShapesAndTypes, SparseTensor_ElemTypeMismatch) {
  TypeProto inferred = MakeSparseTensorTypeProto(TensorProto::DataType::FLOAT);
  TypeProto existing = MakeSparseTensorTypeProto(TensorProto::DataType::DOUBLE);
  EXPECT_THROW(shape_inference::checkShapesAndTypes(inferred, existing),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

// SparseTensor: different ranks throw InferenceError.
TEST(CheckTensorShapesAndTypes, SparseTensor_RankMismatch) {
  TypeProto inferred = MakeSparseTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3, 4});
  TypeProto existing = MakeSparseTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3});
  EXPECT_THROW(shape_inference::checkShapesAndTypes(inferred, existing),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

// SparseTensor: conflicting dim values throw InferenceError.
TEST(CheckTensorShapesAndTypes, SparseTensor_DimValueMismatch) {
  TypeProto inferred = MakeSparseTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3, 4});
  TypeProto existing = MakeSparseTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3, 9});
  EXPECT_THROW(shape_inference::checkShapesAndTypes(inferred, existing),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

// checkShapesAndTypes: VALUE_NOT_SET on either side returns without error.
TEST(CheckTensorShapesAndTypes, checkShapesAndTypes_NoError_InferredValueNotSet) {
  TypeProto inferred; // VALUE_NOT_SET
  TypeProto existing = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3});
  EXPECT_NO_THROW(shape_inference::checkShapesAndTypes(inferred, existing));
}

TEST(CheckTensorShapesAndTypes, checkShapesAndTypes_NoError_ExistingValueNotSet) {
  TypeProto inferred = MakeTensorTypeProtoWithShape(TensorProto::DataType::FLOAT, {3});
  TypeProto existing; // VALUE_NOT_SET
  EXPECT_NO_THROW(shape_inference::checkShapesAndTypes(inferred, existing));
}

// checkShapesAndTypes: mismatched type case (tensor vs sparse tensor) throws InferenceError.
TEST(CheckTensorShapesAndTypes, checkShapesAndTypes_TypeCaseMismatch) {
  TypeProto inferred = MakeTensorTypeProto(TensorProto::DataType::FLOAT);
  TypeProto existing = MakeSparseTensorTypeProto(TensorProto::DataType::FLOAT);
  EXPECT_THROW(shape_inference::checkShapesAndTypes(inferred, existing),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

// Opaque: matching domain and name passes without error.
TEST(CheckTensorShapesAndTypes, Opaque_NoError_MatchingDomainAndName) {
  TypeProto inferred;
  inferred.mutable_opaque_type()->set_domain("d");
  inferred.mutable_opaque_type()->set_name("n");
  TypeProto existing;
  existing.mutable_opaque_type()->set_domain("d");
  existing.mutable_opaque_type()->set_name("n");
  EXPECT_NO_THROW(shape_inference::checkShapesAndTypes(inferred, existing));
}

// Opaque: mismatched domain throws InferenceError.
TEST(CheckTensorShapesAndTypes, Opaque_DomainMismatch) {
  TypeProto inferred;
  inferred.mutable_opaque_type()->set_domain("d1");
  inferred.mutable_opaque_type()->set_name("n");
  TypeProto existing;
  existing.mutable_opaque_type()->set_domain("d2");
  existing.mutable_opaque_type()->set_name("n");
  EXPECT_THROW(shape_inference::checkShapesAndTypes(inferred, existing),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

// Opaque: mismatched name throws InferenceError.
TEST(CheckTensorShapesAndTypes, Opaque_NameMismatch) {
  TypeProto inferred;
  inferred.mutable_opaque_type()->set_name("n1");
  TypeProto existing;
  existing.mutable_opaque_type()->set_name("n2");
  EXPECT_THROW(shape_inference::checkShapesAndTypes(inferred, existing),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

// Opaque: mergeShapesAndTypes fills in missing domain and name from inferred.
TEST(CheckTensorShapesAndTypes, Opaque_MergeFillsDomainAndName) {
  TypeProto inferred;
  inferred.mutable_opaque_type()->set_domain("d");
  inferred.mutable_opaque_type()->set_name("n");
  TypeProto existing;
  existing.mutable_opaque_type(); // create the branch with domain/name unset
  shape_inference::mergeShapesAndTypes(inferred, &existing);
  EXPECT_EQ(existing.ref_opaque_type().str_domain(), "d");
  EXPECT_EQ(existing.ref_opaque_type().str_name(), "n");
}

namespace {

// Builds a model graph holding a single FlexAttention node with rank-4
// Q/K/V inputs of the given shapes (all FLOAT) and an empty-typed output
// ``Y`` so that ``InferShapes`` is responsible for populating it.
ModelProto MakeFlexAttentionModel(const std::vector<int64_t> &q_shape,
                                  const std::vector<int64_t> &k_shape,
                                  const std::vector<int64_t> &v_shape) {
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  auto *opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(14);
  auto *preview_opset = model.add_opset_import();
  preview_opset->set_domain("ai.onnx.preview");
  preview_opset->set_version(1);

  GraphProto *graph = model.mutable_graph();
  graph->set_name("flex_attention_graph");

  auto add_input = [&](const char *name, const std::vector<int64_t> &shape) {
    ValueInfoProto *vi = graph->add_input();
    vi->set_name(name);
    TypeProto::Tensor *t = vi->mutable_type()->mutable_tensor_type();
    t->set_elem_type(TensorProto::FLOAT);
    TensorShapeProto *s = t->mutable_shape();
    for (int64_t d : shape) {
      s->add_dim()->set_dim_value(d);
    }
  };
  add_input("Q", q_shape);
  add_input("K", k_shape);
  add_input("V", v_shape);

  ValueInfoProto *output = graph->add_output();
  output->set_name("Y");
  output->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);

  NodeProto *node = graph->add_node();
  node->set_op_type("FlexAttention");
  node->set_domain("ai.onnx.preview");
  *node->add_input() = "Q";
  *node->add_input() = "K";
  *node->add_input() = "V";
  *node->add_output() = "Y";
  return model;
}

} // namespace

// FlexAttention: same number of Q and KV heads, output is (B, Hq, L, Dv).
TEST(onnx_shape_inference, InferShapesImpl_FlexAttention_BasicShape) {
  ModelProto model = MakeFlexAttentionModel(/*q=*/{2, 4, 8, 16},
                                            /*k=*/{2, 4, 12, 16},
                                            /*v=*/{2, 4, 12, 32});

  shape_inference::InferShapes(model);

  const auto &out = model.ref_graph().ref_output()[0];
  ASSERT_TRUE(out.ref_type().has_tensor_type());
  EXPECT_EQ(out.ref_type().ref_tensor_type().elem_type(), TensorProto::FLOAT);
  const auto &dims = out.ref_type().ref_tensor_type().ref_shape().ref_dim();
  ASSERT_EQ(dims.size(), 4u);
  EXPECT_EQ(dims[0].ref_dim_value(), 2);  // batch
  EXPECT_EQ(dims[1].ref_dim_value(), 4);  // q_num_heads
  EXPECT_EQ(dims[2].ref_dim_value(), 8);  // q_seq_len
  EXPECT_EQ(dims[3].ref_dim_value(), 32); // v_head_size
}

// FlexAttention with Grouped Query Attention: q_num_heads is a multiple of
// kv_num_heads. Output's head dim must reflect q_num_heads, not kv_num_heads.
TEST(onnx_shape_inference, InferShapesImpl_FlexAttention_GroupedQueryAttention) {
  ModelProto model = MakeFlexAttentionModel(/*q=*/{1, 8, 5, 6},
                                            /*k=*/{1, 2, 7, 6},
                                            /*v=*/{1, 2, 7, 6});

  shape_inference::InferShapes(model);

  const auto &dims =
      model.ref_graph().ref_output()[0].ref_type().ref_tensor_type().ref_shape().ref_dim();
  ASSERT_EQ(dims.size(), 4u);
  EXPECT_EQ(dims[0].ref_dim_value(), 1);
  EXPECT_EQ(dims[1].ref_dim_value(), 8);
  EXPECT_EQ(dims[2].ref_dim_value(), 5);
  EXPECT_EQ(dims[3].ref_dim_value(), 6);
}

// FlexAttention rejects mismatched K/V sequence lengths.
TEST(onnx_shape_inference, InferShapesImpl_FlexAttention_RejectsMismatchedKvSeqLen) {
  ModelProto model = MakeFlexAttentionModel(/*q=*/{1, 2, 3, 4},
                                            /*k=*/{1, 2, 5, 4},
                                            /*v=*/{1, 2, 7, 4});
  EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                            ShapeInferenceOptions(false, 1, false)),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

// FlexAttention rejects q_num_heads that is not a multiple of kv_num_heads.
TEST(onnx_shape_inference, InferShapesImpl_FlexAttention_RejectsInvalidGqa) {
  ModelProto model = MakeFlexAttentionModel(/*q=*/{1, 7, 3, 4},
                                            /*k=*/{1, 2, 3, 4},
                                            /*v=*/{1, 2, 3, 4});
  EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                            ShapeInferenceOptions(false, 1, false)),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

// FlexAttention rejects non-rank-4 inputs.
TEST(onnx_shape_inference, InferShapesImpl_FlexAttention_RejectsWrongRank) {
  ModelProto model = MakeFlexAttentionModel(/*q=*/{1, 2, 3},
                                            /*k=*/{1, 2, 3},
                                            /*v=*/{1, 2, 3});
  EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                            ShapeInferenceOptions(false, 1, false)),
               ONNX_LIGHT_NAMESPACE::InferenceError);
}

TEST(onnx_shape_inference, UntypedInputIdempotence) {
  RegisterAllOnnxOperatorSchemas();
  ModelProto model;
  model.set_ir_version(IR_VERSION);
  auto *opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);
  auto *graph = model.mutable_graph();
  graph->set_name("untyped_input_graph");
  graph->add_input()->set_name("X");
  auto *node = graph->add_node();
  node->set_op_type("EyeLike");
  node->add_input("X");
  node->add_output("Y");
  auto *attr = node->add_attribute();
  attr->set_name("dtype");
  attr->set_type(AttributeProto::INT);
  attr->set_i(TensorProto_DataType_FLOAT);

  shape_inference::InferShapes(model);
  // The input now has an empty TypeProto, which must still be treated as untyped.
  shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                               ShapeInferenceOptions(false, 1, false));
  EXPECT_FALSE(model.graph().input(0).type().has_tensor_type());
}

TEST(onnx_shape_inference, SplitNumOutputsFarAboveOutputCount) {
  RegisterAllOnnxOperatorSchemas();
  ModelProto model;
  const auto status = OnnxParser::Parse(model, R"ONNX(
    <ir_version: 8, opset_import: [ "" : 18 ]>
    split_graph (float[2, 5] x) => (y, z)
    {
      y, z = Split <axis = 1, num_outputs = 1099511627776> (x)
    }
  )ONNX");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                               ShapeInferenceOptions(false, 1, false)));
  for (int i = 0; i < 2; ++i) {
    const auto &shape = model.graph().output(i).type().tensor_type().shape();
    ASSERT_EQ(shape.dim_size(), 2);
    EXPECT_EQ(shape.dim(0).dim_value(), 2);
    EXPECT_FALSE(shape.dim(1).has_dim_value());
  }
}

TEST(onnx_shape_inference, OversizedAxisIsRejectedBeforeNarrowing) {
  RegisterAllOnnxOperatorSchemas();
  for (const auto &[op, version] :
       std::initializer_list<std::pair<const char *, int>>{{"Concat", 4},
                                                           {"Concat", 13},
                                                           {"Flatten", 1},
                                                           {"Flatten", 25},
                                                           {"LogSoftmax", 11},
                                                           {"Softmax", 13},
                                                           {"Split", 11},
                                                           {"Split", 18},
                                                           {"SplitToSequence", 11}}) {
    for (const int64_t axis : {int64_t{1} << 32, -(int64_t{1} << 32)}) {
      if (std::string_view(op) == "Concat" && version == 4 && axis < 0) {
        continue; // Concat-4 skips inference for negative axes.
      }
      SCOPED_TRACE(::testing::Message() << op << "-" << version << ", axis=" << axis);
      ModelProto model;
      model.add_opset_import()->set_version(version);
      auto *graph = model.mutable_graph();
      auto *input = graph->add_input();
      input->set_name("x");
      auto *type = input->mutable_type()->mutable_tensor_type();
      type->set_elem_type(TensorProto::FLOAT);
      type->mutable_shape()->add_dim()->set_dim_value(2);
      auto *node = graph->add_node();
      node->set_op_type(op);
      node->add_input("x");
      node->add_output("y");
      AddAttribute<int64_t>(*node, "axis", axis);
      if (std::string_view(op) == "Split" && version == 18) {
        AddAttribute<int64_t>(*node, "num_outputs", 1);
      }
      graph->add_output()->set_name("y");
      EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                ShapeInferenceOptions(false, 1, false)),
                   InferenceError);
    }
  }
}

TEST(onnx_shape_inference, SplitUsesInt64Dimensions) {
  RegisterAllOnnxOperatorSchemas();
  for (const int version : {2, 11, 13, 18}) {
    SCOPED_TRACE(version);
    ModelProto model;
    const auto status = OnnxParser::Parse(model, R"ONNX(
      <ir_version: 8, opset_import: [ "" : 18 ]>
      split_graph (float[2, 1099511627776] x) => (y, z)
      {
        y, z = Split <axis = -1> (x)
      }
    )ONNX");
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    model.mutable_opset_import(0)->set_version(version);
    if (version == 18) {
      AddAttribute<int64_t>(*model.mutable_graph()->mutable_node(0), "num_outputs", 2);
    }
    ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                 ShapeInferenceOptions(false, 1, false)));
    for (const auto &output : model.ref_graph().ref_output()) {
      const auto &shape = output.type().tensor_type().shape();
      ASSERT_EQ(shape.dim_size(), 2);
      EXPECT_EQ(shape.dim(0).dim_value(), 2);
      EXPECT_EQ(shape.dim(1).dim_value(), int64_t{1} << 39);
    }
  }
}

TEST(onnx_shape_inference, SplitRejectsLengthsWhoseSumExceedsInt64) {
  RegisterAllOnnxOperatorSchemas();
  ModelProto model;
  const auto status = OnnxParser::Parse(model, R"ONNX(
    <ir_version: 8, opset_import: [ "" : 18 ]>
    split_graph (float[10] x) => (a, b)
    {
      lengths = Constant <value = int64[2] {9223372036854775807, 11}> ()
      a, b = Split (x, lengths)
    }
  )ONNX");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                            ShapeInferenceOptions(false, 1, false)),
               InferenceError);
}

TEST(onnx_shape_inference, Split18RetainsOtherDimensionsWhenChunkingIsUnknown) {
  RegisterAllOnnxOperatorSchemas();
  for (const auto &[dim, count, expected_first, expected_last] :
       std::initializer_list<std::tuple<int64_t, int64_t, int64_t, int64_t>>{
           {4, 3, 2, 0},
           {5, 4, -1, -1},
           {std::numeric_limits<int64_t>::max(), (int64_t{1} << 62) + 1, -1, -1},
           {0, std::numeric_limits<int64_t>::max(), 0, 0},
           {-1, 3, -1, -1}}) {
    SCOPED_TRACE(::testing::Message() << "dimension=" << dim << ", num_outputs=" << count);
    ModelProto model;
    const auto status = OnnxParser::Parse(model, R"ONNX(
      <ir_version: 8, opset_import: [ "" : 18 ]>
      split_graph (float[2, n, 7] x) => (a, b, c)
      {
        a, b, c = Split <axis = 1> (x)
      }
    )ONNX");
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    auto *graph = model.mutable_graph();
    AddAttribute<int64_t>(*graph->mutable_node(0), "num_outputs", count);
    if (dim >= 0) {
      graph->mutable_input(0)
          ->mutable_type()
          ->mutable_tensor_type()
          ->mutable_shape()
          ->mutable_dim(1)
          ->set_dim_value(dim);
    }
    ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                 ShapeInferenceOptions(false, 1, false)));
    for (int i = 0; i < graph->output_size(); ++i) {
      const auto &shape = graph->output(i).type().tensor_type().shape();
      ASSERT_EQ(shape.dim_size(), 3);
      EXPECT_EQ(shape.dim(0).dim_value(), 2);
      EXPECT_EQ(shape.dim(2).dim_value(), 7);
      const int64_t expected = i == 2 ? expected_last : expected_first;
      EXPECT_EQ(shape.dim(1).has_dim_value(), expected >= 0);
      if (expected >= 0) {
        EXPECT_EQ(shape.dim(1).dim_value(), expected);
      }
    }
  }
}

TEST(onnx_shape_inference, DataPropagationDoesNotMaterializeExcessiveRank) {
  RegisterAllOnnxOperatorSchemas();
  ModelProto model;
  const auto status = OnnxParser::Parse(model, R"ONNX(
    <ir_version: 8, opset_import: [ "" : 18 ]>
    cast_graph (float[2147483648] x) => (y)
    {
      y = Cast <to = 7> (x)
    }
  )ONNX");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                               ShapeInferenceOptions(false, 1, true)));
  const auto &type = model.graph().output(0).type().tensor_type();
  EXPECT_EQ(type.elem_type(), TensorProto::INT64);
  ASSERT_EQ(type.shape().dim_size(), 1);
  EXPECT_EQ(type.shape().dim(0).dim_value(), int64_t{2147483648});
}

TEST(onnx_shape_inference, RMSNormalizationOutputHasScaleType) {
  RegisterAllOnnxOperatorSchemas();
  ModelProto model;
  const auto status = OnnxParser::Parse(model, R"ONNX(
    <ir_version: 10, opset_import: [ "" : 23 ]>
    rms_graph (float[2, 3] x, bfloat16[3] scale) => (y)
    {
      y = RMSNormalization (x, scale)
    }
  )ONNX");
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                               ShapeInferenceOptions(true, 1, false)));
  const auto &type = model.graph().output(0).type().tensor_type();
  EXPECT_EQ(type.elem_type(), TensorProto::BFLOAT16);
  ASSERT_EQ(type.shape().dim_size(), 2);
  EXPECT_EQ(type.shape().dim(0).dim_value(), 2);
  EXPECT_EQ(type.shape().dim(1).dim_value(), 3);
}

TEST(onnx_shape_inference, RejectsOutOfRangeOpsetImports) {
  for (const int64_t version : {(int64_t{1} << 32) + 13, int64_t{-1}}) {
    for (const bool local_function : {false, true}) {
      SCOPED_TRACE(version);
      SCOPED_TRACE(local_function);
      ModelProto model;
      model.set_ir_version(IR_VERSION);
      model.mutable_graph()->set_name("empty_graph");
      model.add_opset_import()->set_version(local_function ? 13 : version);
      if (local_function) {
        auto *func = model.add_functions();
        func->set_name("Unused");
        func->set_domain("local");
        func->add_opset_import()->set_version(version);
      }
      EXPECT_THROW(shape_inference::InferShapes(model), InferenceError);
    }
  }
}

TEST(onnx_shape_inference, ExpandRejectsOutOfRangeOpsetImport) {
  RegisterAllOnnxOperatorSchemas();
  NodeProto node;
  node.set_op_type("Identity");
  node.add_input("a");
  node.add_output("b");
  FunctionProto function;
  function.set_name("Identity");
  function.add_input("x");
  function.add_output("y");
  auto *inner = function.add_node();
  inner->set_op_type("Identity");
  inner->add_input("x");
  inner->add_output("y");
  auto *opset = function.add_opset_import();
  opset->set_domain("");
  opset->set_version(13);

  GraphProto expanded;
  ASSERT_NO_THROW(FunctionExpandHelper(node, function, expanded));
  EXPECT_EQ(expanded.node_size(), 1);
  for (const int64_t version : {(int64_t{1} << 32) + 13, int64_t{-1}}) {
    opset->set_version(version);
    GraphProto rejected;
    EXPECT_THROW(FunctionExpandHelper(node, function, rejected), std::runtime_error) << version;
    EXPECT_EQ(rejected.node_size(), 0);
  }
}

TEST(onnx_shape_inference, UniqueInfersPartialOutputTypesWithUnknownInput) {
  RegisterAllOnnxOperatorSchemas();
  for (const int64_t version : {11, 28}) {
    SCOPED_TRACE(version);
    ModelProto model;
    const auto status = OnnxParser::Parse(model, R"ONNX(
      <ir_version: 10, opset_import: [ "" : 28, "custom" : 1 ]>
      unique_graph (float[2, 3] x) => (y, indices, inverse_indices, counts)
      {
        u = custom.Unknown (x)
        y, indices, inverse_indices, counts = Unique (u)
      }
    )ONNX");
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    model.mutable_opset_import(0)->set_version(version);
    ASSERT_NO_THROW(shape_inference::InferShapes(model, OpSchemaRegistry::Instance(),
                                                 ShapeInferenceOptions(true, 0, false)));
    for (int i = 0; i < 4; ++i) {
      const auto &type = model.graph().output(i).type().tensor_type();
      EXPECT_EQ(type.elem_type(), i == 0 ? TensorProto::UNDEFINED : TensorProto::INT64);
      ASSERT_EQ(type.shape().dim_size(), 1);
    }
  }
}

TEST(onnx_shape_inference, LoopInfersOutputsWithUnknownStateType) {
  RegisterAllOnnxOperatorSchemas();
  for (const int64_t version : {1, 11, 13, 16, 21}) {
    SCOPED_TRACE(version);
    ModelProto model;
    const auto status = OnnxParser::Parse(model, R"ONNX(
        <ir_version: 10, opset_import: [ "" : 21, "custom" : 1 ]>
        loop_graph (float[2] x, int64 trip_count, bool condition, int64[3] known) =>
                   (unknown_result, known_result)
        {
          unknown = custom.Unknown (x)
          unknown_result, known_result = Loop (trip_count, condition, unknown, known) <
            body = loop_body (int64 iter, bool cond, unknown_in, int64[] known_in) =>
                             (cond_out, unknown_out, known_out)
            {
              cond_out = Identity (cond)
              unknown_out = Size (unknown_in)
              known_out = Identity (known_in)
            }
          >
        }
      )ONNX");
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    model.mutable_opset_import(0)->set_version(version);
    ASSERT_NO_THROW(shape_inference::InferShapes(model));
    for (int i = 0; i < 2; ++i) {
      EXPECT_EQ(model.graph().output(i).type().tensor_type().elem_type(), TensorProto::INT64);
    }
  }
}

TEST(InferenceContextImplTest, GetInputTypeOrFail) {
  TypeProto known_type;
  known_type.mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  NodeProto node;
  node.add_input("known");
  node.add_input("unknown");
  const std::unordered_map<std::string, TypeProto *> types{{"known", &known_type}};
  ShapeInferenceOptions options;
  shape_inference::InferenceContextImpl inference(node, types, {}, {}, options);
  shape_inference::DataValueMap generated_data;
  shape_inference::DataPropagationContextImpl propagation(node, types, {}, generated_data);
  EXPECT_EQ(&inference.getInputTypeOrFail(0), &known_type);
  EXPECT_EQ(&propagation.getInputTypeOrFail(0), &known_type);
  EXPECT_THROW(inference.getInputTypeOrFail(1), InferenceError);
  EXPECT_THROW(propagation.getInputTypeOrFail(1), InferenceError);
}
