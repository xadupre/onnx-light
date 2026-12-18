// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Translated from file onnx/test/cpp/inliner_test.cc for onnx-light.
// Skipped tests: VersionConversion, NestedVersionConversion (require version_converter),
//                SchemaFunctionInliner.* (require op schema registration at startup).

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include "onnx_lib/checker.h"
#include "onnx_lib/common/visitor.h"
#include "onnx_lib/defs/function.h"
#include "onnx_lib/defs/schema.h"
#include "onnx_lib/inliner/inliner.h"
#include "onnx_manipulations/parser.h"
#include "onnx_op/operator_sets_reduction.h"
#include "gtest/gtest.h"

namespace ONNX_LIGHT_NAMESPACE {
namespace Test {

static GraphProto ParseGraph(const char *input) {
  GraphProto graph;
  OnnxParser parser(input);
  auto status = parser.Parse(graph);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(parser.EndOfInput()) << "Extra unparsed input unexpected.";
  return graph;
}

// Helper: parse an ONNX text model, optionally inline functions, and return
// the result via the model out-parameter.
//
// Note: checker::check_model and shape_inference::InferShapes are omitted here
// because the corresponding source files are not yet compiled into onnx-light.
static void InlineFunctions(ModelProto &model, const char *input,
                            const inliner::FunctionIdSet *to_inline = nullptr,
                            const ISchemaRegistry *schema_registry = nullptr) {
  auto status = OnnxParser::Parse(model, input);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();

  if (schema_registry != nullptr)
    inliner::InlineSelectedFunctions(model, *to_inline, schema_registry);
  else if (to_inline != nullptr)
    inliner::InlineSelectedFunctions(model, *to_inline);
  else
    inliner::InlineLocalFunctions(model, true);
}

TEST(FunctionInliner, BasicTest) {
  const char *code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 10, "local" : 1 ]>
  agraph (float[N, 128] X, float[128,10] W, float[10] B) => (float[N, 10] C)
  {
    T = local.foo (X, W, B)
    C = local.square(T)
  }

  <opset_import: [ "" : 10 ], domain: "local", doc_string: "Function foo.">
  foo (x, w, b) => (c) {
    T = MatMul(x, w)
    S = Add(T, b)
    c = Softmax(S)
  }

  <opset_import: [ "" : 10 ], domain: "local", doc_string: "Function square.">
  square (x) => (y) {
    y = Mul (x, x)
  }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code);
  auto num_nodes = model.ref_graph().ref_node().size();
  ASSERT_EQ(num_nodes, 4U);
  auto num_functions = model.ref_functions().size();
  ASSERT_EQ(num_functions, 0U);
}

TEST(FunctionInliner, StableMathFunctionVersions) {
  RegisterAllOnnxOperatorSchemas();
  struct FindOp : internal::Visitor {
    explicit FindOp(const char *op_type_) : op_type(op_type_) {}
    bool ProcessNode(const NodeProto &node) override {
      found |= node.op_type() == op_type;
      return !found;
    }
    const char *op_type;
    bool found = false;
  };
  struct {
    const char *name;
    int since_version;
    int legacy_opset;
    const char *primitive;
  } cases[] = {{"Softplus", 22, 18, "Log1p"}, {"Elu", 22, 18, "Expm1"},
               {"Selu", 22, 18, "Expm1"},     {"Celu", 28, 22, "Expm1"},
               {"Mish", 22, 22, "Log1p"},     {"ReduceLogSumExp", 28, 28, "Log1p"}};
  for (const auto &[name, since_version, legacy_opset, primitive] : cases) {
    SCOPED_TRACE(name);
    const auto *schema = OpSchemaRegistry::Schema(name, 29);
    ASSERT_NE(schema, nullptr);
    EXPECT_EQ(schema->SinceVersion(), since_version);
    for (int version : {28, 29}) {
      SCOPED_TRACE(version);
      const auto *body = schema->GetFunction(version, false);
      ASSERT_NE(body, nullptr);
      ASSERT_EQ(body->opset_import_size(), 1);
      EXPECT_EQ(body->opset_import(0).version(), version == 29 ? 29 : legacy_opset);
      FindOp finder(primitive);
      finder.VisitFunction(*body);
      EXPECT_EQ(finder.found, version == 29);
      checker::CheckerContext context;
      context.set_ir_version(13);
      checker::LexicalScopeContext lexical_scope;
      EXPECT_NO_THROW(checker::check_function(*body, context, lexical_scope));
    }
  }
  const auto light = onnx_op::reduction::GetAllOnnxOpReductionSchemasWithHistory("ReduceLogSumExp");
  ASSERT_FALSE(light.empty());
  EXPECT_EQ(light.front().since_version(), 28);
  EXPECT_TRUE(light.front().has_function_implementation());
}

TEST(FunctionInliner, BindsSchemaDefaultsAndPreservesExplicitAttributes) {
  RegisterAllOnnxOperatorSchemas();
  const auto selected = inliner::FunctionIdSet::Create({{"", "Elu"}, {"", "ReduceLogSumExp"}});
  const char *code = R"ONNX(
    <ir_version: 13, opset_import: [ "" : 29 ]>
    agraph (float[2] X) => (float[2] A, float[2] B, float[1] C, float D)
    {
      A = Elu(X)
      B = Elu <alpha = 0.0> (X)
      C = ReduceLogSumExp(X)
      D = ReduceLogSumExp <keepdims = 0> (X)
    }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code, selected.get(), OpSchemaRegistry::Instance());
  EXPECT_NO_THROW(checker::check_model(model));
  std::vector<float> alphas;
  std::vector<int64_t> keepdims;
  for (const auto &node : model.graph().node()) {
    EXPECT_NE(node.op_type(), "Elu");
    EXPECT_NE(node.op_type(), "ReduceLogSumExp");
    bool has_keepdims = false;
    bool has_noop = false;
    for (const auto &attr : node.attribute()) {
      EXPECT_TRUE(attr.ref_attr_name().empty());
      if (node.op_type() == "Constant" && attr.name() == "value_float") {
        alphas.push_back(attr.f());
      }
      if (node.op_type() == "ReduceSum" && attr.name() == "keepdims") {
        has_keepdims = true;
        keepdims.push_back(attr.i());
      }
      if (node.op_type() == "ReduceSum" && attr.name() == "noop_with_empty_axes") {
        has_noop = true;
        EXPECT_EQ(attr.i(), 0);
      }
    }
    if (node.op_type() == "ReduceSum") {
      EXPECT_TRUE(has_keepdims);
      EXPECT_TRUE(has_noop);
    }
  }
  EXPECT_EQ(alphas, (std::vector<float>{1.0f, 0.0f}));
  EXPECT_EQ(keepdims, (std::vector<int64_t>{1, 1, 0, 0}));
}

TEST(FunctionInliner, PreservesContextDependentCallsWithoutCompleteInputTypes) {
  RegisterAllOnnxOperatorSchemas();
  const auto selected = inliner::FunctionIdSet::Create({{"", "MeanVarianceNormalization"}});
  for (const int opset : {13, 18}) {
    for (const int annotation : {0, 1, 2, 3, 4}) {
      SCOPED_TRACE(opset);
      SCOPED_TRACE(annotation);
      ModelProto model;
      model.add_opset("", opset);
      model.add_opset("local", 1);
      auto &graph = *model.mutable_graph();
      graph.set_name("partial_types");
      graph.add_input()->set_name("X");
      auto &producer = *graph.add_node();
      producer.set_domain("local");
      producer.set_op_type("Producer");
      producer.add_input("X");
      producer.add_output("intermediate");
      if (annotation != 0) {
        auto &value = *graph.add_value_info();
        value.set_name("intermediate");
        if (annotation >= 2) {
          auto &type = *value.mutable_type()->mutable_tensor_type();
          type.mutable_shape()->add_dim()->set_dim_value(2);
          if (annotation >= 3)
            type.set_elem_type(annotation == 3 ? TensorProto::UNDEFINED : TensorProto::FLOAT);
        }
      }
      auto &node = *graph.add_node();
      node.set_op_type("MeanVarianceNormalization");
      node.add_input("intermediate");
      node.add_output("Y");
      graph.add_output()->set_name("Y");
      const auto original = graph.SerializeAsString();
      ASSERT_NO_THROW(
          inliner::InlineSelectedFunctions(model, *selected, OpSchemaRegistry::Instance()));
      if (annotation == 4) {
        EXPECT_GT(graph.node_size(), 2);
        EXPECT_TRUE(std::none_of(graph.node().begin(), graph.node().end(), [](const auto &item) {
          return item.op_type() == "MeanVarianceNormalization";
        }));
      } else {
        EXPECT_EQ(graph.SerializeAsString(), original);
      }
    }
  }
}

TEST(FunctionInliner, ContextDependentCallsAllowOnlyOmittedOptionalInputs) {
  RegisterAllOnnxOperatorSchemas();
  const auto selected = inliner::FunctionIdSet::Create({{"", "CausalConvWithState"}});
  for (const int scenario : {0, 1, 2}) {
    SCOPED_TRACE(scenario);
    ModelProto model;
    model.add_opset("", 29);
    auto &graph = *model.mutable_graph();
    for (const std::string name : {"X", "W", "P"}) {
      auto *input = graph.add_input();
      input->set_name(name);
      auto *tensor = input->mutable_type()->mutable_tensor_type();
      tensor->set_elem_type(TensorProto::FLOAT);
      for (const int64_t dim : {int64_t{1}, int64_t{1}, name == "P" ? int64_t{1} : int64_t{2}})
        tensor->mutable_shape()->add_dim()->set_dim_value(dim);
    }
    auto *node = graph.add_node();
    node->set_op_type("CausalConvWithState");
    node->add_input(scenario == 1 ? "" : "X");
    node->add_input("W");
    node->add_input("");
    node->add_input(scenario == 2 ? "untyped" : "P");
    node->add_output("Y");
    node->add_output("S");
    const auto original = graph.SerializeAsString();
    inliner::InlineSelectedFunctions(model, *selected, OpSchemaRegistry::Instance());
    if (scenario == 0) {
      EXPECT_GT(graph.node_size(), 1);
    } else {
      EXPECT_EQ(graph.SerializeAsString(), original);
    }
  }
}

TEST(FunctionInliner, PreservesUnresolvedMeanVarianceNormalizationAxes) {
  RegisterAllOnnxOperatorSchemas();
  const auto selected = inliner::FunctionIdSet::Create({{"", "MeanVarianceNormalization"}});
  ModelProto model;
  model.add_opset("", 18);
  model.add_opset("local", 1);
  auto *graph_input = model.mutable_graph()->add_input();
  graph_input->set_name("x");
  graph_input->mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  auto &function = *model.add_functions();
  function.set_domain("local");
  function.set_name("normalize");
  function.add_opset_import()->set_version(18);
  function.add_input("x");
  function.add_output("y");
  function.add_attribute("axes");
  auto &input_type = *function.add_value_info();
  input_type.set_name("x");
  input_type.mutable_type()->mutable_tensor_type()->set_elem_type(TensorProto::FLOAT);
  auto &node = *function.add_node();
  node.set_op_type("MeanVarianceNormalization");
  node.add_input("x");
  node.add_output("y");
  auto &axes = *node.add_attribute();
  axes.set_name("axes");
  axes.set_ref_attr_name("axes");
  axes.set_type(AttributeProto::INTS);

  inliner::InlineSelectedFunctions(model, *selected, OpSchemaRegistry::Instance());

  ASSERT_EQ(model.functions_size(), 1);
  ASSERT_EQ(model.functions(0).node_size(), 1);
  EXPECT_EQ(model.functions(0).node(0).op_type(), "MeanVarianceNormalization");
  ASSERT_EQ(model.functions(0).node(0).attribute_size(), 1);
  EXPECT_EQ(model.functions(0).node(0).attribute(0).ref_attr_name(), "axes");
}

TEST(FunctionInliner, ContextDependentCallsUseRetainedFunctionTypes) {
  RegisterAllOnnxOperatorSchemas();
  const auto selected = inliner::FunctionIdSet::Create({{"", "MeanVarianceNormalization"}});
  for (int opset : {13, 18}) {
    for (int dtype : {TensorProto::FLOAT, TensorProto::DOUBLE}) {
      for (int annotation = 0; annotation < 3; ++annotation) {
        SCOPED_TRACE(opset);
        SCOPED_TRACE(dtype);
        SCOPED_TRACE(annotation);
        ModelProto model;
        auto status = OnnxParser::Parse(model, R"ONNX(
          <ir_version: 10, opset_import: [ "" : 18, "local" : 1 ]>
          main (double[1,1,2,2] x, float[1,1,2,2] actual) => (float[1,1,2,2] result) {
            result = local.normalize(actual)
          }
          <opset_import: [ "" : 18 ], domain: "local">
          normalize (x) => (y) <float[1,1,2,2] x> {
            y = MeanVarianceNormalization(x)
          }
        )ONNX");
        ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
        model.ref_opset_import()[0].set_version(opset);
        auto &graph = *model.mutable_graph();
        graph.mutable_input(0)->mutable_type()->mutable_tensor_type()->set_elem_type(
            dtype == TensorProto::FLOAT ? TensorProto::DOUBLE : TensorProto::FLOAT);
        graph.mutable_input(1)->mutable_type()->mutable_tensor_type()->set_elem_type(dtype);
        graph.mutable_output(0)->mutable_type()->mutable_tensor_type()->set_elem_type(dtype);
        auto &function = model.ref_functions()[0];
        function.ref_opset_import()[0].set_version(opset);
        if (annotation == 0)
          function.clear_value_info();
        else
          function.mutable_value_info(0)->mutable_type()->mutable_tensor_type()->set_elem_type(
              annotation == 1 ? TensorProto::UNDEFINED : dtype);
        const auto original = function.SerializeAsString();

        inliner::InlineSelectedFunctions(model, *selected, OpSchemaRegistry::Instance());

        ASSERT_EQ(model.functions_size(), 1);
        const auto &retained = model.functions(0);
        if (annotation != 2) {
          EXPECT_EQ(retained.SerializeAsString(), original);
        } else {
          ASSERT_GT(retained.node_size(), 1);
          const auto &last = retained.node(retained.node_size() - 1);
          EXPECT_EQ(last.op_type(), "Cast");
          EXPECT_EQ(last.output(0), "y");
          ASSERT_EQ(last.attribute_size(), 1);
          EXPECT_EQ(last.attribute(0).name(), "to");
          EXPECT_EQ(last.attribute(0).i(), dtype);
          ASSERT_NO_THROW(checker::check_model(model, true));
        }
      }
    }
  }
}

TEST(FunctionInliner, SubgraphCapturesUseTheirEnclosingFunctionTypes) {
  RegisterAllOnnxOperatorSchemas();
  const auto selected = inliner::FunctionIdSet::Create({{"", "MeanVarianceNormalization"}});
  for (bool typed : {false, true}) {
    ModelProto model;
    auto status = OnnxParser::Parse(model, R"ONNX(
      <ir_version: 10, opset_import: [ "" : 18, "local" : 1 ]>
      main (double[1,1,2,2] x, float[1,1,2,2] actual, bool cond) => (float[1,1,2,2] result) {
        result = local.normalize(actual, cond)
      }
      <opset_import: [ "" : 18 ], domain: "local">
      normalize (x, cond) => (y) <float[1,1,2,2] x, bool cond> {
        y = If(cond) <
          then_branch = then_graph () => (float[1,1,2,2] out) {
            out = MeanVarianceNormalization(x)
          },
          else_branch = else_graph () => (float[1,1,2,2] out) {
            out = MeanVarianceNormalization(x)
          }
        >
      }
    )ONNX");
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    if (!typed)
      model.ref_functions()[0].ref_value_info().erase(
          model.ref_functions()[0].ref_value_info().begin());

    inliner::InlineSelectedFunctions(model, *selected, OpSchemaRegistry::Instance());

    ASSERT_EQ(model.functions_size(), 1);
    const auto &conditional = model.functions(0).node(0);
    ASSERT_EQ(conditional.attribute_size(), 2);
    for (const auto &attribute : conditional.attribute()) {
      const auto &body = attribute.g();
      ASSERT_GE(body.node_size(), 1);
      const auto &last = body.node(body.node_size() - 1);
      if (typed) {
        EXPECT_EQ(last.op_type(), "Cast");
        ASSERT_EQ(last.attribute_size(), 1);
        EXPECT_EQ(last.attribute(0).i(), TensorProto::FLOAT);
      } else {
        EXPECT_EQ(body.node_size(), 1);
        EXPECT_EQ(last.op_type(), "MeanVarianceNormalization");
      }
    }
    ASSERT_NO_THROW(checker::check_model(model, true));
  }
}

TEST(FunctionInliner, UnknownSubgraphDefinitionsDoNotUseOuterAnnotations) {
  RegisterAllOnnxOperatorSchemas();
  const auto selected = inliner::FunctionIdSet::Create({{"", "MeanVarianceNormalization"}});
  for (bool typed : {false, true}) {
    ModelProto model;
    auto status = OnnxParser::Parse(model, R"ONNX(
      <ir_version: 10, opset_import: [ "" : 18 ]>
      main (double[1,1,2,2] x, float[1,1,2,2] actual, bool cond) => (float[1,1,2,2] result) {
        result = If(cond) <
          then_branch = then_graph () => (float[1,1,2,2] out) <float[1,1,2,2] x> {
            x = Identity(actual)
            out = MeanVarianceNormalization(x)
          },
          else_branch = else_graph () => (float[1,1,2,2] out) {
            out = Identity(actual)
          }
        >
      }
    )ONNX");
    ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
    if (!typed)
      model.mutable_graph()->mutable_node(0)->mutable_attribute(0)->mutable_g()->clear_value_info();

    inliner::InlineSelectedFunctions(model, *selected, OpSchemaRegistry::Instance());

    const auto &branch = model.graph().node(0).attribute(0).g();
    ASSERT_GE(branch.node_size(), 2);
    const auto &last = branch.node(branch.node_size() - 1);
    if (typed) {
      EXPECT_EQ(last.op_type(), "Cast");
      ASSERT_EQ(last.attribute_size(), 1);
      EXPECT_EQ(last.attribute(0).i(), TensorProto::FLOAT);
    } else {
      EXPECT_EQ(branch.node_size(), 2);
      EXPECT_EQ(last.op_type(), "MeanVarianceNormalization");
    }
  }
}

// Test that inlining processes subgraphs.
TEST(FunctionInliner, SubgraphTest) {
  const char *code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 10, "local" : 1 ]>
  agraph (bool cond, float[N] X) => (float[N] Y)
  {
    Y = If (cond) <
      then_branch = then_graph () => (y) {
          y = local.square (X)
      },
      else_branch = else_graph () => (y) {
          y = local.square (X)
      }
    >
  }

  <opset_import: [ "" : 10 ], domain: "local", doc_string: "Function square.">
  square (x) => (y) {
    y = Mul (x, x)
  }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code);
  const auto &if_node = model.ref_graph().ref_node()[0];
  const auto &graph1 = if_node.ref_attribute()[0].ref_g();
  ASSERT_EQ(graph1.ref_node()[0].ref_op_type(), "Mul");
  const auto &graph2 = if_node.ref_attribute()[1].ref_g();
  ASSERT_EQ(graph2.ref_node()[0].ref_op_type(), "Mul");
  auto num_functions = model.ref_functions().size();
  ASSERT_EQ(num_functions, 0U);
}

TEST(FunctionInliner, Nested) {
  const char *code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
  agraph (float[N] X) => (float[N] Y)
  {
    Y = local.foo (X)
  }

  <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
  foo (x) => (y) {
    temp = Add(x, x)
    y = local.bar(temp)
  }

  <opset_import: [ "" : 17 ], domain: "local">
  bar (x) => (y) {
    y = Mul (x, x)
  }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code);
  auto num_nodes = model.ref_graph().ref_node().size();
  ASSERT_EQ(num_nodes, 2U);
  auto num_functions = model.ref_functions().size();
  ASSERT_EQ(num_functions, 0U);
}

TEST(FunctionInliner, Renaming) {
  const char *code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
  agraph (float[N] X) => (float[N] Y)
  {
    temp = local.foo (X)
    temp__1 = Mul (temp, temp)
    Y = Abs (temp__1)
  }

  <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
  foo (x) => (y) {
    temp = Add(x, x)
    y = Neg (temp)
  }
  )ONNX";

  ModelProto model;
  // Check that renaming handles accidental collision of names: when "temp" in "foo"
  // is inlined, it will be renamed into something distinct from "temp" and "temp__1"
  // as both these names occur in the main graph.
  InlineFunctions(model, code);
  // Verify no duplicate output names exist after inlining.
  std::unordered_set<std::string> output_names;
  for (const auto &node : model.ref_graph().ref_node()) {
    for (const auto &out : node.ref_output()) {
      if (!out.empty()) {
        ASSERT_TRUE(output_names.insert(out).second) << "Duplicate output name: " << out;
      }
    }
  }
}

TEST(FunctionInliner, ValueInfoPropagation) {
  const char *code = R"ONNX(
  <ir_version: 10, opset_import: [ "" : 17, "local" : 1 ]>
  agraph (float[N] X) => (float[N] Y)
  {
    result = local.foo (X)
    Y = Abs (result)
  }

  <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
  foo (x) => (y)
  <float[N] temp> {
    temp = Add(x, x)
    y = Neg (temp)
  }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code);
  // Check that valueinfo is propagated from function to main graph.
  const auto &graph = model.ref_graph();
  const std::string temp_new_name = graph.ref_node()[0].ref_output()[0];
  const auto &valueinfos = graph.ref_value_info();
  for (const auto &valueinfo : valueinfos) {
    if (valueinfo.ref_name() == temp_new_name) {
      ASSERT_TRUE(valueinfo.has_type());
      ASSERT_TRUE(valueinfo.ref_type().has_tensor_type());
      ASSERT_TRUE(valueinfo.ref_type().ref_tensor_type().has_shape());
      ASSERT_EQ(valueinfo.ref_type().ref_tensor_type().ref_shape().ref_dim().size(), 1U);
      return;
    }
  }
  ASSERT_TRUE(false) << "ValueInfo not found";
}

TEST(FunctionInliner, TwoCallsToSameFunction) {
  const char *code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
  agraph (float[N] X) => (float[N] Y)
  {
    temp = local.foo (X)
    Y = local.foo (temp)
  }

  <opset_import: [ "" : 17, "local" : 1 ], domain: "local">
  foo (x) => (y) {
    temp = Add(x, x)
    y = Neg (temp)
  }
  )ONNX";

  ModelProto model;
  // The call below will check that multiple assignments to same name does not happen
  // after inlining two calls to same function.
  InlineFunctions(model, code);
  // Verify no duplicate output names exist after inlining.
  std::unordered_set<std::string> output_names;
  for (const auto &node : model.ref_graph().ref_node()) {
    for (const auto &out : node.ref_output()) {
      if (!out.empty()) {
        ASSERT_TRUE(output_names.insert(out).second) << "Duplicate output name: " << out;
      }
    }
  }
}

TEST(FunctionInliner, OpsetMismatch) {
  const char *code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
  agraph (float[N] X) => (float[N] Y)
  {
    temp = local.foo (X)
    Y = local.bar (temp)
  }

  <opset_import: [ "" : 18], domain: "local">
  foo (x) => (y) {
    y = Add(x, x)
  }

  <opset_import: [ "" : 17], domain: "local">
  bar (x) => (y) {
    y = Add(x, x)
  }
  )ONNX";

  ModelProto model;
  InlineFunctions(model, code);

  // Both foo and bar must be inlined.
  // foo uses opset 18 which mismatches model's opset 17 for "", but InlineLocalFunctions
  // with convert_version=true will still inline it since it only needs standard ONNX domain.
  const auto &first_node = model.ref_graph().ref_node()[0];
  ASSERT_EQ(first_node.ref_op_type(), "Add");

  const auto &second_node = model.ref_graph().ref_node()[1];
  ASSERT_EQ(second_node.ref_op_type(), "Add");

  ASSERT_EQ(model.ref_functions().size(), 0U);
}

TEST(FunctionInliner, SelectiveInlining) {
  const char *code = R"ONNX(
  <ir_version: 8, opset_import: [ "" : 17, "local" : 1 ]>
  agraph (float[N] X) => (float[N] Y)
  {
    temp = local.foo (X)
    Y = local.bar (temp)
  }

  <opset_import: [ "" : 17], domain: "local">
  foo (x) => (y) {
    y = Add(x, x)
  }

  <opset_import: [ "" : 17, "local" : 1], domain: "local">
  bar (x) => (y) {
    y = local.foo(x)
  }
  )ONNX";

  ModelProto model;
  inliner::FunctionIdVector to_inline = {{"local", "foo"}};
  auto to_inline_set = inliner::FunctionIdSet::Create(std::move(to_inline));
  InlineFunctions(model, code, to_inline_set.get());

  // The first node's call, to foo, must be inlined.
  const auto &first_node = model.ref_graph().ref_node()[0];
  ASSERT_EQ(first_node.ref_op_type(), "Add");

  // The second node's call, to bar, must not be inlined.
  const auto &second_node = model.ref_graph().ref_node()[1];
  ASSERT_EQ(second_node.ref_op_type(), "bar");

  // foo will be removed, bar will remain, in model.functions()
  ASSERT_EQ(model.ref_functions().size(), 1U);

  const auto &bar_node = model.ref_functions()[0].ref_node()[0];
  // Check that it is a call to Add, due to inlining the call to foo in bar.
  ASSERT_EQ(bar_node.ref_op_type(), "Add");
}

TEST(FunctionBuilder, AddMultipleAttributes) {
  FunctionProto function;
  const std::vector<int64_t> kernel_shape{2, 3};
  FunctionBuilder(function).Add("Y = MaxPool(X)", "ceil_mode", 1, "kernel_shape", kernel_shape);

  ASSERT_EQ(function.ref_node().size(), 1U);
  const auto &attributes = function.ref_node()[0].ref_attribute();
  ASSERT_EQ(attributes.size(), 2U);
  EXPECT_EQ(attributes[0].ref_name(), "ceil_mode");
  EXPECT_EQ(attributes[0].ref_i(), 1);
  EXPECT_EQ(attributes[1].ref_name(), "kernel_shape");
  const auto &dims = attributes[1].ref_ints();
  ASSERT_EQ(dims.size(), kernel_shape.size());
  EXPECT_TRUE(std::equal(dims.begin(), dims.end(), kernel_shape.begin()));
}

TEST(FunctionBuilder, AddInlinedCallBasic) {
  auto graph = ParseGraph(R"ONNX(
  test_graph (float x) => (float y) <float const_val = {2.0}> {
    y = Add(x, const_val)
  }
  )ONNX");

  FunctionProto function;
  FunctionBuilder builder(function);

  builder.AddInlinedCall({"result"}, graph, {"input_x"}, "test");

  ASSERT_EQ(function.ref_node().size(), 2U);

  ASSERT_EQ(function.ref_node()[0].ref_op_type(), "Constant");
  ASSERT_EQ(function.ref_node()[0].ref_output().size(), 1U);
  ASSERT_NE(std::string(function.ref_node()[0].ref_output()[0]).find("test"), std::string::npos);

  ASSERT_EQ(function.ref_node()[1].ref_op_type(), "Add");
  ASSERT_EQ(function.ref_node()[1].ref_input().size(), 2U);
  ASSERT_EQ(function.ref_node()[1].ref_output().size(), 1U);
  ASSERT_EQ(function.ref_node()[1].ref_input()[0], "input_x");
  ASSERT_EQ(function.ref_node()[1].ref_output()[0], "result");
}

TEST(Renamer, BasicFunctionality) {
  auto graph = ParseGraph(R"ONNX(
  test_graph (float input, float formal_input) => (float temp_output) {
    temp_output = Identity(formal_input)
  }
  )ONNX");

  inliner::Renamer renamer("test", graph);

  renamer.BindName("formal_input", "actual_input");

  std::string unique_name = renamer.BindToUniqueName("temp");
  ASSERT_NE(unique_name.find("test"), std::string::npos);

  NodeProto node = graph.ref_node()[0];
  renamer.RenameNode(node);

  ASSERT_EQ(node.ref_input()[0], "actual_input");
  ASSERT_NE(node.ref_output()[0].find("test"), std::string::npos);
}

// Tests for GetUsedVars (ComputeInputs).

// A plain node's inputs are all direct input names.
TEST(ComputeInputs, SimpleNode) {
  NodeProto node;
  node.set_op_type("Add");
  *node.add_input() = "x";
  *node.add_input() = "y";
  *node.add_output() = "z";

  auto used = inliner::GetUsedVars(node);
  ASSERT_EQ(used.size(), 2U);
  EXPECT_EQ(used[0], "x");
  EXPECT_EQ(used[1], "y");
}

// Empty (optional) inputs are skipped.
TEST(ComputeInputs, EmptyInputsSkipped) {
  NodeProto node;
  node.set_op_type("Add");
  *node.add_input() = "x";
  *node.add_input() = ""; // optional input, absent
  *node.add_output() = "z";

  auto used = inliner::GetUsedVars(node);
  ASSERT_EQ(used.size(), 1U);
  EXPECT_EQ(used[0], "x");
}

// Node with no inputs returns an empty result.
TEST(ComputeInputs, NoInputs) {
  NodeProto node;
  node.set_op_type("Constant");
  *node.add_output() = "c";

  auto used = inliner::GetUsedVars(node);
  EXPECT_TRUE(used.empty());
}

// A node with a subgraph attribute (e.g. If): variables from the outer scope
// that are referenced inside the subgraph are included; variables defined
// locally inside the subgraph are not.
TEST(ComputeInputs, SubgraphImplicitInputs) {
  // Build an If node whose then-branch references outer var "X".
  const char *model_text = R"ONNX(
<ir_version: 8, opset_import: [ "" : 17 ]>
agraph (bool cond, float[N] X) => (float[N] Y)
{
  Y = If (cond) <
    then_branch = then_graph () => (y) {
        y = Abs (X)
    },
    else_branch = else_graph () => (y) {
        y = Abs (X)
    }
  >
}
)ONNX";

  ModelProto model;
  auto status = OnnxParser::Parse(model, model_text);
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();

  // The If node is the only node in the graph.
  const NodeProto &if_node = model.ref_graph().ref_node()[0];
  ASSERT_EQ(if_node.ref_op_type(), "If");

  auto used = inliner::GetUsedVars(if_node);

  // "cond" is the direct input; "X" is an implicit input referenced in the
  // subgraph bodies.
  EXPECT_NE(std::find(used.begin(), used.end(), "cond"), used.end());
  EXPECT_NE(std::find(used.begin(), used.end(), "X"), used.end());
}

// Variables produced (defined) inside a subgraph are NOT treated as inputs.
TEST(ComputeInputs, SubgraphLocalVarsNotIncluded) {
  // Build an If node whose branches use only locally-defined intermediates.
  const char *model_text = R"ONNX(
<ir_version: 8, opset_import: [ "" : 17 ]>
agraph (bool cond, float[N] X) => (float[N] Y)
{
  Y = If (cond) <
    then_branch = then_graph () => (y) {
        tmp = Abs (X)
        y = Neg (tmp)
    },
    else_branch = else_graph () => (y) {
        tmp = Abs (X)
        y = Neg (tmp)
    }
  >
}
)ONNX";

  ModelProto model;
  auto status = OnnxParser::Parse(model, model_text);
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();

  const NodeProto &if_node = model.ref_graph().ref_node()[0];
  auto used = inliner::GetUsedVars(if_node);

  // "tmp" is produced inside the subgraph, so it must not appear in used vars.
  EXPECT_EQ(std::find(used.begin(), used.end(), "tmp"), used.end());
  // "cond" and "X" are outer-scope; they must appear.
  EXPECT_NE(std::find(used.begin(), used.end(), "cond"), used.end());
  EXPECT_NE(std::find(used.begin(), used.end(), "X"), used.end());
}

} // namespace Test
} // namespace ONNX_LIGHT_NAMESPACE
