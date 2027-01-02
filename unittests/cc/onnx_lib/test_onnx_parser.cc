#include "onnx.h"
#include "onnx_lib/common/assertions.h"
#include "onnx_manipulations/parser.h"
#include "onnx_manipulations/printer.h"
#include <bit>
#include <clocale>
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <locale>
#include <sstream>
#include <string_view>
#include <type_traits>

using namespace ONNX_LIGHT_NAMESPACE;

namespace {

class LocaleGuard {
public:
  explicit LocaleGuard(int category = LC_NUMERIC) : category_(category) {
    const char *loc = std::setlocale(category_, nullptr);
    saved_ = loc ? loc : "C";
  }

  ~LocaleGuard() { std::setlocale(category_, saved_.c_str()); }

  LocaleGuard(const LocaleGuard &) = delete;
  LocaleGuard &operator=(const LocaleGuard &) = delete;

private:
  int category_;
  std::string saved_;
};

class CommaDecimalPoint : public std::numpunct<char> {
protected:
  char do_decimal_point() const override { return ','; }
};

class CppLocaleGuard {
public:
  explicit CppLocaleGuard(const std::locale &locale) : saved_(std::locale::global(locale)) {}
  ~CppLocaleGuard() { std::locale::global(saved_); }

  CppLocaleGuard(const CppLocaleGuard &) = delete;
  CppLocaleGuard &operator=(const CppLocaleGuard &) = delete;

private:
  std::locale saved_;
};

// Parse a single ONNX-text-format entity and assert the parse succeeded and
// the entire input was consumed.
template <typename T> static void ParseIt(T &parsedData, std::string_view input) {
  OnnxParser parser(input);
  auto status = parser.Parse(parsedData);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(parser.EndOfInput()) << "Extra unparsed input unexpected.";
}

template <typename T> static void ExpectParseFailure(T &result, std::string_view input) {
  auto status = OnnxParser::Parse(result, input);
  EXPECT_FALSE(status.IsOK());
}

} // namespace

// parser.cc tests
// ===========================================================================

TEST(onnx_defs, Parser_PrinterRoundTripsIncompleteTypes) {
  TypeProto tensor;
  ParseIt(tensor, "undefined[N]");
  ASSERT_TRUE(tensor.has_tensor_type());
  EXPECT_FALSE(tensor.tensor_type().has_elem_type());
  ASSERT_EQ(tensor.tensor_type().shape().dim_size(), 1);

  TypeProto sparse;
  ParseIt(sparse, "sparse_tensor(undefined[])");
  ASSERT_TRUE(sparse.has_sparse_tensor_type());
  EXPECT_FALSE(sparse.sparse_tensor_type().has_elem_type());
  EXPECT_FALSE(sparse.sparse_tensor_type().has_shape());

  TypeProto type;
  ParseIt(type, "seq(optional(map(undefined,)))");
  const auto &map = type.sequence_type().elem_type().optional_type().elem_type().map_type();
  EXPECT_EQ(map.key_type(), TypeProto_Map{}.key_type());
  EXPECT_FALSE(map.has_value_type());
  std::ostringstream text;
  text << type;
  EXPECT_EQ(text.str(), "seq(optional(map(undefined, )))");
  ParseIt(type, "seq()");
  EXPECT_FALSE(type.sequence_type().has_elem_type());
  ParseIt(type, "optional()");
  EXPECT_FALSE(type.optional_type().has_elem_type());

  GraphProto graph;
  ParseIt(graph, "g(undefined) => (undefined x) {}");
  ASSERT_EQ(graph.input_size(), 1);
  ASSERT_EQ(graph.output_size(), 1);
  const auto &named = graph.input(0);
  const auto &typed = graph.output(0);
  EXPECT_EQ(named.name().sv(), "undefined");
  EXPECT_FALSE(named.has_type());
  ASSERT_TRUE(typed.type().has_tensor_type());
  EXPECT_FALSE(typed.type().tensor_type().has_elem_type());

  AttributeProto attr;
  ParseIt(attr, "body = undefined() => () {}");
  ASSERT_TRUE(attr.has_g());
  EXPECT_EQ(attr.g().name().sv(), "undefined");
}

TEST(onnx_defs, Parser_PrinterRoundTripsQuotedNames) {
  NodeProto node;
  ParseIt(node, R"(y = "my.domain v1"."op.name":"v:2" <"attr name" = @"ref name"> (x))");
  EXPECT_EQ(node.domain().sv(), "my.domain v1");
  EXPECT_EQ(node.op_type().sv(), "op.name");
  EXPECT_EQ(node.overload().sv(), "v:2");
  ASSERT_EQ(node.attribute_size(), 1);
  EXPECT_EQ(node.attribute(0).name().sv(), "attr name");
  EXPECT_EQ(node.attribute(0).ref_attr_name().sv(), "ref name");
  EXPECT_EQ(node.attribute(0).type(), AttributeProto::UNDEFINED);

  std::ostringstream text;
  text << node;
  NodeProto roundtrip;
  ParseIt(roundtrip, text.str());
  ASSERT_EQ(roundtrip.attribute_size(), 1);
  EXPECT_EQ(roundtrip.domain().sv(), node.domain().sv());
  EXPECT_EQ(roundtrip.op_type().sv(), node.op_type().sv());
  EXPECT_EQ(roundtrip.overload().sv(), node.overload().sv());
  EXPECT_EQ(roundtrip.attribute(0).name().sv(), node.attribute(0).name().sv());
  EXPECT_EQ(roundtrip.attribute(0).ref_attr_name().sv(), node.attribute(0).ref_attr_name().sv());

  FunctionProto fn;
  ParseIt(fn, R"(f <"attr name"> (x) => (y) { y = Identity(x) })");
  std::ostringstream fn_text;
  fn_text << fn;
  FunctionProto roundtrip_fn;
  ParseIt(roundtrip_fn, fn_text.str());
  ASSERT_EQ(roundtrip_fn.attribute_size(), 1);
  EXPECT_EQ(roundtrip_fn.attribute(0).sv(), "attr name");
}

TEST(onnx_defs, Parser_PrinterRoundTripsOpaqueTypeAndInfersAttributeType) {
  TypeProto opaque;
  ParseIt(opaque, R"(opaque("domain name", type.name))");
  std::ostringstream text;
  text << opaque;
  EXPECT_EQ(text.str(), R"(opaque("domain name",type.name))");
  ParseIt(opaque, R"(opaque("domain name",))");
  EXPECT_EQ(opaque.opaque_type().domain().sv(), "domain name");
  EXPECT_FALSE(opaque.opaque_type().has_name());

  AttributeProto attr;
  attr.set_name("legacy attr");
  attr.set_i(0);
  std::ostringstream attr_text;
  attr_text << attr;
  AttributeProto parsed;
  ParseIt(parsed, attr_text.str());
  EXPECT_EQ(parsed.name().sv(), "legacy attr");
  EXPECT_EQ(parsed.type(), AttributeProto::INT);
  EXPECT_EQ(parsed.i(), 0);
}

TEST(onnx_defs, Parser_TypeProto_Scalar) {
  TypeProto type;
  ParseIt(type, "float");
  EXPECT_TRUE(type.has_tensor_type());
  EXPECT_EQ(static_cast<int32_t>(type.ref_tensor_type().ref_elem_type()),
            static_cast<int32_t>(TensorProto::DataType::FLOAT));
  EXPECT_TRUE(type.ref_tensor_type().has_shape());
  EXPECT_EQ(type.ref_tensor_type().ref_shape().ref_dim().size(), 0u);
}

TEST(onnx_defs, Parser_TypeProto_1D_Symbolic) {
  TypeProto type;
  ParseIt(type, "float[N]");
  EXPECT_TRUE(type.has_tensor_type());
  EXPECT_TRUE(type.ref_tensor_type().has_shape());
  ASSERT_EQ(type.ref_tensor_type().ref_shape().ref_dim().size(), 1u);
  EXPECT_EQ(type.ref_tensor_type().ref_shape().ref_dim()[0].ref_dim_param(), "N");
}

TEST(onnx_defs, Parser_TypeProto_1D_Value) {
  TypeProto type;
  ParseIt(type, "int64[3]");
  EXPECT_TRUE(type.has_tensor_type());
  EXPECT_EQ(static_cast<int32_t>(type.ref_tensor_type().ref_elem_type()),
            static_cast<int32_t>(TensorProto::DataType::INT64));
  ASSERT_EQ(type.ref_tensor_type().ref_shape().ref_dim().size(), 1u);
  EXPECT_TRUE(type.ref_tensor_type().ref_shape().ref_dim()[0].has_dim_value());
  EXPECT_EQ(type.ref_tensor_type().ref_shape().ref_dim()[0].ref_dim_value(), int64_t{3});
}

TEST(onnx_defs, Parser_TypeProto_UnknownRank) {
  TypeProto type;
  ParseIt(type, "float[]");
  EXPECT_TRUE(type.has_tensor_type());
  EXPECT_FALSE(type.ref_tensor_type().has_shape());
}

TEST(onnx_defs, Parser_TypeProto_MultiDim) {
  TypeProto type;
  ParseIt(type, "float[N,M,K]");
  EXPECT_EQ(type.ref_tensor_type().ref_shape().ref_dim().size(), 3u);
}

TEST(onnx_defs, Parser_TypeProto_UnspecifiedDim) {
  TypeProto type;
  ParseIt(type, "float[N,?,K]");
  ASSERT_EQ(type.ref_tensor_type().ref_shape().ref_dim().size(), 3u);
  EXPECT_FALSE(type.ref_tensor_type().ref_shape().ref_dim()[1].has_dim_param());
  EXPECT_FALSE(type.ref_tensor_type().ref_shape().ref_dim()[1].has_dim_value());
}

TEST(onnx_defs, Parser_TypeProto_Sequence) {
  TypeProto type;
  ParseIt(type, "seq(float[])");
  EXPECT_TRUE(type.has_sequence_type());
  const auto &elem = type.ref_sequence_type().ref_elem_type();
  EXPECT_TRUE(elem.has_tensor_type());
  EXPECT_EQ(static_cast<int32_t>(elem.ref_tensor_type().ref_elem_type()),
            static_cast<int32_t>(TensorProto::DataType::FLOAT));
}

TEST(onnx_defs, Parser_TypeProto_Optional) {
  TypeProto type;
  ParseIt(type, "optional(float)");
  EXPECT_TRUE(type.has_optional_type());
  const auto &elem = type.ref_optional_type().ref_elem_type();
  EXPECT_TRUE(elem.has_tensor_type());
}

TEST(onnx_defs, Parser_TypeProto_Map) {
  TypeProto type;
  ParseIt(type, "map(int32, float[N])");
  EXPECT_TRUE(type.has_map_type());
  EXPECT_EQ(type.ref_map_type().ref_key_type(), static_cast<int32_t>(TensorProto::DataType::INT32));
  const auto &valtype = type.ref_map_type().ref_value_type();
  EXPECT_TRUE(valtype.has_tensor_type());
  EXPECT_EQ(static_cast<int32_t>(valtype.ref_tensor_type().ref_elem_type()),
            static_cast<int32_t>(TensorProto::DataType::FLOAT));
  EXPECT_EQ(valtype.ref_tensor_type().ref_shape().ref_dim().size(), 1u);
}

TEST(onnx_defs, Parser_TypeProto_SparseTensor) {
  TypeProto type;
  ParseIt(type, "sparse_tensor(float[1000])");
  EXPECT_TRUE(type.has_sparse_tensor_type());
  EXPECT_EQ(static_cast<int32_t>(type.ref_sparse_tensor_type().ref_elem_type()),
            static_cast<int32_t>(TensorProto::DataType::FLOAT));
  EXPECT_EQ(type.ref_sparse_tensor_type().ref_shape().ref_dim().size(), 1u);
}

TEST(onnx_defs, Parser_TypeProto_Opaque_DomainAndName) {
  TypeProto type;
  ParseIt(type, "opaque(com.microsoft.test, ComplexOpaqueType)");
  ASSERT_TRUE(type.has_opaque_type());
  EXPECT_EQ(type.ref_opaque_type().str_domain(), "com.microsoft.test");
  EXPECT_EQ(type.ref_opaque_type().str_name(), "ComplexOpaqueType");
}

TEST(onnx_defs, Parser_TypeProto_Opaque_NameOnly) {
  TypeProto type;
  ParseIt(type, "opaque(ComplexOpaqueType)");
  ASSERT_TRUE(type.has_opaque_type());
  EXPECT_FALSE(type.ref_opaque_type().has_domain());
  EXPECT_EQ(type.ref_opaque_type().str_name(), "ComplexOpaqueType");
}

TEST(onnx_defs, Parser_TypeProto_Opaque_Empty) {
  TypeProto type;
  ParseIt(type, "opaque()");
  ASSERT_TRUE(type.has_opaque_type());
  EXPECT_FALSE(type.ref_opaque_type().has_domain());
  EXPECT_FALSE(type.ref_opaque_type().has_name());
}

TEST(onnx_defs, Printer_TypeProto_Opaque_RoundTrip) {
  TypeProto type;
  type.ref_opaque_type().set_domain("com.microsoft.test");
  type.ref_opaque_type().set_name("ComplexOpaqueType");

  std::ostringstream oss;
  oss << type;
  EXPECT_EQ(oss.str(), "opaque(com.microsoft.test,ComplexOpaqueType)");

  TypeProto reparsed;
  ParseIt(reparsed, oss.str());
  ASSERT_TRUE(reparsed.has_opaque_type());
  EXPECT_EQ(reparsed.ref_opaque_type().str_domain(), "com.microsoft.test");
  EXPECT_EQ(reparsed.ref_opaque_type().str_name(), "ComplexOpaqueType");
}

TEST(onnx_defs, Parser_TypeProto_QuotedSymbolicDim) {
  TypeProto type;
  ParseIt(type, R"(float["M + N"])");
  ASSERT_EQ(type.ref_tensor_type().ref_shape().ref_dim().size(), 1u);
  EXPECT_TRUE(type.ref_tensor_type().ref_shape().ref_dim()[0].has_dim_param());
  EXPECT_FALSE(type.ref_tensor_type().ref_shape().ref_dim()[0].has_dim_value());
  EXPECT_EQ(type.ref_tensor_type().ref_shape().ref_dim()[0].ref_dim_param(), "M + N");
}

TEST(onnx_defs, Parser_AttributeProto_Int) {
  AttributeProto attr;
  ParseIt(attr, "x = 2");
  EXPECT_EQ(attr.ref_name(), "x");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::INT);
  EXPECT_EQ(attr.ref_i(), int64_t{2});
}

TEST(onnx_defs, Parser_AttributeProto_Float) {
  AttributeProto attr;
  ParseIt(attr, "x = 0.625");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::FLOAT);
  EXPECT_FLOAT_EQ(attr.ref_f(), 0.625f);
}

TEST(onnx_defs, Parser_AttributeProto_FloatFromIntLiteral) {
  AttributeProto attr;
  ParseIt(attr, "x : float = 2");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::FLOAT);
  EXPECT_TRUE(attr.has_f());
  EXPECT_FALSE(attr.has_i());
  EXPECT_FLOAT_EQ(attr.ref_f(), 2.0f);
}

TEST(onnx_defs, Parser_AttributeProto_String) {
  AttributeProto attr;
  ParseIt(attr, R"(x = "astring")");
  EXPECT_EQ(attr.ref_name(), "x");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::STRING);
  EXPECT_EQ(attr.ref_s(), "astring");
}

TEST(onnx_defs, Parser_AttributeProto_Ints) {
  AttributeProto attr;
  ParseIt(attr, "x = [2, 4, 6]");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::INTS);
  ASSERT_EQ(attr.ref_ints().size(), 3u);
  EXPECT_EQ(attr.ref_ints()[0], int64_t{2});
  EXPECT_EQ(attr.ref_ints()[2], int64_t{6});
}

TEST(onnx_defs, Parser_AttributeProto_Floats) {
  AttributeProto attr;
  ParseIt(attr, "x = [0.125, 0.625]");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::FLOATS);
  ASSERT_EQ(attr.ref_floats().size(), 2u);
  EXPECT_FLOAT_EQ(attr.ref_floats()[0], 0.125f);
}

TEST(onnx_defs, Parser_AttributeProto_TypeAnnotatedEmptyInts) {
  AttributeProto attr;
  ParseIt(attr, "x : ints = []");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::INTS);
  EXPECT_EQ(attr.ref_ints().size(), 0u);
}

TEST(onnx_defs, Parser_AttributeProto_Tensor) {
  AttributeProto attr;
  ParseIt(attr, "x = float[3] {2.1, 4.1, 6.1}");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::TENSOR);
  ASSERT_EQ(attr.ref_t().ref_float_data().size(), 3u);
  EXPECT_FLOAT_EQ(attr.ref_t().ref_float_data()[0], 2.1f);
  EXPECT_FLOAT_EQ(attr.ref_t().ref_float_data()[1], 4.1f);
  EXPECT_FLOAT_EQ(attr.ref_t().ref_float_data()[2], 6.1f);
}

TEST(onnx_defs, Parser_AttributeProto_Strings) {
  AttributeProto attr;
  ParseIt(attr, R"(x = ["abc", "def"])");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::STRINGS);
  ASSERT_EQ(attr.ref_strings().size(), 2u);
  EXPECT_EQ(attr.ref_strings()[0], "abc");
  EXPECT_EQ(attr.ref_strings()[1], "def");
}

TEST(onnx_defs, Printer_EmptyStringsAttributeRoundTrip) {
  AttributeProto attr;
  ParseIt(attr, "x: strings = []");
  std::ostringstream text;
  text << attr;
  ASSERT_EQ(text.str(), "x: strings = []");

  AttributeProto parsed;
  ParseIt(parsed, text.str());
  EXPECT_EQ(parsed.type(), AttributeProto::STRINGS);
  EXPECT_EQ(parsed.strings_size(), 0);
}

TEST(onnx_defs, Parser_AttributeProto_RefAttr) {
  AttributeProto attr;
  ParseIt(attr, "x : ints = @xyz");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::INTS);
  EXPECT_EQ(attr.ref_ref_attr_name(), "xyz");
}

TEST(onnx_defs, Parser_AttributeProto_Graph) {
  AttributeProto attr;
  ParseIt(attr, R"ONNX(
body = somegraph (float[N] y, float[N] z) => (float[N] w)
{
    x = foo(y, z)
    w = bar(x, y)
}
)ONNX");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::GRAPH);
  EXPECT_EQ(attr.ref_g().ref_node().size(), 2u);
}

TEST(onnx_defs, Parser_AttributeProto_TypeProto) {
  AttributeProto attr;
  ParseIt(attr, "type = float[3]");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::TYPE_PROTO);
  EXPECT_TRUE(attr.ref_tp().has_tensor_type());
  EXPECT_EQ(static_cast<int32_t>(attr.ref_tp().ref_tensor_type().ref_elem_type()),
            static_cast<int32_t>(TensorProto::DataType::FLOAT));
}

TEST(onnx_defs, Parser_AttrList_Basic) {
  AttrList attrs;
  ParseIt(attrs, "<x = 2, w = 3>");
  ASSERT_EQ(attrs.size(), 2u);
  EXPECT_EQ(attrs[0].ref_name(), "x");
  EXPECT_EQ(attrs[1].ref_name(), "w");
}

TEST(onnx_defs, Parser_RejectsExcessivelyNestedTypes) {
  for (const std::string wrapper : {"seq(", "optional(", "map(int32,"}) {
    std::string type = "float";
    for (int i = 0; i < 99; ++i) {
      type = wrapper + type + ")";
    }

    TypeProto parsed_type;
    ParseIt(parsed_type, type);

    AttributeProto attr;
    ParseIt(attr, "type = " + type);
    FunctionProto function;
    ParseIt(function,
            "f <type = " + type + "> (" + type + " x) => (" + type + " y) <" + type + " z> {}");

    type = wrapper + type + ")";
    TypeProto excessive_type;
    auto status = OnnxParser::Parse(excessive_type, type);
    EXPECT_FALSE(status.IsOK());
    EXPECT_NE(status.ErrorMessage().find("Maximum parser recursion depth of 100 exceeded."),
              std::string::npos);
  }
}

TEST(onnx_defs, Parser_RejectsExcessivelyNestedGraphs) {
  std::string graph = "g () => () {}";
  for (int i = 0; i < 99; ++i) {
    graph = "g () => () { = Op <body = " + graph + "> () }";
  }

  GraphProto parsed_graph;
  ParseIt(parsed_graph, graph);

  NodeProto node;
  ParseIt(node, "= Op <body = " + graph + "> ()");
  NodeProto node_with_trailing_attributes;
  ParseIt(node_with_trailing_attributes, "= Op () <body = " + graph + ">");
  FunctionProto function;
  std::string function_text =
      "f <body = " + graph + "> () => () { = Op <body = " + graph + "> () }";
  ParseIt(function, function_text);
  ModelProto model;
  ParseIt(model, graph + " " + function_text);

  graph = "g () => () { = Op <body = " + graph + "> () }";
  GraphProto excessive_graph;
  auto status = OnnxParser::Parse(excessive_graph, graph);
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(status.ErrorMessage().find("Maximum parser recursion depth of 100 exceeded."),
            std::string::npos);
}

TEST(onnx_defs, Parser_SharesRecursionDepthBetweenGraphsAndTypes) {
  std::string type = "float";
  for (int i = 0; i < 98; ++i) {
    type = "seq(" + type + ")";
  }

  GraphProto parsed_graph;
  ParseIt(parsed_graph, "g (" + type + " x) => (" + type + " y) <" + type + " z> {}");

  type = "seq(" + type + ")";
  GraphProto excessive_graph;
  auto status = OnnxParser::Parse(excessive_graph, "g (" + type + " x) => () {}");
  EXPECT_FALSE(status.IsOK());
  EXPECT_NE(status.ErrorMessage().find("Maximum parser recursion depth"), std::string::npos);
}

TEST(onnx_defs, Parser_RestoresRecursionDepth) {
  std::string type = "float";
  for (int i = 0; i < 99; ++i) {
    type = "seq(" + type + ")";
  }
  std::string input = type + " " + type;
  OnnxParser parser(input);
  TypeProto first, second;
  ASSERT_TRUE(parser.Parse(first).IsOK());
  ASSERT_TRUE(parser.Parse(second).IsOK());
  EXPECT_TRUE(parser.EndOfInput());

  input = "seq(" + type + ")";
  OnnxParser failing_parser(input);
  failing_parser.SavePos();
  TypeProto excessive_type;
  auto status = failing_parser.Parse(excessive_type);
  ASSERT_FALSE(status.IsOK());
  ASSERT_NE(status.ErrorMessage().find("Maximum parser recursion depth"), std::string::npos);
  failing_parser.RestorePos();
  ASSERT_TRUE(failing_parser.Matches('s'));
  ASSERT_TRUE(failing_parser.Matches('e'));
  ASSERT_TRUE(failing_parser.Matches('q'));
  ASSERT_TRUE(failing_parser.Matches('('));
  TypeProto recovered_type;
  EXPECT_TRUE(failing_parser.Parse(recovered_type).IsOK());
}

TEST(onnx_defs, Parser_NodeProto_Basic) {
  NodeProto n;
  ParseIt(n, "x = foo(y, z)");
  ASSERT_EQ(n.ref_input().size(), 2u);
  EXPECT_EQ(n.ref_input()[0], "y");
  EXPECT_EQ(n.ref_input()[1], "z");
  ASSERT_EQ(n.ref_output().size(), 1u);
  EXPECT_EQ(n.ref_output()[0], "x");
  EXPECT_EQ(n.ref_op_type(), "foo");
}

TEST(onnx_defs, Parser_NodeProto_QualifiedDomain) {
  NodeProto n;
  ParseIt(n, "x = com.example.foo(y, z)");
  EXPECT_EQ(n.ref_domain(), "com.example");
  EXPECT_EQ(n.ref_op_type(), "foo");
}

TEST(onnx_defs, Parser_NodeProto_DomainQualifiedOp) {
  NodeProto n;
  ParseIt(n, "x = somedomain.foo(y, z)");
  EXPECT_EQ(n.ref_domain(), "somedomain");
  EXPECT_EQ(n.ref_op_type(), "foo");
  ASSERT_EQ(n.ref_input().size(), 2u);
  EXPECT_EQ(n.ref_input()[0], "y");
  EXPECT_EQ(n.ref_input()[1], "z");
  ASSERT_EQ(n.ref_output().size(), 1u);
  EXPECT_EQ(n.ref_output()[0], "x");
}

TEST(onnx_defs, Parser_NodeProto_WithLabel) {
  NodeProto n;
  ParseIt(n, "[node1] x = foo(y, z)");
  EXPECT_EQ(n.ref_name(), "node1");
}

TEST(onnx_defs, Parser_NodeProto_WithAttributes) {
  NodeProto n;
  ParseIt(n, R"(x = foo <a = 100, b = 200.5, c = "astring"> (y, z))");
  ASSERT_EQ(n.ref_attribute().size(), 3u);
  EXPECT_EQ(n.ref_attribute()[0].ref_name(), "a");
  EXPECT_EQ(n.ref_attribute()[1].ref_name(), "b");
  EXPECT_EQ(n.ref_attribute()[2].ref_name(), "c");
}

TEST(onnx_defs, Parser_NodeProto_OptionalInput) {
  NodeProto n;
  ParseIt(n, "x = SomeOp(y, , z)");
  ASSERT_EQ(n.ref_input().size(), 3u);
  EXPECT_EQ(n.ref_input()[0], "y");
  EXPECT_EQ(n.ref_input()[1], "");
  EXPECT_EQ(n.ref_input()[2], "z");
}

TEST(onnx_defs, Parser_NodeProto_LeadingOptionalInput) {
  NodeProto n;
  ParseIt(n, "x = SomeOp( , z)");
  ASSERT_EQ(n.ref_input().size(), 2u);
  EXPECT_EQ(n.ref_input()[0], "");
  EXPECT_EQ(n.ref_input()[1], "z");
}

TEST(onnx_defs, Parser_NodeProto_QuotedOptionalInput) {
  NodeProto n;
  ParseIt(n, "x = SomeOp(y, \"\", z)");
  ASSERT_EQ(n.ref_input().size(), 3u);
  EXPECT_EQ(n.ref_input()[0], "y");
  EXPECT_EQ(n.ref_input()[1], "");
  EXPECT_EQ(n.ref_input()[2], "z");
}

TEST(onnx_defs, Parser_NodeProto_LeadingEmptyStringInput) {
  NodeProto n;
  ParseIt(n, "x = SomeOp(\"\", z)");
  ASSERT_EQ(n.ref_input().size(), 2u);
  EXPECT_EQ(n.ref_input()[0], "");
  EXPECT_EQ(n.ref_input()[1], "z");
}

TEST(onnx_defs, Parser_NodeList_Basic) {
  NodeList nodes;
  ParseIt(nodes, R"ONNX(
{
    x = foo(y, z)
    w = bar(x, y)
}
)ONNX");
  ASSERT_EQ(nodes.size(), 2u);
  EXPECT_EQ(nodes[0].ref_op_type(), "foo");
  EXPECT_EQ(nodes[1].ref_op_type(), "bar");
}

TEST(onnx_defs, Parser_NodeList_WithLabels) {
  NodeList nodes;
  ParseIt(nodes, R"ONNX(
{
    [node1] x = foo(y, z)
    [node2] w = bar(x, y)
    s = foobar(x, w)
}
)ONNX");
  ASSERT_EQ(nodes.size(), 3u);
  EXPECT_EQ(nodes[0].ref_name(), "node1");
  EXPECT_EQ(nodes[1].ref_name(), "node2");
  EXPECT_TRUE(nodes[2].ref_name().empty());
  EXPECT_EQ(nodes[0].ref_op_type(), "foo");
  EXPECT_EQ(nodes[1].ref_op_type(), "bar");
  EXPECT_EQ(nodes[2].ref_op_type(), "foobar");
  ASSERT_EQ(nodes[0].ref_output().size(), 1u);
  ASSERT_EQ(nodes[1].ref_output().size(), 1u);
  ASSERT_EQ(nodes[2].ref_output().size(), 1u);
  EXPECT_EQ(nodes[0].ref_output()[0], "x");
  EXPECT_EQ(nodes[1].ref_output()[0], "w");
  EXPECT_EQ(nodes[2].ref_output()[0], "s");
}

TEST(onnx_defs, Parser_NodeProto_ListValuedAttributes) {
  NodeProto n;
  ParseIt(n, R"(x = foo <d = [5, 10], e = [0.55, 0.66], f = ["str1", "str2"]> (y, z))");
  ASSERT_EQ(n.ref_attribute().size(), 3u);
  EXPECT_EQ(n.ref_attribute()[0].ref_name(), "d");
  EXPECT_EQ(n.ref_attribute()[1].ref_name(), "e");
  EXPECT_EQ(n.ref_attribute()[2].ref_name(), "f");
  EXPECT_EQ(n.ref_attribute()[0].ref_type(), AttributeProto::AttributeType::INTS);
  EXPECT_EQ(n.ref_attribute()[1].ref_type(), AttributeProto::AttributeType::FLOATS);
  EXPECT_EQ(n.ref_attribute()[2].ref_type(), AttributeProto::AttributeType::STRINGS);
  ASSERT_EQ(n.ref_attribute()[0].ref_ints().size(), 2u);
  EXPECT_EQ(n.ref_attribute()[0].ref_ints()[0], int64_t{5});
  EXPECT_EQ(n.ref_attribute()[0].ref_ints()[1], int64_t{10});
  ASSERT_EQ(n.ref_attribute()[1].ref_floats().size(), 2u);
  EXPECT_FLOAT_EQ(n.ref_attribute()[1].ref_floats()[0], 0.55f);
  EXPECT_FLOAT_EQ(n.ref_attribute()[1].ref_floats()[1], 0.66f);
  ASSERT_EQ(n.ref_attribute()[2].ref_strings().size(), 2u);
  EXPECT_EQ(n.ref_attribute()[2].ref_strings()[0], "str1");
  EXPECT_EQ(n.ref_attribute()[2].ref_strings()[1], "str2");
}

TEST(onnx_defs, Parser_NodeList_SequentialOperations) {
  NodeList nodes;
  ParseIt(nodes, R"ONNX(
{
  sub_result = Sub(limit, start)
  sub_result_casted = Cast<to = 1>(sub_result)
  delta_casted = Cast<to = 1>(delta)
  div_result = Div(sub_result_casted, delta_casted)
  ceil_result = Ceil(div_result)
  ceil_result_relu = Relu(ceil_result)
  ceil_result_relu_int = Cast<to = 7>(ceil_result_relu)
  ceil_result_relu_bool = Cast<to = 9>(ceil_result_relu)
  variadic_output, output = Loop (ceil_result_relu_int, ceil_result_relu_bool, start)
}
)ONNX");
  ASSERT_EQ(nodes.size(), 9u);
  EXPECT_EQ(nodes[0].ref_op_type(), "Sub");
  EXPECT_EQ(nodes[1].ref_op_type(), "Cast");
  EXPECT_EQ(nodes[8].ref_op_type(), "Loop");
  ASSERT_EQ(nodes[0].ref_output().size(), 1u);
  EXPECT_EQ(nodes[0].ref_output()[0], "sub_result");
  ASSERT_EQ(nodes[8].ref_output().size(), 2u);
  EXPECT_EQ(nodes[8].ref_output()[0], "variadic_output");
  EXPECT_EQ(nodes[8].ref_output()[1], "output");
}

TEST(onnx_defs, Parser_GraphProto_Basic) {
  const char *code = R"ONNX(
agraph (float[N] y, float[N] z) => (float[N] w)
{
    x = foo(y, z)
    w = bar(x, y)
}
)ONNX";
  GraphProto graph;
  ParseIt(graph, code);
  EXPECT_EQ(graph.ref_name(), "agraph");
  EXPECT_EQ(graph.ref_input().size(), 2u);
  EXPECT_EQ(graph.ref_output().size(), 1u);
  EXPECT_EQ(graph.ref_node().size(), 2u);
  EXPECT_EQ(graph.ref_node()[0].ref_op_type(), "foo");
  EXPECT_EQ(graph.ref_node()[1].ref_op_type(), "bar");
}

TEST(onnx_defs, Parser_GraphProto_WithInitializers) {
  const char *code = R"ONNX(
agraph (float[N] y, float[N] z) => (float[N] w)
<float[2] w1 = {1.0, 2.0}, float[3] w2 = {4.0, 5.0, 6.0}, float[N] x>
{
    x = foo(y, z, w1)
    w = bar(x, y, w2)
}
)ONNX";
  GraphProto graph;
  ParseIt(graph, code);
  EXPECT_EQ(graph.ref_name(), "agraph");
  EXPECT_EQ(graph.ref_input().size(), 2u);
  EXPECT_EQ(graph.ref_output().size(), 1u);
  EXPECT_EQ(graph.ref_node().size(), 2u);
  EXPECT_EQ(graph.ref_initializer().size(), 2u);
  EXPECT_EQ(graph.ref_value_info().size(), 1u);
}

TEST(onnx_defs, Parser_GraphProto_WithComments) {
  const char *code = R"ONNX(
agraph (float[N] y, float[N] z) => (float[N] w)
<float[2] w1 = {1.0, 2.0}, float[3] w2 = {4.0, 5.0, 6.0}, float[N] x>
{
    # This is a comment.
    x = foo(y, z, w1) # More comments.
    w = bar(x, y, w2)
}
)ONNX";
  GraphProto graph;
  ParseIt(graph, code);
  EXPECT_EQ(graph.ref_node().size(), 2u);
  EXPECT_EQ(graph.ref_initializer().size(), 2u);
}

TEST(onnx_defs, Parser_GraphProto_PartialType) {
  const char *code = R"ONNX(
agraph (float[N] y, z) => (float[N] w)
{
    x = foo(y, z)
    w = bar(x, y)
}
)ONNX";
  GraphProto graph;
  ParseIt(graph, code);
  EXPECT_EQ(graph.ref_input().size(), 2u);
  EXPECT_EQ(graph.ref_output().size(), 1u);
}

TEST(onnx_defs, Parser_GraphProto_InitializerInInput) {
  const char *code = R"ONNX(
agraph (float y = {1.0}, float[N] z) => (float[N] w)
<float[2] w1 = {1.0, 2.0}, float[3] w2 = {4.0, 5.0, 6.0}, float[N] x>
{
    x = foo(y, z, w1)
    w = bar(x, y, w2)
}
)ONNX";
  GraphProto graph;
  ParseIt(graph, code);
  EXPECT_EQ(graph.ref_input().size(), 2u);
  EXPECT_EQ(graph.ref_initializer().size(), 3u);
  EXPECT_EQ(graph.ref_value_info().size(), 1u);
}

TEST(onnx_defs, Parser_NodeProto_IfNodeAttributes) {
  const char *code = R"ONNX(
z = If (b) <
    then_branch = g1 () => (float[N] z_then)
      {
        z_then = foo(y)
      },
    else_branch = g2 () => (float[N] z_else)
      {
        z_else = bar(x)
      }
    >
)ONNX";
  NodeProto node;
  ParseIt(node, code);
  EXPECT_EQ(node.ref_input().size(), 1u);
  EXPECT_EQ(node.ref_output().size(), 1u);
  EXPECT_EQ(node.ref_attribute().size(), 2u);
  EXPECT_EQ(node.ref_input()[0], "b");
  EXPECT_EQ(node.ref_output()[0], "z");
  EXPECT_EQ(node.ref_attribute()[0].ref_name(), "then_branch");
  EXPECT_EQ(node.ref_attribute()[1].ref_name(), "else_branch");
  EXPECT_EQ(node.ref_attribute()[0].ref_type(), AttributeProto::AttributeType::GRAPH);
  EXPECT_EQ(node.ref_attribute()[1].ref_type(), AttributeProto::AttributeType::GRAPH);
  EXPECT_EQ(node.ref_attribute()[0].ref_g().ref_name(), "g1");
  EXPECT_EQ(node.ref_attribute()[1].ref_g().ref_name(), "g2");
}

TEST(onnx_defs, Parser_ModelProto_Basic) {
  const char *code = R"ONNX(
<
  ir_version: 7,
  opset_import: [ "ai.onnx.ml" : 10 ],
  producer_name: "ParserTest",
  producer_version: "1.0",
  domain: "ai.onnx.ml",
  model_version: 1,
  doc_string: "A parser test case model."
>
agraph (float[N] y, float[N] z) => (float[N] w)
{
    x = foo(y, z)
    w = bar(x, y)
}
)ONNX";
  ModelProto model;
  ParseIt(model, code);
  EXPECT_EQ(model.ref_graph().ref_input().size(), 2u);
  EXPECT_EQ(model.ref_graph().ref_output().size(), 1u);
  EXPECT_EQ(model.ref_graph().ref_node().size(), 2u);
  EXPECT_EQ(model.ref_opset_import().size(), 1u);
  EXPECT_EQ(model.ref_producer_name(), "ParserTest");
}

TEST(onnx_defs, Parser_ModelProto_MetadataProps) {
  const char *code = R"ONNX(
<
  ir_version: 7,
  opset_import: [ "ai.onnx.ml" : 10 ],
  metadata_props: [ "somekey" : "somevalue", "key2" : "value2" ]
>
agraph (float[N] y, float[N] z) => (float[N] w)
{
    x = foo(y, z)
    w = bar(x, y)
}
)ONNX";
  ModelProto model;
  ParseIt(model, code);
  ASSERT_EQ(model.ref_metadata_props().size(), 2u);
  EXPECT_EQ(model.ref_metadata_props()[0].ref_key(), "somekey");
  EXPECT_EQ(model.ref_metadata_props()[0].ref_value(), "somevalue");
  EXPECT_EQ(model.ref_metadata_props()[1].ref_key(), "key2");
  EXPECT_EQ(model.ref_metadata_props()[1].ref_value(), "value2");
}

TEST(onnx_defs, Parser_ModelProto_WithFunctions) {
  const char *code = R"ONNX(
<
  ir_version: 8,
  opset_import: [ "" : 10, "local" : 1 ]
>
agraph (float[N, 128] X, float[128,10] W, float[10] B) => (float[N] C)
{
  T = local.foo (X, W, B)
  C = local.square(T)
}

<
  opset_import: [ "" : 10 ],
  domain: "local",
  doc_string: "Function foo."
>
foo (x, w, b) => (c) {
  T = MatMul(x, w)
  S = Add(T, b)
  c = Softmax(S)
}

<
  opset_import: [ "" : 10 ],
  domain: "local",
  doc_string: "Function square."
>
square (x) => (y) {
  y = Mul (x, x)
}
)ONNX";
  ModelProto model;
  ParseIt(model, code);
  EXPECT_EQ(model.ref_graph().ref_node().size(), 2u);
  EXPECT_EQ(model.ref_functions().size(), 2u);
  EXPECT_EQ(model.ref_functions()[0].ref_name(), "foo");
  EXPECT_EQ(model.ref_functions()[1].ref_name(), "square");
}

TEST(onnx_defs, Parser_GraphProto_QuotedIdentifiers) {
  const char *code = R"ONNX(
"a graph name" (float[N, 128] "input/X", float[128,10] "input W", float[10] B) => (float[N] C)
{
    "some/temp" = MatMul("input/X", "input W")
    S = Add("some/temp", B)
    C = Softmax(S)
}
)ONNX";
  GraphProto graph;
  ParseIt(graph, code);
  EXPECT_EQ(graph.ref_name(), "a graph name");
  EXPECT_EQ(graph.ref_input().size(), 3u);
  EXPECT_EQ(graph.ref_node().size(), 3u);
  EXPECT_EQ(graph.ref_node()[0].ref_input()[0], "input/X");
  EXPECT_EQ(graph.ref_node()[0].ref_output()[0], "some/temp");
}

TEST(onnx_defs, Parser_TensorProto_Int32) {
  TensorProto tp;
  ParseIt(tp, "int32[5] {1, 2, 3, 4, 5}");
  EXPECT_EQ(static_cast<int32_t>(tp.ref_data_type()),
            static_cast<int32_t>(TensorProto::DataType::INT32));
  ASSERT_EQ(tp.ref_dims().size(), 1u);
  EXPECT_EQ(tp.ref_dims()[0], uint64_t{5});
  EXPECT_EQ(tp.ref_int32_data().size(), 5u);
}

TEST(onnx_defs, Parser_TensorProto_PacksSubByteLiterals) {
  const struct {
    std::string_view input;
    int32_t first_byte;
    int32_t last_byte;
  } cases[] = {
      {"int2[5] {-2, -1, 0, 1, -1}", 0x4E, 0x03}, {"uint2[5] {3, 0, 1, 2, 3}", 0x93, 0x03},
      {"int4[3] {-8, 7, -1}", 0x78, 0x0F},        {"uint4[3] {15, 1, 14}", 0x1F, 0x0E},
      {"float4e2m1[3] {0, 15, 8}", 0xF0, 0x08},
  };
  for (const auto &[input, first_byte, last_byte] : cases) {
    SCOPED_TRACE(input);
    TensorProto tp;
    ParseIt(tp, input);
    ASSERT_EQ(tp.int32_data().size(), 2u);
    EXPECT_EQ(tp.int32_data()[0], first_byte);
    EXPECT_EQ(tp.int32_data()[1], last_byte);
  }
}

TEST(onnx_defs, Parser_TensorProto_RejectsSubByteLiteralsOutOfRange) {
  for (const auto *input : {"int2[1] {-3}", "int2[1] {2}", "uint2[1] {-1}", "uint2[1] {4}",
                            "int4[1] {-9}", "int4[1] {8}", "uint4[1] {-1}", "uint4[1] {16}",
                            "float4e2m1[1] {-1}", "float4e2m1[1] {16}", "float4e2m1[1] {0.5}"}) {
    SCOPED_TRACE(input);
    TensorProto tp;
    ExpectParseFailure(tp, input);
  }
}

TEST(onnx_defs, Printer_ComplexAndSubByteTensorRoundTrips) {
  using namespace std::string_view_literals;
  const struct {
    std::string_view type;
    std::string_view literals;
    std::string_view raw;
  } cases[] = {
      {"complex64[2]", "{1.5,-2.25,-0.5,3.125}",
       "\x00\x00\xc0\x3f\x00\x00\x10\xc0\x00\x00\x00\xbf\x00\x00\x48\x40"sv},
      {"complex128[2]", "{1.5,-2.25,-0.5,3.125}",
       "\x00\x00\x00\x00\x00\x00\xf8\x3f\x00\x00\x00\x00\x00\x00\x02\xc0"
       "\x00\x00\x00\x00\x00\x00\xe0\xbf\x00\x00\x00\x00\x00\x00\x09\x40"sv},
      {"int2[5]", "{-2,-1,0,1,-1}", "\x4e\x03"sv},
      {"uint2[5]", "{3,0,1,2,3}", "\x93\x03"sv},
      {"int4[3]", "{-8,7,-1}", "\x78\x0f"sv},
      {"uint4[3]", "{15,1,14}", "\x1f\x0e"sv},
      {"float4e2m1[3]", "{0,15,8}", "\xf0\x08"sv},
      {"float6e2m3[5]", "{1,35,62,20,47}", "\xc1\xe8\x53\x2f"sv},
      {"float6e3m2[5]", "{63,2,45,17,56}", "\xbf\xd0\x46\x38"sv},
      {"int4", "{-2}", "\x0e"sv},
      {"uint2[2,0]", "{}", ""sv},
  };
  for (const auto &[type, literals, raw] : cases) {
    SCOPED_TRACE(type);
    GraphProto graph;
    ParseIt(graph,
            MakeString("g () => (Y) <", type, " X = ", literals, "> { C = Constant <value = ", type,
                       " ", literals, "> () Y = Add(X, C) }"));
    ASSERT_EQ(graph.initializer_size(), 1);
    ASSERT_EQ(graph.node_size(), 2);
    ASSERT_EQ(graph.node(0).attribute_size(), 1);
    ASSERT_TRUE(graph.node(0).attribute(0).has_t());
    const auto expected = graph.SerializeAsString();
    for (const bool use_raw : {false, true}) {
      SCOPED_TRACE(use_raw);
      if (use_raw) {
        for (auto *tensor : {graph.mutable_initializer(0),
                             graph.mutable_node(0)->mutable_attribute(0)->mutable_t()}) {
          tensor->clear_float_data();
          tensor->clear_double_data();
          tensor->clear_int32_data();
          tensor->set_raw_data(raw.data(), raw.size());
        }
      }
      std::ostringstream text;
      text << graph;
      const auto printed = text.str();
      const auto initializer = printed.find(literals);
      ASSERT_NE(initializer, std::string::npos) << printed;
      EXPECT_NE(printed.find(literals, initializer + literals.size()), std::string::npos)
          << printed;
      GraphProto parsed;
      ParseIt(parsed, printed);
      EXPECT_EQ(parsed.SerializeAsString(), expected) << printed;
    }
  }
}

TEST(onnx_defs, Printer_RejectsIncorrectPackedPayloadLengths) {
  TensorProto tensor;
  ParseIt(tensor, "int4[3] {-2,0}");
  std::ostringstream text;
  EXPECT_THROW(text << tensor, assert_error);

  tensor.clear_int32_data();
  tensor.set_raw_data("\x0e", 1);
  EXPECT_THROW(text << tensor, assert_error);
  tensor.set_raw_data("\x0e\x01\x00", 3);
  EXPECT_THROW(text << tensor, assert_error);

  ParseIt(tensor, "float6e2m3[2] {35,63}");
  tensor.clear_int32_data();
  tensor.set_raw_data("\xe3", 1);
  EXPECT_THROW(text << tensor, assert_error);
}

TEST(onnx_defs, Printer_ExternalPackedTensorRoundTrips) {
  TensorProto tensor;
  ParseIt(tensor, R"(int4[3] X ["location": "weights.bin", "length": "2"])");
  std::ostringstream text;
  text << tensor;
  TensorProto parsed;
  ParseIt(parsed, text.str());
  EXPECT_EQ(parsed.SerializeAsString(), tensor.SerializeAsString());
}

TEST(onnx_defs, Parser_TensorProto_Float) {
  TensorProto tp;
  ParseIt(tp, "float[3] {1.0, 2.0, 3.0}");
  EXPECT_EQ(static_cast<int32_t>(tp.ref_data_type()),
            static_cast<int32_t>(TensorProto::DataType::FLOAT));
  ASSERT_EQ(tp.ref_float_data().size(), 3u);
  EXPECT_FLOAT_EQ(tp.ref_float_data()[0], 1.0f);
}

TEST(onnx_defs, Parser_TensorProto_Named) {
  TensorProto tp;
  ParseIt(tp, "int32[5] T {1, 2, 3, 4, 5}");
  EXPECT_EQ(tp.ref_name(), "T");
}

TEST(onnx_defs, Parser_TensorProto_InvalidShapeFailures) {
  TensorProto tp;
  // TensorProto parsing requires concrete numeric dimensions in the tensor shape.
  // Unknown-rank and symbolic dimensions are valid in TypeProto, but not in TensorProto literals.
  ExpectParseFailure(tp, "int32[] {1, 2, 3, 4, 5}");
  ExpectParseFailure(tp, "int32[N] {1, 2, 3, 4, 5}");
}

TEST(onnx_defs, Parser_TensorProto_ScientificAndStringLiterals) {
  TensorProto tp;
  ParseIt(tp, "float[5] {1e1, 2.0e-1, 3.1E-1, 4E+1, 5.5e-10}");
  ASSERT_EQ(tp.ref_float_data().size(), 5u);
  EXPECT_FLOAT_EQ(tp.ref_float_data()[0], 10.0f);
  ParseIt(tp, R"(string[2] { "Hello", "World" })");
  ASSERT_EQ(tp.ref_string_data().size(), 2u);
  EXPECT_EQ(tp.ref_string_data()[0], "Hello");
  ParseIt(tp, R"(string[2] { "Use a \"quoted\" word", "Use a backslash \\ like this." })");
  ASSERT_EQ(tp.ref_string_data().size(), 2u);
  EXPECT_EQ(tp.ref_string_data()[1], "Use a backslash \\ like this.");
}

TEST(onnx_defs, Printer_EmptyStringTensorRoundTrip) {
  TensorProto tensor;
  ParseIt(tensor, "string[2,0]{}");
  std::ostringstream text;
  text << tensor;
  ASSERT_EQ(text.str(), "string[2,0]{}");

  TensorProto parsed;
  ParseIt(parsed, text.str());
  EXPECT_EQ(parsed.data_type(), TensorProto::STRING);
  ASSERT_EQ(parsed.dims_size(), 2);
  EXPECT_EQ(parsed.dims(0), 2);
  EXPECT_EQ(parsed.dims(1), 0);
  EXPECT_EQ(parsed.string_data_size(), 0);
}

TEST(onnx_defs, Parser_TensorProto_ExternalData) {
  const char *code = R"ONNX(
agraph (float y = {1.0}, float[N] z) => (w) <
    float[3, 2] m1 = ["location": "weight_1.bin", "offset": "17"],
    float[2, 1] m2 = {1.0, 2.0}
>
{
    x = Add(y, z)
    m = Mul(m1, m1)
}
)ONNX";
  GraphProto graph;
  ParseIt(graph, code);
  ASSERT_EQ(graph.ref_initializer().size(), 3u);
  EXPECT_EQ(graph.ref_initializer()[1].ref_data_location(), TensorProto::DataLocation::EXTERNAL);
  ASSERT_EQ(graph.ref_initializer()[1].ref_external_data().size(), 2u);
  EXPECT_EQ(graph.ref_initializer()[1].ref_external_data()[0].ref_key(), "location");
  EXPECT_EQ(graph.ref_initializer()[1].ref_external_data()[0].ref_value(), "weight_1.bin");
}

TEST(onnx_defs, Parser_EscapeStringLiteral) {
  OnnxParser parser(R"("123\"56\\89")");
  std::string s;
  auto status = parser.Parse(s);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(parser.EndOfInput()) << "Extra unparsed input unexpected.";
  EXPECT_EQ(s, std::string("123\"56\\89"));
}

TEST(onnx_defs, Parser_LocaleIndependentFloatParsing) {
  LocaleGuard locale_guard;

  const char *locale_candidates[] = {
      "de_DE.UTF-8",
      "German_Germany.1252",
      "fr_FR.UTF-8",
      "French_France.1252",
  };

  for (const auto *candidate : locale_candidates) {
    if (std::setlocale(LC_NUMERIC, candidate) != nullptr) {
      break;
    }
  }

  const char *code = R"ONNX(
    <ir_version: 7, opset_import: ["" : 13]>
    agraph (float[1, 5] X) => (float[1, 5] Y) {
        Y = LeakyRelu <alpha = 0.123> (X)
    }
  )ONNX";

  ModelProto model;
  OnnxParser parser(code);
  auto status = parser.Parse(model);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();

  ASSERT_EQ(model.graph().node_size(), 1);
  const auto &node = model.graph().node(0);
  ASSERT_EQ(node.attribute_size(), 1);
  EXPECT_EQ(node.attribute(0).name(), "alpha");
  const float alpha = node.attribute(0).f();
  EXPECT_NEAR(alpha, 0.123f, 1e-6f);
}

TEST(onnx_defs, Parser_LocaleIndependentSpecialFloatParsing) {
  LocaleGuard locale_guard(LC_CTYPE);

  const char *locale_candidates[] = {
      "tr_TR.UTF-8",
      "Turkish_Turkey.1254",
  };

  for (const auto *candidate : locale_candidates) {
    if (std::setlocale(LC_CTYPE, candidate) != nullptr) {
      break;
    }
  }

  AttributeProto attr;
  ParseIt(attr, "x = INF");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::FLOAT);
  EXPECT_TRUE(std::isinf(attr.ref_f()));
  EXPECT_GT(attr.ref_f(), 0.0f);
}

TEST(onnx_defs, Parser_FloatUnderflowAccepted) {
  AttributeProto attr;
  ParseIt(attr, "x = 1e-45");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::FLOAT);
  EXPECT_EQ(attr.ref_f(), std::numeric_limits<float>::denorm_min());
}

TEST(onnx_defs, Parser_FloatAttributePreservesNegativeZero) {
  AttributeProto attr;
  ParseIt(attr, "x : float = -0");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::FLOAT);
  EXPECT_TRUE(std::signbit(attr.ref_f()));
  EXPECT_EQ(std::bit_cast<uint32_t>(attr.ref_f()), std::bit_cast<uint32_t>(-0.0f));

  AttributeProto attr_with_extra_zeros;
  ParseIt(attr_with_extra_zeros, "x : float = -00");
  EXPECT_EQ(attr_with_extra_zeros.ref_type(), AttributeProto::AttributeType::FLOAT);
  EXPECT_TRUE(std::signbit(attr_with_extra_zeros.ref_f()));
  EXPECT_EQ(std::bit_cast<uint32_t>(attr_with_extra_zeros.ref_f()), std::bit_cast<uint32_t>(-0.0f));

  AttributeProto positive_zero_attr;
  ParseIt(positive_zero_attr, "x : float = 0");
  EXPECT_EQ(positive_zero_attr.ref_type(), AttributeProto::AttributeType::FLOAT);
  EXPECT_FALSE(std::signbit(positive_zero_attr.ref_f()));
  EXPECT_EQ(std::bit_cast<uint32_t>(positive_zero_attr.ref_f()), std::bit_cast<uint32_t>(0.0f));
}

TEST(onnx_defs, Printer_FloatRoundTripExact) {
  ModelProto model;
  model.set_ir_version(7);
  auto *opset = model.ref_opset_import().Add();
  opset->set_domain("");
  opset->set_version(13);
  auto &graph = model.ref_graph();
  graph.set_name("agraph");
  auto *input = graph.ref_input().Add();
  input->set_name("X");
  auto &input_type = input->ref_type();
  input_type.ref_tensor_type().set_elem_type(static_cast<int32_t>(TensorProto::DataType::FLOAT));
  auto *output = graph.ref_output().Add();
  output->set_name("Y");
  auto &output_type = output->ref_type();
  output_type.ref_tensor_type().set_elem_type(static_cast<int32_t>(TensorProto::DataType::FLOAT));
  auto *node = graph.ref_node().Add();
  node->set_op_type("LeakyRelu");
  node->ref_input().push_back("X");
  node->ref_output().push_back("Y");
  auto *attr = node->ref_attribute().Add();
  attr->set_name("alpha");
  attr->set_type(AttributeProto::AttributeType::FLOAT);
  attr->set_f(0.12345679f);

  std::ostringstream oss;
  oss << model;

  ModelProto reparsed_model;
  ParseIt(reparsed_model, oss.str());
  ASSERT_EQ(reparsed_model.ref_graph().ref_node().size(), 1u);
  ASSERT_EQ(reparsed_model.ref_graph().ref_node()[0].ref_attribute().size(), 1u);
  EXPECT_EQ(
      std::bit_cast<uint32_t>(reparsed_model.ref_graph().ref_node()[0].ref_attribute()[0].ref_f()),
      std::bit_cast<uint32_t>(attr->ref_f()));
}

TEST(onnx_defs, Printer_LocaleIndependentFloatingPointRoundTrip) {
  CppLocaleGuard locale_guard(std::locale(std::locale::classic(), new CommaDecimalPoint));

  const auto check_round_trip = []<typename T, typename Bits>() {
    const T values[] = {T{0.1},
                        std::nextafter(T{1}, T{2}),
                        std::numeric_limits<T>::min(),
                        std::numeric_limits<T>::max(),
                        std::numeric_limits<T>::lowest(),
                        std::numeric_limits<T>::denorm_min(),
                        T{0},
                        -T{0},
                        std::numeric_limits<T>::infinity(),
                        -std::numeric_limits<T>::infinity(),
                        std::numeric_limits<T>::quiet_NaN(),
                        -std::numeric_limits<T>::quiet_NaN()};
    for (T value : values) {
      TensorProto tensor;
      tensor.set_name("value");
      if constexpr (std::is_same_v<T, float>) {
        tensor.set_data_type(TensorProto::DataType::FLOAT);
        tensor.ref_float_data().push_back(value);
      } else {
        tensor.set_data_type(TensorProto::DataType::DOUBLE);
        tensor.ref_double_data().push_back(value);
      }

      std::ostringstream stream;
      stream.precision(2);
      stream << std::scientific << tensor;
      const std::string text = stream.str();
      SCOPED_TRACE(text);
      EXPECT_EQ(text.find(','), std::string::npos);
      if (std::isnan(value)) {
        EXPECT_NE(text.find(std::signbit(value) ? "{-nan}" : "{nan}"), std::string::npos);
      }

      TensorProto parsed;
      ParseIt(parsed, text);
      const auto &data = [&]() -> const auto & {
        if constexpr (std::is_same_v<T, float>) {
          return parsed.ref_float_data();
        } else {
          return parsed.ref_double_data();
        }
      }();
      ASSERT_EQ(data.size(), 1u);
      if (std::isnan(value)) {
        EXPECT_TRUE(std::isnan(data[0]));
        EXPECT_EQ(std::signbit(data[0]), std::signbit(value));
      } else {
        EXPECT_EQ(std::bit_cast<Bits>(data[0]), std::bit_cast<Bits>(value));
      }
    }
  };

  check_round_trip.operator()<float, uint32_t>();
  check_round_trip.operator()<double, uint64_t>();
}

TEST(onnx_defs, Parser_NonNulTerminatedStringView) {
  std::string backing = "inf9";
  std::string_view view(backing.data(), 3);
  OnnxParser parser(view);
  float value = 0.0f;
  auto status = parser.Parse(value);
  EXPECT_TRUE(status.IsOK()) << status.ErrorMessage();
  EXPECT_TRUE(std::isinf(value));
  EXPECT_TRUE(parser.EndOfInput()) << "Extra unparsed input unexpected.";
}

TEST(onnx_defs, Parser_BoundedQuotedStringView) {
  const std::string value("a\0b\"\\", 5);
  const std::string literal("\"a\0b\\\"\\\\\"", 9);
  const std::string backing = literal + "ignored";
  ParserBase parser(std::string_view(backing.data(), literal.size()));
  ParserBase::Literal parsed;
  const auto status = parser.Parse(parsed);
  ASSERT_TRUE(status.IsOK()) << status.ErrorMessage();
  std::string decoded;
  parsed.DecodeString(decoded);
  EXPECT_EQ(decoded, value);
  EXPECT_TRUE(parser.EndOfInput());

  const char unfinished[] = {'"', 'a', '\\', '"'};
  ParserBase incomplete(std::string_view(unfinished, 3));
  EXPECT_FALSE(incomplete.Parse(parsed).IsOK());
}

TEST(onnx_defs, Parser_ErrorContextBoundaries) {
  for (const auto &[text, expected] :
       std::vector<std::pair<std::string, std::string>>{{"", ""},
                                                        {" \t\v\f\r", " \t\v\f\r"},
                                                        {"\n", ""},
                                                        {"\nabc", ""},
                                                        {"first\nsecond \t\n", "second \t"}}) {
    SCOPED_TRACE(text);
    ParserBase parser(text);
    while (!parser.EndOfInput())
      parser.Matches(static_cast<char>(parser.NextChar(false)), false);
    EXPECT_EQ(parser.GetErrorContext(), expected);
  }
}

TEST(onnx_defs, Parser_IntegerLiteralRanges) {
  int64_t signed_value = 0;
  ParseIt(signed_value, "-9223372036854775808");
  EXPECT_EQ(signed_value, std::numeric_limits<int64_t>::min());
  ParseIt(signed_value, "9223372036854775807");
  EXPECT_EQ(signed_value, std::numeric_limits<int64_t>::max());
  uint64_t unsigned_value = 0;
  ParseIt(unsigned_value, "18446744073709551615");
  EXPECT_EQ(unsigned_value, std::numeric_limits<uint64_t>::max());

  const std::string backing = "1234";
  ParseIt(signed_value, std::string_view(backing.data(), 3));
  EXPECT_EQ(signed_value, 123);
  ParseIt(unsigned_value, std::string_view(backing.data(), 3));
  EXPECT_EQ(unsigned_value, 123u);

  for (const auto *literal :
       {"9223372036854775808", "-9223372036854775809", "999999999999999999999999999999999999"}) {
    SCOPED_TRACE(literal);
    OnnxParser parser(literal);
    signed_value = 42;
    EXPECT_FALSE(parser.Parse(signed_value).IsOK());
    EXPECT_EQ(signed_value, 42);
    AttributeProto attr;
    ExpectParseFailure(attr, std::string("x = ") + literal);
    TensorProto tensor;
    ExpectParseFailure(tensor, std::string("int64[1] {") + literal + "}");
    TypeProto type;
    ExpectParseFailure(type, std::string("float[") + literal + "]");
  }
  for (const auto *literal :
       {"-1", "-0", "-00", "18446744073709551616", "999999999999999999999999999999999999"}) {
    SCOPED_TRACE(literal);
    OnnxParser parser(literal);
    unsigned_value = 42;
    EXPECT_FALSE(parser.Parse(unsigned_value).IsOK());
    EXPECT_EQ(unsigned_value, 42u);
    TensorProto tensor;
    ExpectParseFailure(tensor, std::string("uint64[1] {") + literal + "}");
  }
}

TEST(onnx_defs, Parser_FloatingPointLiteralErrorsAndRounding) {
  for (const auto *literal : {"1e1000", "-1e1000", "1e99999999999999999", "1e+", "1e-"}) {
    SCOPED_TRACE(literal);
    float float_value = 42.0f;
    double double_value = 42.0;
    OnnxParser float_parser(literal);
    OnnxParser double_parser(literal);
    EXPECT_FALSE(float_parser.Parse(float_value).IsOK());
    EXPECT_FALSE(double_parser.Parse(double_value).IsOK());
    EXPECT_EQ(float_value, 42.0f);
    EXPECT_EQ(double_value, 42.0);
    AttributeProto attr;
    ExpectParseFailure(attr, std::string("x : float = ") + literal);
    TensorProto tensor;
    ExpectParseFailure(tensor, std::string("double[1] {") + literal + "}");
  }

  for (const auto *literal : {"-1e-1000", "-0", "-00"}) {
    float float_value = 1.0f;
    double double_value = 1.0;
    ParseIt(float_value, literal);
    ParseIt(double_value, literal);
    EXPECT_EQ(float_value, 0.0f);
    EXPECT_EQ(double_value, 0.0);
    EXPECT_TRUE(std::signbit(float_value));
    EXPECT_TRUE(std::signbit(double_value));
  }
  double subnormal = 0.0;
  ParseIt(subnormal, "4.9406564584124654e-324");
  EXPECT_EQ(subnormal, std::numeric_limits<double>::denorm_min());
  const std::string backing = "1.25e9";
  float float_value = 0.0f;
  double double_value = 0.0;
  ParseIt(float_value, std::string_view(backing.data(), 4));
  ParseIt(double_value, std::string_view(backing.data(), 4));
  EXPECT_EQ(float_value, 1.25f);
  EXPECT_EQ(double_value, 1.25);
  AttributeProto attr;
  ExpectParseFailure(attr, "x : float = 1e40");
  TensorProto tensor;
  ParseIt(tensor, "double[1] {1e40}");
  EXPECT_EQ(tensor.ref_double_data()[0], 1e40);
  ParseIt(attr, "x : float = 18446744073709551615");
  EXPECT_EQ(attr.ref_f(), 0x1p64f);
  ParseIt(attr, "x : float = 1.0000000596046447753906250000000001");
  EXPECT_EQ(attr.ref_f(), std::nextafter(1.0f, 2.0f));
}

TEST(onnx_defs, Parser_StringLiteralPreservesBytes) {
  for (const auto &value : {std::string(), std::string("before\0after", 12),
                            std::string("quote: \" backslash: \\ newline: \n"),
                            std::string("\xc3\xa9\xe4\xb8\xad\xf0\x9f\x99\x82")}) {
    std::string quoted = "\"";
    for (char c : value) {
      if (c == '\\' || c == '"')
        quoted += '\\';
      quoted += c;
    }
    quoted += '"';
    std::string parsed;
    ParseIt(parsed, quoted);
    EXPECT_EQ(parsed, value);
    AttributeProto attr;
    ParseIt(attr, "x = " + quoted);
    EXPECT_EQ(attr.ref_s(), value);
    TensorProto tensor;
    ParseIt(tensor, "string[1] {" + quoted + "}");
    ASSERT_EQ(tensor.ref_string_data().size(), 1u);
    EXPECT_EQ(tensor.ref_string_data()[0], value);
  }
  std::string parsed;
  ExpectParseFailure(parsed, "\"trailing\\");
  ExpectParseFailure(parsed, "\"unterminated");
}

TEST(onnx_defs, Parser_FunctionProto_Basic) {
  const char *code = R"ONNX(
<
  opset_import: [ "" : 10 ],
  domain: "ai.onnx.ml"
>
f (y, z) => (w)
{
    x = Add(y, z)
    w = Mul(x, y)
}
)ONNX";
  FunctionProto fn;
  ParseIt(fn, code);
  EXPECT_EQ(fn.ref_name(), "f");
  EXPECT_EQ(fn.ref_input().size(), 2u);
  EXPECT_EQ(fn.ref_output().size(), 1u);
  EXPECT_EQ(fn.ref_node().size(), 2u);
  EXPECT_EQ(fn.ref_opset_import().size(), 1u);
}

TEST(onnx_defs, Parser_FunctionProto_RejectsInvalidAttributeDefault) {
  FunctionProto fn;
  auto status = OnnxParser::Parse(fn, "f <a: int = 1.0> () => () {}");
  ASSERT_FALSE(status.IsOK());
  EXPECT_NE(status.ErrorMessage().find("Mismatch between expected attribute type"),
            std::string::npos);
}

TEST(onnx_defs, Parser_FunctionProto_AttributeDefault) {
  FunctionProto fn;
  ParseIt(fn, "f <required, a: int = 1> () => () {}");
  ASSERT_EQ(fn.ref_attribute().size(), 1u);
  EXPECT_EQ(fn.ref_attribute()[0], "required");
  ASSERT_EQ(fn.ref_attribute_proto().size(), 1u);
  const auto &attr = fn.ref_attribute_proto()[0];
  EXPECT_EQ(attr.ref_name(), "a");
  EXPECT_EQ(attr.ref_type(), AttributeProto::AttributeType::INT);
  EXPECT_EQ(attr.ref_i(), int64_t{1});
}

TEST(onnx_defs, Parser_FunctionProto_AttributeDefaultRoundTrip) {
  FunctionProto fn;
  ParseIt(fn, "f <required, a: int = 1> () => () {}");
  std::stringstream ss;
  ss << fn;
  const std::string text = ss.str();
  EXPECT_NE(text.find("<required,a: int = 1>"), std::string::npos) << text;
  FunctionProto reparsed;
  ParseIt(reparsed, text);
  ASSERT_EQ(reparsed.ref_attribute().size(), 1u);
  EXPECT_EQ(reparsed.ref_attribute()[0], "required");
  ASSERT_EQ(reparsed.ref_attribute_proto().size(), 1u);
  EXPECT_EQ(reparsed.ref_attribute_proto()[0].ref_name(), "a");
  EXPECT_EQ(reparsed.ref_attribute_proto()[0].ref_i(), int64_t{1});
}

TEST(onnx_defs, Parser_ListAttributeOfTensorsGraphsAndTypes) {
  NodeProto node;
  ParseIt(node, R"ONNX(
    y = custom_domain.Foo <
      tensors = [float[1] {1.0}, int64[2] {2, 3}],
      graphs: graphs = [g (float[1] a) => (float[1] b) { b = Identity (a) }],
      types = [float[2], int64]
    > ()
  )ONNX");
  ASSERT_EQ(node.ref_attribute().size(), 3u);
  const auto &tensors = node.ref_attribute()[0];
  EXPECT_EQ(tensors.ref_type(), AttributeProto::AttributeType::TENSORS);
  ASSERT_EQ(tensors.ref_tensors().size(), 2u);
  EXPECT_EQ(tensors.ref_tensors()[1].ref_int64_data().size(), 2u);
  const auto &graphs = node.ref_attribute()[1];
  EXPECT_EQ(graphs.ref_type(), AttributeProto::AttributeType::GRAPHS);
  ASSERT_EQ(graphs.ref_graphs().size(), 1u);
  EXPECT_EQ(graphs.ref_graphs()[0].ref_name(), "g");
  const auto &types = node.ref_attribute()[2];
  EXPECT_EQ(types.ref_type(), AttributeProto::AttributeType::TYPE_PROTOS);
  EXPECT_EQ(types.ref_type_protos().size(), 2u);
}

TEST(onnx_defs, Parser_GraphAndTensorAttributeWithQuotedOrEmptyName) {
  NodeProto node;
  ParseIt(node, R"ONNX(
    Y = CustomOp <
      quoted_body: graph = "sub-graph/0" (float[1] a) => (float[1] b) { b = Identity (a) },
      quoted_tensor: tensor = float[1] "my-tensor" {1.5},
      empty_body: graph = "" () => () {}
    > (X)
  )ONNX");
  const auto check = [](const NodeProto &parsed) {
    ASSERT_EQ(parsed.ref_attribute().size(), 3u);
    EXPECT_EQ(parsed.ref_attribute()[0].ref_type(), AttributeProto::AttributeType::GRAPH);
    EXPECT_EQ(parsed.ref_attribute()[0].ref_g().ref_name(), "sub-graph/0");
    EXPECT_EQ(parsed.ref_attribute()[1].ref_type(), AttributeProto::AttributeType::TENSOR);
    EXPECT_EQ(parsed.ref_attribute()[1].ref_t().ref_name(), "my-tensor");
    EXPECT_EQ(parsed.ref_attribute()[2].ref_type(), AttributeProto::AttributeType::GRAPH);
    EXPECT_EQ(parsed.ref_attribute()[2].ref_g().ref_name(), "");
  };
  check(node);

  std::ostringstream text;
  text << node;
  NodeProto reparsed;
  ParseIt(reparsed, text.str());
  check(reparsed);
}

TEST(onnx_defs, Parser_FunctionProto_ValueInfo) {
  const char *code = R"ONNX(
<
  opset_import: [ "" : 10 ],
  domain: "ai.onnx.ml"
>
f (float[N] y, float[N] z) => (float[N] w)
<float[N] x>
{
    x = Add(y, z)
    w = Mul(x, y)
}
)ONNX";
  FunctionProto fn;
  ParseIt(fn, code);
  ASSERT_EQ(fn.ref_value_info().size(), 4u);
  EXPECT_EQ(fn.ref_value_info()[0].ref_name(), "y");
  EXPECT_EQ(fn.ref_value_info()[1].ref_name(), "z");
  EXPECT_EQ(fn.ref_value_info()[2].ref_name(), "w");
  EXPECT_EQ(fn.ref_value_info()[3].ref_name(), "x");
}

TEST(onnx_defs, Parser_FunctionProto_ValueInfoTypedIO) {
  const char *code = R"ONNX(
<
  opset_import: [ "" : 10 ],
  domain: "ai.onnx.ml"
>
f (float[N] y, float[N] z) => (float[N] w)
{
    x = Add(y, z)
    w = Mul(x, y)
}
)ONNX";
  FunctionProto fn;
  ParseIt(fn, code);
  ASSERT_EQ(fn.ref_value_info().size(), 3u);
  EXPECT_EQ(fn.ref_value_info()[0].ref_name(), "y");
  EXPECT_EQ(fn.ref_value_info()[1].ref_name(), "z");
  EXPECT_EQ(fn.ref_value_info()[2].ref_name(), "w");
  for (const auto &vi : fn.ref_value_info()) {
    EXPECT_NE(vi.ref_name(), "x");
  }
}

TEST(onnx_defs, Parser_FunctionProto_ValueInfoPartialTypedAndLocals) {
  const char *code = R"ONNX(
<
  opset_import: [ "" : 10 ],
  domain: "ai.onnx.ml"
>
f (float[N] y, z) => (float[N] w)
<float[N] x, float[N] t>
{
    x = Add(y, z)
    t = Add(x, x)
    w = Mul(t, y)
}
)ONNX";
  FunctionProto fn;
  ParseIt(fn, code);
  ASSERT_EQ(fn.ref_value_info().size(), 4u);
  EXPECT_EQ(fn.ref_value_info()[0].ref_name(), "y");
  EXPECT_EQ(fn.ref_value_info()[1].ref_name(), "w");
  EXPECT_EQ(fn.ref_value_info()[2].ref_name(), "x");
  EXPECT_EQ(fn.ref_value_info()[3].ref_name(), "t");
}

TEST(onnx_defs, Parser_FunctionProto_QuotedIdentifiers) {
  const char *code = R"ONNX(
<
  opset_import: [ "" : 10 ],
  domain: "ai.onnx.ml",
  doc_string: "A function test case."
>
"a function name" (float[N] "#y", "$z") => (float[N] "!w")
<float[N] "/layer/x", float[N] t>
{
    "/layer/x" = Add("#y", "$z")
    t = Add("/layer/x", "/layer/x")
    "!w" = Mul(t, "#y")
}
)ONNX";
  FunctionProto fn;
  ParseIt(fn, code);
  EXPECT_EQ(fn.ref_name(), "a function name");
  ASSERT_EQ(fn.ref_input().size(), 2u);
  EXPECT_EQ(fn.ref_input()[0], "#y");
  EXPECT_EQ(fn.ref_input()[1], "$z");
  ASSERT_EQ(fn.ref_output().size(), 1u);
  EXPECT_EQ(fn.ref_output()[0], "!w");
  ASSERT_EQ(fn.ref_value_info().size(), 4u);
  EXPECT_EQ(fn.ref_value_info()[0].ref_name(), "#y");
  EXPECT_EQ(fn.ref_value_info()[1].ref_name(), "!w");
  EXPECT_EQ(fn.ref_value_info()[2].ref_name(), "/layer/x");
  EXPECT_EQ(fn.ref_value_info()[3].ref_name(), "t");
}

// ===========================================================================
