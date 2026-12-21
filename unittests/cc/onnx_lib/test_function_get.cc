// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

// Translated from file onnx/test/cpp/function_get_test.cc
// and adapted to work with onnx-light.
//
// Uses a test-only operator so this suite never replaces or removes a built-in schema.

#include "../common/constants.h"
#include "../defs/schema.h"
#include <gtest/gtest.h>

using namespace ONNX_LIGHT_NAMESPACE;

namespace Test {

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------
namespace {

constexpr char kFunctionLookupOp[] = "FunctionLookupTestOp";

void RegisterTestFunction(int sinceVersion) {
  OpSchema schema;
  schema.SetName(kFunctionLookupOp);
  schema.SetDomain(ONNX_DOMAIN);
  schema.SinceVersion(sinceVersion);
  schema.SetDoc("Minimal operator for function lookup tests.");
  schema.Input(0, "X", "Input tensor", "T");
  schema.Output(0, "Y", "Output tensor", "T");
  schema.TypeConstraint("T",
                        {"tensor(float16)", "tensor(float)", "tensor(double)", "tensor(bfloat16)"},
                        "Constrain to numeric tensors.");
  // Register a static function body (empty node list).  BuildFunction() is
  // called inside Finalize(), which sets the FunctionProto name/domain etc.
  schema.FunctionBody(std::vector<NodeProto>{}, sinceVersion);
  RegisterSchema(std::move(schema));
}

} // namespace

// ---------------------------------------------------------------------------
// Test fixture – registers the required schemas once for the suite.
// ---------------------------------------------------------------------------
class FunctionAPITest : public ::testing::Test {
protected:
  static void SetUpTestSuite() {
    RegisterTestFunction(9);
    RegisterTestFunction(13);
  }
  static void TearDownTestSuite() {
    DeregisterSchema(kFunctionLookupOp, 9, ONNX_DOMAIN);
    DeregisterSchema(kFunctionLookupOp, 13, ONNX_DOMAIN);
  }
};

// ---------------------------------------------------------------------------
// Translated tests
// ---------------------------------------------------------------------------

// Original: GetFunctionOpWithVersion
// Verifies that the test operator at opset 9 has a function body and
// that the body carries the correct operator name.
TEST_F(FunctionAPITest, GetFunctionOpWithVersion) {
  const auto *const schema = OpSchemaRegistry::Schema(kFunctionLookupOp, 9, ONNX_DOMAIN);
  ASSERT_NE(schema, nullptr);
  EXPECT_TRUE(schema->HasFunction());
  const auto *const func = schema->GetFunction();
  ASSERT_TRUE(func);
  EXPECT_EQ(func->ref_name(), kFunctionLookupOp);
}

// Original: GetMeanVarianceNormalizationFunctionWithVersion
// Verifies lookup at several opset versions.  Versions 17 and 18 have no
// dedicated schema; the lookup falls back to the version-13 schema
// (the latest sinceVersion <= 17/18).
TEST_F(FunctionAPITest, GetFunctionWithVersionFallback) {
  for (int opset : {13, 17, 18}) {
    SCOPED_TRACE(opset);
    const auto *const schema = OpSchemaRegistry::Schema(kFunctionLookupOp, opset, ONNX_DOMAIN);
    ASSERT_NE(schema, nullptr);
    EXPECT_EQ(schema->SinceVersion(), 13);
    EXPECT_TRUE(schema->HasFunction());
    const auto *const func = schema->GetFunction();
    ASSERT_TRUE(func);
    EXPECT_EQ(func->ref_name(), kFunctionLookupOp);
  }
}

} // namespace Test
