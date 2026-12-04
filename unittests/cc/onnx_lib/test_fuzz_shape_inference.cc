#include "shape_inference_model.h"

#include "onnx_lib/checker.h"

#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <string>
#include <vector>

using namespace ONNX_LIGHT_NAMESPACE;

extern "C" int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size);

namespace {

std::vector<uint8_t> StructuredInput(int kind, int nested_kind, int dtype, bool malformed) {
  std::vector<uint8_t> data(40, static_cast<uint8_t>(nested_kind));
  data[0] = static_cast<uint8_t>(kind);
  data[1] = 1;
  data[2] = 2;
  data[3] = 1;
  data[4] = static_cast<uint8_t>(dtype);
  data[5] = malformed ? 1 : 0;
  return data;
}

void ExpectInferredBodies(const GraphProto &graph, int &body_count, int &node_count) {
  node_count += graph.node_size();
  for (const auto &node : graph.node()) {
    for (const auto &attr : node.attribute()) {
      const auto check = [&](const GraphProto &body) {
        ++body_count;
        EXPECT_GT(body.node_size(), 0u);
        ASSERT_GT(body.output_size(), 0u);
        for (const auto &output : body.output()) {
          ASSERT_TRUE(output.has_type());
          ASSERT_TRUE(output.type().has_tensor_type());
          EXPECT_NE(output.type().tensor_type().elem_type(), TensorProto::UNDEFINED);
        }
        ExpectInferredBodies(body, body_count, node_count);
      };
      if (attr.has_g()) {
        check(attr.g());
      }
      for (const auto &body : attr.graphs()) {
        check(body);
      }
    }
  }
}

} // namespace

TEST(ShapeInferenceFuzz, StructuredBodiesReachInference) {
  for (int kind = 0; kind < 4; ++kind) {
    for (int nested_kind = 0; nested_kind < 3; ++nested_kind) {
      for (int dtype = 0; dtype < 2; ++dtype) {
        for (bool data_prop : {false, true}) {
          SCOPED_TRACE(::testing::Message() << "kind=" << kind << " nested=" << nested_kind
                                            << " dtype=" << dtype << " data_prop=" << data_prop);
          const auto data = StructuredInput(kind, nested_kind, dtype, false);
          auto model = fuzz::ShapeInferenceModelBuilder(data.data(), data.size()).Build();
          ASSERT_NO_THROW(checker::check_model(model));
          const ShapeInferenceOptions options(true, 1, data_prop);
          ASSERT_NO_THROW(fuzz::InferShapeInferenceModel(model, true, options));

          int body_count = 0;
          int node_count = 0;
          ExpectInferredBodies(model.graph(), body_count, node_count);
          EXPECT_GT(body_count, 1);
          EXPECT_LE(body_count, 32);
          EXPECT_LE(node_count, 128);

          if (kind == 1 || kind == 2) {
            const auto &node = model.graph().node(0);
            const auto &body = node.attribute(kind == 1 ? 0 : 1).g();
            const int state_index = kind == 1 ? 2 : 0;
            ASSERT_TRUE(body.input(state_index).has_type());
            EXPECT_EQ(body.input(state_index).type().tensor_type().elem_type(),
                      dtype == 0 ? TensorProto::FLOAT : TensorProto::INT64);
          }
          const auto before = fuzz::SnapshotTensorTypes(model.graph());
          ASSERT_NO_THROW(fuzz::InferShapeInferenceModel(
              model, true, ShapeInferenceOptions(false, 1, data_prop)));
          EXPECT_TRUE(
              fuzz::PreservesKnownTensorTypes(before, fuzz::SnapshotTensorTypes(model.graph())));
          EXPECT_NO_THROW(checker::check_model(model));
        }
      }
    }
  }
}

TEST(ShapeInferenceFuzz, MalformedControlFlowBodiesRemainCovered) {
  for (int kind : {1, 2}) {
    SCOPED_TRACE(kind);
    auto data = StructuredInput(kind, 0, 0, true);
    auto model = fuzz::ShapeInferenceModelBuilder(data.data(), data.size()).Build();
    EXPECT_THROW(
        fuzz::InferShapeInferenceModel(model, true, ShapeInferenceOptions(false, 1, false)),
        InferenceError);
    data.push_back(5);
    EXPECT_EQ(LLVMFuzzerTestOneInput(data.data(), data.size()), 0);
  }
}

TEST(ShapeInferenceFuzz, RawModelsRemainUnframedAndFallbackIsOptional) {
  ModelProto original;
  original.set_ir_version(8);
  original.mutable_graph()->set_name("end4");
  const auto bytes = original.SerializeAsString();
  ASSERT_FALSE(bytes.empty());
  ASSERT_NE(static_cast<uint8_t>(bytes.back()) & 4, 0);
  ModelProto decoded;
  bool structured = true;
  ASSERT_TRUE(fuzz::DecodeShapeInferenceInput(reinterpret_cast<const uint8_t *>(bytes.data()),
                                              bytes.size(), decoded, structured));
  EXPECT_FALSE(structured);
  EXPECT_EQ(decoded.graph().name(), "end4");

  std::array<uint8_t, 7> invalid{0, 1, 2, 1, 0, 0, 0};
  EXPECT_FALSE(
      fuzz::DecodeShapeInferenceInput(invalid.data(), invalid.size(), decoded, structured));
  invalid.back() = 5;
  ASSERT_TRUE(fuzz::DecodeShapeInferenceInput(invalid.data(), invalid.size(), decoded, structured));
  EXPECT_TRUE(structured);
  ASSERT_GT(decoded.graph().node_size(), 0u);
  EXPECT_EQ(decoded.graph().node(0).op_type(), "If");
  EXPECT_EQ(LLVMFuzzerTestOneInput(invalid.data(), invalid.size()), 0);
}

TEST(ShapeInferenceFuzz, RepeatedInferenceChecksNestedInputs) {
  for (int kind : {1, 3}) {
    SCOPED_TRACE(kind);
    const auto data = StructuredInput(kind, 0, 0, false);
    auto model = fuzz::ShapeInferenceModelBuilder(data.data(), data.size()).Build();
    ASSERT_NO_THROW(
        fuzz::InferShapeInferenceModel(model, true, ShapeInferenceOptions(false, 1, false)));
    const auto before = fuzz::SnapshotTensorTypes(model.graph());
    auto *graph = model.mutable_graph();
    auto *body = kind == 1 ? graph->mutable_node(0)->mutable_attribute(0)->mutable_g()
                           : graph->mutable_node(1)->mutable_attribute(0)->mutable_graphs(0);
    auto *type = body->mutable_input(kind == 1 ? 2 : 0)->mutable_type()->mutable_tensor_type();
    type->set_elem_type(TensorProto::INT64);
    EXPECT_FALSE(fuzz::PreservesKnownTensorTypes(before, fuzz::SnapshotTensorTypes(model.graph())));
  }
}

TEST(ShapeInferenceFuzz, RepeatedInferenceAllowsUnknownDimensionsToBeRefined) {
  GraphProto graph;
  auto *type = graph.add_input()->mutable_type()->mutable_tensor_type();
  type->set_elem_type(TensorProto::FLOAT);
  type->mutable_shape()->add_dim();
  const auto before = fuzz::SnapshotTensorTypes(graph);
  type->mutable_shape()->mutable_dim(0)->set_dim_value(3);
  const auto refined = fuzz::SnapshotTensorTypes(graph);
  EXPECT_TRUE(fuzz::PreservesKnownTensorTypes(before, refined));
  type->mutable_shape()->mutable_dim(0)->set_dim_value(4);
  EXPECT_FALSE(fuzz::PreservesKnownTensorTypes(refined, fuzz::SnapshotTensorTypes(graph)));
}
