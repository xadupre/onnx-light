// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/compute/inplace_reuse_types.h"
#include "onnx_core/runtime/runtime_session.h"

#include <algorithm>
#include <gtest/gtest.h>
#include <stdexcept>
#include <string_view>

using namespace ONNX_LIGHT_NAMESPACE;
using namespace ONNX_LIGHT_NAMESPACE::core::runtime;

TEST(ExecutionPlanner, WarmsArenaAndChecksHardBoundsIndependentlyOfHints) {
  ModelProto model;
  model.add_opset("test.planner", 1);
  auto &graph = *model.add_graph();
  graph.add_node("Copy", {"x"}, {"y"}, "test.planner");
  auto declare = [](ValueInfoProto &value, const char *name) {
    value.set_name(name);
    auto &type = *value.mutable_type()->mutable_tensor_type();
    type.set_elem_type(TensorProto::FLOAT);
    type.mutable_shape()->add_dim()->set_dim_param("N");
  };
  declare(*graph.add_input(), "x");
  declare(*graph.add_output(), "y");
  EXPECT_THROW(SetDimRange(graph, "N", 1, 2000, 2048), std::invalid_argument);
  SetDimRange(graph, "N", 1, 4096, 2048);
  EXPECT_EQ(ReadDimRanges(graph).at("N").hint_max, 2048);

  RuntimeSession session(model);
  RuntimeContext rt;
  rt.RegisterCustomKernel("test.planner", "Copy", [](const NodeProto &, RuntimeContext &ctx) {
    const auto &input = ctx.Get("x");
    auto output = ctx.MakeOutputTensor(0, input.data_type, input.shape, input.size_bytes());
    std::copy_n(input.AsFloat(), input.element_count(), output.AsFloat());
    ctx.Put("y", std::move(output));
  });
  for (const int64_t n : {8, 2048, 3000}) {
    const std::vector<float> data(n, 2.0f);
    rt.Put("x", Tensor::FromFloat("x", {n}, data));
    const size_t overflows = rt.dim_hint_overflows();
    session.Run(rt);
    EXPECT_EQ(rt.dim_preallocated_bytes(), 2048u * sizeof(float));
    EXPECT_EQ(rt.dim_hint_overflows() > overflows, n > 2048);
    const auto &result = rt.Get("y");
    EXPECT_EQ(result.shape, Shape({n}));
    EXPECT_TRUE(std::equal(data.begin(), data.end(), result.AsFloat()));
    ASSERT_TRUE(rt.Remove("y"));
    EXPECT_GE(static_cast<IOArena *>(rt.io_allocator())->RetainedSize(), 2048u * sizeof(float));
  }
  for (const int64_t n : {0, 4097}) {
    rt.Put("x", Tensor::FromFloat("x", {n}, std::vector<float>(n)));
    EXPECT_THROW(session.Run(rt), std::invalid_argument);
    EXPECT_FALSE(rt.Has("y"));
  }
}

TEST(ExecutionPlanner, IsSessionLocalAndLeavesNestedBodiesInDefaultOrder) {
  const std::string domain = "test.planner";
  ModelProto model;
  model.add_opset("", 18);
  model.add_opset(domain, 1);
  auto &function = *model.add_functions();
  function.set_domain(domain);
  function.set_name("Local");
  function.add_input("a");
  function.add_output("b");
  function.add_opset(domain, 1);
  function.add_node("Probe", {"a"}, {"c"}, domain);
  function.add_node("Probe", {"a"}, {"b"}, domain);

  auto &graph = *model.add_graph();
  graph.add_input()->set_name("x");
  graph.add_input()->set_name("cond");
  graph.add_output()->set_name("y");
  graph.add_output()->set_name("z");
  graph.add_node("Probe", {"x"}, {"t"}, domain);
  auto &branch = graph.add_node("If", {"cond"}, {"y"});
  for (const char *name : {"then_branch", "else_branch"}) {
    auto *attr = branch.add_attribute();
    attr->set_name(name);
    attr->set_type(AttributeProto::AttributeType::GRAPH);
    auto &body = *attr->add_g();
    body.add_node("Probe", {"t"}, {"unused"}, domain);
    body.add_node("Local", {"t"}, {"out"}, domain);
    body.add_output()->set_name("out");
  }
  graph.add_node("Probe", {"t"}, {"z"}, domain);

  std::vector<std::string> executed;
  RuntimeContext rt(RuntimeContextOptions{.events_enabled = true});
  rt.set_release_intermediates(true);
  rt.RegisterCustomKernel(domain, "Probe", [&](const NodeProto &node, RuntimeContext &ctx) {
    executed.push_back(node.output(0));
    ctx.Set(node.output(0), ctx.Get(node.input(0)), RuntimeEventKind::kIntermediate);
  });
  rt.Set("cond", Tensor::FromBool("cond", {}, {true}));
  rt.Set("x", Tensor::FromFloat("x", {1}, {5}));
  const ExecutionPlan &cached = rt.GetExecutionPlan(model);
  RuntimeSession default_session(model);
  RuntimeSessionOptions options;
  size_t planner_calls = 0;
  options.execution_planner = [&](std::span<const NodeProto *const> nodes) {
    ++planner_calls;
    EXPECT_EQ(nodes.size(), 3u);
    return std::vector<size_t>{0, 2, 1};
  };
  RuntimeSession custom_session(model, options);
  EXPECT_THROW(RuntimeSession(cached, options), std::invalid_argument);
  const auto verify = [&](RuntimeSession &session, const std::vector<std::string> &order) {
    executed.clear();
    rt.ClearEvents();
    session.Run(rt);
    EXPECT_EQ(executed, order);
    int root_nodes = 0;
    int branch_nodes = 0;
    int root_output = 0;
    for (const auto &event : rt.events()) {
      if (event.name == "z" && event.kind == RuntimeEventKind::kIntermediate &&
          event.action != RuntimeEventAction::kRemove) {
        EXPECT_EQ(event.node_index, 2);
        ++root_output;
      }
      if (event.action != RuntimeEventAction::kRunNode)
        continue;
      if (event.subgraph_attr_name == "then_branch" && event.op_type == "Probe" &&
          event.inputs == std::vector<std::string>{"t"}) {
        EXPECT_EQ(event.subgraph_node_index, 1);
        EXPECT_EQ(event.node_index, 0);
        ++branch_nodes;
      } else if (event.subgraph_attr_name.empty() && event.op_type == "If") {
        EXPECT_EQ(event.node_index, 1);
        ++root_nodes;
      } else if (event.subgraph_attr_name.empty() && event.op_type == "Probe") {
        ASSERT_EQ(event.inputs.size(), 1u);
        EXPECT_EQ(event.node_index, event.inputs[0] == "x" ? 0 : 2);
        ++root_nodes;
      }
    }
    EXPECT_EQ(root_nodes, 3);
    EXPECT_EQ(branch_nodes, 1);
    EXPECT_EQ(root_output, 1);
    EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], 5);
    EXPECT_FLOAT_EQ(rt.Get("z").AsFloat()[0], 5);
    EXPECT_FALSE(rt.Has("t"));
    rt.Remove("y");
    rt.Remove("z");
  };
  for (int i = 0; i < 2; ++i) {
    verify(default_session, {"t", "unused", "c", "b", "z"});
    verify(custom_session, {"t", "z", "unused", "c", "b"});
  }
  EXPECT_EQ(&rt.GetExecutionPlan(model), &cached);
  EXPECT_EQ(cached.nodes().back()->output(0), "z");
  EXPECT_EQ(planner_calls, 1u);
}

TEST(ExecutionPlanner, SelectsOrderForADirectFunctionSession) {
  FunctionProto function;
  function.add_input("x");
  function.add_output("y");
  function.add_output("z");
  function.add_node("Probe", {"x"}, {"y"});
  function.add_node("Probe", {"x"}, {"z"});
  std::vector<std::string> executed;
  std::vector<int64_t> graph_indices;
  RuntimeContext rt;
  rt.RegisterCustomKernel("", "Probe", [&](const NodeProto &node, RuntimeContext &ctx) {
    executed.push_back(node.output(0));
    graph_indices.push_back(ctx.current_node_index());
    ctx.Set(node.output(0), ctx.Get(node.input(0)));
  });
  rt.Set("x", Tensor::FromFloat("x", {1}, {5}));
  RuntimeSession session(function,
                         {.execution_planner = [](auto) { return std::vector<size_t>{1, 0}; }});
  session.Run(rt);
  EXPECT_EQ(executed, (std::vector<std::string>{"z", "y"}));
  EXPECT_EQ(graph_indices, (std::vector<int64_t>{1, 0}));
  EXPECT_FLOAT_EQ(rt.Get("y").AsFloat()[0], 5);
  EXPECT_FLOAT_EQ(rt.Get("z").AsFloat()[0], 5);
}

TEST(ExecutionPlanner, RejectsInvalidPermutationCaptureAndLifetime) {
  GraphProto graph;
  graph.add_node("Identity", {"x"}, {"t"});
  graph.add_node("Identity", {"t"}, {"y"});
  auto &node = graph.add_node("If", {"cond"}, {"z"});
  auto *attr = node.add_attribute();
  attr->set_type(AttributeProto::AttributeType::GRAPH);
  attr->add_g()->add_output()->set_name("t");
  node.add_metadata(core::compute::kReleaseAfterMetadataKey, "t");

  const auto reject = [&](std::vector<size_t> order, std::string_view diagnostic) {
    RuntimeSessionOptions options;
    options.execution_planner = [order](auto) { return order; };
    try {
      RuntimeSession session(graph, options);
      ADD_FAILURE() << "Invalid order was accepted.";
    } catch (const std::invalid_argument &error) {
      EXPECT_NE(std::string_view(error.what()).find(diagnostic), std::string_view::npos)
          << error.what();
    }
  };
  reject({0, 1}, "one index for each node");
  reject({0, 1, 3}, "out of range");
  reject({0, 1, 1}, "duplicate node index");
  reject({1, 0, 2}, "consumes 't' before its producer");
  reject({2, 0, 1}, "consumes 't' before its producer");
  reject({0, 2, 1}, "release_after for 't' precedes its last topological use");
  node.add_metadata(core::compute::kInPlaceReuseMetadataKey, "0:0:equal");
  auto &other = graph.add_node("Identity", {"cond"}, {"other"});
  reject({0, 1, 2, 3}, "in-place reuse of 'cond' precedes its last topological use");
  other.add_metadata(core::compute::kReleaseAfterMetadataKey, "t");
  reject({3, 0, 1, 2}, "release_after for 't' precedes its producer");
}
