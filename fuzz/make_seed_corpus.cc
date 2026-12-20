// Copyright (c) ONNX Project Contributors
// SPDX-License-Identifier: Apache-2.0
//
// Seed corpus generator for the libFuzzer harnesses living next to
// this file. Replaces the former
// ``onnx_light/fuzz/make_seed_corpus.py``: writes one seed file per
// model into the requested output directories so that they can be
// passed directly to libFuzzer (``./fuzz_target <corpus_dir>``) or
// packaged by OSS-Fuzz's build scripts.
//
// Usage:
//   make_seed_corpus <version_converter_out_dir>
//                    <parser_out_dir>
//                    <shape_inference_out_dir>
//                    [external_data_out_dir [reduction_out_dir [native_kernels_out_dir]]]
//
// Model seeds are authored in ONNX text format and serialized to bytes
// via ``OnnxParser``, so the seed bodies stay close to what a human
// would read in the upstream OSS-Fuzz seed-corpus zips.
// External-data seeds use a six-byte header followed by tensor payload bytes.

#include "onnx_manipulations/parser.h"
#include "onnx_proto/onnx.h"

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using ONNX_LIGHT_NAMESPACE::GraphProto;
using ONNX_LIGHT_NAMESPACE::ModelProto;
using ONNX_LIGHT_NAMESPACE::NodeProto;
using ONNX_LIGHT_NAMESPACE::OnnxParser;
using ONNX_LIGHT_NAMESPACE::OperatorSetIdProto;
using ONNX_LIGHT_NAMESPACE::TensorProto;
using ONNX_LIGHT_NAMESPACE::TensorShapeProto;
using ONNX_LIGHT_NAMESPACE::TypeProto;
using ONNX_LIGHT_NAMESPACE::ValueInfoProto;

namespace {

// Builds a serialized ModelProto with explicit, possibly inconsistent graph
// I/O. The graph output need not be produced by the node, so the result can
// carry a topological gap (an output or node input that nothing produces) to
// seed the version converter's undefined-name handling.
std::string make_model_unchecked(const char *op_type, int64_t opset_version,
                                 const std::vector<std::string> &node_inputs,
                                 const std::vector<std::string> &node_outputs,
                                 const std::vector<std::string> &graph_inputs,
                                 const std::vector<std::string> &graph_outputs) {
  auto add_value_info = [](GraphProto *g, bool is_input, const std::string &name) {
    ValueInfoProto *v = is_input ? g->add_input() : g->add_output();
    v->set_name(name);
    TypeProto *t = v->add_type();
    TypeProto::Tensor *tt = t->add_tensor_type();
    tt->set_elem_type(static_cast<int32_t>(TensorProto::DataType::FLOAT));
    tt->add_shape()->add_dim()->set_dim_value(1);
  };

  ModelProto model;
  model.set_ir_version(7);
  model.set_producer_name("oss-fuzz");

  OperatorSetIdProto *opset = model.add_opset_import();
  opset->set_domain("");
  opset->set_version(opset_version);

  std::string graph_name(op_type);
  std::transform(graph_name.begin(), graph_name.end(), graph_name.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  graph_name += "-unchecked";

  GraphProto *graph = model.add_graph();
  graph->set_name(graph_name);

  for (const auto &name : graph_inputs) {
    add_value_info(graph, true, name);
  }
  for (const auto &name : graph_outputs) {
    add_value_info(graph, false, name);
  }

  NodeProto *node = graph->add_node();
  node->set_op_type(op_type);
  for (const auto &name : node_inputs) {
    node->add_input(name);
  }
  for (const auto &name : node_outputs) {
    node->add_output(name);
  }

  std::string out;
  model.SerializeToString(out);
  return out;
}

std::string text_to_serialized_model(const char *text) {
  ModelProto m;
  auto status = OnnxParser::Parse(m, text);
  if (!status.IsOK()) {
    throw std::runtime_error(std::string("seed parse failed: ") + status.ErrorMessage());
  }
  std::string out;
  m.SerializeToString(out);
  return out;
}

void write_file(const std::filesystem::path &dir, const std::string &name,
                const std::string &bytes) {
  std::filesystem::create_directories(dir);
  std::ofstream f(dir / name, std::ios::binary);
  if (!f) {
    throw std::runtime_error("failed to open " + (dir / name).string());
  }
  f.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string external_data_seed(uint8_t operation, uint8_t location, uint8_t flags = 0,
                               uint8_t offset = 0, uint8_t length = 0,
                               const std::string &payload = "seed payload", uint8_t alternate = 0) {
  const char header[] = {static_cast<char>(operation), static_cast<char>(location),
                         static_cast<char>(flags),     static_cast<char>(offset),
                         static_cast<char>(length),    static_cast<char>(alternate)};
  return std::string(header, sizeof(header)) + payload;
}

void write_reduction_seeds(const std::filesystem::path &dir) {
  const auto seed = [&](const char *name, std::initializer_list<uint8_t> bytes) {
    write_file(dir, name, std::string(bytes.begin(), bytes.end()));
  };
  // See fuzz_reduction.cc for the seven-byte header. The tail is repeated to
  // fill the selected shape.
  seed("sum_last_axis.bin", {0x04, 1, 0x22, 2, 3, 0, 0, 5, 128, 250, 40});
  seed("mean_nonadjacent_axes.bin", {0x09, 4, 0x45, 1, 2, 3, 0, 150, 99, 201});
  seed("max_omitted_axes.bin", {0x0f, 8, 0, 1, 0, 3, 2, 255, 7, 170});
  seed("l1_empty_axes_noop.bin", {0x0a, 2, 0, 2, 3, 0, 0, 31, 184, 0});
  seed("mean_empty_axes_reduce_all.bin", {0x05, 1, 0, 2, 1, 0, 0, 127, 135, 204});
  seed("l1_explicit_full_axes.bin", {0x06, 3, 0x13, 1, 2, 0, 0, 10, 147, 30});
}

void write_native_kernel_seeds(const std::filesystem::path &dir) {
  const auto seed = [&](const char *name, std::initializer_list<uint8_t> bytes) {
    write_file(dir, name, std::string(bytes.begin(), bytes.end()));
  };
  // See fuzz_native_kernels.cc for the operator-specific fields after the selector.
  seed("gemm_transposed_bias.bin",
       {0, 1, 2, 1, 31, 32, 224, 16, 8, 24, 40, 56, 72, 88, 104, 248, 64, 128});
  seed("dft_onesided_padding.bin", {1, 1, 2, 4, 25, 32, 64, 224, 16, 240, 96});
  seed("dft_complex_inverse.bin", {1, 0, 2, 1, 10, 32, 16, 64, 240, 224, 96});
  seed("layer_normalization_suffix.bin",
       {2, 1, 1, 1, 15, 16, 32, 240, 80, 48, 96, 160, 64, 32, 224, 64, 96, 20, 40, 60, 80});
  seed("scatter_replacement.bin",
       {3, 2, 1, 4, 1, 2, 16, 32, 48, 64, 80, 96, 240, 224, 0, 128, 128, 0, 128, 0});
  seed("scatter_add_repeated_indices.bin", {3,  1,   2,  3,   2,  0,   16,  32,  48,  64, 80, 96,
                                            32, 224, 64, 192, 96, 160, 128, 128, 128, 0,  0,  0});
}

} // namespace

int main(int argc, char *argv[]) {
  if (argc < 4 || argc > 7) {
    std::cerr << "Usage: " << (argc > 0 ? argv[0] : "make_seed_corpus")
              << " <version_converter_out_dir> <parser_out_dir>"
                 " <shape_inference_out_dir>"
                 " [external_data_out_dir [reduction_out_dir [native_kernels_out_dir]]]\n";
    return 2;
  }
  const std::filesystem::path vc_dir = argv[1];
  const std::filesystem::path parser_dir = argv[2];
  const std::filesystem::path si_dir = argv[3];

  try {
    // version_converter seeds: a handful of single-op models that
    // exercise the per-opset converter dispatch.
    write_file(vc_dir, "average_pool_10.onnx",
               text_to_serialized_model("<ir_version: 5, opset_import: [\"\" : 10]>\n"
                                        "g (float[1, 1, 5, 5] X) => (float[1, 1, 2, 2] Y)\n"
                                        "{ Y = AveragePool<kernel_shape=[2, 2], strides=[2, 2], "
                                        "ceil_mode=0>(X) }"));
    write_file(vc_dir, "depth_to_space_11.onnx",
               text_to_serialized_model("<ir_version: 6, opset_import: [\"\" : 11]>\n"
                                        "g (float[1, 8, 2, 2] X) => (float[1, 2, 4, 4] Y)\n"
                                        "{ Y = DepthToSpace<blocksize=2, mode=\"DCR\">(X) }"));
    write_file(vc_dir, "reshape_4_legacy_ir.onnx",
               text_to_serialized_model("<ir_version: 3, opset_import: [\"\" : 4]>\n"
                                        "g (float[2, 3] X) => (float[3, 2] Y)\n"
                                        "{ Y = Reshape<shape=[3, -1]>(X) }"));
    write_file(vc_dir, "softmax_12.onnx",
               text_to_serialized_model("<\n"
                                        "  ir_version: 7,\n"
                                        "  opset_import: [\"\" : 12]\n"
                                        ">\n"
                                        "agraph (float[N, 4] X) => (float[N, 4] Y)\n"
                                        "{ Y = Softmax(X) }\n"));
    write_file(vc_dir, "softmax_13.onnx",
               text_to_serialized_model("<\n"
                                        "  ir_version: 7,\n"
                                        "  opset_import: [\"\" : 13]\n"
                                        ">\n"
                                        "agraph (float[N, 4] X) => (float[N, 4] Y)\n"
                                        "{ Y = Softmax(X) }\n"));
    write_file(vc_dir, "cast_9_to_float.onnx",
               text_to_serialized_model("<\n"
                                        "  ir_version: 7,\n"
                                        "  opset_import: [\"\" : 9]\n"
                                        ">\n"
                                        "agraph (int64[N] X) => (float[N] Y)\n"
                                        "{ Y = Cast<to=1>(X) }\n"));
    write_file(vc_dir, "relu_15.onnx",
               text_to_serialized_model("<\n"
                                        "  ir_version: 7,\n"
                                        "  opset_import: [\"\" : 15]\n"
                                        ">\n"
                                        "agraph (float[N] X) => (float[N] Y)\n"
                                        "{ Y = Relu(X) }\n"));
    write_file(vc_dir, "sigmoid_15.onnx",
               text_to_serialized_model("<\n"
                                        "  ir_version: 7,\n"
                                        "  opset_import: [\"\" : 15]\n"
                                        ">\n"
                                        "agraph (float[N] X) => (float[N] Y)\n"
                                        "{ Y = Sigmoid(X) }\n"));
    // Models with a topological gap (an output or node input that nothing
    // produces) seed graphProtoToGraph's undefined-name handling directly.
    write_file(vc_dir, "identity_13_output_undefined.onnx",
               make_model_unchecked("Identity", 13, {"X"}, {"Y"}, {"X"}, {"Z"}));
    write_file(vc_dir, "add_13_output_partial_undefined.onnx",
               make_model_unchecked("Add", 13, {"X", "X"}, {"Y"}, {"X"}, {"Y", "Z"}));
    write_file(vc_dir, "add_13_node_input_undefined.onnx",
               make_model_unchecked("Add", 13, {"X", "W"}, {"Y"}, {"X"}, {"Y"}));

    // Parser seeds include raw literals and malformed numeric conversions.
    write_file(parser_dir, "string_escapes.txt", "quote: \" backslash: \\ newline: \n");
    write_file(parser_dir, "string_nul.txt", std::string("before\0after", 12));
    write_file(parser_dir, "string_unicode.txt", "\xc3\xa9\xe4\xb8\xad\xf0\x9f\x99\x82");
    const std::vector<std::pair<std::string, std::string>> literals = {
        {"int64_min", "-9223372036854775808"},
        {"int64_max", "9223372036854775807"},
        {"int64_overflow", "9223372036854775808"},
        {"int64_underflow", "-9223372036854775809"},
        {"uint64_max", "18446744073709551615"},
        {"uint64_overflow", "18446744073709551616"},
        {"negative", "-1"},
        {"negative_zero", "-0"},
        {"long_integer", std::string(128, '9')},
        {"float_overflow", "1e1000"},
        {"negative_float_overflow", "-1e1000"},
        {"float_subnormal", "1.401298464324817e-45"},
        {"double_subnormal", "4.9406564584124654e-324"},
        {"double_rounding", "1.0000000596046447753906250000000001"},
        {"long_exponent", "1e99999999999999999"},
        {"float_underflow", "-1e-1000"},
        {"incomplete_exponent", "1e+"},
        {"infinity", "inf"},
        {"nan", "nan"}};
    for (const auto &[name, literal] : literals) {
      write_file(parser_dir, "literal_" + name + ".txt", literal);
      const std::vector<std::pair<std::string, std::string>> contexts = {
          {"attribute", "value_int=" + literal},
          {"float_attribute", "value_float: float=" + literal},
          {"dimension", "value=int64[" + literal + "] {0}"},
          {"int64_tensor", "value=int64[1] {" + literal + "}"},
          {"uint64_tensor", "value=uint64[1] {" + literal + "}"},
          {"double_tensor", "value=double[1] {" + literal + "}"}};
      for (const auto &[context, body] : contexts) {
        const std::string node = "Y = Constant<" + body + ">()";
        const std::string graph = "numeric () => () { " + node + " }\n";
        write_file(parser_dir, "node_" + context + "_" + name + ".txt", node);
        write_file(parser_dir, "graph_" + context + "_" + name + ".txt", graph);
        write_file(parser_dir, "model_" + context + "_" + name + ".txt",
                   "<ir_version: 8, opset_import: [\"\": 18]>\n" + graph);
      }
    }
    write_file(parser_dir, "basic_matmul_softmax.txt",
               "<\n"
               "  ir_version: 7,\n"
               "  opset_import: [\"\" : 10]\n"
               ">\n"
               "agraph (float[N, 128] X, float[128, 10] W, float[10] B) => (float[N] C)\n"
               "{\n"
               "   T = MatMul(X, W)\n"
               "   S = Add(T, B)\n"
               "   C = Softmax(S)\n"
               "}\n");
    write_file(parser_dir, "multi_opset.txt",
               "<\n"
               "  ir_version: 7,\n"
               "  opset_import: [\"\" : 10, \"com.microsoft\" : 1]\n"
               ">\n"
               "agraph (float[N] X) => (float[N] Y)\n"
               "{ Y = Relu(X) }\n");
    write_file(parser_dir, "model_with_metadata.txt",
               "<\n"
               "  ir_version: 9,\n"
               "  opset_import: [\"\" : 15],\n"
               "  producer_name: \"oss-fuzz-seed\",\n"
               "  producer_version: \"1.0\",\n"
               "  model_version: 1,\n"
               "  doc_string: \"seed model for fuzz_parser\"\n"
               ">\n"
               "agraph (float[N] x) => (float[N] y)\n"
               "{ y = Relu(x) }\n");

    // shape-inference seeds: serialized ModelProtos. The harness
    // loads each seed via ParseFromString and then runs InferShapes.
    write_file(si_dir, "linear_relu_sigmoid.onnx",
               text_to_serialized_model("<\n"
                                        "  ir_version: 7,\n"
                                        "  opset_import: [\"\" : 15]\n"
                                        ">\n"
                                        "agraph (float[1, 4] X) => (float[1, 4] Y)\n"
                                        "{\n"
                                        "   T = Relu(X)\n"
                                        "   Y = Sigmoid(T)\n"
                                        "}\n"));
    write_file(si_dir, "matmul_4x8_8x2.onnx",
               text_to_serialized_model("<\n"
                                        "  ir_version: 7,\n"
                                        "  opset_import: [\"\" : 15]\n"
                                        ">\n"
                                        "agraph (float[4, 8] A, float[8, 2] B) => (float[4, 2] Y)\n"
                                        "{ Y = MatMul(A, B) }\n"));
    write_file(si_dir, "concat_axis0.onnx",
               text_to_serialized_model("<\n"
                                        "  ir_version: 7,\n"
                                        "  opset_import: [\"\" : 15]\n"
                                        ">\n"
                                        "agraph (float[2, 4] A, float[3, 4] B) => (float[5, 4] Y)\n"
                                        "{ Y = Concat<axis=0>(A, B) }\n"));
    // Keep these as ordinary models so mutations can reach the same inference paths.
    write_file(si_dir, "eyelike_unknown_producer.onnx", text_to_serialized_model(R"(
<ir_version: 9, opset_import: ["" : 22, "custom.domain" : 1]>
agraph (float[2, 3] X) => (Y) {
  T = custom.domain.Unknown(X)
  Y = EyeLike<dtype=7>(T)
}
)"));
    write_file(si_dir, "if_captures_typed_inputs.onnx", text_to_serialized_model(R"(
<ir_version: 8, opset_import: ["" : 16]>
agraph (bool C, float[2, 3] X, float[2, 1] Z) => (Y) {
  Y = If<
    then_branch = then_graph () => (T) { T = Add(X, Z) },
    else_branch = else_graph () => (E) { E = Identity(X) }
  >(C)
}
)"));
    write_file(si_dir, "loop_carried_tensor.onnx", text_to_serialized_model(R"(
<ir_version: 8, opset_import: ["" : 16]>
agraph (float[2] X) => (Y) <int64 Trips = {2}, bool Cond = {1}> {
  Y = Loop<body = loop_body (int64 I, bool B, float[2] State) => (NextCond, NextState) {
    NextCond = Identity(B)
    NextState = Identity(State)
  }>(Trips, Cond, X)
}
)"));
    write_file(si_dir, "scan_state_and_sequence.onnx", text_to_serialized_model(R"(
<ir_version: 8, opset_import: ["" : 16]>
agraph (float[2] Init, float[3, 2] X) => (Final, Y) {
  Final, Y = Scan<num_scan_inputs=1,
    body = scan_body (float[2] State, float[2] Item) => (Next, ScanOut) {
      Next = Add(State, Item)
      ScanOut = Identity(Next)
    }>(Init, X)
}
)"));
    write_file(si_dir, "slice_optional_input.onnx", text_to_serialized_model(R"(
<ir_version: 8, opset_import: ["" : 16]>
agraph (float[4] X) => (Y) <int64[1] Starts = {0}, int64[1] Ends = {9223372036854775807},
                           int64[1] Steps = {2}> {
  Y = Slice(X, Starts, Ends, "", Steps)
}
)"));
    write_file(si_dir, "shape_data_propagation.onnx", text_to_serialized_model(R"(
<ir_version: 10, opset_import: ["" : 24]>
agraph (float[0, 3] X, float[1, 3] V) => (Y) {
  Dims = Shape(X)
  Y = Expand(V, Dims)
}
)"));
#ifdef ONNX_ML
    write_file(si_dir, "label_encoder_ml.onnx", text_to_serialized_model(R"(
<ir_version: 8, opset_import: ["" : 16, "ai.onnx.ml" : 2]>
agraph (string[3] X) => (Y) {
  Y = ai.onnx.ml.LabelEncoder<keys_strings=["a"], values_int64s=[1]>(X)
}
)"));
#endif
    if (argc >= 5) {
      const std::filesystem::path external_dir = argv[4];
      write_file(external_dir, "metadata_duplicates_unknown.bin",
                 external_data_seed(0, 0, 0x0f, 3, 10));
      write_file(external_dir, "load_regular.bin", external_data_seed(1, 0));
      write_file(external_dir, "load_traversal.bin", external_data_seed(1, 3));
      write_file(external_dir, "load_absolute.bin", external_data_seed(1, 5));
      write_file(external_dir, "load_symlink.bin", external_data_seed(1, 6));
      write_file(external_dir, "load_hardlink.bin", external_data_seed(1, 7));
      write_file(external_dir, "load_hardlink_zero_length.bin", external_data_seed(1, 7, 0, 1, 1));
      write_file(external_dir, "load_oversized_length.bin", external_data_seed(1, 0, 0, 1, 7));
      write_file(external_dir, "load_windows_unc.bin", external_data_seed(1, 9));
      write_file(external_dir, "load_windows_drive.bin", external_data_seed(1, 11));
      write_file(external_dir, "save_regular.bin", external_data_seed(2, 2, 0, 1, 2, "s"));
      write_file(external_dir, "save_hardlink.bin", external_data_seed(2, 7, 0, 1, 2, "s"));
      write_file(external_dir, "model_out_of_bounds.bin", external_data_seed(3, 0, 0, 8, 10));
      write_file(external_dir, "model_read_regular.bin", external_data_seed(3, 0, 0, 1, 2));
      write_file(external_dir, "model_read_no_copy.bin", external_data_seed(3, 0, 64, 1, 2));
      write_file(external_dir, "write_overlapping_offsets.bin",
                 external_data_seed(4, 2, 0, 1, 2, "s", 1));
      write_file(external_dir, "model_load_regular.bin", external_data_seed(5, 0));
      write_file(external_dir, "model_load_hardlink.bin", external_data_seed(5, 7));
      write_file(external_dir, "save_model_traversal.bin", external_data_seed(6, 3));
      write_file(external_dir, "save_model_regular.bin", external_data_seed(6, 0));
      write_file(external_dir, "model_roundtrip.bin", external_data_seed(7, 0));
    }
    if (argc >= 6) {
      write_reduction_seeds(argv[5]);
    }
    if (argc == 7) {
      write_native_kernel_seeds(argv[6]);
    }
  } catch (const std::exception &ex) {
    std::cerr << "make_seed_corpus: " << ex.what() << "\n";
    return 1;
  }
  return 0;
}
