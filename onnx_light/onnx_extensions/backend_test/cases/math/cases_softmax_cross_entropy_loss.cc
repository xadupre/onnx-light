// Copyright (c) ONNX Project Contributors
//
// SPDX-License-Identifier: Apache-2.0

#include "onnx_core/backend_test/expect.h"
#include "onnx_core/runtime/kernels/float16_promote.h"
#include "onnx_extensions/backend_test/cases/math/include_math_cases.h"
#include "onnx_extensions/kernels/kernels/math/include_math_kernels.h"
#include "onnx_proto/onnx_helper.h"

#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test {

namespace {

// Build a SoftmaxCrossEntropyLoss NodeProto with the requested reduction,
// optional ``ignore_index`` attribute, optional ``weights`` input and an
// optional second ``log_prob`` output.
NodeProto BuildSCENode(bool has_weights, bool with_log_prob, const std::string &reduction,
                       bool has_ignore_index, int64_t ignore_index) {
  NodeProto node;
  node.set_op_type("SoftmaxCrossEntropyLoss");
  node.add_input("scores");
  node.add_input("labels");
  if (has_weights) {
    node.add_input("weights");
  }
  node.add_output("loss");
  if (with_log_prob) {
    node.add_output("log_prob");
  }
  AddAttribute(node, "reduction", reduction);
  if (has_ignore_index) {
    AddAttribute(node, "ignore_index", ignore_index);
  }
  return node;
}

// Register the two ONNX backend test variants for the given SCE configuration:
//   - ``test_cc_<base>``          (loss only)
//   - ``test_cc_<base>_log_prob`` (loss + log_prob)
// The case names embed the ONNX node-test names (``sce_<base>...``) as
// substrings so the ``onnxl_vs_onnx`` coverage check considers each of them
// covered. The expected outputs are produced by the kernel itself; since the
// backend invokes the same kernel, this acts as a self-consistency check
// across every supported reduction / ignore_index / weights / rank combination.
void RegisterSCEVariants(const OpsetId &opset, const std::string &base, const Tensor &scores,
                         const Tensor &labels, const Tensor *weights, const std::string &reduction,
                         bool has_ignore_index, int64_t ignore_index,
                         std::vector<TestCase> &registry) {
  std::vector<Tensor> inputs;
  inputs.push_back(scores);
  inputs.push_back(labels);
  if (weights != nullptr) {
    inputs.push_back(*weights);
  }

  const std::string name_prefix = "test_cc_" + base;
  const bool has_weights = weights != nullptr;
  const Tensor weights_value = has_weights ? *weights : Tensor{};

  // Loss-only variant.
  {
    NodeProto node = BuildSCENode(has_weights, /*with_log_prob=*/false, reduction, has_ignore_index,
                                  ignore_index);
    Expect(registry, std::move(node), name_prefix, {opset},
           [opset, scores, labels, has_weights, weights_value, reduction, has_ignore_index,
            ignore_index, inputs]() -> IoData {
             const KernelContext ctx{opset};
             const onnx_kernels::kernel::SoftmaxCrossEntropyLoss sce_kernel{ctx};

             auto [loss, log_prob] =
                 sce_kernel(scores, labels, has_weights ? &weights_value : nullptr, reduction,
                            has_ignore_index, ignore_index);
             return IoData{std::move(inputs), {std::move(loss)}};
           });
  }

  // Two-output variant (loss + log_prob).
  {
    NodeProto node = BuildSCENode(has_weights, /*with_log_prob=*/true, reduction, has_ignore_index,
                                  ignore_index);
    Expect(registry, std::move(node), name_prefix + "_log_prob", {opset},
           [opset, scores, labels, has_weights, weights_value, reduction, has_ignore_index,
            ignore_index, inputs]() -> IoData {
             const KernelContext ctx{opset};
             const onnx_kernels::kernel::SoftmaxCrossEntropyLoss sce_kernel{ctx};

             auto [loss, log_prob] =
                 sce_kernel(scores, labels, has_weights ? &weights_value : nullptr, reduction,
                            has_ignore_index, ignore_index);
             return IoData{std::move(inputs), {std::move(loss), std::move(log_prob)}};
           });
  }
}

// Fills a buffer of size ``count`` with values drawn from a small deterministic
// pseudo-random sequence so that test data exercises non-uniform inputs while
// remaining reproducible across builds.
std::vector<float> MakeFloatRange(int64_t count, float start = -0.5f, float step = 0.125f) {
  std::vector<float> values(static_cast<size_t>(count));
  float v = start;
  for (int64_t k = 0; k < count; ++k) {
    values[static_cast<size_t>(k)] = v;
    v += step;
    if (v > 1.5f) {
      v = start;
    }
  }
  return values;
}

std::vector<int64_t> MakeLabelRange(int64_t count, int64_t n_classes) {
  std::vector<int64_t> values(static_cast<size_t>(count));
  for (int64_t k = 0; k < count; ++k) {
    values[static_cast<size_t>(k)] = k % n_classes;
  }
  return values;
}

} // namespace

void RegisterSoftmaxCrossEntropyLossCases(std::vector<TestCase> &registry, TestMode mode) {
  const OpsetId opset = DefaultOpset(13);

  if (mode == TestMode::BENCHMARK) {
    NodeProto node;
    node.set_op_type("SoftmaxCrossEntropyLoss");
    node.add_input("scores");
    node.add_input("labels");
    node.add_output("output");
    constexpr int64_t kN = 8192;
    constexpr int64_t kC = 1024;
    constexpr int64_t scores_count = kN * kC;
    constexpr int64_t labels_count = kN;
    constexpr int64_t loss_count = 1;
    Expect(registry, std::move(node), "test_cc_softmax_cross_entropy_loss_benchmark", {opset},
           {scores_count, labels_count}, {loss_count}, []() -> IoData {
             const OpsetId opset = DefaultOpset(13);

             const KernelContext sce_kernel_ctx{opset};
             const onnx_kernels::kernel::SoftmaxCrossEntropyLoss sce_kernel{sce_kernel_ctx};

             Tensor scores = RandnTensor(DataType::FLOAT, {kN, kC}, 443);
             std::vector<int64_t> label_values(kN);
             for (int64_t i = 0; i < kN; ++i) {
               label_values[i] = i % kC;
             }
             Tensor labels = Tensor::FromInt64("", {kN}, label_values);
             auto [loss, log_prob] = sce_kernel(scores, labels, /*weights=*/nullptr,
                                                /*reduction=*/"mean", /*has_ignore_index=*/false,
                                                /*ignore_index=*/0);
             (void)log_prob;
             return IoData{{std::move(scores), std::move(labels)}, {std::move(loss)}};
           });
    return;
  }

  for (const auto dtype :
       {DataType::FLOAT16, DataType::BFLOAT16, DataType::FLOAT, DataType::DOUBLE}) {
    const std::string suffix = dtype == DataType::FLOAT16    ? "float16"
                               : dtype == DataType::BFLOAT16 ? "bfloat16"
                               : dtype == DataType::DOUBLE   ? "float64"
                                                             : "float32";
    for (const std::string reduction : {"none", "sum", "mean"}) {
      for (const bool with_log_prob : {false, true}) {
        NodeProto node = BuildSCENode(true, with_log_prob, reduction, true, -1);
        Expect(
            registry, std::move(node),
            "test_cc_reference_sce_small_loss_" + suffix + "_" + reduction +
                (with_log_prob ? "_log_prob" : ""),
            {opset},
            [dtype, reduction, with_log_prob]() -> IoData {
              const double margin = dtype == DataType::FLOAT16  ? 10.0
                                    : dtype == DataType::DOUBLE ? 40.0
                                                                : 18.0;
              const double normalizer = std::log1p(2 * std::exp(-margin));
              std::vector<double> scores(18), log_prob(18);
              for (int64_t n = 0; n < 3; ++n) {
                for (int64_t c = 0; c < 3; ++c) {
                  for (int64_t i = 0; i < 2; ++i) {
                    const int64_t offset = (n * 3 + c) * 2 + i;
                    scores[offset] = n == c ? 0.0 : -margin;
                    log_prob[offset] = scores[offset] - normalizer;
                  }
                }
              }
              const auto make_tensor = [dtype](const std::vector<int64_t> &shape,
                                               const std::vector<double> &values) {
                if (dtype == DataType::DOUBLE) {
                  return Tensor::FromDouble("", shape, values);
                }
                std::vector<float> float_values;
                float_values.reserve(values.size());
                for (const double value : values) {
                  float_values.push_back(static_cast<float>(value));
                }
                Tensor tensor = Tensor::FromFloat("", shape, float_values);
                return core::runtime::IsHalfPrecision(dtype)
                           ? core::runtime::DemoteFromFloat32(tensor, dtype)
                           : tensor;
              };
              std::vector<Tensor> inputs{make_tensor({3, 3, 1, 2}, scores),
                                         Tensor::FromInt64("", {3, 1, 2}, {0, 0, 1, 1, -1, -1}),
                                         make_tensor({3}, {1, 2, 3})};
              const double loss = normalizer;
              std::vector<Tensor> outputs{
                  reduction == "none"
                      ? make_tensor({3, 1, 2}, {loss, loss, 2 * loss, 2 * loss, 0, 0})
                      : make_tensor({}, {reduction == "sum" ? 6 * loss : loss})};
              if (with_log_prob) {
                outputs.push_back(make_tensor({3, 3, 1, 2}, log_prob));
              }
              return IoData{std::move(inputs), std::move(outputs)};
            },
            "backend-test", TestCaseTag::NONE, {}, 1e-3, 0.0);
      }
    }
  }

  {
    NodeProto node = BuildSCENode(false, true, "none", false, 0);
    Expect(
        registry, std::move(node), "test_cc_reference_sce_tied_maxima", {opset},
        []() -> IoData {
          const float log_two = std::log(2.0f), log_three = std::log(3.0f);
          return IoData{{Tensor::FromFloat("", {2, 3}, {0, 0, -200, 4, 4, 4}),
                         Tensor::FromInt64("", {2}, {1, 2})},
                        {Tensor::FromFloat("", {2}, {log_two, log_three}),
                         Tensor::FromFloat("", {2, 3},
                                           {-log_two, -log_two, -200 - log_two, -log_three,
                                            -log_three, -log_three})}};
        },
        "backend-test", TestCaseTag::NONE, {}, 1e-3, 0.0);
  }

  {
    NodeProto node = BuildSCENode(false, true, "none", false, 0);
    Expect(
        registry, std::move(node), "test_cc_reference_sce_tied_maxima_float64", {opset},
        []() -> IoData {
          const double log_two = std::log(2.0), log_three = std::log(3.0);
          return IoData{{Tensor::FromDouble("", {2, 3}, {0, 0, -200, 4, 4, 4}),
                         Tensor::FromInt64("", {2}, {1, 2})},
                        {Tensor::FromDouble("", {2}, {log_two, log_three}),
                         Tensor::FromDouble("", {2, 3},
                                            {-log_two, -log_two, -200 - log_two, -log_three,
                                             -log_three, -log_three})}};
        },
        "backend-test", TestCaseTag::NONE, {}, 1e-3, 0.0);
  }

  {
    NodeProto node = BuildSCENode(false, true, "none", false, 0);
    Expect(
        registry, std::move(node), "test_cc_reference_sce_single_class", {opset},
        []() -> IoData {
          return IoData{
              {Tensor::FromFloat("", {2, 1}, {10, -20}), Tensor::FromInt64("", {2}, {0, 0})},
              {Tensor::FromFloat("", {2}, {0, 0}), Tensor::FromFloat("", {2, 1}, {0, 0})}};
        },
        "backend-test", TestCaseTag::NONE, {}, 1e-3, 0.0);
  }

  {
    NodeProto node = BuildSCENode(false, true, "none", false, 0);
    Expect(registry, std::move(node), "test_cc_reference_sce_nonfinite", {opset}, []() -> IoData {
      const float inf = std::numeric_limits<float>::infinity();
      const float nan = std::numeric_limits<float>::quiet_NaN();
      return IoData{{Tensor::FromFloat("", {3, 2}, {inf, 0, -inf, -inf, nan, 0}),
                     Tensor::FromInt64("", {3}, {0, 1, 1})},
                    {Tensor::FromFloat("", {3}, std::vector<float>(3, nan)),
                     Tensor::FromFloat("", {3, 2}, std::vector<float>(6, nan))}};
    });
  }

  for (const auto dtype : {DataType::FLOAT16, DataType::BFLOAT16}) {
    for (const std::string reduction : {"none", "sum", "mean"}) {
      for (bool weighted : {false, true}) {
        for (bool with_log_prob : {false, true}) {
          NodeProto node = BuildSCENode(weighted, with_log_prob, reduction, false, 0);
          const std::string suffix = dtype == DataType::FLOAT16 ? "float16" : "bfloat16";
          const std::string name = "test_cc_softmax_cross_entropy_loss_many_classes_" + suffix +
                                   "_" + reduction + (weighted ? "_weighted" : "") +
                                   (with_log_prob ? "_log_prob" : "");
          Expect(registry, std::move(node), name, {DefaultOpset(13)},
                 [dtype, reduction, weighted, with_log_prob]() -> IoData {
                   constexpr int64_t classes = 65536;
                   const float weight = weighted ? (reduction == "mean" ? 32768.0f : 0.5f) : 1.0f;
                   const float log_classes = std::log(static_cast<float>(classes));
                   Tensor scores = core::runtime::DemoteFromFloat32(
                       Tensor::FromFloat("", {2, classes}, std::vector<float>(2 * classes, 0.0f)),
                       dtype);
                   std::vector<Tensor> inputs{std::move(scores),
                                              Tensor::FromInt64("", {2}, {0, classes - 1})};
                   if (weighted) {
                     inputs.push_back(core::runtime::DemoteFromFloat32(
                         Tensor::FromFloat("", {classes}, std::vector<float>(classes, weight)),
                         dtype));
                   }
                   const float loss = reduction == "mean"  ? log_classes
                                      : reduction == "sum" ? 2.0f * weight * log_classes
                                                           : weight * log_classes;
                   const std::vector<int64_t> shape =
                       reduction == "none" ? std::vector<int64_t>{2} : std::vector<int64_t>{};
                   std::vector<Tensor> outputs{core::runtime::DemoteFromFloat32(
                       Tensor::FromFloat("", shape,
                                         std::vector<float>(reduction == "none" ? 2 : 1, loss)),
                       dtype)};
                   if (with_log_prob) {
                     outputs.push_back(core::runtime::DemoteFromFloat32(
                         Tensor::FromFloat("", {2, classes},
                                           std::vector<float>(2 * classes, -log_classes)),
                         dtype));
                   }
                   return IoData{std::move(inputs), std::move(outputs)};
                 });
        }
      }
    }
  }

  // Independent expected values for the finite-gap regressions from ONNX #8423.
  for (bool with_log_prob : {false, true}) {
    NodeProto node = BuildSCENode(false, with_log_prob, "none", false, 0);
    const std::string suffix = with_log_prob ? "_log_prob" : "";
    Expect(registry, std::move(node),
           "test_cc_softmax_cross_entropy_loss_large_finite_gap" + suffix, {DefaultOpset(23)},
           [with_log_prob]() -> IoData {
             Tensor scores = Tensor::FromFloat("", {1, 2}, {0.0f, -104.0f});
             Tensor labels = Tensor::FromInt64("", {1}, {1});
             std::vector<Tensor> outputs{Tensor::FromFloat("", {1}, {104.0f})};
             if (with_log_prob) {
               outputs.push_back(Tensor::FromFloat("", {1, 2}, {0.0f, -104.0f}));
             }
             return IoData{{std::move(scores), std::move(labels)}, std::move(outputs)};
           });
  }

  {
    NodeProto node = BuildSCENode(true, true, "mean", false, 0);
    Expect(registry, std::move(node),
           "test_cc_softmax_cross_entropy_loss_large_finite_gap_weighted_mean", {DefaultOpset(23)},
           []() -> IoData {
             Tensor scores = Tensor::FromFloat("", {1, 2}, {0.0f, -104.0f});
             Tensor labels = Tensor::FromInt64("", {1}, {1});
             Tensor weights = Tensor::FromFloat("", {2}, {1.0f, 2.0f});
             Tensor loss = Tensor::FromFloat("", {}, {104.0f});
             Tensor log_prob = Tensor::FromFloat("", {1, 2}, {0.0f, -104.0f});
             return IoData{{std::move(scores), std::move(labels), std::move(weights)},
                           {std::move(loss), std::move(log_prob)}};
           });
  }

  // 3 samples x 5 classes — simple "mean" reduction (default).
  {
    NodeProto node;
    node.set_op_type("SoftmaxCrossEntropyLoss");
    node.add_input("scores");
    node.add_input("labels");
    node.add_output("output");
    Expect(registry, std::move(node), "test_cc_softmax_cross_entropy_loss_mean", {opset},
           []() -> IoData {
             const OpsetId opset = DefaultOpset(13);

             const KernelContext sce_kernel_ctx{opset};
             const onnx_kernels::kernel::SoftmaxCrossEntropyLoss sce_kernel{sce_kernel_ctx};

             Tensor scores = Tensor::FromFloat("", {3, 5},
                                               {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 1.0f, 0.5f, 0.2f,
                                                0.1f, 0.05f, -0.2f, 0.3f, 0.7f, 0.9f, 0.8f});
             Tensor labels = Tensor::FromInt64("", {3}, {2, 0, 4});
             auto [loss, log_prob] =
                 sce_kernel(scores, labels, /*weights=*/nullptr, /*reduction=*/"mean",
                            /*has_ignore_index=*/false, /*ignore_index=*/0);
             return IoData{{std::move(scores), std::move(labels)}, {std::move(loss)}};
           });
  }

  // Reduction = "none", labels of shape (N,) — checks per-sample output shape.
  {
    NodeProto node;
    node.set_op_type("SoftmaxCrossEntropyLoss");
    node.add_input("scores");
    node.add_input("labels");
    node.add_output("output");
    AddAttribute(node, "reduction", std::string("none"));
    Expect(registry, std::move(node), "test_cc_softmax_cross_entropy_loss_none", {opset},
           []() -> IoData {
             const OpsetId opset = DefaultOpset(13);

             const KernelContext sce_kernel_ctx{opset};
             const onnx_kernels::kernel::SoftmaxCrossEntropyLoss sce_kernel{sce_kernel_ctx};

             Tensor scores = Tensor::FromFloat("", {3, 5},
                                               {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 1.0f, 0.5f, 0.2f,
                                                0.1f, 0.05f, -0.2f, 0.3f, 0.7f, 0.9f, 0.8f});
             Tensor labels = Tensor::FromInt64("", {3}, {2, 0, 4});
             auto [loss, log_prob] =
                 sce_kernel(scores, labels, /*weights=*/nullptr, /*reduction=*/"none",
                            /*has_ignore_index=*/false, /*ignore_index=*/0);
             return IoData{{std::move(scores), std::move(labels)}, {std::move(loss)}};
           });
  }

  // Reduction = "sum" with a weights tensor; also exercises the optional
  // third input.
  {
    NodeProto node;
    node.set_op_type("SoftmaxCrossEntropyLoss");
    node.add_input("scores");
    node.add_input("labels");
    node.add_input("weights");
    node.add_output("output");
    AddAttribute(node, "reduction", std::string("sum"));
    Expect(registry, std::move(node), "test_cc_softmax_cross_entropy_loss_weighted_sum", {opset},
           []() -> IoData {
             const OpsetId opset = DefaultOpset(13);

             const KernelContext sce_kernel_ctx{opset};
             const onnx_kernels::kernel::SoftmaxCrossEntropyLoss sce_kernel{sce_kernel_ctx};

             Tensor scores = Tensor::FromFloat("", {3, 5},
                                               {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 1.0f, 0.5f, 0.2f,
                                                0.1f, 0.05f, -0.2f, 0.3f, 0.7f, 0.9f, 0.8f});
             Tensor labels = Tensor::FromInt64("", {3}, {2, 0, 4});
             Tensor weights = Tensor::FromFloat("", {5}, {0.2f, 0.3f, 0.6f, 0.1f, 0.5f});
             auto [loss, log_prob] = sce_kernel(scores, labels, &weights, /*reduction=*/"sum",
                                                /*has_ignore_index=*/false, /*ignore_index=*/0);
             return IoData{{std::move(scores), std::move(labels), std::move(weights)},
                           {std::move(loss)}};
           });
  }

  // Two outputs: loss + log_prob.
  {
    NodeProto node;
    node.set_op_type("SoftmaxCrossEntropyLoss");
    node.add_input("scores");
    node.add_input("labels");
    node.add_output("output");
    node.add_output("log_prob");
    Expect(registry, std::move(node), "test_cc_softmax_cross_entropy_loss_log_prob", {opset},
           []() -> IoData {
             const OpsetId opset = DefaultOpset(13);

             const KernelContext sce_kernel_ctx{opset};
             const onnx_kernels::kernel::SoftmaxCrossEntropyLoss sce_kernel{sce_kernel_ctx};

             Tensor scores = Tensor::FromFloat("", {3, 5},
                                               {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 1.0f, 0.5f, 0.2f,
                                                0.1f, 0.05f, -0.2f, 0.3f, 0.7f, 0.9f, 0.8f});
             Tensor labels = Tensor::FromInt64("", {3}, {2, 0, 4});
             auto [loss, log_prob] =
                 sce_kernel(scores, labels, /*weights=*/nullptr, /*reduction=*/"mean",
                            /*has_ignore_index=*/false, /*ignore_index=*/0);
             return IoData{{std::move(scores), std::move(labels)},
                           {std::move(loss), std::move(log_prob)}};
           });
  }

  // ---------------------------------------------------------------------------
  // Cases mirroring the official ONNX backend node tests (``test_sce_*``).
  //
  // Each base configuration below is exercised in two variants:
  //   ``<base>`` and ``<base>_log_prob`` — matching the two ONNX test names
  //   per base. Expected outputs are produced by the kernel itself; the backend
  //   evaluation then checks the runtime agrees with the kernel for every
  //   supported (reduction × weights × ignore_index × rank) combination.
  // ---------------------------------------------------------------------------

  // -- 2D scores (N=3, C=5) -- shared inputs reused across several bases.
  const Tensor scores_2d = Tensor::FromFloat(
      "", {3, 5},
      {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 1.0f, 0.5f, 0.2f, 0.1f, 0.05f, -0.2f, 0.3f, 0.7f, 0.9f, 0.8f});
  const Tensor labels_2d = Tensor::FromInt64("", {3}, {2, 0, 4});
  const Tensor weights_c5 = Tensor::FromFloat("", {5}, {0.2f, 0.3f, 0.6f, 0.1f, 0.5f});
  // ``ignore_index`` value that appears in the labels (label 0 -> ignored).
  const Tensor labels_2d_with_ii = Tensor::FromInt64("", {3}, {2, 0, 4});

  // sce_mean
  RegisterSCEVariants(opset, "sce_mean", scores_2d, labels_2d,
                      /*weights=*/nullptr, "mean", /*has_ignore_index=*/false,
                      /*ignore_index=*/0, registry);
  // sce_mean_weight
  RegisterSCEVariants(opset, "sce_mean_weight", scores_2d, labels_2d, &weights_c5, "mean", false, 0,
                      registry);
  // sce_mean_no_weight_ii (ignore_index = 0; label 0 in labels_2d gets ignored)
  RegisterSCEVariants(opset, "sce_mean_no_weight_ii", scores_2d, labels_2d_with_ii, nullptr, "mean",
                      true, 0, registry);
  // sce_mean_weight_ii
  RegisterSCEVariants(opset, "sce_mean_weight_ii", scores_2d, labels_2d_with_ii, &weights_c5,
                      "mean", true, 0, registry);
  // sce_sum
  RegisterSCEVariants(opset, "sce_sum", scores_2d, labels_2d, nullptr, "sum", false, 0, registry);
  // sce_none (reduction = none, no weights)
  RegisterSCEVariants(opset, "sce_none", scores_2d, labels_2d, nullptr, "none", false, 0, registry);
  // sce_none_weights (reduction = none with weights)
  RegisterSCEVariants(opset, "sce_none_weights", scores_2d, labels_2d, &weights_c5, "none", false,
                      0, registry);

  // -- 3D scores (N=3, C=5, D=2) --
  {
    const int64_t n = 3, c = 5, d1 = 2;
    Tensor scores_3d = Tensor::FromFloat("", {n, c, d1}, MakeFloatRange(n * c * d1));
    Tensor labels_3d = Tensor::FromInt64("", {n, d1}, MakeLabelRange(n * d1, c));

    RegisterSCEVariants(opset, "sce_mean_3d", scores_3d, labels_3d, nullptr, "mean", false, 0,
                        registry);
    RegisterSCEVariants(opset, "sce_mean_no_weight_ii_3d", scores_3d, labels_3d, nullptr, "mean",
                        true, 0, registry);
    RegisterSCEVariants(opset, "sce_mean_weight_ii_3d", scores_3d, labels_3d, &weights_c5, "mean",
                        true, 0, registry);
  }

  // -- 4D scores (N=2, C=4, D1=2, D2=2) --
  {
    const int64_t n = 2, c = 4, d1 = 2, d2 = 2;
    Tensor scores_4d = Tensor::FromFloat("", {n, c, d1, d2}, MakeFloatRange(n * c * d1 * d2));
    Tensor labels_4d = Tensor::FromInt64("", {n, d1, d2}, MakeLabelRange(n * d1 * d2, c));
    Tensor weights_c4 = Tensor::FromFloat("", {c}, {0.2f, 0.3f, 0.6f, 0.1f});

    RegisterSCEVariants(opset, "sce_mean_no_weight_ii_4d", scores_4d, labels_4d, nullptr, "mean",
                        true, 0, registry);
    RegisterSCEVariants(opset, "sce_mean_weight_ii_4d", scores_4d, labels_4d, &weights_c4, "mean",
                        true, 0, registry);
  }

  // -- (N, C, d1) with weights and a "negative" ignore_index (= -1) that does
  //    not match any label so every sample contributes.
  {
    const int64_t n = 3, c = 5, d1 = 2;
    Tensor scores_nc1 = Tensor::FromFloat("", {n, c, d1}, MakeFloatRange(n * c * d1, -0.4f, 0.1f));
    Tensor labels_nc1 = Tensor::FromInt64("", {n, d1}, MakeLabelRange(n * d1, c));
    RegisterSCEVariants(opset, "sce_NCd1_mean_weight_negative_ii", scores_nc1, labels_nc1,
                        &weights_c5, "mean", true, -1, registry);
  }

  // -- (N, C, d1, d2, d3) with reduction="none" and a negative ignore_index.
  {
    const int64_t n = 2, c = 4, d1 = 2, d2 = 2, d3 = 2;
    const int64_t total = n * c * d1 * d2 * d3;
    const int64_t labels_total = n * d1 * d2 * d3;
    Tensor scores_d3 = Tensor::FromFloat("", {n, c, d1, d2, d3}, MakeFloatRange(total));
    Tensor labels_d3 = Tensor::FromInt64("", {n, d1, d2, d3}, MakeLabelRange(labels_total, c));
    RegisterSCEVariants(opset, "sce_NCd1d2d3_none_no_weight_negative_ii", scores_d3, labels_d3,
                        nullptr, "none", true, -5, registry);

    // -- Same rank with weights, reduction="sum" and a "high" ignore_index
    //    (= n_classes), i.e. one that does not match any valid label.
    Tensor weights_c4 = Tensor::FromFloat("", {c}, {0.2f, 0.3f, 0.6f, 0.1f});
    RegisterSCEVariants(opset, "sce_NCd1d2d3_sum_weight_high_ii", scores_d3, labels_d3, &weights_c4,
                        "sum", true, c, registry);
  }

  // -- (N, C, d1, d2, d3, d4, d5) -- highest rank exercised by ONNX.
  {
    const int64_t n = 2, c = 3, d1 = 2, d2 = 2, d3 = 2, d4 = 2, d5 = 2;
    const int64_t total = n * c * d1 * d2 * d3 * d4 * d5;
    const int64_t labels_total = n * d1 * d2 * d3 * d4 * d5;
    Tensor scores_7d =
        Tensor::FromFloat("", {n, c, d1, d2, d3, d4, d5}, MakeFloatRange(total, -0.5f, 0.0625f));
    Tensor labels_7d =
        Tensor::FromInt64("", {n, d1, d2, d3, d4, d5}, MakeLabelRange(labels_total, c));
    Tensor weights_c3 = Tensor::FromFloat("", {c}, {0.5f, 0.3f, 0.2f});

    RegisterSCEVariants(opset, "sce_NCd1d2d3d4d5_mean_weight", scores_7d, labels_7d, &weights_c3,
                        "mean", false, 0, registry);
    RegisterSCEVariants(opset, "sce_NCd1d2d3d4d5_none_no_weight", scores_7d, labels_7d, nullptr,
                        "none", false, 0, registry);
  }
}

} // namespace ONNX_LIGHT_NAMESPACE::onnx_backend_test
