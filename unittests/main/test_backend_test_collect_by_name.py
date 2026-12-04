import re
import unittest


from onnx_light.ext_test_case import ExtTestCase, import_or_skip

# The backend test registries are only available in the full build; skip this
# module on a reduced build (ONNX_LIGHT_BUILD_KERNELS=OFF).
bt = import_or_skip("onnx_light.onnx.backend")


class TestCollectTestCasesByName(ExtTestCase):
    def test_collect_by_substring(self):
        cases = bt.collect_test_cases_by_name("abs")
        self.assertGreater(len(cases), 0)
        for tc in cases:
            self.assertIn("abs", tc.name)

    def test_collect_by_regex(self):
        cases = bt.collect_test_cases_by_name(r"^test_cc_add(_|$)")
        self.assertGreater(len(cases), 0)
        for tc in cases:
            self.assertRegex(tc.name, r"^test_cc_add(_|$)")

    def test_collect_no_match_returns_empty(self):
        cases = bt.collect_test_cases_by_name(r"__definitely_no_such_case__")
        self.assertEqual(cases, [])

    def test_collect_accepts_compiled_pattern(self):
        compiled = re.compile(r"abs")
        cases = bt.collect_test_cases_by_name(compiled)
        cases_str = bt.collect_test_cases_by_name("abs")
        self.assertEqual(sorted(tc.name for tc in cases), sorted(tc.name for tc in cases_str))

    def test_collect_invalid_type_raises(self):
        with self.assertRaises(TypeError):
            bt.collect_test_cases_by_name(123)  # type: ignore[arg-type]

    def test_collect_invalid_regex_raises(self):
        with self.assertRaises(ValueError):
            bt.collect_test_cases_by_name("(")

    def test_collect_include_big(self):
        without_big = bt.collect_test_cases_by_name(
            r"^test_cc_shape_inference_big_qwen3_4_layers_like$"
        )
        with_big = bt.collect_test_cases_by_name(
            r"^test_cc_shape_inference_big_qwen3_4_layers_like$", include_big=True
        )
        self.assertEqual(without_big, [])
        self.assertEqual(
            [tc.name for tc in with_big], ["test_cc_shape_inference_big_qwen3_4_layers_like"]
        )

    def test_qwen3_model_defaults_match_registered_case(self):
        case = bt.collect_test_cases_by_name(
            "^test_cc_shape_inference_big_qwen3_4_layers_like_fused$", include_big=True
        )[0]
        self.assertEqual(
            bt.make_qwen3_like_model().SerializeToString(), case.model.SerializeToString()
        )

    def test_qwen3_model_custom_dimensions(self):
        from onnx_light.onnx.checker import check_model
        from onnx_light.onnx_core.shape_inference import infer_shapes_model
        from onnx_light.onnx_proto.verify import verify_model

        for layers in (1, 2, 4, 28):
            with self.subTest(layers=layers):
                model = bt.make_qwen3_like_model(
                    num_hidden_layers=layers,
                    hidden_size=40,
                    intermediate_size=80,
                    num_attention_heads=6,
                    num_key_value_heads=2,
                    head_dim=8,
                    vocab_size=120,
                )
                graph = model.graph
                self.assertEqual(sum(n.op_type == "Attention" for n in graph.node), layers)
                self.assertEqual(len(graph.input), 2 + 2 * layers)
                self.assertEqual(len(graph.output), 1 + 2 * layers)
                weights = {t.name: list(t.dims) for t in graph.initializer}
                last = layers - 1
                self.assertEqual(
                    weights[f"p_model_layers_{last}_self_attn_q_proj_weight::T10"], [40, 48]
                )
                self.assertEqual(
                    weights[f"p_model_layers_{last}_self_attn_k_proj_weight::T10"], [40, 16]
                )
                self.assertEqual(
                    weights[f"p_model_layers_{last}_mlp_down_proj_weight::T10"], [80, 40]
                )
                self.assertEqual(weights["lm_head.weight"], [120, 40])
                self.assertEqual(weights["to_322"], [1, 1, 4])
                verify_model(model)
                check_model(model)
                infer_shapes_model(model)
                verify_model(model)
                values = {v.name: v for v in graph.value_info}
                dims = values[f"layer_{last}_q_4d"].type.tensor_type.shape.dim
                self.assertEqual([dims[-2].dim_value, dims[-1].dim_value], [6, 8])
                dims = graph.output[-1].type.tensor_type.shape.dim
                self.assertEqual([dims[1].dim_value, dims[3].dim_value], [2, 8])
                self.assertEqual(graph.output[0].type.tensor_type.shape.dim[-1].dim_value, 120)

    def test_qwen3_model_invalid_dimensions(self):
        for options in (
            {"num_hidden_layers": 0},
            {"hidden_size": -1},
            {"head_dim": 3},
            {"num_attention_heads": 5, "num_key_value_heads": 2},
            {"head_dim": 1 << 62, "num_attention_heads": 4},
            {"hidden_size": 1 << 62},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                bt.make_qwen3_like_model(**options)

    def test_collect_test_case_accepts_mode_test(self):
        # ``mode`` is consumed by the C++ ``collect_test_cases`` binding, which
        # returns cases lazily (models and data sets are only materialized when
        # accessed). Exercise the real binding and read only ``name`` so the
        # test stays fast while still verifying that ``TestMode.TEST`` is
        # accepted and matches the default (no ``mode``).
        test_cases = bt.collect_test_cases(mode=bt.TestMode.TEST)
        self.assertGreater(len(test_cases), 0)
        test_names = {tc.name for tc in test_cases}
        # TEST mode does not emit the oversized benchmark cases.
        self.assertFalse(any(name.endswith("_benchmark") for name in test_names))
        # The default (no ``mode``) matches ``TestMode.TEST``.
        default_names = {tc.name for tc in bt.collect_test_cases()}
        self.assertEqual(default_names, test_names)

    def test_collect_test_case_accepts_mode_benchmark(self):
        # ``mode`` is consumed by the C++ ``collect_test_cases`` binding, which
        # returns cases lazily (models and data sets are only materialized when
        # accessed). Exercise the real binding and read only ``name`` so the
        # test stays fast while still verifying that ``TestMode.BENCHMARK`` is
        # accepted and changes the generated cases.
        benchmark_cases = bt.collect_test_cases(mode=bt.TestMode.BENCHMARK)
        self.assertGreater(len(benchmark_cases), 0)
        benchmark_names = {tc.name for tc in benchmark_cases}
        # BENCHMARK mode adds ``*_benchmark`` cases, proving ``mode`` reaches the
        # generator and changes its output.
        self.assertTrue(any(name.endswith("_benchmark") for name in benchmark_names))

    def test_benchmark_expected_outputs_are_opt_in(self):
        pattern = r"^test_cc_abs_benchmark$"
        input_only = bt.collect_test_cases_by_name(pattern, mode=bt.TestMode.BENCHMARK)
        self.assertEqual(len(input_only), 1)
        self.assertFalse(input_only[0].has_expected_outputs)
        self.assertEqual(len(input_only[0].data_sets), 1)
        self.assertFalse(input_only[0].data_sets[0].expected_outputs_generated)
        self.assertEqual(input_only[0].data_sets[0].outputs, [])

        checked = bt.collect_test_cases_by_name(
            pattern, mode=bt.TestMode.BENCHMARK, generate_benchmark_expected_outputs=True
        )
        self.assertEqual(len(checked), 1)
        self.assertTrue(checked[0].has_expected_outputs)
        self.assertTrue(checked[0].data_sets[0].expected_outputs_generated)
        self.assertEqual(len(checked[0].data_sets[0].outputs), 1)

    def test_lazy_case_unloads_and_rematerializes_with_references(self):
        cases = bt.collect_test_cases_by_name(r"^test_cc_abs$")
        self.assertEqual(len(cases), 1)
        case = cases[0]
        self.assertFalse(case.materialized)

        model = case.model
        data_set = case.data_sets[0]
        tensor = data_set.inputs[0]
        self.assertTrue(case.materialized)

        case.unload()
        self.assertFalse(case.materialized)
        self.assertEqual(model.graph.node[0].op_type, "Abs")
        self.assertEqual(tensor.shape, [2, 3])
        self.assertEqual(len(data_set.inputs), 1)

        self.assertEqual(case.model.graph.node[0].op_type, "Abs")
        self.assertEqual(case.data_sets[0].inputs[0].shape, [2, 3])
        self.assertTrue(case.materialized)
        case.unload()
        self.assertFalse(case.materialized)

    def test_manually_built_case_unloads_and_rematerializes(self):
        cases = bt.collect_test_cases_by_name(r"^test_cc_if_seq$")
        self.assertEqual(len(cases), 1)
        case = cases[0]
        self.assertFalse(case.materialized)

        self.assertEqual(case.model.graph.node[0].op_type, "If")
        self.assertGreater(len(case.data_sets), 0)
        case.unload()
        self.assertFalse(case.materialized)

        self.assertEqual(case.model.graph.node[0].op_type, "If")
        self.assertGreater(len(case.data_sets), 0)
        case.unload()
        self.assertFalse(case.materialized)

    def test_post_build_model_mutation_survives_unload(self):
        cases = bt.collect_test_cases_by_name(r"^test_cc_optional$")
        self.assertEqual(len(cases), 1)
        case = cases[0]
        for _ in range(2):
            output_type = case.model.graph.output[0].type
            self.assertTrue(output_type.has_optional_type())
            self.assertFalse(output_type.has_tensor_type())
            case.unload()
            self.assertFalse(case.materialized)

    def test_every_collected_case_is_unloadable(self):
        for mode in (bt.TestMode.TEST, bt.TestMode.BENCHMARK):
            with self.subTest(mode=mode):
                cases = bt.collect_test_cases(include_big=True, mode=mode)
                self.assertGreater(len(cases), 0)
                for case in cases:
                    self.assertFalse(case.materialized, case.name)
                    case.unload()
                    self.assertFalse(case.materialized, case.name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
