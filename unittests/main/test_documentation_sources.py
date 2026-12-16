import importlib.util
import os
import re
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
from io import StringIO
from pathlib import Path
from xml.etree import ElementTree


class TestDocumentationSources(unittest.TestCase):
    ROOT = Path(__file__).resolve().parents[2]

    def test_homepage_build_metadata(self):
        text = (self.ROOT / "docs/index.rst").read_text(encoding="utf-8")
        self.assertIn("Version: |release|", text)
        self.assertIn("Last generated: |today|", text)
        config = (self.ROOT / "docs/conf.py").read_text(encoding="utf-8")
        self.assertIn("release = onnx_light.__version__", config)
        self.assertIn('today_fmt = "%Y-%m-%d"', config)

    @unittest.skipUnless(importlib.util.find_spec("sphinx"), "Sphinx is not installed")
    def test_python_api_references_use_dedicated_pages(self):
        pages = {
            "onnx": ("python/onnx/index", "automodule"),
            "onnx_pb": ("python/onnx/onnx_pb", "automodule"),
            "affine_layout_proto": ("protos/affine_layout_proto", "autoclass"),
            "tools": ("python/tools/index", "automodule"),
            "pretty_print": ("python/tools/pretty_print", "automodule"),
            "translate": ("python/tools/translate", "automodule"),
        }
        gallery = (self.ROOT / "docs/examples/proto/plot_pretty_onnx.py").read_text(
            encoding="utf-8"
        )
        pretty_refs = re.findall(r":func:`[^`]*\.pretty_onnx`", gallery)
        self.assertTrue(pretty_refs)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            (source / "conf.py").write_text(
                'extensions = ["sphinx.ext.autodoc", "sphinx.ext.napoleon"]\n', encoding="utf-8"
            )
            for name, (path, directive) in pages.items():
                text = (self.ROOT / "docs/api" / f"{path}.rst").read_text(encoding="utf-8")
                # Keep the autodoc options without building the surrounding toctrees.
                marker = f".. {directive}::"
                api = marker + text.split(marker, 1)[1]
                (source / f"{name}.rst").write_text(
                    f"{name}\n{'=' * len(name)}\n\n{api}", encoding="utf-8"
                )
            (source / "gallery.rst").write_text(
                ".. _l-example-plot-pretty-onnx:\n\n"
                "Gallery\n=======\n\n" + "\n\n".join(pretty_refs) + "\n",
                encoding="utf-8",
            )
            (source / "index.rst").write_text(
                "Python API\n==========\n\n"
                ":class:`onnx_light.onnx.AffineLayoutProto`\n"
                ":meth:`onnx_light.onnx.AffineLayoutProto.Clear`\n"
                ":func:`onnx_light.onnx.load`\n"
                ":mod:`onnx_light.tools.translate`\n"
                ":func:`onnx_light.tools.translate.translate`\n\n"
                ".. toctree::\n\n"
                "   gallery\n" + "".join(f"   {name}\n" for name in pages),
                encoding="utf-8",
            )
            html = root / "html"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sphinx",
                    "-q",
                    "-W",
                    "-b",
                    "html",
                    str(source),
                    str(html),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            index = (html / "index.html").read_text(encoding="utf-8")
            for target in (
                "affine_layout_proto.html#onnx_light.onnx.AffineLayoutProto",
                "affine_layout_proto.html#onnx_light.onnx.AffineLayoutProto.Clear",
                "onnx.html#onnx_light.onnx.load",
                "translate.html#module-onnx_light.tools.translate",
                "translate.html#onnx_light.tools.translate.translate",
            ):
                self.assertIn(f'href="{target}"', index)
            gallery_html = (html / "gallery.html").read_text(encoding="utf-8")
            pretty_link = 'href="pretty_print.html#onnx_light.tools.pretty_print.pretty_onnx"'
            self.assertEqual(gallery_html.count(pretty_link), len(pretty_refs))
            tools = (html / "tools.html").read_text(encoding="utf-8")
            self.assertIn('href="translate.html#onnx_light.tools.translate.translate"', tools)

    @unittest.skipUnless(
        all(importlib.util.find_spec(name) for name in ("sphinx_issues", "sphinx_datatables")),
        "Sphinx issue and DataTables extensions are not installed",
    )
    def test_stream_issue_link(self):
        from sphinx.application import Sphinx

        config = runpy.run_path(str(self.ROOT / "docs/conf.py"))
        stream_doc = self.ROOT / "docs/api/cpp/onnx_proto/stream.rst"
        prose = stream_doc.read_text(encoding="utf-8").split(".. doxygenfile::", 1)[0]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "index.rst").write_text(prose, encoding="utf-8")
            warnings = StringIO()
            app = Sphinx(
                root,
                None,
                root / "html",
                root / "doctrees",
                "html",
                confoverrides={
                    "extensions": ["sphinx_issues", "sphinx_datatables"],
                    "issues_default_group_project": config.get("issues_default_group_project"),
                },
                status=StringIO(),
                warning=warnings,
                warningiserror=True,
            )
            app.build()
            self.assertEqual(app.statuscode, 0, warnings.getvalue())
            self.assertIn(
                'href="https://github.com/xadupre/onnx-light/issues/5304"',
                (root / "html/index.html").read_text(encoding="utf-8"),
            )
            self.assertTrue((root / "html/_static/activate_datatables.js").is_file())

    @unittest.skipUnless(importlib.util.find_spec("docutils"), "docutils is not installed")
    def test_doxygen_index_preserves_qualified_header_names(self):
        config = runpy.run_path(str(self.ROOT / "docs/conf.py"))
        with tempfile.TemporaryDirectory() as directory:
            xml_dir = Path(directory)
            index_path = xml_dir / "index.xml"
            index_path.write_text(
                '<doxygenindex><compound kind="file" refid="a"><name>utils.h</name></compound>'
                '<compound kind="file" refid="b"><name>utils.h</name></compound>'
                '<compound kind="namespace" refid="ns"><name>ns</name></compound></doxygenindex>',
                encoding="utf-8",
            )
            headers = ["src/a/utils.h", "src/b/utils.h"]
            for refid, header in zip(("a", "b"), headers):
                (xml_dir / f"{refid}.xml").write_text(
                    f'<doxygen><compounddef><location file="{header}"/></compounddef></doxygen>',
                    encoding="utf-8",
                )
            config["_qualify_doxygen_file_names"](xml_dir)
            self.assertEqual(
                [*headers, "ns"],
                [name.text for name in ElementTree.parse(index_path).findall("./compound/name")],
            )

    @unittest.skipUnless(
        shutil.which("doxygen") and importlib.util.find_spec("breathe"),
        "Doxygen and Breathe are required",
    )
    def test_cpp_declarations_render_without_warnings(self):
        docs = self.ROOT / "docs"
        config = runpy.run_path(str(docs / "conf.py"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(
                ["doxygen", str(docs / "Doxyfile")],
                cwd=docs,
                env={**os.environ, "DOXYGEN_OUTPUT_DIR": directory},
                check=True,
            )
            config["_qualify_doxygen_file_names"](root / "xml")
            source = root / "source"
            source.mkdir()
            for page in (
                "onnx_defs/reduction_utils",
                "onnx_proto/onnx",
                "onnx_proto/stream_class",
            ):
                shutil.copyfile(
                    docs / "api/cpp" / f"{page}.rst", source / Path(f"{page}.rst").name
                )
            (source / "index.rst").write_text(
                "C++ API\n=======\n\n.. toctree::\n\n"
                "   reduction_utils\n   onnx\n   stream_class\n",
                encoding="utf-8",
            )
            (source / "conf.py").write_text(
                'extensions = ["breathe"]\n'
                f'breathe_projects = {{"onnx-light": {str(root / "xml")!r}}}\n'
                f'suppress_warnings = {config["suppress_warnings"]!r}\n',
                encoding="utf-8",
            )
            html = root / "html"
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "sphinx",
                    "-q",
                    "-W",
                    "-b",
                    "html",
                    str(source),
                    str(html),
                ],
                capture_output=True,
                text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            onnx = (html / "onnx.html").read_text(encoding="utf-8")
            self.assertRegex(onnx, r'id="_CPPv4[^"]*9TypeProto8has_typeE')
            self.assertRegex(onnx, r'id="_CPPv4[^"]*10ModelProto10ModelProtoERK')

    def test_workflow_badges_link_to_matching_runs(self):
        readme = (self.ROOT / "README.md").read_text(encoding="utf-8")
        index = (self.ROOT / "docs/index.rst").read_text(encoding="utf-8")
        for workflow, badge_filter, run_filter in (
            ("build_release_cpp.yml", "event=release", "event%3Arelease"),
            ("cq_fuzz.yml", "branch=main", "branch%3Amain"),
        ):
            with self.subTest(workflow=workflow):
                url = f"https://github.com/xadupre/onnx-light/actions/workflows/{workflow}"
                image = f"{url}/badge.svg?{badge_filter}"
                target = f"{url}?query={run_filter}"
                self.assertIn(f"]({image})]({target})", readme)
                self.assertIn(f".. image:: {image}\n    :target: {target}\n", index)

    def test_internal_links_use_relative_paths(self):
        docs = self.ROOT / "docs"
        for source in sorted(docs.rglob("*")):
            if source.suffix not in {".rst", ".md"}:
                continue
            with self.subTest(source=source.relative_to(self.ROOT)):
                text = source.read_text(encoding="utf-8")
                self.assertNotRegex(
                    text, r"https://github\.com/xadupre/onnx-light/(?:blob|tree)/main/docs/"
                )
                self.assertNotIn(":epkg:`C++ onnx-light examples`", text)

    def test_relative_documentation_targets(self):
        for name in (
            "quick_tour.rst",
            "getting_started.rst",
            "design/link/cplusplus_linking.rst",
            "design/proto/differences.rst",
            "md/pattern_optimization_comparison.md",
            "misc/technical/thread_pools.rst",
        ):
            source = self.ROOT / "docs" / name
            text = source.read_text(encoding="utf-8")
            targets = re.findall(r":doc:`[^`<>]*<([^<>]+)>`", text)
            targets.extend(re.findall(r"\]\(([^)]+\.rst)\)", text))
            self.assertTrue(targets, source)
            for target in targets:
                with self.subTest(source=name, target=target):
                    self.assertFalse(Path(target).is_absolute())
                    path = source.parent / target
                    if path.suffix != ".rst":
                        path = path.with_suffix(".rst")
                    self.assertTrue(path.is_file(), path)

    def test_section_toctree_entries(self):
        docs = self.ROOT / "docs"
        for parent, pages in (
            ("api/cpp/onnx/version_converter/adapters/index.rst", ("optional_ops.rst",)),
            ("design/index.rst", ("link/index.rst",)),
            ("design/link/index.rst", ("library_split.rst", "cplusplus_linking.rst")),
            ("design/patterns/index.rst", ("../../md/pattern_optimization_comparison.md",)),
            (
                "next_steps/2026/2026-08_kernel_parallelization.rst",
                ("kernel_parallelization_reports/README.md",),
            ),
        ):
            source = docs / parent
            text = source.read_text(encoding="utf-8")
            toctrees = re.findall(r"(?m)^\.\. toctree::\n((?:[ \t]+[^\n]*(?:\n|$)|\n)*)", text)
            entries = {line.strip() for tree in toctrees for line in tree.splitlines()}
            for page in pages:
                with self.subTest(parent=parent, page=page):
                    self.assertTrue((source.parent / page).is_file())
                    self.assertIn(page.rsplit(".", 1)[0], entries)

    def test_thread_pool_references_use_local_api(self):
        source = self.ROOT / "docs/misc/technical/thread_pools.rst"
        text = source.read_text(encoding="utf-8")
        for name in ("cpu_executor", "parallel_for"):
            self.assertIn(f"<../../api/cpp/onnx_core/runtime/{name}>`", text)
        self.assertNotIn("https://github.com/xadupre/onnx-light/", text)

    def test_source_links_preserve_github_browsing(self):
        docs = self.ROOT / "docs"
        sources = [docs / "quick_tour.rst"]
        for name in (
            "aidge_onnx_light",
            "build_save_load_onnx_proto",
            "check_onnx_light_model",
            "export_nnef",
            "load_onnx_light_time",
            "load_onnx_time",
            "print_proto_debug",
            "register_custom_cuda_kernel",
            "register_custom_kernel",
            "run_backend_test_ort",
        ):
            source = docs / "examples_cc" / f"{name}_example.rst"
            text = source.read_text(encoding="utf-8")
            self.assertIn(
                f"<https://github.com/xadupre/onnx-light/tree/main/examples/{name}>`_", text
            )
            sources.append(source)
        for source in sources:
            text = source.read_text(encoding="utf-8")
            self.assertNotIn(":download:", text)
            targets = re.findall(
                r"<https://github\.com/xadupre/onnx-light/(?:blob|tree)/main/([^<>]+)>`_", text
            )
            self.assertTrue(targets, source)
            for target in targets:
                with self.subTest(source=source.relative_to(docs), target=target):
                    self.assertFalse(Path(target).is_absolute())
                    path = (self.ROOT / target).resolve()
                    self.assertTrue(path.is_relative_to(self.ROOT))
                    self.assertTrue(path.exists(), path)

    def test_heading_underlines(self):
        for source, title, adornment in [
            (
                "docs/api/python/onnx_core/graph_builder.rst",
                "Builder-local operator registries",
                "-",
            ),
            ("docs/api/python/tools/kernel_reports.rst", "onnx_light.tools.kernel_reports", "="),
            ("docs/api/python/onnx_core/bitblas.rst", "onnx_light.onnx_core.bitblas", "="),
            ("docs/design/threading.rst", "Threading implementation and ownership", "="),
            (
                "docs/howto/benchmark_methodology.rst",
                "Explicit generation-only TinyLLM benchmark",
                "-",
            ),
            (
                "docs/examples/runtime/plot_quantization_profiles.py",
                "Uses every quantization format from Python",
                "=",
            ),
            (
                "docs/examples/patterns/plot_pattern_replay.py",
                "# ApplyRewriting without matching patterns",
                "+",
            ),
        ]:
            with self.subTest(source=source, title=title):
                lines = (self.ROOT / source).read_text(encoding="utf-8").splitlines()
                prefix = "# " if title.startswith("# ") else ""
                underline = lines[lines.index(title) + 1].removeprefix(prefix)
                self.assertEqual(set(underline), {adornment})
                self.assertGreaterEqual(len(underline), len(title.removeprefix(prefix)))

    @unittest.skipUnless(importlib.util.find_spec("docutils"), "docutils is not installed")
    def test_pattern_progress_table(self):
        from docutils import nodes
        from docutils.core import publish_doctree

        path = self.ROOT / "docs/next_steps/2026/2026-08_graph_builder_optimization.rst"
        lines = path.read_text(encoding="utf-8").splitlines()
        start = lines.index(".. list-table::")
        end = next(
            index
            for index in range(start + 1, len(lines))
            if lines[index] and not lines[index].startswith(" ")
        )
        warnings = StringIO()
        document = publish_doctree(
            "\n".join(lines[start:end]),
            settings_overrides={"warning_stream": warnings, "halt_level": 2},
        )
        self.assertEqual(warnings.getvalue(), "")
        tables = list(document.findall(nodes.table))
        self.assertEqual(len(tables), 1)
        for row in tables[0].findall(nodes.row):
            self.assertEqual(len(row.children), 3)

    def test_proto_shim_does_not_duplicate_imported_members(self):
        text = (self.ROOT / "docs/api/python/onnx/onnx_pb.rst").read_text(encoding="utf-8")
        self.assertIn(".. automodule:: onnx_light.onnx.onnx_pb", text)
        self.assertNotIn(":imported-members:", text)
        self.assertIn(":doc:`../../protos/index`", text)

    def test_gptqmodel_compatibility_matrix(self):
        """Checks tracker coverage, discoverability and local evidence references."""
        docs = self.ROOT / "docs"
        source = docs / "howto/python/gptqmodel_compatibility.rst"
        text = source.read_text(encoding="utf-8")
        for issue in range(5777, 5793):
            with self.subTest(issue=issue):
                self.assertIn(f":issue:`{issue}`", text)
        self.assertIn("c1976918cfe3703fbcf6d1ce2440a82b26394375", text)
        index = (source.parent / "index.rst").read_text(encoding="utf-8")
        self.assertIn("    gptqmodel_compatibility\n", index)
        for language in ("python", "cpp"):
            guide = (docs / f"howto/{language}/quantized_values.rst").read_text(encoding="utf-8")
            self.assertIn("<l-gptqmodel-compatibility>`", guide)
        targets = re.findall(r"``(unittests/[^`]+)``", text)
        self.assertTrue(targets)
        for target in targets:
            with self.subTest(target=target):
                self.assertTrue((self.ROOT / target).is_file(), target)
        labels = set(
            re.findall(
                r"(?m)^\.\. _([^:]+):",
                "\n".join(
                    (source.parent / name).read_text(encoding="utf-8")
                    for name in ("quantized_values.rst", "gguf_blocks.rst")
                ),
            )
        )
        for target in re.findall(r":ref:`[^`<>]*<([^<>]+)>`", text):
            with self.subTest(label=target):
                self.assertIn(target, labels)


if __name__ == "__main__":
    unittest.main(verbosity=2)
