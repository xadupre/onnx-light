import unittest
from pathlib import Path


class TestIntegrationWorkflows(unittest.TestCase):
    def test_ir_py_checks_removed(self):
        """Omits standalone ir-py integration checks."""
        root = Path(__file__).resolve().parents[2]
        workflows = root / ".github" / "workflows"
        self.assertFalse((workflows / "int_ir_py.yml").exists())
        for workflow in workflows.glob("*.yml"):
            with self.subTest(workflow=workflow.name):
                self.assertNotIn(
                    "working-directory: ir-py\n        run: pytest", workflow.read_text()
                )

    def test_removed_workflow_badges(self):
        """Omits badges linking to the removed ir-py workflow."""
        root = Path(__file__).resolve().parents[2]
        for filename in ("README.md", "docs/index.rst"):
            with self.subTest(filename=filename):
                self.assertNotIn("int_ir_py.yml", (root / filename).read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
