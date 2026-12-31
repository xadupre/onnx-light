import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path


class TestDocumentationWorkflows(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[2]
        cls.content = (root / ".github" / "workflows" / "docs.yml").read_text(encoding="utf-8")

    def test_weekly_and_manual_triggers_only(self):
        """Runs documentation weekly or manually, independently of regular CI."""
        triggers = self.content.split("\non:\n", 1)[1].split("\nconcurrency:", 1)[0]
        self.assertEqual(
            [line.strip() for line in triggers.splitlines() if line.endswith(":")],
            ["schedule:", "workflow_dispatch:"],
        )
        cron = triggers.split('cron: "', 1)[1].split('"', 1)[0].split()
        self.assertEqual(len(cron), 5)
        self.assertTrue(0 <= int(cron[0]) <= 59)
        self.assertTrue(0 <= int(cron[1]) <= 23)
        self.assertEqual(cron[2:4], ["*", "*"])
        self.assertTrue(0 <= int(cron[4]) <= 6)
        self.assertNotIn("github.event.workflow_run", self.content)

    def test_scheduled_build_requires_recent_commit(self):
        """Skips the weekly build when nothing changed, with a margin for late schedules."""
        check, build = self.content.split("\n  docs:\n", 1)
        self.assertIn("fetch-depth: 0", check)
        self.assertIn('if [ "${{ github.event_name }}" != "schedule" ]; then', check)
        self.assertIn("git log -1 --since='8 days ago'", check)
        self.assertIn("needs: check_recent_commit", build)
        self.assertIn("if: needs.check_recent_commit.outputs.should_run == 'true'", build)

    def test_warning_filter(self):
        """Tolerates generated-page warnings but never a Doxygen failure."""
        script = textwrap.dedent(
            self.content.split("<<'PY' \"${warnings_file}\"\n", 1)[1].split(
                "\n          PY\n", 1
            )[0]
        )
        tolerated = "/w/docs/api/cpp/a.rst:4: WARNING: cannot find file\n"
        cases = [
            ("tolerated", tolerated, 0),
            ("doxygen", "WARNING: [doxygen] exited with code 1\n" + tolerated, 1),
            ("other page", tolerated + "/w/docs/index.rst:4: WARNING: undefined label\n", 1),
            ("no warning", "", 1),
        ]
        with tempfile.TemporaryDirectory() as folder:
            warnings_file = Path(folder) / "warnings.txt"
            for name, text, expected in cases:
                with self.subTest(case=name):
                    warnings_file.write_text(text, encoding="utf-8")
                    result = subprocess.run(
                        [sys.executable, "-c", script, str(warnings_file)],
                        capture_output=True,
                        text=True,
                        check=False,
                    )
                    self.assertEqual(result.returncode, expected, result.stdout + result.stderr)

    def test_reports_only_failed_builds_with_isolated_permissions(self):
        """Reports failed runs without granting issue access to documentation builds."""
        build, report = self.content.split("\n  report_failure:", 1)
        self.assertIn("contents: read", build)
        self.assertNotIn("issues: write", build)
        self.assertIn("needs: docs", report)
        self.assertIn("if: ${{ failure() && needs.docs.result == 'failure' }}", report)
        self.assertIn("issues: write", report)
        self.assertNotIn("actions/checkout", report)
        self.assertIn("GH_TOKEN: ${{ github.token }}", report)
        self.assertIn('gh issue list --repo "$GITHUB_REPOSITORY" --state all', report)
        self.assertIn('--search "${GITHUB_RUN_ID} in:title"', report)
        self.assertIn('if [ "$issue_count" -eq 0 ]; then', report)
        self.assertIn('gh issue create --repo "$GITHUB_REPOSITORY"', report)
        self.assertIn("/actions/runs/${{ github.run_id }}", report)
        self.assertIn('--title "$ISSUE_TITLE"', report)
        self.assertIn("${RUN_URL}", report)


if __name__ == "__main__":
    unittest.main()
