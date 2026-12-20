import tomllib
import unittest
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


class TestCiRequirements(unittest.TestCase):
    def test_locked_profiles_satisfy_project_requirements(self):
        root = Path(__file__).resolve().parents[2]
        metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        build = metadata["build-system"]["requires"]
        project = metadata["project"]
        extras = project["optional-dependencies"]
        name = canonicalize_name(project["name"])
        for profile, python_version, specs in (
            ("build", "3.12", build),
            ("dev", "3.13", [*build, *project["dependencies"], *extras["dev"], *extras["style"]]),
            (
                "docs",
                "3.12",
                [*build, *project["dependencies"], *extras["docs"], *extras["style"]],
            ),
        ):
            lock = (root / ".github/requirements" / f"{profile}.txt").read_text(encoding="utf-8")
            environment = {
                "python_version": python_version,
                "python_full_version": f"{python_version}.0",
            }
            locked = {}
            for line in lock.splitlines():
                if not line or line.startswith(("#", " ")):
                    continue
                entry = Requirement(line.removesuffix(" \\"))
                if entry.marker is None or entry.marker.evaluate(environment):
                    locked[canonicalize_name(entry.name)] = next(iter(entry.specifier)).version
            for spec in specs:
                requirement = Requirement(spec)
                dependency = canonicalize_name(requirement.name)
                if dependency == name or (
                    requirement.marker and not requirement.marker.evaluate(environment)
                ):
                    continue
                with self.subTest(profile=profile, spec=spec):
                    self.assertIn(dependency, locked)
                    self.assertIn(locked[dependency], requirement.specifier)


if __name__ == "__main__":
    unittest.main()
