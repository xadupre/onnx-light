import tomllib
import unittest
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name


class TestCiRequirements(unittest.TestCase):
    def test_locked_profiles_satisfy_project_requirements(self):
        root = Path(__file__).resolve().parents[2]
        metadata = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
        pixi = tomllib.loads((root / "pixi.toml").read_text(encoding="utf-8"))
        build = {
            canonicalize_name(Requirement(req).name)
            for req in metadata["build-system"]["requires"]
        }
        runtime = {
            canonicalize_name(Requirement(req).name)
            for req in metadata["project"]["dependencies"]
        }
        for profile, python_version, required in (
            ("ci-build", "3.12.*", build),
            ("ci-dev", "3.13.*", build | runtime | {"pytest", "ninja"}),
            ("ci-coverage", "3.13.*", build | runtime | {"pytest-cov", "gcovr"}),
            ("ci-docs", "3.12.*", build | runtime | {"sphinx", "onnxscript"}),
            ("ci-style", "3.12.*", {"black", "ruff"}),
        ):
            with self.subTest(profile=profile):
                configuration = pixi["environments"][profile]
                dependencies = {}
                features = [pixi["feature"][feature] for feature in configuration["features"]]
                if not configuration.get("no-default-feature"):
                    features.insert(0, pixi)
                for feature in features:
                    dependencies.update(feature.get("dependencies", {}))
                    dependencies.update(feature.get("pypi-dependencies", {}))
                names = {canonicalize_name(dep) for dep in dependencies}
                self.assertEqual(dependencies["python"], python_version)
                self.assertFalse(required - names, f"Missing dependencies: {required - names}")
                self.assertNotIn("cxx-compiler", names)


if __name__ == "__main__":
    unittest.main()
