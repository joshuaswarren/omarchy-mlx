import json
import shlex
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKER = ROOT / "scripts/ci/omarchy_syntax_check.py"


@unittest.skipUnless(shutil.which("c++"), "requires a C++ compiler")
class OmarchySyntaxCheckTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="syntax gate ")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.backend = self.root / "mlx/backend/omarchy"
        self.backend.mkdir(parents=True)

    def entry(self, name, source, *, arguments=False, subdir="mlx/backend/omarchy"):
        directory = self.root / subdir
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / name
        path.write_text(source)
        command = [
            shutil.which("c++"), "-DVALUE=7", "-c", str(path),
            "-o", str(self.root / "output file.o"),
            "-MD", "-MT", "target name", "-MF", str(self.root / "output file.d"),
        ]
        return {
            "directory": str(self.root), "file": str(path),
            **({"arguments": command} if arguments else {"command": shlex.join(command)}),
        }

    def run_checker(self, entries, extra=()):
        (self.root / "compile_commands.json").write_text(json.dumps(entries))
        return subprocess.run(
            [sys.executable, str(CHECKER), str(self.root), "--jobs", "2", *extra],
            capture_output=True, text=True, timeout=20, check=False,
        )

    def test_quoted_command_checks_source_without_build_artifacts(self):
        result = self.run_checker([self.entry("valid file.cpp", "static_assert(VALUE == 7);\n")])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("1/1 translation units pass", result.stdout)
        self.assertFalse((self.root / "output file.o").exists())
        self.assertFalse((self.root / "output file.d").exists())

    def test_argument_array_checks_source_without_build_artifacts(self):
        result = self.run_checker([
            self.entry("valid.cpp", "static_assert(VALUE == 7);\n", arguments=True),
        ])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("1/1 translation units pass", result.stdout)
        self.assertFalse((self.root / "output file.o").exists())
        self.assertFalse((self.root / "output file.d").exists())

    def test_reports_compiler_failure_and_ignores_other_backends(self):
        valid = self.entry("valid.cpp", "static_assert(VALUE == 7);\n")
        invalid = self.entry("invalid.cpp", "static_assert(VALUE == 8);\n")
        unrelated = {**invalid, "file": str(self.root / "mlx/backend/cpu/invalid.cpp")}
        result = self.run_checker([valid, invalid, unrelated])
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("FAIL invalid.cpp", result.stdout)
        self.assertIn("1/2 translation units pass", result.stdout)

    def test_cxx_substitutes_the_recorded_compiler(self):
        false_bin = shutil.which("false")
        self.assertIsNotNone(false_bin)
        result = self.run_checker(
            [self.entry("valid.cpp", "static_assert(VALUE == 7);\n")],
            ["--cxx", false_bin],
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("FAIL valid.cpp", result.stdout)

    def test_test_translation_units_are_selected_too(self):
        # Test sources live at mlx/tests/omarchy, outside the backend marker, and
        # were never compiled by any gate: only 22 of 88 test targets are built by
        # a workflow, so the rest could rot into not compiling, as one did.
        result = self.run_checker([self.entry(
            "checks.cpp", "static_assert(VALUE == 7);\n", subdir="mlx/tests/omarchy")])
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("tests/checks.cpp", result.stdout)

    def test_empty_backend_selection_fails_closed(self):
        result = self.run_checker([])
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("no omarchy translation units", result.stderr)

    def test_require_tests_fails_closed_on_a_backend_only_database(self):
        # A configured build can carry backend units and no test units at all.
        # Before the flag that printed "1/1 ... pass" and exited 0, so the test
        # sweep this gate exists to run could be empty and still look green.
        result = self.run_checker(
            [self.entry("valid.cpp", "static_assert(VALUE == 7);\n")],
            ["--require-tests"],
        )
        self.assertEqual(result.returncode, 1, result.stdout + result.stderr)
        self.assertIn("--require-tests", result.stderr)
        self.assertNotIn("translation units pass", result.stdout)

    def test_require_tests_passes_when_a_test_unit_is_present(self):
        # The flag must not be so strict that a real build with tests fails: one
        # backend unit plus one test unit is the shape CI actually configures.
        result = self.run_checker(
            [
                self.entry("valid.cpp", "static_assert(VALUE == 7);\n"),
                self.entry("checks.cpp", "static_assert(VALUE == 7);\n",
                           subdir="mlx/tests/omarchy"),
            ],
            ["--require-tests"],
        )
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("2/2 translation units pass", result.stdout)

    def test_missing_database_requests_configuration(self):
        result = subprocess.run(
            [sys.executable, str(CHECKER), str(self.root)],
            capture_output=True, text=True, timeout=10, check=False,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("configure first", result.stderr)


if __name__ == "__main__":
    unittest.main()
