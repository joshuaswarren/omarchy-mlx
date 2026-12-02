"""Tests for the requirements pin guard (scripts/check-wheel-pins.py).

Stdlib unittest only, no network. The 2026-09-03 trap: a requirements
freeze carried ``mlx-omarchy @ file:///...whl#sha256=...`` and an
exclusion filter anchored on ``==`` missed it, so pip reinstalled a
stale wheel generation in every fresh venv.
"""


import importlib.util
import unittest
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

_spec = importlib.util.spec_from_file_location(
    "check_wheel_pins", REPO_ROOT / "scripts" / "check-wheel-pins.py")
pins = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(pins)


FILE_PIN = ("mlx_omarchy @ file:///home/u/dist/"
            "mlx_omarchy-0.32.2.dev20260903-cp311-cp311-linux_x86_64.whl"
            "#sha256=6e54ab2b8e808b78d052eae0d5dc76e4f4111f2afac3e572e9eec"
            "243d8c5f42c")


class WheelPinTests(unittest.TestCase):
    def violations(self, *lines):
        return [msg for sev, msg in pins.check_lines(list(lines))
                if sev == "VIOLATION"]

    def test_clean_requirements_pass(self):
        self.assertEqual(self.violations(
            "numpy==1.26.0",
            "# a comment mentioning mlx-omarchy is not a pin",
            "mlx-lm>=0.4",
            "-r other.txt",
        ), [])

    def test_version_pin_rejected(self):
        found = self.violations("mlx-omarchy==0.32.2")
        self.assertEqual(len(found), 1)
        self.assertIn("pinned in a requirements input", found[0])

    def test_local_file_pin_rejected(self):
        found = self.violations(f"mlx-omarchy @ {FILE_PIN}")
        self.assertEqual(len(found), 1)
        self.assertIn(FILE_PIN, found[0])

    def test_direct_url_pin_rejected(self):
        found = self.violations(
            "mlx-omarchy @ https://example.com/mlx_omarchy-1.0-cp311.whl")
        self.assertEqual(len(found), 1)

    def test_bare_direct_url_line_rejected(self):
        found = self.violations(
            "https://example.com/mlx_omarchy-1.0-cp311-none-any.whl")
        self.assertEqual(len(found), 1)
        self.assertIn("direct URL", found[0])

    def test_range_pin_and_underscore_name_rejected(self):
        self.assertEqual(len(self.violations("mlx-omarchy>=0.3",
                                             "mlx_omarchy==0.1")), 2)

    def test_direct_url_pin_with_any_spacing_rejected(self):
        # PEP 508 allows no space, or space on one side only, around '@';
        # pip installs every one of these, and none ends in .whl.
        for line in (
            "mlx-omarchy@git+https://github.com/example/omarchy-mlx@main",
            "mlx-omarchy@ https://example.com/mlx-omarchy-0.32.tar.gz",
            "mlx-omarchy @https://example.com/mlx-omarchy-0.32.tar.gz",
            "mlx_omarchy@git+https://github.com/example/omarchy-mlx",
            "mlx-omarchy[extra]@git+https://github.com/example/omarchy-mlx",
        ):
            with self.subTest(line=line):
                found = self.violations(line)
                self.assertEqual(len(found), 1)
                self.assertIn("pinned in a requirements input", found[0])

    def test_parenthesized_and_hash_pins_rejected(self):
        for line in ("mlx-omarchy (==0.1)", "mlx-omarchy(==0.1)",
                     "mlx-omarchy (>=0.3)",
                     "mlx-omarchy===0.1",
                     "mlx-omarchy --hash=sha256:6e54ab2b"):
            with self.subTest(line=line):
                self.assertEqual(len(self.violations(line)), 1)

    def test_other_direct_url_packages_pass(self):
        self.assertEqual(self.violations(
            "foo@git+https://github.com/example/foo",
            "mlx-lm@ https://example.com/mlx_lm-0.4.tar.gz",
            "mlx-omarchy-tools@git+https://github.com/example/tools",
            "mlx-omarchy/other_pkg-1.0-py3-none-any.whl",
        ), [])

    def test_no_deprecation_warning(self):
        # Python 3.13+ warns on a positional re.split maxsplit.
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.assertEqual(len(self.violations("mlx-omarchy==0.32.2")), 1)

    def test_editable_install_is_warning_only(self):
        out = list(pins.check_lines(["-e ./src/mlx-omarchy"]))
        self.assertEqual([sev for sev, _ in out], ["WARNING"])

    def test_self_test(self):
        self.assertEqual(pins._self_test(), 0)

    def test_pin_inside_an_included_file_is_rejected(self):
        import contextlib
        import io
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "sub").mkdir()
            (root / "requirements.txt").write_text(
                "numpy==1.26.0\n-r sub/support.txt\n--constraint=loop.txt\t# pinned\n")
            (root / "sub" / "support.txt").write_text(f"mlx-omarchy @ {FILE_PIN}\n")
            (root / "loop.txt").write_text("-r 'requirements.txt'\n-c quoted.txt\n")
            (root / "quoted.txt").write_text("mlx-omarchy==0.1\n")
            err = io.StringIO()
            with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
                rc = pins.main([str(root / "requirements.txt")])
        self.assertEqual(rc, 1, err.getvalue())
        self.assertIn("support.txt:1", err.getvalue())
        self.assertIn("quoted.txt:1", err.getvalue())
        self.assertIn("2 violation(s)", err.getvalue())


if __name__ == "__main__":
    unittest.main()
