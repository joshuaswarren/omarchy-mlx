# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for scripts/patch-mlx-lm-qwen3-rope-norm.py."""

from __future__ import annotations

import ast
import contextlib
import errno
import importlib.util
import io
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "patch-mlx-lm-qwen3-rope-norm.py"


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module("patch_mlx_lm_qwen3_rope_norm", SCRIPT)


def _make_qwen3_source(
    *,
    import_header: str | None = None,
    norm_body: str | None = None,
    trailing_text: str = "",
    newline: str = "\n",
) -> str:
    header = MOD.IMPORT_OLD if import_header is None else import_header
    body = MOD.NORM_OLD if norm_body is None else norm_body
    text = (
        f"{header}"
        "\n"
        "class Attention:\n"
        "    def __call__(self, x, mask=None, cache=None):\n"
        "        B, L, D = x.shape\n"
        f"{body}"
        "        return queries, keys, values\n"
        f"{trailing_text}"
    )
    if newline != "\n":
        text = text.replace("\n", newline)
    return text


def _make_old_patched_qwen3_source(*, include_os_import: bool = True) -> str:
    header = MOD.IMPORT_NEW if include_os_import else MOD.IMPORT_OLD
    old_norm = MOD.NORM_NEW.replace(MOD.GATE_NEW, MOD.GATE_OLD, 1)
    assert MOD.GATE_OLD in old_norm and MOD.GATE_NEW not in old_norm
    return _make_qwen3_source(import_header=header, norm_body=old_norm)


def _make_venv(
    root: pathlib.Path,
    *,
    venv_name: str = "venv",
    py_dir: str = "python3.14",
    source: str | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    venv = root / venv_name
    models = venv / "lib" / py_dir / "site-packages" / "mlx_lm" / "models"
    models.mkdir(parents=True, exist_ok=True)
    qwen3_py = models / "qwen3.py"
    if source is not None:
        qwen3_py.write_text(source, encoding="utf-8")
    return venv, qwen3_py


class PatchQwen3SourceTests(unittest.TestCase):
    def test_script_has_no_unhardened_open_or_glob_import(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "glob")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "glob")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotEqual(node.func.id, "open")

    def test_fresh_patch_without_import_new_and_idempotence(self):
        src = _make_qwen3_source()
        status, patched = MOD.patch_qwen3_source(src, "qwen3.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        ast.parse(patched)
        self.assertIn(MOD.IMPORT_NEW, patched)
        self.assertEqual(patched.count("import os\n"), 1)
        self.assertIn(MOD.NORM_NEW, patched)
        self.assertNotIn(MOD.NORM_OLD, patched)
        self.assertIn(MOD.GATE_NEW, patched)

        # Second pass reports already_patched and returns None.
        status2, patched2 = MOD.patch_qwen3_source(patched, "qwen3.py")
        self.assertEqual(status2, "already_patched")
        self.assertIsNone(patched2)

    def test_fresh_patch_with_import_new_and_other_top_level_os_imports(self):
        for tag, header in (
            ("import_new", MOD.IMPORT_NEW),
            ("standalone_os", "import os\n"),
            ("multi_import", "import sys, os\n"),
            ("os_as_os", "import os as os\n"),
            ("os_path", "import os.path\n"),
        ):
            with self.subTest(import_header=tag):
                src = _make_qwen3_source(import_header=header)
                status, patched = MOD.patch_qwen3_source(src, "qwen3.py")
                self.assertEqual(status, "patched")
                assert patched is not None
                ast.parse(patched)
                self.assertIn(MOD.NORM_NEW, patched)
                self.assertTrue(patched.startswith(header))
                self.assertEqual(patched.count("import os"), header.count("import os"))

    def test_non_top_level_or_aliased_os_import_still_inserts_import_os(self):
        for tag, extra in (
            ("aliased", "import os as _os\n"),
            ("from_os", "from os import path\n"),
            ("indented", "def _helper():\n    import os\n"),
            ("if_block", "if False:\n    import os\n"),
        ):
            with self.subTest(case=tag):
                src = _make_qwen3_source(import_header=MOD.IMPORT_OLD + extra)
                status, patched = MOD.patch_qwen3_source(src, "qwen3.py")
                self.assertEqual(status, "patched")
                assert patched is not None
                tree = ast.parse(patched)
                self.assertTrue(MOD._has_top_level_os_import(tree))
                self.assertIn(MOD.IMPORT_NEW, patched)

    def test_gate_old_to_gate_new_upgrade_and_idempotence(self):
        old_src = _make_old_patched_qwen3_source()
        status, upgraded = MOD.patch_qwen3_source(old_src, "qwen3.py")
        self.assertEqual(status, "upgraded")
        assert upgraded is not None
        ast.parse(upgraded)
        self.assertIn(MOD.GATE_NEW, upgraded)
        self.assertNotIn(MOD.GATE_OLD, upgraded)

        # Idempotent after upgrade.
        status2, upgraded2 = MOD.patch_qwen3_source(upgraded, "qwen3.py")
        self.assertEqual(status2, "already_patched")
        self.assertIsNone(upgraded2)

    def test_unexpected_gate_and_ambiguous_gate_refusals(self):
        # Marker present without either GATE_OLD or GATE_NEW.
        no_gate = (
            "import os\n"
            "# MLX_OMARCHY_ROPE_NORM_FUSE custom\n"
            "x = 1\n"
        )
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_source(no_gate, "qwen3.py")
        self.assertIn(
            "patched qwen3.py without the expected fused gate; refusing to upgrade qwen3.py",
            str(ctx.exception),
        )

        # Duplicate GATE_OLD refused.
        old_src = _make_old_patched_qwen3_source()
        dup_gate_old = old_src + f'\nDOC = """\n{MOD.GATE_OLD}\n"""\n'
        ast.parse(dup_gate_old)
        with self.assertRaises(SystemExit) as ctx2:
            MOD.patch_qwen3_source(dup_gate_old, "qwen3.py")
        self.assertIn("without the expected fused gate", str(ctx2.exception))

        # Duplicate GATE_NEW refused.
        _, fresh_patched = MOD.patch_qwen3_source(_make_qwen3_source(), "qwen3.py")
        assert fresh_patched is not None
        dup_gate_new = fresh_patched + f'\nDOC = """\n{MOD.GATE_NEW}\n"""\n'
        ast.parse(dup_gate_new)
        with self.assertRaises(SystemExit) as ctx3:
            MOD.patch_qwen3_source(dup_gate_new, "qwen3.py")
        self.assertIn("without the expected fused gate", str(ctx3.exception))

        # Both GATE_OLD and GATE_NEW present simultaneously refused.
        both_gates = fresh_patched + f'\nDOC = """\n{MOD.GATE_OLD}\n"""\n'
        ast.parse(both_gates)
        with self.assertRaises(SystemExit) as ctx4:
            MOD.patch_qwen3_source(both_gates, "qwen3.py")
        self.assertIn("without the expected fused gate", str(ctx4.exception))

        # Mid-line leading prefix (extra indentation) on GATE_OLD refused.
        midline_lead_old = old_src.replace(
            '            and queries.dtype == mx.bfloat16\n',
            '                and queries.dtype == mx.bfloat16\n',
            1,
        )
        ast.parse(midline_lead_old)
        with self.assertRaises(SystemExit) as ctx5:
            MOD.patch_qwen3_source(midline_lead_old, "qwen3.py")
        self.assertIn("without the expected fused gate", str(ctx5.exception))

        # Mid-line trailing text on GATE_OLD refused.
        midline_trail_old = (
            "import os\n"
            f"# {MOD.MARKER}\n"
            f'DOC = """\n{MOD.GATE_OLD} trailing"""\n'
        )
        ast.parse(midline_trail_old)
        with self.assertRaises(SystemExit) as ctx6:
            MOD.patch_qwen3_source(midline_trail_old, "qwen3.py")
        self.assertIn("without the expected fused gate", str(ctx6.exception))

        # Mid-line trailing text on GATE_NEW refused.
        midline_trail_new = (
            "import os\n"
            f"# {MOD.MARKER}\n"
            f'DOC = """\n{MOD.GATE_NEW} trailing"""\n'
        )
        ast.parse(midline_trail_new)
        with self.assertRaises(SystemExit) as ctx7:
            MOD.patch_qwen3_source(midline_trail_new, "qwen3.py")
        self.assertIn("without the expected fused gate", str(ctx7.exception))

        # Already-patched or upgradeable file missing top-level import os refused.
        old_no_os = _make_old_patched_qwen3_source(include_os_import=False)
        with self.assertRaises(SystemExit) as ctx8:
            MOD.patch_qwen3_source(old_no_os, "qwen3.py")
        self.assertIn("missing top-level import os", str(ctx8.exception))

        patched_no_os = _make_qwen3_source(
            import_header=MOD.IMPORT_OLD, norm_body=MOD.NORM_NEW
        )
        with self.assertRaises(SystemExit) as ctx9:
            MOD.patch_qwen3_source(patched_no_os, "qwen3.py")
        self.assertIn("missing top-level import os", str(ctx9.exception))

    def test_duplicate_missing_and_midline_anchor_refusals(self):
        # Missing IMPORT_OLD without top-level import os.
        missing_import = _make_qwen3_source(import_header="from typing import Any\n")
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_source(missing_import, "qwen3.py")
        self.assertIn("unrecognized import block in qwen3.py", str(ctx.exception))

        # Duplicate IMPORT_OLD.
        dup_import = _make_qwen3_source(
            import_header=MOD.IMPORT_OLD + MOD.IMPORT_OLD
        )
        with self.assertRaises(SystemExit) as ctx2:
            MOD.patch_qwen3_source(dup_import, "qwen3.py")
        self.assertIn("unrecognized import block in qwen3.py", str(ctx2.exception))

        # Mid-line IMPORT_OLD (commented or indented).
        for tag, header in (
            ("commented", f"# {MOD.IMPORT_OLD}"),
            ("indented", f"if True:\n    {MOD.IMPORT_OLD}"),
        ):
            with self.subTest(import_midline=tag):
                src = _make_qwen3_source(import_header=header)
                with self.assertRaises(SystemExit) as ctx3:
                    MOD.patch_qwen3_source(src, "qwen3.py")
                self.assertIn("unrecognized import block in qwen3.py", str(ctx3.exception))

        # IMPORT_OLD inside a triple-quoted docstring caught by post-patch top-level import os check.
        doc_import = _make_qwen3_source(
            import_header=f'DOC = """\n{MOD.IMPORT_OLD}"""\n'
        )
        ast.parse(doc_import)
        with self.assertRaises(SystemExit) as ctx4:
            MOD.patch_qwen3_source(doc_import, "qwen3.py")
        self.assertIn("patched output missing top-level import os", str(ctx4.exception))

        # Missing NORM_OLD.
        missing_norm = _make_qwen3_source(norm_body="        queries = keys = values = x\n")
        with self.assertRaises(SystemExit) as ctx5:
            MOD.patch_qwen3_source(missing_norm, "qwen3.py")
        self.assertIn("unrecognized attention block in qwen3.py", str(ctx5.exception))

        # Duplicate NORM_OLD.
        dup_norm = _make_qwen3_source(norm_body=MOD.NORM_OLD + "\n" + MOD.NORM_OLD)
        ast.parse(dup_norm)
        with self.assertRaises(SystemExit) as ctx6:
            MOD.patch_qwen3_source(dup_norm, "qwen3.py")
        self.assertIn("unrecognized attention block in qwen3.py", str(ctx6.exception))

        # Mid-line NORM_OLD (extra leading spaces on first line, valid Python via nested if).
        midline_norm = _make_qwen3_source(
            norm_body=f'        _doc = """\n    {MOD.NORM_OLD}"""\n'
        )
        ast.parse(midline_norm)
        with self.assertRaises(SystemExit) as ctx7:
            MOD.patch_qwen3_source(midline_norm, "qwen3.py")
        self.assertIn("unrecognized attention block in qwen3.py", str(ctx7.exception))

    def test_syntax_and_nul_refusals_input_and_output(self):
        # Input syntax error and NUL byte (ValueError on older Python 3.11, SyntaxError on newer Python).
        for tag, bad in (
            ("syntax_error", "import os\ndef broken(:\n"),
            ("nul_byte", _make_qwen3_source() + "\x00"),
        ):
            with self.subTest(bad_input=tag):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.patch_qwen3_source(bad, "qwen3.py")
                self.assertIn("invalid Python syntax", str(ctx.exception))

        # Explicit ValueError on input ast.parse (older Python 3.11 NUL-byte behavior).
        with mock.patch.object(
            ast, "parse", side_effect=ValueError("source code string cannot contain null bytes")
        ):
            with self.assertRaises(SystemExit) as ctx_ve:
                MOD.patch_qwen3_source(_make_qwen3_source(), "qwen3.py")
        self.assertIn("invalid Python syntax", str(ctx_ve.exception))

        # Post-patch syntax / ValueError guards.
        for exc_cls in (SyntaxError, ValueError):
            with self.subTest(post_patch_exc=exc_cls.__name__):
                src = _make_qwen3_source()
                real_parse = ast.parse
                calls = 0

                def fail_second(code, *a, **k):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise exc_cls("injected post-patch error")
                    return real_parse(code, *a, **k)

                with mock.patch.object(ast, "parse", side_effect=fail_second):
                    with self.assertRaises(SystemExit) as ctx2:
                        MOD.patch_qwen3_source(src, "qwen3.py")
                self.assertIn("patched output failed syntax check", str(ctx2.exception))

        # Post-upgrade syntax / ValueError guards.
        for exc_cls in (SyntaxError, ValueError):
            with self.subTest(post_upgrade_exc=exc_cls.__name__):
                old_src = _make_old_patched_qwen3_source()
                real_parse = ast.parse
                calls = 0

                def fail_second_up(code, *a, **k):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise exc_cls("injected post-upgrade error")
                    return real_parse(code, *a, **k)

                with mock.patch.object(ast, "parse", side_effect=fail_second_up):
                    with self.assertRaises(SystemExit) as ctx3:
                        MOD.patch_qwen3_source(old_src, "qwen3.py")
                self.assertIn("upgraded output failed syntax check", str(ctx3.exception))


class PatchFileHardeningTests(unittest.TestCase):
    def test_patch_file_fresh_idempotent_mode_and_refusals(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "sample.py"
            target.write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
            os.chmod(target, 0o640)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                MOD.patch_file(str(target), "beta = 2\n", "beta = 3  # DONE\n", "DONE")
            self.assertIn(f"patched: {target}", buf.getvalue())
            self.assertEqual(target.read_text(encoding="utf-8"), "alpha = 1\nbeta = 3  # DONE\n")
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
            self.assertEqual([p.name for p in root.iterdir()], ["sample.py"])

            # Idempotent second call does not rewrite inode.
            ino_before = target.stat().st_ino
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                MOD.patch_file(target, "beta = 2\n", "beta = 3  # DONE\n", "DONE")
            self.assertIn(f"already patched: {target}", buf2.getvalue())
            self.assertEqual(target.stat().st_ino, ino_before)

            # Missing, duplicate, and empty old anchors refused.
            dup = root / "dup.py"
            dup.write_text("x = 1\nx = 1\n", encoding="utf-8")
            for tag, old_val in (("missing", "z = 9\n"), ("duplicate", "x = 1\n"), ("empty", "")):
                with self.subTest(anchor=tag):
                    with self.assertRaises(SystemExit) as ctx:
                        MOD.patch_file(str(dup), old_val, "x = 2\n", "MARK")
                    self.assertIn(
                        f"unrecognized content in {dup}; refusing to patch",
                        str(ctx.exception),
                    )
            self.assertEqual(dup.read_text(encoding="utf-8"), "x = 1\nx = 1\n")

            # Relative filename in cwd works.
            prev_cwd = os.getcwd()
            try:
                os.chdir(root)
                rel = root / "rel.py"
                rel.write_text("a = 1\n", encoding="utf-8")
                buf3 = io.StringIO()
                with contextlib.redirect_stdout(buf3):
                    MOD.patch_file("rel.py", "a = 1\n", "a = 2  # M\n", "M")
                self.assertIn("patched: rel.py", buf3.getvalue())
                self.assertEqual(rel.read_text(encoding="utf-8"), "a = 2  # M\n")
            finally:
                os.chdir(prev_cwd)

    def test_patch_file_refuses_symlinks_fifos_dirs_bad_paths_and_invalid_utf8(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            victim = root / "victim.py"
            victim.write_text("x = 1\n", encoding="utf-8")

            link = root / "link.py"
            link.symlink_to(victim)
            with self.assertRaises(SystemExit) as ctx_sym:
                MOD.patch_file(str(link), "x = 1\n", "x = 2\n", "M")
            self.assertIn("symlink", str(ctx_sym.exception))
            self.assertEqual(victim.read_text(encoding="utf-8"), "x = 1\n")

            fifo = root / "pipe.py"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit) as ctx_fifo:
                MOD.patch_file(str(fifo), "x = 1\n", "x = 2\n", "M")
            self.assertIn("not a regular file", str(ctx_fifo.exception))

            subdir = root / "subdir"
            subdir.mkdir()
            with self.assertRaises(SystemExit) as ctx_dir:
                MOD.patch_file(str(subdir), "x = 1\n", "x = 2\n", "M")
            self.assertIn("not a regular file", str(ctx_dir.exception))

            bad_utf8 = root / "bad.py"
            bad_utf8.write_bytes(b"\xff\xfe\n")
            with self.assertRaises(SystemExit) as ctx_utf8:
                MOD.patch_file(str(bad_utf8), "x = 1\n", "x = 2\n", "M")
            self.assertIn("invalid UTF-8", str(ctx_utf8.exception))

            for bad_path in (
                "",
                "bad\x00path",
                b"bytes.py",
                None,
                str(victim) + "/",
                ".",
                "..",
                str(root) + "/.",
                str(root) + "/..",
                str(root / "no_such_dir" / "file.py"),
            ):
                with self.subTest(bad_path=bad_path):
                    with self.assertRaises(SystemExit):
                        MOD.patch_file(bad_path, "x = 1\n", "x = 2\n", "M")


class VenvDiscoveryTests(unittest.TestCase):
    def test_normalize_venv_display_handles_root_and_trailing_slashes(self):
        self.assertEqual(MOD._normalize_venv_display("/"), "/")
        self.assertEqual(MOD._normalize_venv_display("///"), "/")
        self.assertEqual(MOD._normalize_venv_display("/tmp/venv///"), "/tmp/venv")
        self.assertEqual(MOD._normalize_venv_display("."), ".")
        self.assertEqual(MOD._normalize_venv_display("./"), ".")
        self.assertEqual(MOD._normalize_venv_display("venv[1]/"), "venv[1]")

    def test_glob_metacharacters_and_trailing_slashes_literal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _, decoy = _make_venv(
                root, venv_name="venv1", source=_make_qwen3_source()
            )
            decoy_before = decoy.read_text(encoding="utf-8")

            venv, q_py = _make_venv(
                root, venv_name="venv[1]", source=_make_qwen3_source()
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([str(venv) + "///"])
            self.assertEqual(rc, 0)
            self.assertIn(f"patched: {q_py}", buf.getvalue())
            self.assertNotIn("///", buf.getvalue())
            self.assertIn(MOD.MARKER, q_py.read_text(encoding="utf-8"))
            self.assertEqual(decoy.read_text(encoding="utf-8"), decoy_before)

            for name in ("venv*", "venv?"):
                with self.subTest(venv_name=name):
                    special_v, special_q = _make_venv(
                        root, venv_name=name, source=_make_qwen3_source()
                    )
                    buf2 = io.StringIO()
                    with contextlib.redirect_stdout(buf2):
                        self.assertEqual(MOD.main([str(special_v)]), 0)
                    self.assertIn(MOD.MARKER, special_q.read_text(encoding="utf-8"))

            # Non-existent glob pattern must not match decoy venv1.
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(root / "venv[0-9]")])
            self.assertIn("mlx_lm/models not found under", str(ctx.exception))

    def test_deterministic_numeric_python3_ordering(self):
        names = [
            "python3.14",
            "python3.9",
            "python3.11",
            "python3.2",
            "python3.10.10",
            "python3.10.2",
            "python3.14t",
            "python3.\u0669",
            "python3",
        ]
        self.assertEqual(
            sorted(names, key=MOD._py_dir_sort_key),
            [
                "python3",
                "python3.2",
                "python3.9",
                "python3.10.2",
                "python3.10.10",
                "python3.11",
                "python3.14",
                "python3.14t",
                "python3.\u0669",
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _, q14 = _make_venv(
                root, venv_name="v", py_dir="python3.14", source=_make_qwen3_source()
            )
            _, q9 = _make_venv(
                root, venv_name="v", py_dir="python3.9", source=_make_qwen3_source()
            )
            _, q11 = _make_venv(
                root, venv_name="v", py_dir="python3.11", source=_make_qwen3_source()
            )
            # Non-directory mlx_lm under python3.8 must be skipped.
            sp8 = root / "v" / "lib" / "python3.8" / "site-packages"
            sp8.mkdir(parents=True)
            (sp8 / "mlx_lm").write_text("file\n", encoding="utf-8")

            fd, display = MOD._open_models_dir(str(root / "v"))
            try:
                self.assertEqual(display, str(q9.parent))
            finally:
                os.close(fd)
            self.assertNotIn(MOD.MARKER, q11.read_text(encoding="utf-8"))
            self.assertNotIn(MOD.MARKER, q14.read_text(encoding="utf-8"))

    def test_non_traversable_python3_candidate_skipping_and_refusals(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o000 directory permissions")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Case 1: unsearchable 0o000 python3.10 skipped when python3.14 resolves.
            venv_skip, q14 = _make_venv(
                root, venv_name="v_skip", py_dir="python3.14", source=_make_qwen3_source()
            )
            py10 = venv_skip / "lib" / "python3.10"
            (py10 / "site-packages").mkdir(parents=True)
            os.chmod(py10, 0o000)
            try:
                fd, display = MOD._open_models_dir(str(venv_skip))
                try:
                    self.assertEqual(display, str(q14.parent))
                finally:
                    os.close(fd)
            finally:
                os.chmod(py10, 0o700)

            # Case 2: unsearchable 0o000 site-packages under python3.10 skipped when python3.14 resolves.
            venv_sp_skip, q14_sp = _make_venv(
                root, venv_name="v_sp_skip", py_dir="python3.14", source=_make_qwen3_source()
            )
            sp10 = venv_sp_skip / "lib" / "python3.10" / "site-packages"
            sp10.mkdir(parents=True)
            os.chmod(sp10, 0o000)
            try:
                fd, display = MOD._open_models_dir(str(venv_sp_skip))
                try:
                    self.assertEqual(display, str(q14_sp.parent))
                finally:
                    os.close(fd)
            finally:
                os.chmod(sp10, 0o700)

            # Case 3: unsearchable 0o000 mlx_lm under python3.10 skipped when python3.14 resolves.
            venv_mlx_skip, q14_mlx = _make_venv(
                root, venv_name="v_mlx_skip", py_dir="python3.14", source=_make_qwen3_source()
            )
            mlx10 = venv_mlx_skip / "lib" / "python3.10" / "site-packages" / "mlx_lm"
            mlx10.mkdir(parents=True)
            os.chmod(mlx10, 0o000)
            try:
                fd, display = MOD._open_models_dir(str(venv_mlx_skip))
                try:
                    self.assertEqual(display, str(q14_mlx.parent))
                finally:
                    os.close(fd)
            finally:
                os.chmod(mlx10, 0o700)

            # Case 4: ONLY an unsearchable 0o000 candidate -> raises loud hop refusal.
            venv_only_000 = root / "v_only_000"
            only_py = venv_only_000 / "lib" / "python3.10"
            only_py.mkdir(parents=True)
            os.chmod(only_py, 0o000)
            try:
                with self.assertRaises(SystemExit) as ctx_hop:
                    MOD._open_models_dir(str(venv_only_000))
                self.assertIn("cannot open", str(ctx_hop.exception))
            finally:
                os.chmod(only_py, 0o700)

            # Case 5: unsearchable 0o000 python3.10 + symlink python3.11 (no valid candidate) -> symlink refusal wins.
            venv_both_bad = root / "v_both_bad"
            bad_py10 = venv_both_bad / "lib" / "python3.10"
            bad_py10.mkdir(parents=True)
            (venv_both_bad / "lib" / "python3.11").symlink_to(root)
            os.chmod(bad_py10, 0o000)
            try:
                with self.assertRaises(SystemExit) as ctx_sym:
                    MOD._open_models_dir(str(venv_both_bad))
                self.assertIn("refusing to traverse symlink", str(ctx_sym.exception))
            finally:
                os.chmod(bad_py10, 0o700)

    def test_symlink_fifo_and_nondir_refusals_at_every_hop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            outside_models = root / "outside" / "models"
            outside_models.mkdir(parents=True)
            outside_q = outside_models / "qwen3.py"
            outside_q.write_text(_make_qwen3_source(), encoding="utf-8")
            outside_before = outside_q.read_text(encoding="utf-8")

            # 1. venv root follows caller-supplied symlink, refuses FIFO and regular file.
            real_venv, real_q = _make_venv(
                root, venv_name="real_venv", source=_make_qwen3_source()
            )
            venv_sym = root / "venv_sym"
            venv_sym.symlink_to(real_venv)
            for arg in (str(venv_sym), str(venv_sym) + "/"):
                fd, display = MOD._open_models_dir(arg)
                try:
                    self.assertEqual(
                        display,
                        f"{venv_sym}/lib/python3.14/site-packages/mlx_lm/models",
                    )
                finally:
                    os.close(fd)
            buf_sym = io.StringIO()
            with contextlib.redirect_stdout(buf_sym):
                self.assertEqual(MOD.main([str(venv_sym) + "/"]), 0)
            self.assertIn("patched:", buf_sym.getvalue())
            self.assertIn(MOD.MARKER, real_q.read_text(encoding="utf-8"))

            venv_fifo = root / "venv_fifo"
            os.mkfifo(venv_fifo)
            with self.assertRaises(SystemExit) as ctx:
                MOD._open_models_dir(str(venv_fifo))
            self.assertIn("mlx_lm/models not found under", str(ctx.exception))

            venv_file = root / "venv_file"
            venv_file.write_text("x\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                MOD._open_models_dir(str(venv_file))

            # 2. lib is symlink / FIFO / regular file
            v_lib_sym = root / "v_lib_sym"
            v_lib_sym.mkdir()
            (v_lib_sym / "lib").symlink_to(root / "outside")
            with self.assertRaises(SystemExit) as ctx_lib:
                MOD._open_models_dir(str(v_lib_sym))
            self.assertIn("refusing to traverse symlink", str(ctx_lib.exception))

            v_lib_fifo = root / "v_lib_fifo"
            v_lib_fifo.mkdir()
            os.mkfifo(v_lib_fifo / "lib")
            with self.assertRaises(SystemExit) as ctx_lib_f:
                MOD._open_models_dir(str(v_lib_fifo))
            self.assertIn("mlx_lm/models not found under", str(ctx_lib_f.exception))

            v_lib_file = root / "v_lib_file"
            v_lib_file.mkdir()
            (v_lib_file / "lib").write_text("x\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                MOD._open_models_dir(str(v_lib_file))

            # 3. python3* is symlink (alone -> symlink refusal), or skipped alongside real python3.14
            v_py_sym = root / "v_py_sym"
            (v_py_sym / "lib").mkdir(parents=True)
            (v_py_sym / "lib" / "python3.14").symlink_to(root / "outside")
            with self.assertRaises(SystemExit) as ctx_py:
                MOD._open_models_dir(str(v_py_sym))
            self.assertIn("refusing to traverse symlink", str(ctx_py.exception))

            v_py_both, q_both = _make_venv(
                root, venv_name="v_py_both", py_dir="python3.14", source=_make_qwen3_source()
            )
            (v_py_both / "lib" / "python3").symlink_to("python3.14")
            os.mkfifo(v_py_both / "lib" / "python3.1")
            (v_py_both / "lib" / "python3.2").write_text("file\n", encoding="utf-8")
            fd, display = MOD._open_models_dir(str(v_py_both))
            try:
                self.assertEqual(display, str(q_both.parent))
            finally:
                os.close(fd)

            # 4. site-packages is symlink / FIFO / regular file
            v_sp_sym = root / "v_sp_sym"
            (v_sp_sym / "lib" / "python3.14").mkdir(parents=True)
            (v_sp_sym / "lib" / "python3.14" / "site-packages").symlink_to(
                root / "outside"
            )
            with self.assertRaises(SystemExit) as ctx_sp:
                MOD._open_models_dir(str(v_sp_sym))
            self.assertIn("refusing to traverse symlink", str(ctx_sp.exception))

            v_sp_fifo = root / "v_sp_fifo"
            (v_sp_fifo / "lib" / "python3.14").mkdir(parents=True)
            os.mkfifo(v_sp_fifo / "lib" / "python3.14" / "site-packages")
            with self.assertRaises(SystemExit):
                MOD._open_models_dir(str(v_sp_fifo))

            v_sp_file = root / "v_sp_file"
            (v_sp_file / "lib" / "python3.14").mkdir(parents=True)
            (v_sp_file / "lib" / "python3.14" / "site-packages").write_text(
                "x\n", encoding="utf-8"
            )
            with self.assertRaises(SystemExit):
                MOD._open_models_dir(str(v_sp_file))

            # 5. mlx_lm escaping symlink, dot/dotdot symlink, chained symlink, loop, FIFO, file refused
            outside_same = root / "outside" / "same_name" / "models"
            outside_same.mkdir(parents=True)
            for tag, target_fn in (
                ("escape_abs", lambda sp: root / "outside"),
                ("escape_same_basename", lambda sp: root / "outside" / "same_name"),
                ("escape_rel", lambda sp: pathlib.Path("../../../../outside")),
                ("dot_target", lambda sp: pathlib.Path(".")),
                ("dotdot_target", lambda sp: pathlib.Path("..")),
                ("self_loop", lambda sp: pathlib.Path("mlx_lm")),
                ("root_target", lambda sp: pathlib.Path("/")),
            ):
                with self.subTest(mlx_lm_symlink=tag):
                    v_m = root / f"v_mlx_{tag}"
                    sp = v_m / "lib" / "python3.14" / "site-packages"
                    sp.mkdir(parents=True)
                    if tag == "escape_same_basename":
                        (sp / "same_name" / "models").mkdir(parents=True)
                    if tag == "dot_target":
                        (sp / "models").mkdir(parents=True)
                    if tag == "dotdot_target":
                        (sp.parent / "models").mkdir(parents=True)
                    (sp / "mlx_lm").symlink_to(target_fn(sp))
                    with self.assertRaises(SystemExit) as ctx_m:
                        MOD._open_models_dir(str(v_m))
                    self.assertIn("refusing to traverse symlink", str(ctx_m.exception))

            v_chain = root / "v_mlx_chain"
            sp_chain = v_chain / "lib" / "python3.14" / "site-packages"
            sp_chain.mkdir(parents=True)
            (sp_chain / "hop").symlink_to(root / "outside")
            (sp_chain / "mlx_lm").symlink_to(sp_chain / "hop")
            with self.assertRaises(SystemExit) as ctx_chain:
                MOD._open_models_dir(str(v_chain))
            self.assertIn("refusing to traverse symlink", str(ctx_chain.exception))

            # Chained parent symlinks refused.
            outside_to_sp = root / "outside_link_to_sp"
            for tag in (
                "rel_parent_alias",
                "abs_venv_parent_alias",
                "abs_outside_parent_alias",
            ):
                with self.subTest(mlx_lm_chained_parent=tag):
                    v_cp = root / f"v_mlx_cp_{tag}"
                    sp_cp = v_cp / "lib" / "python3.14" / "site-packages"
                    (sp_cp / "sib_mlx_lm" / "models").mkdir(parents=True)
                    (sp_cp / "sib_mlx_lm" / "models" / "qwen3.py").write_text(
                        _make_qwen3_source(), encoding="utf-8"
                    )
                    (sp_cp / "alias").symlink_to(".")
                    if tag == "rel_parent_alias":
                        (sp_cp / "mlx_lm").symlink_to("alias/sib_mlx_lm")
                    elif tag == "abs_venv_parent_alias":
                        (sp_cp / "mlx_lm").symlink_to(sp_cp / "alias" / "sib_mlx_lm")
                    else:
                        if outside_to_sp.is_symlink():
                            outside_to_sp.unlink()
                        outside_to_sp.symlink_to(sp_cp)
                        (sp_cp / "mlx_lm").symlink_to(outside_to_sp / "sib_mlx_lm")
                    with self.assertRaises(SystemExit) as ctx_cp:
                        MOD._open_models_dir(str(v_cp))
                    self.assertIn("refusing to traverse symlink", str(ctx_cp.exception))

            v_mlx_fifo = root / "v_mlx_fifo"
            sp_fifo = v_mlx_fifo / "lib" / "python3.14" / "site-packages"
            sp_fifo.mkdir(parents=True)
            os.mkfifo(sp_fifo / "mlx_lm")
            with self.assertRaises(SystemExit):
                MOD._open_models_dir(str(v_mlx_fifo))

            # 6. models is symlink / FIFO / regular file
            v_mod_sym = root / "v_mod_sym"
            pkg = v_mod_sym / "lib" / "python3.14" / "site-packages" / "mlx_lm"
            pkg.mkdir(parents=True)
            (pkg / "models").symlink_to(outside_models)
            with self.assertRaises(SystemExit) as ctx_mod:
                MOD._open_models_dir(str(v_mod_sym))
            self.assertIn("refusing to traverse symlink", str(ctx_mod.exception))

            v_mod_fifo = root / "v_mod_fifo"
            pkg_f = v_mod_fifo / "lib" / "python3.14" / "site-packages" / "mlx_lm"
            pkg_f.mkdir(parents=True)
            os.mkfifo(pkg_f / "models")
            with self.assertRaises(SystemExit):
                MOD._open_models_dir(str(v_mod_fifo))

            v_mod_file = root / "v_mod_file"
            pkg_reg = v_mod_file / "lib" / "python3.14" / "site-packages" / "mlx_lm"
            pkg_reg.mkdir(parents=True)
            (pkg_reg / "models").write_text("x\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                MOD._open_models_dir(str(v_mod_file))

            # Outside file was never modified by any symlink refusal case.
            self.assertEqual(outside_q.read_text(encoding="utf-8"), outside_before)

    def test_same_site_packages_sibling_mlx_lm_symlink_allowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp).resolve()
            for tag in (
                "abs",
                "rel",
                "dot_rel",
                "trailing_slash",
                "symlinked_venv",
                "rel_venv_abs_target",
            ):
                with self.subTest(sibling_symlink=tag):
                    venv = root / f"sib_{tag}"
                    site = venv / "lib" / "python3" / "site-packages"
                    sibling_models = site / "alt_mlx_lm" / "models"
                    sibling_models.mkdir(parents=True)
                    q_py = sibling_models / "qwen3.py"
                    q_py.write_text(_make_qwen3_source(), encoding="utf-8")
                    arg_venv = venv
                    if tag == "rel":
                        (site / "mlx_lm").symlink_to("alt_mlx_lm")
                    elif tag == "dot_rel":
                        (site / "mlx_lm").symlink_to("./alt_mlx_lm")
                    elif tag == "trailing_slash":
                        (site / "mlx_lm").symlink_to(str(site / "alt_mlx_lm") + "/")
                    elif tag == "symlinked_venv":
                        venv_link = root / f"sib_{tag}_link"
                        venv_link.symlink_to(venv)
                        arg_venv = venv_link
                        (site / "mlx_lm").symlink_to(
                            venv_link / "lib" / "python3" / "site-packages" / "alt_mlx_lm"
                        )
                    else:
                        (site / "mlx_lm").symlink_to(site / "alt_mlx_lm")

                    buf = io.StringIO()
                    if tag == "rel_venv_abs_target":
                        prev_cwd = os.getcwd()
                        try:
                            os.chdir(root)
                            with contextlib.redirect_stdout(buf):
                                rc = MOD.main([f"sib_{tag}"])
                        finally:
                            os.chdir(prev_cwd)
                    else:
                        with contextlib.redirect_stdout(buf):
                            rc = MOD.main([str(arg_venv)])
                    self.assertEqual(rc, 0)
                    self.assertIn("patched:", buf.getvalue())
                    self.assertIn(MOD.MARKER, q_py.read_text(encoding="utf-8"))
                    self.assertEqual(
                        [p.name for p in sibling_models.iterdir()], ["qwen3.py"]
                    )

    def test_search_only_fallback_retains_nofollow(self):
        real_open = os.open
        seen_flags: list[int] = []
        calls = 0

        def eacces_then_record(path, flags, *args, **kwargs):
            nonlocal calls
            calls += 1
            seen_flags.append(flags)
            if calls == 1:
                raise PermissionError(errno.EACCES, "search-only")
            return real_open(path, flags, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            search_bits = getattr(os, "O_SEARCH", 0) | getattr(os, "O_PATH", 0)
            if not search_bits:
                self.skipTest("platform lacks O_PATH and O_SEARCH")
            with mock.patch.object(os, "open", side_effect=eacces_then_record):
                fd = MOD._open_dir_fd_at(
                    None, tmp, follow_symlinks=False, allow_search_only=True
                )
                os.close(fd)
            self.assertEqual(len(seen_flags), 2)
            required_bits = (
                getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NONBLOCK", 0)
                | getattr(os, "O_CLOEXEC", 0)
                | getattr(os, "O_NOFOLLOW", 0)
            )
            self.assertEqual(seen_flags[0] & required_bits, required_bits)
            self.assertEqual(seen_flags[1] & required_bits, required_bits)
            self.assertTrue(seen_flags[1] & search_bits)

            # Even if the initial open fails with EACCES and falls back to O_PATH/O_SEARCH,
            # O_DIRECTORY | O_NOFOLLOW still refuses a symlink to a directory.
            root = pathlib.Path(tmp)
            real_sub = root / "real_sub"
            real_sub.mkdir()
            sym_sub = root / "sym_sub"
            sym_sub.symlink_to(real_sub)
            sym_calls = 0

            def eacces_then_real_on_sym(path, flags, *args, **kwargs):
                nonlocal sym_calls
                sym_calls += 1
                if sym_calls == 1:
                    raise PermissionError(errno.EACCES, "search-only")
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(os, "open", side_effect=eacces_then_real_on_sym):
                with self.assertRaises(OSError):
                    MOD._open_dir_fd_at(
                        None, str(sym_sub), follow_symlinks=False, allow_search_only=True
                    )
            self.assertEqual(sym_calls, 2)

    def test_unreadable_lib_dir_fails_cleanly_on_open(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o300 directory permissions")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, _ = _make_venv(root, source=_make_qwen3_source())
            lib_dir = venv / "lib"
            os.chmod(lib_dir, 0o300)
            try:
                with self.assertRaises(SystemExit) as ctx:
                    MOD._open_models_dir(str(venv))
                self.assertIn(f"cannot open {lib_dir}:", str(ctx.exception))
            finally:
                os.chmod(lib_dir, 0o700)

    def test_invalid_venv_and_cli_arg_handling(self):
        for help_arg in (["-h"], ["--help"]):
            with self.subTest(argv=help_arg):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = MOD.main(help_arg)
                self.assertEqual(rc, 0)
                self.assertIn("usage:", buf.getvalue())

        with self.assertRaises(SystemExit) as ctx:
            MOD.main(["a", "b"])
        self.assertIn("usage:", str(ctx.exception))

        for bad_venv in ("", "bad\x00path"):
            with self.subTest(venv=bad_venv):
                with self.assertRaises(SystemExit) as ctx2:
                    MOD._open_models_dir(bad_venv)
                self.assertIn("invalid venv path", str(ctx2.exception))


class BoundedReadTests(unittest.TestCase):
    def test_missing_symlink_directory_fifo_invalid_utf8_and_blocking_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with self.assertRaises(SystemExit):
                MOD._read_regular_text("")
            with self.assertRaises(SystemExit):
                MOD._read_regular_text("bad\x00path")
            with self.assertRaises(SystemExit):
                MOD._read_regular_text(str(root / "missing.py"))

            real = root / "real.py"
            real.write_text("x = 1\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx_slash:
                MOD._read_regular_text(str(real) + "/")
            self.assertIn("not a regular file", str(ctx_slash.exception))

            with self.assertRaises(SystemExit) as ctx_neg:
                MOD._read_regular_text(str(real), max_bytes=-1)
            self.assertIn("invalid max_bytes", str(ctx_neg.exception))

            link = root / "link.py"
            link.symlink_to(real)
            with self.assertRaises(SystemExit) as ctx:
                MOD._read_regular_text(str(link))
            self.assertIn("symlink", str(ctx.exception))

            sub = root / "adir"
            sub.mkdir()
            with self.assertRaises(SystemExit) as ctx2:
                MOD._read_regular_text(str(sub))
            self.assertIn("not a regular file", str(ctx2.exception))

            fifo = root / "pipe.py"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit) as ctx3:
                MOD._read_regular_text(str(fifo))
            self.assertIn("not a regular file", str(ctx3.exception))

            bad = root / "bad.py"
            bad.write_bytes(b"\xff\xfe\x80\n")
            with self.assertRaises(SystemExit) as ctx4:
                MOD._read_regular_text(str(bad))
            self.assertIn("invalid UTF-8", str(ctx4.exception))

            with mock.patch.object(
                os, "read", side_effect=BlockingIOError(errno.EAGAIN, "eagain")
            ):
                with self.assertRaises(SystemExit) as ctx5:
                    MOD._read_regular_text(str(real))
            self.assertIn("non-blocking read would block", str(ctx5.exception))

            with mock.patch.object(os, "read", side_effect=OSError(errno.EIO, "io err")):
                with self.assertRaises(SystemExit) as ctx6:
                    MOD._read_regular_text(str(real))
            self.assertIn("cannot read file", str(ctx6.exception))

    def test_read_flags_and_size_cap_st_size_and_streamed_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            exact = root / "exact.py"
            exact.write_bytes(b"a" * 64)

            real_open = os.open
            seen_flags: list[int] = []

            def capture_open(path, flags, *args, **kwargs):
                seen_flags.append(flags)
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(os, "open", side_effect=capture_open):
                self.assertEqual(
                    MOD._read_regular_text(str(exact), max_bytes=64), "a" * 64
                )
            expected_bits = os.O_RDONLY
            for flag_name in ("O_NONBLOCK", "O_NOFOLLOW", "O_CLOEXEC", "O_NOCTTY"):
                expected_bits |= getattr(os, flag_name, 0)
            self.assertEqual(len(seen_flags), 1)
            self.assertEqual(seen_flags[0] & expected_bits, expected_bits)

            empty = root / "empty.py"
            empty.write_bytes(b"")
            self.assertEqual(MOD._read_regular_text(str(empty), max_bytes=0), "")

            big = root / "big.py"
            big.write_bytes(b"a" * 65)
            # st_size gate must reject oversize files before calling os.read().
            with mock.patch.object(
                os, "read", side_effect=AssertionError("st_size gate did not fire")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    MOD._read_regular_text(str(big), max_bytes=64)
            self.assertIn("exceeds maximum size", str(ctx.exception))

            # Simulate virtual/growing file whose st_size reports 0.
            real_fstat = os.fstat

            def zero_size_fstat(fd):
                st = real_fstat(fd)
                return os.stat_result(
                    (
                        st.st_mode,
                        st.st_ino,
                        st.st_dev,
                        st.st_nlink,
                        st.st_uid,
                        st.st_gid,
                        0,
                        st.st_atime,
                        st.st_mtime,
                        st.st_ctime,
                    )
                )

            with mock.patch.object(os, "fstat", side_effect=zero_size_fstat):
                with self.assertRaises(SystemExit) as ctx2:
                    MOD._read_regular_text(str(big), max_bytes=64)
                self.assertIn("exceeds maximum size", str(ctx2.exception))

    def test_crlf_and_cr_normalized_on_patch_and_upgrade(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for tag, nl in (("crlf", "\r\n"), ("cr", "\r")):
                with self.subTest(kind="fresh", newline=tag):
                    venv, q_py = _make_venv(root, venv_name=f"v_{tag}", source=None)
                    q_py.write_bytes(_make_qwen3_source(newline=nl).encode("utf-8"))
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = MOD.main([str(venv)])
                    self.assertEqual(rc, 0)
                    out_text = q_py.read_text(encoding="utf-8")
                    self.assertNotIn("\r", out_text)
                    self.assertIn(MOD.GATE_NEW, out_text)
                    ast.parse(out_text)

                with self.subTest(kind="upgrade", newline=tag):
                    venv_up, q_up = _make_venv(
                        root, venv_name=f"v_up_{tag}", source=None
                    )
                    old_text = _make_old_patched_qwen3_source().replace("\n", nl)
                    q_up.write_bytes(old_text.encode("utf-8"))
                    buf_up = io.StringIO()
                    with contextlib.redirect_stdout(buf_up):
                        rc_up = MOD.main([str(venv_up)])
                    self.assertEqual(rc_up, 0)
                    self.assertIn("upgraded wrap-fallback gate:", buf_up.getvalue())
                    up_text = q_up.read_text(encoding="utf-8")
                    self.assertNotIn("\r", up_text)
                    self.assertIn(MOD.GATE_NEW, up_text)
                    ast.parse(up_text)


def _write_atomic_via_dir_fd(target: pathlib.Path, text: str) -> None:
    dir_fd = os.open(
        str(target.parent),
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    try:
        MOD._write_text_atomic_at(
            dir_fd, target.name, text, display_path=str(target)
        )
    finally:
        os.close(dir_fd)


class AtomicWriteTests(unittest.TestCase):
    def test_refuses_symlink_directory_fifo_missing_bad_names_and_surrogates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            real = root / "real.py"
            real.write_text("orig\n", encoding="utf-8")
            link = root / "link.py"
            link.symlink_to(real)
            with self.assertRaises(SystemExit) as ctx_sym:
                _write_atomic_via_dir_fd(link, "new\n")
            self.assertIn("symlink", str(ctx_sym.exception))
            self.assertEqual(real.read_text(encoding="utf-8"), "orig\n")

            sub = root / "sub"
            sub.mkdir()
            with self.assertRaises(SystemExit) as ctx_dir:
                _write_atomic_via_dir_fd(sub, "new\n")
            self.assertIn("directory", str(ctx_dir.exception))

            fifo = root / "fifo"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit) as ctx_fifo:
                _write_atomic_via_dir_fd(fifo, "new\n")
            self.assertIn("non-regular file", str(ctx_fifo.exception))

            with self.assertRaises(SystemExit):
                _write_atomic_via_dir_fd(root / "missing.py", "new\n")

            with self.assertRaises(SystemExit) as ctx_enc:
                _write_atomic_via_dir_fd(real, "\ud800")
            self.assertIn("cannot encode UTF-8", str(ctx_enc.exception))
            self.assertEqual(real.read_text(encoding="utf-8"), "orig\n")

            nested = root / "sub" / "nested.py"
            nested.write_text("nested_orig\n", encoding="utf-8")
            dir_fd = os.open(
                str(root),
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0),
            )
            try:
                for bad_name in ("", ".", "..", "sub/nested.py", "bad\x00name"):
                    with self.assertRaises(SystemExit) as ctx_bad:
                        MOD._write_text_atomic_at(
                            dir_fd, bad_name, "new\n", display_path=f"{root}/{bad_name}"
                        )
                    self.assertIn("target path must name a file", str(ctx_bad.exception))
            finally:
                os.close(dir_fd)
            self.assertEqual(nested.read_text(encoding="utf-8"), "nested_orig\n")

            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                ["fifo", "link.py", "real.py", "sub"],
            )

    def test_preserves_full_mode_handles_short_writes_and_dir_fsync_einval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "qwen3.py"
            target.write_text("before\n", encoding="utf-8")
            os.chmod(target, 0o640)

            real_write = os.write
            write_calls = 0

            def short_write(fd, data):
                nonlocal write_calls
                write_calls += 1
                chunk = bytes(data)[:7]
                return real_write(fd, chunk)

            real_fsync = os.fsync
            fsync_calls = 0

            def fsync_with_dir_einval(fd):
                nonlocal fsync_calls
                fsync_calls += 1
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(errno.EINVAL, "dir fsync unsupported")
                return real_fsync(fd)

            payload = "after content spanning multiple chunks\n" * 4
            with (
                mock.patch.object(os, "write", side_effect=short_write),
                mock.patch.object(os, "fsync", side_effect=fsync_with_dir_einval),
            ):
                _write_atomic_via_dir_fd(target, payload)

            self.assertGreater(write_calls, 5)
            self.assertEqual(fsync_calls, 2)
            self.assertEqual(target.read_text(encoding="utf-8"), payload)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
            self.assertEqual([p.name for p in root.iterdir()], ["qwen3.py"])

    def test_preserves_special_mode_bits_via_full_s_imode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "qwen3.py"
            target.write_text("before\n", encoding="utf-8")
            real_lstat = os.lstat
            seen_fchmod: list[int] = []

            def special_mode_lstat(name, *, dir_fd=None):
                st = real_lstat(name, dir_fd=dir_fd)
                return os.stat_result(
                    (
                        stat.S_IFREG | 0o2640,
                        st.st_ino,
                        st.st_dev,
                        st.st_nlink,
                        st.st_uid,
                        st.st_gid,
                        st.st_size,
                        st.st_atime,
                        st.st_mtime,
                        st.st_ctime,
                    )
                )

            real_fchmod = os.fchmod

            def capture_fchmod(fd, mode):
                seen_fchmod.append(mode)
                return real_fchmod(fd, mode & 0o777)

            with (
                mock.patch.object(os, "lstat", side_effect=special_mode_lstat),
                mock.patch.object(os, "fchmod", side_effect=capture_fchmod),
            ):
                _write_atomic_via_dir_fd(target, "after\n")

            self.assertEqual(seen_fchmod, [0o2640])
            self.assertEqual(target.read_text(encoding="utf-8"), "after\n")

    def test_write_error_preserves_original_and_cleans_only_own_temp_without_masking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "qwen3.py"
            target.write_text("original\n", encoding="utf-8")
            bystander = root / ".unrelated.tmp"
            bystander.write_text("keep\n", encoding="utf-8")

            real_write = os.write
            calls = 0

            def failing_write(fd, data):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return real_write(fd, bytes(data)[:4])
                raise OSError(errno.ENOSPC, "No space left on device")

            with mock.patch.object(os, "write", side_effect=failing_write):
                with self.assertRaises(SystemExit) as ctx:
                    _write_atomic_via_dir_fd(target, "replacement payload\n")
            self.assertIn("atomic write failed", str(ctx.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                [".unrelated.tmp", "qwen3.py"],
            )

            for bad_ret in (0, -1):
                with self.subTest(write_return=bad_ret):
                    with mock.patch.object(os, "write", return_value=bad_ret):
                        with self.assertRaises(SystemExit) as ctx_zero:
                            _write_atomic_via_dir_fd(target, "replacement\n")
                    self.assertIn(
                        "short write returned zero bytes", str(ctx_zero.exception)
                    )
                    self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
                    self.assertEqual(
                        sorted(p.name for p in root.iterdir()),
                        [".unrelated.tmp", "qwen3.py"],
                    )

            with (
                mock.patch.object(os, "fsync", side_effect=RuntimeError("boom")),
                mock.patch.object(
                    os, "unlink", side_effect=OSError(errno.EPERM, "nope")
                ),
            ):
                with self.assertRaises(RuntimeError) as ctx2:
                    _write_atomic_via_dir_fd(target, "replacement\n")
            self.assertEqual(str(ctx2.exception), "boom")
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual(bystander.read_text(encoding="utf-8"), "keep\n")

    def test_staging_0600_flags_collision_retry_and_close_before_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "qwen3.py"
            target.write_text("before\n", encoding="utf-8")
            os.chmod(target, 0o644)

            real_open = os.open
            real_close = os.close
            real_replace = os.replace
            seen_modes: list[int] = []
            seen_flags: list[int] = []
            seen_names: list[str] = []
            events: list[str] = []
            staging_fd: list[int] = []
            attempts = 0

            def open_with_collision(path, flags, mode=0o777, *, dir_fd=None):
                nonlocal attempts
                if flags & os.O_CREAT:
                    attempts += 1
                    seen_modes.append(mode)
                    seen_flags.append(flags)
                    seen_names.append(path)
                    if attempts == 1:
                        raise FileExistsError("collision")
                    fd = real_open(path, flags, mode, dir_fd=dir_fd)
                    staging_fd.append(fd)
                    return fd
                return real_open(path, flags, mode, dir_fd=dir_fd)

            def track_close(fd):
                if staging_fd and fd == staging_fd[0]:
                    events.append("close_tmp")
                return real_close(fd)

            def track_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
                self.assertIsNotNone(src_dir_fd)
                self.assertEqual(src_dir_fd, dst_dir_fd)
                events.append("replace")
                return real_replace(
                    src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd
                )

            with (
                mock.patch.object(os, "open", side_effect=open_with_collision),
                mock.patch.object(os, "close", side_effect=track_close),
                mock.patch.object(os, "replace", side_effect=track_replace),
            ):
                _write_atomic_via_dir_fd(target, "after\n")

            self.assertEqual(attempts, 2)
            self.assertEqual(seen_modes, [0o600, 0o600])
            for name in seen_names:
                self.assertTrue(name.isascii())
            expected_bits = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            for flag_name in ("O_NOFOLLOW", "O_CLOEXEC"):
                expected_bits |= getattr(os, flag_name, 0)
            for flags in seen_flags:
                self.assertEqual(flags & expected_bits, expected_bits)
            self.assertEqual(events, ["close_tmp", "replace"])
            self.assertEqual(target.read_text(encoding="utf-8"), "after\n")
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o644)

    def test_replace_error_and_exhausted_tmp_attempts_preserve_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "qwen3.py"
            target.write_text("original\n", encoding="utf-8")

            with mock.patch.object(
                os, "replace", side_effect=OSError(errno.EACCES, "denied")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    _write_atomic_via_dir_fd(target, "new\n")
            self.assertIn("atomic write failed", str(ctx.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual([p.name for p in root.iterdir()], ["qwen3.py"])

            real_open = os.open

            def always_exists(path, flags, mode=0o777, *, dir_fd=None):
                if flags & os.O_CREAT:
                    raise FileExistsError("always collides")
                return real_open(path, flags, mode, dir_fd=dir_fd)

            with mock.patch.object(os, "open", side_effect=always_exists):
                with self.assertRaises(SystemExit) as ctx2:
                    _write_atomic_via_dir_fd(target, "new\n")
            self.assertIn("could not allocate unique staging file", str(ctx2.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")

    def test_search_only_dirs_0300_end_to_end(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o300 directory permissions")
        if not (hasattr(os, "O_PATH") or hasattr(os, "O_SEARCH")):
            self.skipTest("platform lacks O_PATH and O_SEARCH")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, q_py = _make_venv(root, source=_make_qwen3_source())
            models_dir = q_py.parent
            mlx_lm_dir = models_dir.parent
            site_dir = mlx_lm_dir.parent
            py_dir = site_dir.parent
            locked = (models_dir, mlx_lm_dir, site_dir, py_dir, venv)
            for d in locked:
                os.chmod(d, 0o300)
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = MOD.main([str(venv)])
                self.assertEqual(rc, 0)
                self.assertIn("patched:", buf.getvalue())
            finally:
                for d in reversed(locked):
                    os.chmod(d, 0o700)
            self.assertIn(MOD.GATE_NEW, q_py.read_text(encoding="utf-8"))

    def test_long_multibyte_filename_and_fchown_before_fchmod(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            long_name = ("é" * 120) + ".py"
            target = root / long_name
            target.write_text("before\n", encoding="utf-8")
            os.chmod(target, 0o640)
            st = target.stat()

            events: list[str] = []
            real_fchmod = os.fchmod

            def fake_fchown(fd, uid, gid):
                self.assertEqual((uid, gid), (st.st_uid, st.st_gid))
                events.append("fchown")

            def track_fchmod(fd, mode):
                events.append("fchmod")
                return real_fchmod(fd, mode)

            with (
                mock.patch.object(os, "fchown", side_effect=fake_fchown),
                mock.patch.object(os, "fchmod", side_effect=track_fchmod),
            ):
                _write_atomic_via_dir_fd(target, "after\n")

            self.assertEqual(events, ["fchown", "fchmod"])
            self.assertEqual(target.read_text(encoding="utf-8"), "after\n")
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)

            with mock.patch.object(
                os, "fchown", side_effect=OSError(errno.EPERM, "unsupported")
            ):
                _write_atomic_via_dir_fd(target, "after2\n")
            self.assertEqual(target.read_text(encoding="utf-8"), "after2\n")


class CliFlowsAndResourceWarningTests(unittest.TestCase):
    def _run_cli(
        self, *args: str, cwd: pathlib.Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", str(SCRIPT), *args],
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=30,
        )

    def test_patch_upgrade_idempotent_default_cwd_help_and_errors_zero_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, q_py = _make_venv(
                root, venv_name="venv[test]", source=_make_qwen3_source()
            )
            first = self._run_cli(str(venv))
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stderr, "")
            self.assertIn(f"patched: {q_py}", first.stdout)

            # Second run is idempotent and does not rewrite the file.
            st_before = q_py.stat()
            second = self._run_cli(str(venv))
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(second.stderr, "")
            self.assertIn(f"already patched: {q_py}", second.stdout)
            self.assertEqual(q_py.stat().st_ino, st_before.st_ino)

            # Upgrade from GATE_OLD to GATE_NEW prints exact stdout line and is idempotent.
            up_venv, up_q = _make_venv(
                root, venv_name="venv_upgrade", source=_make_old_patched_qwen3_source()
            )
            up_run = self._run_cli(str(up_venv))
            self.assertEqual(up_run.returncode, 0, up_run.stderr)
            self.assertEqual(up_run.stderr, "")
            self.assertIn(f"upgraded wrap-fallback gate: {up_q}", up_run.stdout)
            self.assertIn(MOD.GATE_NEW, up_q.read_text(encoding="utf-8"))
            up_run2 = self._run_cli(str(up_venv))
            self.assertEqual(up_run2.returncode, 0, up_run2.stderr)
            self.assertIn(f"already patched: {up_q}", up_run2.stdout)

            # Zero-arg invocation defaults to "." (cwd).
            cwd_venv, cwd_q = _make_venv(
                root, venv_name="cwd_venv", source=_make_qwen3_source()
            )
            cwd_run = self._run_cli(cwd=cwd_venv)
            self.assertEqual(cwd_run.returncode, 0, cwd_run.stderr)
            self.assertIn(
                "patched: ./lib/python3.14/site-packages/mlx_lm/models/qwen3.py",
                cwd_run.stdout,
            )
            self.assertIn(MOD.GATE_NEW, cwd_q.read_text(encoding="utf-8"))

            # -h / --help exit 0 with usage on stdout, no stderr.
            for help_flag in ("-h", "--help"):
                with self.subTest(help_flag=help_flag):
                    res = self._run_cli(help_flag)
                    self.assertEqual(res.returncode, 0, res.stderr)
                    self.assertEqual(res.stderr, "")
                    self.assertIn("usage:", res.stdout)

            # Extra CLI args exit non-zero cleanly with usage on stderr.
            extra = self._run_cli("one", "two")
            self.assertNotEqual(extra.returncode, 0)
            self.assertIn("usage:", extra.stderr)
            self.assertNotIn("Traceback", extra.stderr)

            # Missing venv exits cleanly without traceback.
            miss = self._run_cli(str(root / "missing_venv"))
            self.assertNotEqual(miss.returncode, 0)
            self.assertIn("mlx_lm/models not found under", miss.stderr)
            self.assertNotIn("Traceback", miss.stderr)

            # Symlinked qwen3.py is refused cleanly via dir_fd O_NOFOLLOW.
            sym_venv, sym_q = _make_venv(root, venv_name="sym_q", source=None)
            victim = root / "victim.py"
            victim.write_text(_make_qwen3_source(), encoding="utf-8")
            sym_q.symlink_to(victim)
            sym_run = self._run_cli(str(sym_venv))
            self.assertNotEqual(sym_run.returncode, 0)
            self.assertIn("refusing to read symlink", sym_run.stderr)
            self.assertNotIn("Traceback", sym_run.stderr)
            self.assertNotIn(MOD.MARKER, victim.read_text(encoding="utf-8"))

    def test_no_raw_fd_leaks_across_success_upgrade_patch_file_and_error_paths(self):
        fd_dir = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
        if not os.path.isdir(fd_dir):
            self.skipTest("platform lacks /proc/self/fd and /dev/fd")

        def open_fd_count() -> int:
            return len(os.listdir(fd_dir))

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, _ = _make_venv(
                root, venv_name="v_ok", source=_make_qwen3_source()
            )
            up_venv, _ = _make_venv(
                root, venv_name="v_up", source=_make_old_patched_qwen3_source()
            )
            bad_utf8_venv, bad_utf8_q = _make_venv(
                root, venv_name="v_utf8", source=None
            )
            bad_utf8_q.write_bytes(b"\xff\xfe\n")
            sym_venv = root / "v_sym"
            (sym_venv / "lib" / "python3.14" / "site-packages").mkdir(parents=True)
            (sym_venv / "lib" / "python3.14" / "site-packages" / "mlx_lm").symlink_to(
                root
            )
            refuse_venv, _ = _make_venv(
                root, venv_name="v_refuse", source="import os\nclass Other:\n    pass\n"
            )
            pf_target = root / "pf.py"
            pf_target.write_text("old_line\n", encoding="utf-8")

            before = open_fd_count()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(MOD.main([str(venv)]), 0)
                self.assertEqual(MOD.main([str(venv)]), 0)
                self.assertEqual(MOD.main([str(up_venv)]), 0)
                MOD.patch_file(str(pf_target), "old_line\n", "new_line\n", "new_line")
                MOD.patch_file(str(pf_target), "old_line\n", "new_line\n", "new_line")
            for bad in (root / "missing", sym_venv, bad_utf8_venv, refuse_venv):
                with self.assertRaises(SystemExit):
                    MOD.main([str(bad)])
            with self.assertRaises(SystemExit):
                MOD.patch_file(str(pf_target), "missing\n", "new\n", "NOMATCH")
            after = open_fd_count()
            self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
