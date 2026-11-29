# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for scripts/patch-mlx-lm-gemma4-rope-offset.py."""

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
SCRIPT = REPO / "scripts" / "patch-mlx-lm-gemma4-rope-offset.py"


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module("patch_mlx_lm_gemma4_rope_offset", SCRIPT)


def _make_gemma4_source(
    *,
    offset_line: str | None = None,
    trailing_text: str = "",
    newline: str = "\n",
) -> str:
    body_line = MOD.OLD if offset_line is None else offset_line
    text = (
        "import mlx.core as mx\n"
        "\n"
        "class Gemma4Attention:\n"
        "    def __call__(self, x, mask=None, cache=None):\n"
        "        if True:\n"
        f"{body_line}"
        "            return offset\n"
        f"{trailing_text}"
    )
    if newline != "\n":
        text = text.replace("\n", newline)
    return text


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
    gemma_py = models / "gemma4_text.py"
    if source is not None:
        gemma_py.write_text(source, encoding="utf-8")
    return venv, gemma_py


class PatchGemma4SourceTests(unittest.TestCase):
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

    def test_valid_patch_and_idempotence(self):
        src = _make_gemma4_source()
        status, patched = MOD.patch_gemma4_source(src, "gemma4_text.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        ast.parse(patched)
        self.assertIn(MOD.MARKER, patched)
        self.assertIn(MOD.NEW, patched)
        self.assertNotIn(MOD.OLD, patched)

        # Second pass reports already_patched and returns None.
        status2, patched2 = MOD.patch_gemma4_source(patched, "gemma4_text.py")
        self.assertEqual(status2, "already_patched")
        self.assertIsNone(patched2)

    def test_missing_duplicate_and_midline_old_refusals(self):
        # Missing OLD.
        missing = _make_gemma4_source(offset_line="            offset = 0\n")
        with self.assertRaises(SystemExit) as ctx_miss:
            MOD.patch_gemma4_source(missing, "gemma4_text.py")
        self.assertEqual(
            str(ctx_miss.exception),
            "unrecognized gemma4_text.py content in gemma4_text.py; refusing to patch",
        )

        # Duplicate OLD.
        dup = _make_gemma4_source(offset_line=MOD.OLD + MOD.OLD)
        ast.parse(dup)
        with self.assertRaises(SystemExit) as ctx_dup:
            MOD.patch_gemma4_source(dup, "gemma4_text.py")
        self.assertEqual(
            str(ctx_dup.exception),
            "unrecognized gemma4_text.py content in gemma4_text.py; refusing to patch",
        )

        # Mid-line leading indentation (16 spaces instead of 12).
        midline_indent = (
            "import mlx.core as mx\n"
            "class Gemma4Attention:\n"
            "    def __call__(self, x, cache=None):\n"
            "        if True:\n"
            "            if True:\n"
            "                offset = mx.array(cache.offset) if cache is not None else 0\n"
        )
        ast.parse(midline_indent)
        with self.assertRaises(SystemExit) as ctx_ind:
            MOD.patch_gemma4_source(midline_indent, "gemma4_text.py")
        self.assertIn(
            "unrecognized gemma4_text.py content in gemma4_text.py; refusing to patch",
            str(ctx_ind.exception),
        )

        # Commented-out OLD on same line.
        commented = _make_gemma4_source(
            offset_line="            # " + MOD.OLD + "            offset = 0\n"
        )
        ast.parse(commented)
        with self.assertRaises(SystemExit) as ctx_cmt:
            MOD.patch_gemma4_source(commented, "gemma4_text.py")
        self.assertIn("refusing to patch", str(ctx_cmt.exception))

        # Trailing comment on OLD line.
        trailing_cmt = _make_gemma4_source(
            offset_line=MOD.OLD.rstrip("\n") + "  # trailing\n"
        )
        ast.parse(trailing_cmt)
        with self.assertRaises(SystemExit) as ctx_tc:
            MOD.patch_gemma4_source(trailing_cmt, "gemma4_text.py")
        self.assertIn("refusing to patch", str(ctx_tc.exception))

        # Helper direct checks on non-newline-terminated needle.
        self.assertTrue(MOD._has_unique_line_match("abc\n", "abc"))
        self.assertTrue(MOD._has_unique_line_match("abc", "abc"))
        self.assertFalse(MOD._has_unique_line_match("xabc\n", "abc"))
        self.assertFalse(MOD._has_unique_line_match("abcx\n", "abc"))
        self.assertFalse(MOD._has_unique_line_match("abc\n", ""))

    def test_syntax_and_nul_refusals_input_and_output(self):
        for tag, bad in (
            ("syntax_error", "def broken(:\n"),
            ("marked_but_broken", f"# {MOD.MARKER}\ndef broken(:\n"),
            ("nul_byte", _make_gemma4_source() + "\x00"),
        ):
            with self.subTest(bad_input=tag):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.patch_gemma4_source(bad, "gemma4_text.py")
                self.assertIn("invalid Python syntax", str(ctx.exception))

        # Explicit ValueError on input ast.parse (Python 3.11 NUL-byte behavior).
        with mock.patch.object(
            ast,
            "parse",
            side_effect=ValueError("source code string cannot contain null bytes"),
        ):
            with self.assertRaises(SystemExit) as ctx_ve:
                MOD.patch_gemma4_source(_make_gemma4_source(), "gemma4_text.py")
        self.assertIn("invalid Python syntax", str(ctx_ve.exception))

        # Post-patch SyntaxError and ValueError guards.
        for exc_cls in (SyntaxError, ValueError):
            with self.subTest(post_patch_exc=exc_cls.__name__):
                src = _make_gemma4_source()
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
                        MOD.patch_gemma4_source(src, "gemma4_text.py")
                self.assertIn("patched output failed syntax check", str(ctx2.exception))


class VenvDiscoveryTests(unittest.TestCase):
    def test_normalize_venv_display_handles_root_and_trailing_slashes(self):
        self.assertEqual(MOD._normalize_venv_display("/"), "/")
        self.assertEqual(MOD._normalize_venv_display("///"), "/")
        self.assertEqual(MOD._normalize_venv_display("/tmp/venv///"), "/tmp/venv")
        self.assertEqual(MOD._normalize_venv_display("."), ".")
        self.assertEqual(MOD._normalize_venv_display("./"), ".")
        self.assertEqual(MOD._normalize_venv_display("venv[1]/"), "venv[1]")

    def test_clean_exit_0_skip_when_gemma4_or_models_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cases: list[tuple[str, pathlib.Path]] = []

            # 1. Empty venv dir (no lib/).
            v_empty = root / "v_empty"
            v_empty.mkdir()
            cases.append(("no_lib", v_empty))

            # 2. lib/ exists with no python3* entries.
            v_nolibpy = root / "v_no_py"
            (v_nolibpy / "lib" / "other").mkdir(parents=True)
            cases.append(("no_python3", v_nolibpy))

            # 3. lib/python3.14/ exists with no site-packages/.
            v_nosp = root / "v_no_sp"
            (v_nosp / "lib" / "python3.14").mkdir(parents=True)
            cases.append(("no_site_packages", v_nosp))

            # 4. site-packages/ exists with no mlx_lm/.
            v_nomlx = root / "v_no_mlx"
            (v_nomlx / "lib" / "python3.14" / "site-packages").mkdir(parents=True)
            cases.append(("no_mlx_lm", v_nomlx))

            # 5. mlx_lm/ exists with no models/.
            v_nomod = root / "v_no_models"
            (v_nomod / "lib" / "python3.14" / "site-packages" / "mlx_lm").mkdir(
                parents=True
            )
            cases.append(("no_models", v_nomod))

            # 6. mlx_lm/models/ exists cleanly without gemma4_text.py (older mlx-lm).
            v_nogemma, _ = _make_venv(root, venv_name="v_no_gemma", source=None)
            (v_nogemma / "lib" / "python3.14" / "site-packages" / "mlx_lm" / "models" / "cache.py").write_text(
                "x = 1\n", encoding="utf-8"
            )
            cases.append(("no_gemma4_file", v_nogemma))

            # 7. Same-site-packages sibling mlx_lm symlink without gemma4_text.py.
            v_sib_nogemma = root / "v_sib_no_gemma"
            sp = v_sib_nogemma / "lib" / "python3" / "site-packages"
            (sp / "mlx_lm_copy" / "models").mkdir(parents=True)
            (sp / "mlx_lm").symlink_to(sp / "mlx_lm_copy")
            cases.append(("sibling_no_gemma4", v_sib_nogemma))

            # 8. lib/python3 -> python3.14 symlink alongside clean mlx_lm/models
            # without gemma4_text.py (older mlx-lm venv layout).
            v_py_alias_nogemma, _ = _make_venv(
                root, venv_name="v_py_alias_no_gemma", py_dir="python3.14", source=None
            )
            (v_py_alias_nogemma / "lib" / "python3").symlink_to("python3.14")
            cases.append(("py_alias_symlink_no_gemma4", v_py_alias_nogemma))

            # 9. Escaping mlx_lm symlink in python3.10 alongside clean python3.14
            # mlx_lm/models without gemma4_text.py -> resolved candidate still skips 0.
            v_esc_sib_nogemma, _ = _make_venv(
                root, venv_name="v_esc_sib_no_gemma", py_dir="python3.14", source=None
            )
            sp10_esc = v_esc_sib_nogemma / "lib" / "python3.10" / "site-packages"
            sp10_esc.mkdir(parents=True)
            (sp10_esc / "mlx_lm").symlink_to(root)
            cases.append(("escaping_sibling_no_gemma4", v_esc_sib_nogemma))

            for tag, venv_path in cases:
                with self.subTest(clean_skip=tag):
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = MOD.main([str(venv_path)])
                    self.assertEqual(rc, 0)
                    self.assertEqual(
                        buf.getvalue().strip(),
                        f"no gemma4_text.py under {venv_path}; nothing to patch",
                    )

            # Clean python3.11 models/ without gemma4_text.py + poisoned python3.14
            # gemma4_text.py (symlink, FIFO, directory) must still fail loudly.
            outside_target = root / "outside_poison.py"
            outside_target.write_text(_make_gemma4_source(), encoding="utf-8")
            for kind, expected_msg in (
                ("symlink", "refusing to read symlink"),
                ("fifo", "not a regular file"),
                ("dir", "not a regular file"),
            ):
                with self.subTest(clean_then_poisoned_gemma4=kind):
                    v_mix = root / f"v_mix_{kind}"
                    _make_venv(root, venv_name=v_mix.name, py_dir="python3.11", source=None)
                    _, g14_poison = _make_venv(
                        root, venv_name=v_mix.name, py_dir="python3.14", source=None
                    )
                    if kind == "symlink":
                        g14_poison.symlink_to(outside_target)
                    elif kind == "fifo":
                        os.mkfifo(g14_poison)
                    else:
                        g14_poison.mkdir()
                    with self.assertRaises(SystemExit) as ctx_poison:
                        MOD.main([str(v_mix)])
                    self.assertIn(expected_msg, str(ctx_poison.exception))
            self.assertNotIn(MOD.MARKER, outside_target.read_text(encoding="utf-8"))

    def test_untraversable_sibling_with_clean_models_without_gemma4_exits_0(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o000/0o400 directory permissions")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for tag, mode in (("000", 0o000), ("400", 0o400)):
                with self.subTest(blocked_sibling_mode=tag):
                    venv, _ = _make_venv(
                        root,
                        venv_name=f"v_blocked_sib_{tag}",
                        py_dir="python3.14",
                        source=None,
                    )
                    py10 = venv / "lib" / "python3.10"
                    (py10 / "site-packages").mkdir(parents=True)
                    os.chmod(py10, mode)
                    try:
                        buf = io.StringIO()
                        with contextlib.redirect_stdout(buf):
                            rc = MOD.main([str(venv)])
                        self.assertEqual(rc, 0)
                        self.assertEqual(
                            buf.getvalue().strip(),
                            f"no gemma4_text.py under {venv}; nothing to patch",
                        )
                    finally:
                        os.chmod(py10, 0o700)

    def test_glob_metacharacters_and_trailing_slashes_literal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _, decoy = _make_venv(
                root, venv_name="venv1", source=_make_gemma4_source()
            )
            decoy_before = decoy.read_text(encoding="utf-8")

            venv, g_py = _make_venv(
                root, venv_name="venv[1]", source=_make_gemma4_source()
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([str(venv) + "///"])
            self.assertEqual(rc, 0)
            self.assertIn(f"patched: {g_py}", buf.getvalue())
            self.assertNotIn("///", buf.getvalue())
            self.assertIn(MOD.MARKER, g_py.read_text(encoding="utf-8"))
            self.assertEqual(decoy.read_text(encoding="utf-8"), decoy_before)

            for name in ("venv*", "venv?"):
                with self.subTest(venv_name=name):
                    special_v, special_g = _make_venv(
                        root, venv_name=name, source=_make_gemma4_source()
                    )
                    buf2 = io.StringIO()
                    with contextlib.redirect_stdout(buf2):
                        self.assertEqual(MOD.main([str(special_v)]), 0)
                    self.assertIn(MOD.MARKER, special_g.read_text(encoding="utf-8"))

            # Non-existent glob pattern must not match decoy venv1 and must fail loudly.
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(root / "venv[0-9]")])
            self.assertIn("cannot open", str(ctx.exception))
            self.assertEqual(decoy.read_text(encoding="utf-8"), decoy_before)

    def test_deterministic_numeric_python3_ordering_and_skip_without_gemma4(self):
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
            # Case A: python3.8 has non-directory mlx_lm (skipped), python3.9 has
            # mlx_lm/models/ WITHOUT gemma4_text.py (skipped cleanly), and
            # python3.11 / python3.14 both have gemma4_text.py -> picks 3.11.
            sp8 = root / "v" / "lib" / "python3.8" / "site-packages"
            sp8.mkdir(parents=True)
            (sp8 / "mlx_lm").write_text("file\n", encoding="utf-8")
            _make_venv(root, venv_name="v", py_dir="python3.9", source=None)
            _, g14 = _make_venv(
                root, venv_name="v", py_dir="python3.14", source=_make_gemma4_source()
            )
            _, g11 = _make_venv(
                root, venv_name="v", py_dir="python3.11", source=_make_gemma4_source()
            )

            target = MOD._open_gemma4_target(str(root / "v"))
            assert target is not None
            models_fd, display, file_fd = target
            try:
                self.assertEqual(display, str(g11.parent))
            finally:
                os.close(file_fd)
                os.close(models_fd)
            self.assertNotIn(MOD.MARKER, g14.read_text(encoding="utf-8"))

            # Case B: python3.9 vs python3.11 both have gemma4_text.py ->
            # numeric version ordering picks python3.9 over lexically smaller python3.11.
            _, g11_b = _make_venv(
                root, venv_name="v_num", py_dir="python3.11", source=_make_gemma4_source()
            )
            _, g9_b = _make_venv(
                root, venv_name="v_num", py_dir="python3.9", source=_make_gemma4_source()
            )
            target_b = MOD._open_gemma4_target(str(root / "v_num"))
            assert target_b is not None
            m_fd_b, display_b, f_fd_b = target_b
            try:
                self.assertEqual(display_b, str(g9_b.parent))
            finally:
                os.close(f_fd_b)
                os.close(m_fd_b)
            self.assertNotIn(MOD.MARKER, g11_b.read_text(encoding="utf-8"))

    def test_non_traversable_python3_candidate_skipping_000_and_400_and_refusals(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o000/0o400 directory permissions")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for mode_tag, mode in (("000", 0o000), ("400", 0o400)):
                # Unsearchable python3.10 skipped when python3.14 resolves.
                venv_py, g14_py = _make_venv(
                    root,
                    venv_name=f"v_py_{mode_tag}",
                    py_dir="python3.14",
                    source=_make_gemma4_source(),
                )
                py10 = venv_py / "lib" / "python3.10"
                (py10 / "site-packages").mkdir(parents=True)
                os.chmod(py10, mode)
                try:
                    target = MOD._open_gemma4_target(str(venv_py))
                    assert target is not None
                    m_fd, display, f_fd = target
                    try:
                        self.assertEqual(display, str(g14_py.parent))
                    finally:
                        os.close(f_fd)
                        os.close(m_fd)
                finally:
                    os.chmod(py10, 0o700)

                # Unsearchable site-packages under python3.10 skipped when python3.14 resolves.
                venv_sp, g14_sp = _make_venv(
                    root,
                    venv_name=f"v_sp_{mode_tag}",
                    py_dir="python3.14",
                    source=_make_gemma4_source(),
                )
                sp10 = venv_sp / "lib" / "python3.10" / "site-packages"
                sp10.mkdir(parents=True)
                os.chmod(sp10, mode)
                try:
                    target = MOD._open_gemma4_target(str(venv_sp))
                    assert target is not None
                    m_fd, display, f_fd = target
                    try:
                        self.assertEqual(display, str(g14_sp.parent))
                    finally:
                        os.close(f_fd)
                        os.close(m_fd)
                finally:
                    os.chmod(sp10, 0o700)

                # Unsearchable mlx_lm under python3.10 skipped when python3.14 resolves.
                venv_mlx, g14_mlx = _make_venv(
                    root,
                    venv_name=f"v_mlx_{mode_tag}",
                    py_dir="python3.14",
                    source=_make_gemma4_source(),
                )
                mlx10 = venv_mlx / "lib" / "python3.10" / "site-packages" / "mlx_lm"
                mlx10.mkdir(parents=True)
                os.chmod(mlx10, mode)
                try:
                    target = MOD._open_gemma4_target(str(venv_mlx))
                    assert target is not None
                    m_fd, display, f_fd = target
                    try:
                        self.assertEqual(display, str(g14_mlx.parent))
                    finally:
                        os.close(f_fd)
                        os.close(m_fd)
                finally:
                    os.chmod(mlx10, 0o700)

                # Unsearchable models under python3.10 skipped when python3.14 resolves.
                venv_mod, g14_mod = _make_venv(
                    root,
                    venv_name=f"v_mod_{mode_tag}",
                    py_dir="python3.14",
                    source=_make_gemma4_source(),
                )
                mod10 = (
                    venv_mod
                    / "lib"
                    / "python3.10"
                    / "site-packages"
                    / "mlx_lm"
                    / "models"
                )
                mod10.mkdir(parents=True)
                os.chmod(mod10, mode)
                try:
                    target = MOD._open_gemma4_target(str(venv_mod))
                    assert target is not None
                    m_fd, display, f_fd = target
                    try:
                        self.assertEqual(display, str(g14_mod.parent))
                    finally:
                        os.close(f_fd)
                        os.close(m_fd)
                finally:
                    os.chmod(mod10, 0o700)

                # ONLY an unsearchable candidate -> raises loud hop refusal (never silent exit 0).
                venv_only = root / f"v_only_{mode_tag}"
                only_mod = (
                    venv_only
                    / "lib"
                    / "python3.10"
                    / "site-packages"
                    / "mlx_lm"
                    / "models"
                )
                only_mod.mkdir(parents=True)
                os.chmod(only_mod, mode)
                try:
                    with self.assertRaises(SystemExit) as ctx_hop:
                        MOD._open_gemma4_target(str(venv_only))
                    self.assertIn("cannot open", str(ctx_hop.exception))
                finally:
                    os.chmod(only_mod, 0o700)

            # Unsearchable 0o000 python3.10 + symlink python3.11 (no valid candidate) -> symlink refusal wins.
            venv_both_bad = root / "v_both_bad"
            bad_py10 = venv_both_bad / "lib" / "python3.10"
            bad_py10.mkdir(parents=True)
            (venv_both_bad / "lib" / "python3.11").symlink_to(root)
            os.chmod(bad_py10, 0o000)
            try:
                with self.assertRaises(SystemExit) as ctx_sym:
                    MOD._open_gemma4_target(str(venv_both_bad))
                self.assertIn("refusing to traverse symlink", str(ctx_sym.exception))
            finally:
                os.chmod(bad_py10, 0o700)

            # Unsearchable 0o400 venv root fails loudly.
            venv_400, _ = _make_venv(
                root, venv_name="v_root_400", source=_make_gemma4_source()
            )
            os.chmod(venv_400, 0o400)
            try:
                with self.assertRaises(SystemExit) as ctx_v400:
                    MOD._open_gemma4_target(str(venv_400))
                self.assertIn(f"cannot open {venv_400}:", str(ctx_v400.exception))
            finally:
                os.chmod(venv_400, 0o700)

    def test_symlink_fifo_and_nondir_refusals_at_every_hop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            outside_models = root / "outside" / "models"
            outside_models.mkdir(parents=True)
            outside_g = outside_models / "gemma4_text.py"
            outside_g.write_text(_make_gemma4_source(), encoding="utf-8")
            outside_before = outside_g.read_text(encoding="utf-8")

            # 1. venv root follows caller-supplied symlink, refuses FIFO and regular file.
            real_venv, real_g = _make_venv(
                root, venv_name="real_venv", source=_make_gemma4_source()
            )
            venv_sym = root / "venv_sym"
            venv_sym.symlink_to(real_venv)
            for arg in (str(venv_sym), str(venv_sym) + "/"):
                target = MOD._open_gemma4_target(arg)
                assert target is not None
                m_fd, display, f_fd = target
                try:
                    self.assertEqual(
                        display,
                        f"{venv_sym}/lib/python3.14/site-packages/mlx_lm/models",
                    )
                finally:
                    os.close(f_fd)
                    os.close(m_fd)
            buf_sym = io.StringIO()
            with contextlib.redirect_stdout(buf_sym):
                self.assertEqual(MOD.main([str(venv_sym) + "/"]), 0)
            self.assertIn("patched:", buf_sym.getvalue())
            self.assertIn(MOD.MARKER, real_g.read_text(encoding="utf-8"))

            venv_fifo = root / "venv_fifo"
            os.mkfifo(venv_fifo)
            with self.assertRaises(SystemExit) as ctx_vf:
                MOD._open_gemma4_target(str(venv_fifo))
            self.assertIn("cannot open", str(ctx_vf.exception))

            venv_file = root / "venv_file"
            venv_file.write_text("x\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                MOD._open_gemma4_target(str(venv_file))

            # 2. lib is symlink / FIFO / regular file -> loud refusal.
            v_lib_sym = root / "v_lib_sym"
            v_lib_sym.mkdir()
            (v_lib_sym / "lib").symlink_to(root / "outside")
            with self.assertRaises(SystemExit) as ctx_lib:
                MOD._open_gemma4_target(str(v_lib_sym))
            self.assertIn("refusing to traverse symlink", str(ctx_lib.exception))

            v_lib_fifo = root / "v_lib_fifo"
            v_lib_fifo.mkdir()
            os.mkfifo(v_lib_fifo / "lib")
            with self.assertRaises(SystemExit) as ctx_lib_f:
                MOD._open_gemma4_target(str(v_lib_fifo))
            self.assertIn("cannot open", str(ctx_lib_f.exception))

            v_lib_file = root / "v_lib_file"
            v_lib_file.mkdir()
            (v_lib_file / "lib").write_text("x\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                MOD._open_gemma4_target(str(v_lib_file))

            # 3. python3* is symlink (alone -> symlink refusal), or skipped alongside real python3.14.
            v_py_sym = root / "v_py_sym"
            (v_py_sym / "lib").mkdir(parents=True)
            (v_py_sym / "lib" / "python3.14").symlink_to(root / "outside")
            with self.assertRaises(SystemExit) as ctx_py:
                MOD._open_gemma4_target(str(v_py_sym))
            self.assertIn("refusing to traverse symlink", str(ctx_py.exception))

            v_py_both, g_both = _make_venv(
                root, venv_name="v_py_both", py_dir="python3.14", source=_make_gemma4_source()
            )
            (v_py_both / "lib" / "python3").symlink_to("python3.14")
            os.mkfifo(v_py_both / "lib" / "python3.1")
            (v_py_both / "lib" / "python3.2").write_text("file\n", encoding="utf-8")
            target_both = MOD._open_gemma4_target(str(v_py_both))
            assert target_both is not None
            m_fd, display, f_fd = target_both
            try:
                self.assertEqual(display, str(g_both.parent))
            finally:
                os.close(f_fd)
                os.close(m_fd)

            # 4. site-packages is symlink -> refused loudly.
            v_sp_sym = root / "v_sp_sym"
            (v_sp_sym / "lib" / "python3.14").mkdir(parents=True)
            (v_sp_sym / "lib" / "python3.14" / "site-packages").symlink_to(
                root / "outside"
            )
            with self.assertRaises(SystemExit) as ctx_sp:
                MOD._open_gemma4_target(str(v_sp_sym))
            self.assertIn("refusing to traverse symlink", str(ctx_sp.exception))

            # 5. mlx_lm escaping symlink, dot/dotdot symlink, chained symlink, loop, root refused.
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
                        MOD._open_gemma4_target(str(v_m))
                    self.assertIn("refusing to traverse symlink", str(ctx_m.exception))

            # Chained target symlink inside site-packages refused.
            v_chain = root / "v_mlx_chain"
            sp_chain = v_chain / "lib" / "python3.14" / "site-packages"
            sp_chain.mkdir(parents=True)
            (sp_chain / "hop").symlink_to(root / "outside")
            (sp_chain / "mlx_lm").symlink_to(sp_chain / "hop")
            with self.assertRaises(SystemExit) as ctx_chain:
                MOD._open_gemma4_target(str(v_chain))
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
                    (sp_cp / "sib_mlx_lm" / "models" / "gemma4_text.py").write_text(
                        _make_gemma4_source(), encoding="utf-8"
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
                        MOD._open_gemma4_target(str(v_cp))
                    self.assertIn("refusing to traverse symlink", str(ctx_cp.exception))

            # 6. models is symlink -> loud refusal.
            v_mod_sym = root / "v_mod_sym"
            pkg = v_mod_sym / "lib" / "python3.14" / "site-packages" / "mlx_lm"
            pkg.mkdir(parents=True)
            (pkg / "models").symlink_to(outside_models)
            with self.assertRaises(SystemExit) as ctx_mod:
                MOD._open_gemma4_target(str(v_mod_sym))
            self.assertIn("refusing to traverse symlink", str(ctx_mod.exception))

            # 7. gemma4_text.py is symlink / FIFO / directory -> loud refusal (never exit 0).
            v_g_sym, g_sym = _make_venv(root, venv_name="v_g_sym", source=None)
            g_sym.symlink_to(outside_g)
            with self.assertRaises(SystemExit) as ctx_gsym:
                MOD.main([str(v_g_sym)])
            self.assertIn("refusing to read symlink", str(ctx_gsym.exception))

            v_g_fifo, g_fifo = _make_venv(root, venv_name="v_g_fifo", source=None)
            os.mkfifo(g_fifo)
            with self.assertRaises(SystemExit) as ctx_gfifo:
                MOD.main([str(v_g_fifo)])
            self.assertIn("not a regular file", str(ctx_gfifo.exception))

            v_g_dir, g_dir = _make_venv(root, venv_name="v_g_dir", source=None)
            g_dir.mkdir()
            with self.assertRaises(SystemExit) as ctx_gdir:
                MOD.main([str(v_g_dir)])
            self.assertIn("not a regular file", str(ctx_gdir.exception))

            # Outside file was never modified by any refusal case.
            self.assertEqual(outside_g.read_text(encoding="utf-8"), outside_before)

    def test_same_site_packages_sibling_mlx_lm_symlink_allowed(self):
        # Mirrors tests/test_rotkv_host_offset_behavior.py:53 where
        # site-packages/mlx_lm symlinks to sibling site-packages/mlx_lm_copy.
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
                    sibling_models = site / "mlx_lm_copy" / "models"
                    sibling_models.mkdir(parents=True)
                    g_py = sibling_models / "gemma4_text.py"
                    g_py.write_text(_make_gemma4_source(), encoding="utf-8")
                    arg_venv = venv
                    if tag == "rel":
                        (site / "mlx_lm").symlink_to("mlx_lm_copy")
                    elif tag == "dot_rel":
                        (site / "mlx_lm").symlink_to("./mlx_lm_copy")
                    elif tag == "trailing_slash":
                        (site / "mlx_lm").symlink_to(str(site / "mlx_lm_copy") + "/")
                    elif tag == "symlinked_venv":
                        venv_link = root / f"sib_{tag}_link"
                        venv_link.symlink_to(venv)
                        arg_venv = venv_link
                        (site / "mlx_lm").symlink_to(
                            venv_link / "lib" / "python3" / "site-packages" / "mlx_lm_copy"
                        )
                    else:
                        (site / "mlx_lm").symlink_to(site / "mlx_lm_copy")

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
                    self.assertIn(MOD.MARKER, g_py.read_text(encoding="utf-8"))
                    self.assertEqual(
                        [p.name for p in sibling_models.iterdir()], ["gemma4_text.py"]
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

            # Fallback retains O_DIRECTORY | O_NOFOLLOW and refuses symlink.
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

    def test_unreadable_and_unsearchable_lib_dir_fail_cleanly(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o300/0o400 directory permissions")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for tag, mode in (("0300", 0o300), ("0400", 0o400)):
                with self.subTest(lib_mode=tag):
                    venv, _ = _make_venv(
                        root, venv_name=f"v_lib_{tag}", source=_make_gemma4_source()
                    )
                    lib_dir = venv / "lib"
                    os.chmod(lib_dir, mode)
                    try:
                        with self.assertRaises(SystemExit) as ctx:
                            MOD._open_gemma4_target(str(venv))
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
                    MOD._open_gemma4_target(bad_venv)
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

            for bad_max in (-1, True, False):
                with self.subTest(max_bytes=bad_max):
                    with self.assertRaises(SystemExit) as ctx_neg:
                        MOD._read_regular_text(str(real), max_bytes=bad_max)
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

            # Simulate virtual/growing file whose st_size reports 0 -> streamed cap catches it.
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

    def test_crlf_and_cr_normalized_on_patch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for tag, nl in (("crlf", "\r\n"), ("cr", "\r")):
                with self.subTest(newline=tag):
                    venv, g_py = _make_venv(root, venv_name=f"v_{tag}", source=None)
                    g_py.write_bytes(_make_gemma4_source(newline=nl).encode("utf-8"))
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = MOD.main([str(venv)])
                    self.assertEqual(rc, 0)
                    out_text = g_py.read_text(encoding="utf-8")
                    self.assertNotIn("\r", out_text)
                    self.assertIn(MOD.NEW, out_text)
                    ast.parse(out_text)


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
            target = root / "gemma4_text.py"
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
            self.assertEqual([p.name for p in root.iterdir()], ["gemma4_text.py"])

    def test_preserves_special_mode_bits_via_full_s_imode(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "gemma4_text.py"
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
            target = root / "gemma4_text.py"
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
                [".unrelated.tmp", "gemma4_text.py"],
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
                        [".unrelated.tmp", "gemma4_text.py"],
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
            target = root / "gemma4_text.py"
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
            target = root / "gemma4_text.py"
            target.write_text("original\n", encoding="utf-8")

            with mock.patch.object(
                os, "replace", side_effect=OSError(errno.EACCES, "denied")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    _write_atomic_via_dir_fd(target, "new\n")
            self.assertIn("atomic write failed", str(ctx.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual([p.name for p in root.iterdir()], ["gemma4_text.py"])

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
            venv, g_py = _make_venv(root, source=_make_gemma4_source())
            models_dir = g_py.parent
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
            self.assertIn(MOD.NEW, g_py.read_text(encoding="utf-8"))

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

    def test_patch_idempotent_clean_skip_default_cwd_help_and_errors_zero_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, g_py = _make_venv(
                root, venv_name="venv[test]", source=_make_gemma4_source()
            )
            first = self._run_cli(str(venv))
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stderr, "")
            self.assertIn(f"patched: {g_py}", first.stdout)

            # Second run is idempotent and does not rewrite the file.
            st_before = g_py.stat()
            second = self._run_cli(str(venv))
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(second.stderr, "")
            self.assertIn(f"already patched: {g_py}", second.stdout)
            self.assertEqual(g_py.stat().st_ino, st_before.st_ino)

            # Clean venv without gemma4_text.py exits 0 with exact message and empty stderr.
            no_gemma_venv, _ = _make_venv(root, venv_name="v_no_gemma", source=None)
            skip_run = self._run_cli(str(no_gemma_venv))
            self.assertEqual(skip_run.returncode, 0, skip_run.stderr)
            self.assertEqual(skip_run.stderr, "")
            self.assertEqual(
                skip_run.stdout.strip(),
                f"no gemma4_text.py under {no_gemma_venv}; nothing to patch",
            )

            # Zero-arg invocation defaults to "." (cwd).
            cwd_venv, cwd_g = _make_venv(
                root, venv_name="cwd_venv", source=_make_gemma4_source()
            )
            cwd_run = self._run_cli(cwd=cwd_venv)
            self.assertEqual(cwd_run.returncode, 0, cwd_run.stderr)
            self.assertIn(
                "patched: ./lib/python3.14/site-packages/mlx_lm/models/gemma4_text.py",
                cwd_run.stdout,
            )
            self.assertIn(MOD.NEW, cwd_g.read_text(encoding="utf-8"))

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
            self.assertIn("cannot open", miss.stderr)
            self.assertNotIn("Traceback", miss.stderr)

            # Symlinked gemma4_text.py is refused cleanly via dir_fd O_NOFOLLOW.
            sym_venv, sym_g = _make_venv(root, venv_name="sym_g", source=None)
            victim = root / "victim.py"
            victim.write_text(_make_gemma4_source(), encoding="utf-8")
            sym_g.symlink_to(victim)
            sym_run = self._run_cli(str(sym_venv))
            self.assertNotEqual(sym_run.returncode, 0)
            self.assertIn("refusing to read symlink", sym_run.stderr)
            self.assertNotIn("Traceback", sym_run.stderr)
            self.assertNotIn(MOD.MARKER, victim.read_text(encoding="utf-8"))

    def test_no_raw_fd_leaks_across_success_skip_and_error_paths(self):
        fd_dir = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
        if not os.path.isdir(fd_dir):
            self.skipTest("platform lacks /proc/self/fd and /dev/fd")

        def open_fd_count() -> int:
            return len(os.listdir(fd_dir))

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, _ = _make_venv(
                root, venv_name="v_ok", source=_make_gemma4_source()
            )
            skip_venv, _ = _make_venv(
                root, venv_name="v_skip", source=None
            )
            bad_utf8_venv, bad_utf8_g = _make_venv(
                root, venv_name="v_utf8", source=None
            )
            bad_utf8_g.write_bytes(b"\xff\xfe\n")
            sym_venv = root / "v_sym"
            (sym_venv / "lib" / "python3.14" / "site-packages").mkdir(parents=True)
            (sym_venv / "lib" / "python3.14" / "site-packages" / "mlx_lm").symlink_to(
                root
            )
            fifo_venv, fifo_g = _make_venv(root, venv_name="v_fifo", source=None)
            os.mkfifo(fifo_g)
            refuse_venv, _ = _make_venv(
                root, venv_name="v_refuse", source="class Other:\n    pass\n"
            )

            before = open_fd_count()
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(MOD.main([str(venv)]), 0)
                self.assertEqual(MOD.main([str(venv)]), 0)
                self.assertEqual(MOD.main([str(skip_venv)]), 0)
            for bad_v in (
                bad_utf8_venv,
                sym_venv,
                fifo_venv,
                refuse_venv,
                root / "missing",
            ):
                with self.assertRaises(SystemExit):
                    MOD.main([str(bad_v)])
            after = open_fd_count()
            self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
