# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression and hardening tests for scripts/patch-mlx-lm-qwen35-gdn-conv-delta.py."""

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
SCRIPT = REPO / "scripts" / "patch-mlx-lm-qwen35-gdn-conv-delta.py"


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module("patch_mlx_lm_qwen35_gdn_conv_delta", SCRIPT)


def _make_qwen35_source(
    *,
    import_header: str | None = None,
    branch_body: str | None = None,
    trailing_text: str = "",
    newline: str = "\n",
) -> str:
    header = MOD.IMPORT_OLD if import_header is None else import_header
    body = MOD.BRANCH_ANCHOR if branch_body is None else branch_body
    text = (
        f"{header}"
        "from typing import Any, Optional\n"
        "\n"
        "class GatedDeltaNet:\n"
        "    def __call__(self, qkv, a, b, z, conv_state, cache, mask=None, B=1, S=1):\n"
        f"{body}"
        "        return ('composed', qkv)\n"
        f"{trailing_text}"
    )
    if newline != "\n":
        text = text.replace("\n", newline)
    return text


def _make_old_patched_source() -> str:
    return _make_qwen35_source(
        import_header=MOD.IMPORT_PATCHED_OLD,
        branch_body=MOD.BRANCH_PATCHED_OLD,
    )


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
    target = models / "qwen3_5.py"
    if source is not None:
        target.write_text(source, encoding="utf-8")
    return venv, target


def _open_fds() -> set[int]:
    if os.path.isdir("/proc/self/fd"):
        return {int(name) for name in os.listdir("/proc/self/fd") if name.isdigit()}
    return set()


def _chmod_tree_writable(path: pathlib.Path) -> None:
    for root, dirs, _files in os.walk(path, followlinks=False):
        try:
            os.chmod(root, 0o700)
        except OSError:
            pass
        for d in dirs:
            p = os.path.join(root, d)
            if not os.path.islink(p):
                try:
                    os.chmod(p, 0o700)
                except OSError:
                    pass


class StaticAndSourcePatchTests(unittest.TestCase):
    def test_script_has_no_glob_import_or_unhardened_open(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "glob")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "glob")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotEqual(node.func.id, "open")

    def test_fresh_patch_and_idempotence(self):
        src = _make_qwen35_source()
        patched = MOD.patch_qwen35_source(src, "qwen3_5.py")
        assert patched is not None
        ast.parse(patched)
        self.assertIn(MOD.MARKER, patched)
        self.assertIn(MOD.IMPORT_NEW, patched)
        self.assertIn(MOD.BRANCH_NEW, patched)

        self.assertIsNone(MOD.patch_qwen35_source(patched, "qwen3_5.py"))

    def test_upgrade_from_earlier_patch_and_idempotence(self):
        old_src = _make_old_patched_source()
        upgraded = MOD.patch_qwen35_source(old_src, "qwen3_5.py")
        assert upgraded is not None
        ast.parse(upgraded)
        self.assertEqual(upgraded.count(MOD.MARKER), 2)
        self.assertEqual(
            upgraded.count('os.environ.get("MLX_OMARCHY_GDN_CONV_DELTA")'), 1
        )
        self.assertIn(MOD.BRANCH_ANCHOR, upgraded)
        self.assertNotIn(MOD.BRANCH_PATCHED_OLD, upgraded)

        self.assertIsNone(MOD.patch_qwen35_source(upgraded, "qwen3_5.py"))

    def test_refuses_invalid_syntax_and_nul_bytes(self):
        with self.assertRaises(SystemExit) as cm:
            MOD.patch_qwen35_source("def broken(:\n", "qwen3_5.py")
        self.assertIn("invalid Python syntax", str(cm.exception))

        with self.assertRaises(SystemExit) as cm2:
            MOD.patch_qwen35_source("x = 1\x00\n", "qwen3_5.py")
        self.assertIn("invalid Python syntax", str(cm2.exception))

    def test_refuses_missing_duplicate_or_unaligned_anchors(self):
        cases = {
            "missing import": _make_qwen35_source(import_header="import sys\n"),
            "duplicate import": _make_qwen35_source(
                import_header=MOD.IMPORT_OLD + MOD.IMPORT_OLD
            ),
            "commented import only": _make_qwen35_source(
                import_header="# " + MOD.IMPORT_OLD
            ),
            "missing branch": _make_qwen35_source(branch_body="        pass\n"),
            "duplicate branch": _make_qwen35_source(
                branch_body=MOD.BRANCH_ANCHOR + MOD.BRANCH_ANCHOR
            ),
            "upgrade missing old import": _make_qwen35_source(
                import_header=MOD.IMPORT_OLD,
                branch_body=MOD.BRANCH_PATCHED_OLD,
            ),
            "upgrade missing old branch": _make_qwen35_source(
                import_header=MOD.IMPORT_PATCHED_OLD,
                branch_body="        # gdn_conv_delta_update\n        pass\n",
            ),
            "upgrade duplicate old branch": _make_qwen35_source(
                import_header=MOD.IMPORT_PATCHED_OLD,
                branch_body=MOD.BRANCH_PATCHED_OLD + MOD.BRANCH_PATCHED_OLD,
            ),
        }
        for name, src in cases.items():
            with self.subTest(name):
                with self.assertRaises(SystemExit) as cm:
                    MOD.patch_qwen35_source(src, "qwen3_5.py")
                self.assertIn("refusing to patch", str(cm.exception))

    def test_refuses_if_patched_output_fails_post_syntax_check(self):
        src = _make_qwen35_source()
        real_parse = ast.parse
        calls = [0]

        def parse_fail_second(source, *a, **kw):
            calls[0] += 1
            if calls[0] == 2:
                raise SyntaxError("injected post-patch error")
            return real_parse(source, *a, **kw)

        with mock.patch.object(MOD.ast, "parse", side_effect=parse_fail_second):
            with self.assertRaises(SystemExit) as cm:
                MOD.patch_qwen35_source(src, "qwen3_5.py")
        self.assertIn("patched output failed syntax check", str(cm.exception))

    def test_has_unique_line_match_edge_cases(self):
        self.assertFalse(MOD._has_unique_line_match("abc\n", ""))
        self.assertTrue(MOD._has_unique_line_match("abc\ndef\n", "abc\n"))
        self.assertTrue(MOD._has_unique_line_match("abc\ndef", "def"))
        self.assertTrue(MOD._has_unique_line_match("abc\ndef\n", "def"))
        self.assertFalse(MOD._has_unique_line_match("xabc\n", "abc\n"))
        self.assertFalse(MOD._has_unique_line_match("abcx\n", "abc"))
        self.assertFalse(MOD._has_unique_line_match("abc\nabc\n", "abc\n"))


class VenvDiscoveryTests(unittest.TestCase):
    def test_normalize_venv_display(self):
        self.assertEqual(MOD._normalize_venv_display("/"), "/")
        self.assertEqual(MOD._normalize_venv_display("///"), "/")
        self.assertEqual(MOD._normalize_venv_display("/tmp/venv/"), "/tmp/venv")
        self.assertEqual(MOD._normalize_venv_display("venv///"), "venv")

    def test_py_dir_sort_key_numeric_order(self):
        names = [
            "python3.14",
            "python3.9",
            "python3.11",
            "python3",
            "python3.14.0",
            "python310",
            "python3.14t",
            "python3.\u0661",
            "python3.2",
        ]
        ordered = sorted(names, key=MOD._py_dir_sort_key)
        self.assertEqual(
            ordered[:5],
            ["python3", "python3.2", "python3.9", "python3.11", "python3.14"],
        )
        self.assertEqual(ordered[5], "python3.14.0")
        self.assertEqual(
            set(ordered[6:]), {"python310", "python3.14t", "python3.\u0661"}
        )

    def test_invalid_venv_paths(self):
        for bad in ("", "a\x00b", 123, None):
            with self.subTest(bad=bad):
                with self.assertRaises(SystemExit) as cm:
                    MOD._open_models_dir(bad)  # type: ignore[arg-type]
                self.assertIn("invalid venv path", str(cm.exception))

    def test_caller_venv_root_symlink_and_glob_metacharacters_and_trailing_slash(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            real_venv, target = _make_venv(
                root, venv_name="venv[1]*?", source=_make_qwen35_source()
            )
            venv_link = root / "venv_link"
            venv_link.symlink_to(real_venv)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main(["prog", str(venv_link) + "///"])
            self.assertEqual(rc, 0)
            self.assertIn("patched:", buf.getvalue())
            self.assertIn(MOD.MARKER, target.read_text(encoding="utf-8"))

            # Direct literal glob-metacharacter path is idempotent
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = MOD.main(["prog", str(real_venv)])
            self.assertEqual(rc2, 0)
            self.assertIn("already patched:", buf2.getvalue())

    def test_venv_root_missing_or_non_directory_or_broken_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            missing = root / "does_not_exist"
            reg = root / "reg_file"
            reg.write_text("x", encoding="utf-8")
            fifo = root / "venv_fifo"
            os.mkfifo(fifo)
            broken = root / "broken_venv"
            broken.symlink_to(missing)

            for path in (missing, reg, fifo, broken):
                with self.subTest(path=path.name):
                    with self.assertRaises(SystemExit) as cm:
                        MOD._open_models_dir(str(path))
                    self.assertIn("mlx_lm/models not found under", str(cm.exception))

    def test_strict_symlink_refusal_at_every_hop_beneath_venv(self):
        hops = ("lib", "python3.14", "site-packages", "mlx_lm", "models", "qwen3_5.py")
        for hop in hops:
            with self.subTest(hop=hop), tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                outside = root / "outside"
                outside_models = outside / "lib/python3.14/site-packages/mlx_lm/models"
                outside_models.mkdir(parents=True)
                outside_file = outside_models / "qwen3_5.py"
                orig_text = _make_qwen35_source()
                outside_file.write_text(orig_text, encoding="utf-8")

                venv = root / "venv"
                if hop == "lib":
                    venv.mkdir()
                    (venv / "lib").symlink_to(outside / "lib")
                elif hop == "python3.14":
                    (venv / "lib").mkdir(parents=True)
                    (venv / "lib/python3.14").symlink_to(outside / "lib/python3.14")
                elif hop == "site-packages":
                    (venv / "lib/python3.14").mkdir(parents=True)
                    (venv / "lib/python3.14/site-packages").symlink_to(
                        outside / "lib/python3.14/site-packages"
                    )
                elif hop == "mlx_lm":
                    site = venv / "lib/python3.14/site-packages"
                    site.mkdir(parents=True)
                    # Even a same-site-packages sibling symlink must be refused.
                    sibling = site / "mlx_lm_real"
                    (sibling / "models").mkdir(parents=True)
                    (sibling / "models/qwen3_5.py").write_text(
                        orig_text, encoding="utf-8"
                    )
                    (site / "mlx_lm").symlink_to("mlx_lm_real")
                elif hop == "models":
                    pkg = venv / "lib/python3.14/site-packages/mlx_lm"
                    pkg.mkdir(parents=True)
                    (pkg / "models").symlink_to(outside_models)
                elif hop == "qwen3_5.py":
                    models = venv / "lib/python3.14/site-packages/mlx_lm/models"
                    models.mkdir(parents=True)
                    (models / "qwen3_5.py").symlink_to(outside_file)

                with self.assertRaises(SystemExit) as cm:
                    MOD.main(["prog", str(venv)])
                msg = str(cm.exception)
                self.assertIn("symlink", msg)
                self.assertEqual(outside_file.read_text(encoding="utf-8"), orig_text)

    def test_enotdir_on_symlink_still_reports_symlink_refusal(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv = root / "venv"
            (venv / "lib").mkdir(parents=True)
            (venv / "lib/python3.14").symlink_to(root / "target")
            orig_open = os.open

            def enotdir_for_py(path, flags, *a, **kw):
                if path == "python3.14":
                    raise OSError(errno.ENOTDIR, "not a directory")
                return orig_open(path, flags, *a, **kw)

            with mock.patch.object(MOD.os, "open", side_effect=enotdir_for_py):
                with self.assertRaises(SystemExit) as cm:
                    MOD._open_models_dir(str(venv))
            self.assertIn("refusing to traverse symlink", str(cm.exception))

    def test_non_directory_and_fifo_hops_refused_without_blocking(self):
        for kind in ("file", "fifo"):
            for hop in ("lib", "python3.14", "site-packages", "mlx_lm", "models"):
                with self.subTest(kind=kind, hop=hop), tempfile.TemporaryDirectory() as td:
                    root = pathlib.Path(td)
                    venv = root / "venv"
                    chain = {
                        "lib": venv / "lib",
                        "python3.14": venv / "lib/python3.14",
                        "site-packages": venv / "lib/python3.14/site-packages",
                        "mlx_lm": venv / "lib/python3.14/site-packages/mlx_lm",
                        "models": venv / "lib/python3.14/site-packages/mlx_lm/models",
                    }[hop]
                    chain.parent.mkdir(parents=True, exist_ok=True)
                    if kind == "file":
                        chain.write_text("not a dir", encoding="utf-8")
                    else:
                        os.mkfifo(chain)
                    with self.assertRaises(SystemExit) as cm:
                        MOD._open_models_dir(str(venv))
                    self.assertIn("not a directory", str(cm.exception))

    def test_per_candidate_skip_on_failure_and_numeric_selection(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv = root / "venv"
            lib = venv / "lib"
            lib.mkdir(parents=True)
            # Non-python3 entry with a full mlx_lm/models tree must be ignored
            m27 = lib / "python2.7/site-packages/mlx_lm/models"
            m27.mkdir(parents=True)
            f27 = m27 / "qwen3_5.py"
            f27.write_text(_make_qwen35_source(), encoding="utf-8")
            # Earlier candidates with every failure mode
            (lib / "python3.7").write_text("regular file", encoding="utf-8")
            os.mkfifo(lib / "python3.8")
            (lib / "python3.8.5").symlink_to(root)
            (lib / "python3.8.6").mkdir()  # missing site-packages
            (lib / "python3.8.7").mkdir()
            (lib / "python3.8.7/site-packages").symlink_to(root)
            # Valid python3.9 and python3.11: python3.9 must be picked first
            # (numeric order beats lexicographic "python3.11" < "python3.9").
            m9 = lib / "python3.9/site-packages/mlx_lm/models"
            m9.mkdir(parents=True)
            f9 = m9 / "qwen3_5.py"
            f9.write_text(_make_qwen35_source(), encoding="utf-8")
            m11 = lib / "python3.11/site-packages/mlx_lm/models"
            m11.mkdir(parents=True)
            f11 = m11 / "qwen3_5.py"
            f11.write_text(_make_qwen35_source(), encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main(["prog", str(venv)])
            self.assertEqual(rc, 0)
            self.assertIn("python3.9", buf.getvalue())
            self.assertNotIn(MOD.MARKER, f27.read_text(encoding="utf-8"))
            self.assertIn(MOD.MARKER, f9.read_text(encoding="utf-8"))
            self.assertNotIn(MOD.MARKER, f11.read_text(encoding="utf-8"))

    def test_refusal_priority_when_no_candidate_resolves(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv = root / "venv"
            lib = venv / "lib"
            lib.mkdir(parents=True)
            # File before symlink: symlink refusal still surfaces loudly.
            (lib / "python3.9").write_text("file", encoding="utf-8")
            (lib / "python3.11").symlink_to(root)
            with self.assertRaises(SystemExit) as cm:
                MOD._open_models_dir(str(venv))
            self.assertIn("refusing to traverse symlink", str(cm.exception))

        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv = root / "venv"
            (venv / "lib/python3.11").mkdir(parents=True)
            with self.assertRaises(SystemExit) as cm:
                MOD._open_models_dir(str(venv))
            self.assertIn("mlx_lm/models not found under", str(cm.exception))

        # Non-python3 entry alone (even with a complete mlx_lm/models tree) must not match.
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv = root / "venv"
            (venv / "lib/python2.7/site-packages/mlx_lm/models").mkdir(parents=True)
            with self.assertRaises(SystemExit) as cm:
                MOD._open_models_dir(str(venv))
            self.assertIn("mlx_lm/models not found under", str(cm.exception))

    @unittest.skipIf(os.geteuid() == 0, "permission bits bypassed as root")
    def test_search_only_hops_and_unsearchable_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv, target = _make_venv(root, source=_make_qwen35_source())
            lib = venv / "lib"
            py = lib / "python3.14"
            site = py / "site-packages"
            pkg = site / "mlx_lm"
            models = pkg / "models"
            try:
                # 0o100 search-only on non-listed dirs, 0o500 on lib, 0o300 on models
                os.chmod(models, 0o300)
                os.chmod(pkg, 0o100)
                os.chmod(site, 0o100)
                os.chmod(py, 0o100)
                os.chmod(lib, 0o500)
                os.chmod(venv, 0o100)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = MOD.main(["prog", str(venv)])
                self.assertEqual(rc, 0)
                self.assertIn("patched:", buf.getvalue())
            finally:
                _chmod_tree_writable(venv)
            self.assertIn(MOD.MARKER, target.read_text(encoding="utf-8"))

        # Unsearchable 0o000 and 0o400 models dir in earlier candidate must fail
        # the '.' searchability probe so discovery skips to valid python3.14
        for bad_mode in (0o000, 0o400):
            with self.subTest(bad_mode=oct(bad_mode)), tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                venv, _ = _make_venv(
                    root, py_dir="python3.14", source=_make_qwen35_source()
                )
                bad_models = venv / "lib/python3.9/site-packages/mlx_lm/models"
                bad_models.mkdir(parents=True)
                try:
                    os.chmod(bad_models, bad_mode)
                    with self.assertRaises(PermissionError):
                        MOD._open_dir_fd_at(
                            None,
                            str(bad_models),
                            follow_symlinks=False,
                            allow_search_only=True,
                        )
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = MOD.main(["prog", str(venv)])
                    self.assertEqual(rc, 0)
                    self.assertIn("python3.14", buf.getvalue())
                finally:
                    _chmod_tree_writable(venv)

        # Sole 0o000 candidate fails loudly with EACCES refusal detail
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv = root / "venv"
            bad_py = venv / "lib/python3.11"
            bad_py.mkdir(parents=True)
            try:
                os.chmod(bad_py, 0o000)
                with self.assertRaises(SystemExit) as cm:
                    MOD._open_models_dir(str(venv))
                self.assertIn("cannot open", str(cm.exception))
            finally:
                _chmod_tree_writable(venv)

        # Search-only lib (0o100) fails because lib requires O_RDONLY for os.listdir
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv, _ = _make_venv(root, source=_make_qwen35_source())
            try:
                os.chmod(venv / "lib", 0o100)
                with self.assertRaises(SystemExit) as cm:
                    MOD._open_models_dir(str(venv))
                self.assertIn("cannot open", str(cm.exception))
            finally:
                _chmod_tree_writable(venv)

        # Unsearchable venv root (0o000) fails searchability probe
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv, _ = _make_venv(root, source=_make_qwen35_source())
            try:
                os.chmod(venv, 0o000)
                with self.assertRaises(SystemExit) as cm:
                    MOD._open_models_dir(str(venv))
                self.assertIn("cannot open", str(cm.exception))
            finally:
                _chmod_tree_writable(venv)

    def test_search_fallback_propagates_eloop_race(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv = root / "venv"
            (venv / "lib/python3.14").mkdir(parents=True)
            orig_open = os.open
            py_calls = [0]

            def open_race(path, flags, *a, **kw):
                if path == "python3.14":
                    py_calls[0] += 1
                    if py_calls[0] == 1:
                        raise OSError(errno.EACCES, "denied")
                    if hasattr(os, "O_NOFOLLOW"):
                        self.assertTrue(flags & os.O_NOFOLLOW)
                    raise OSError(errno.ELOOP, "symlink swapped in")
                return orig_open(path, flags, *a, **kw)

            with mock.patch.object(MOD.os, "open", side_effect=open_race):
                with self.assertRaises(SystemExit) as cm:
                    MOD._open_models_dir(str(venv))
            self.assertIn("refusing to traverse symlink", str(cm.exception))


class BoundedReadTests(unittest.TestCase):
    def test_main_reads_qwen35_exactly_once(self):
        for label, src in (
            ("fresh", _make_qwen35_source()),
            ("upgrade", _make_old_patched_source()),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                venv, _ = _make_venv(root, source=src)
                orig_open = os.open
                read_opens = [0]

                def counting_open(path, flags, *a, **kw):
                    if path == "qwen3_5.py" and (flags & os.O_ACCMODE) == os.O_RDONLY:
                        read_opens[0] += 1
                    return orig_open(path, flags, *a, **kw)

                with mock.patch.object(MOD.os, "open", side_effect=counting_open):
                    with contextlib.redirect_stdout(io.StringIO()):
                        MOD.main(["prog", str(venv)])
                self.assertEqual(read_opens[0], 1)

                # Idempotent re-run also reads exactly once and does not write
                read_opens[0] = 0
                with (
                    mock.patch.object(MOD.os, "open", side_effect=counting_open),
                    mock.patch.object(MOD, "_write_text_atomic_at") as mock_write,
                ):
                    with contextlib.redirect_stdout(io.StringIO()):
                        MOD.main(["prog", str(venv)])
                self.assertEqual(read_opens[0], 1)
                mock_write.assert_not_called()

    def test_read_regular_text_rejects_invalid_args_and_non_regular(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for bad in ("", "a\x00b", None):
                with self.assertRaises(SystemExit) as cm:
                    MOD._read_regular_text(bad)  # type: ignore[arg-type]
                self.assertIn("invalid path", str(cm.exception))

            f = root / "ok.py"
            f.write_text("x = 1\n", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                MOD._read_regular_text(str(f) + "/")
            self.assertIn("not a regular file", str(cm.exception))

            with self.assertRaises(SystemExit) as cm:
                MOD._read_regular_text(str(f), max_bytes=-1)
            self.assertIn("invalid max_bytes", str(cm.exception))

            sub = root / "adir"
            sub.mkdir()
            with self.assertRaises(SystemExit) as cm:
                MOD._read_regular_text(str(sub))
            self.assertIn("not a regular file", str(cm.exception))

            fifo = root / "afifo"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit) as cm:
                MOD._read_regular_text(str(fifo))
            self.assertIn("not a regular file", str(cm.exception))

            link = root / "alink"
            link.symlink_to(f)
            with self.assertRaises(SystemExit) as cm:
                MOD._read_regular_text(str(link))
            self.assertIn("refusing to read symlink", str(cm.exception))

            with mock.patch.object(
                MOD.os, "open", side_effect=OSError(errno.ENXIO, "no reader")
            ):
                with self.assertRaises(SystemExit) as cm:
                    MOD._read_regular_text(str(f))
                self.assertIn("not a regular file", str(cm.exception))

    def test_read_regular_text_bounds_st_size_and_streamed_and_multichunk(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            # Exact boundary succeeds; +1 rejected via st_size
            exact = root / "exact.py"
            exact.write_bytes(b"a" * 32)
            self.assertEqual(MOD._read_regular_text(str(exact), max_bytes=32), "a" * 32)
            over = root / "over.py"
            over.write_bytes(b"a" * 33)
            with mock.patch.object(MOD.os, "read") as mock_read:
                with self.assertRaises(SystemExit) as cm:
                    MOD._read_regular_text(str(over), max_bytes=32)
            self.assertIn("exceeds maximum size of 32 bytes", str(cm.exception))
            mock_read.assert_not_called()

            # Streamed cap catches file whose st_size lies (e.g., 0 or growing file)
            orig_fstat = os.fstat

            def zero_size_fstat(fd):
                st = orig_fstat(fd)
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

            with mock.patch.object(MOD.os, "fstat", side_effect=zero_size_fstat):
                with self.assertRaises(SystemExit) as cm:
                    MOD._read_regular_text(str(over), max_bytes=32)
            self.assertIn("exceeds maximum size of 32 bytes", str(cm.exception))

            # Multi-chunk read (> 64 KiB)
            big_payload = "x = 1\n" * 15000
            big = root / "big.py"
            big.write_text(big_payload, encoding="utf-8")
            self.assertEqual(MOD._read_regular_text(str(big)), big_payload)

    def test_read_regular_text_invalid_utf8_crlf_and_io_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            bad_utf8 = root / "bad.py"
            bad_utf8.write_bytes(b"\xff\xfe\xfd")
            with self.assertRaises(SystemExit) as cm:
                MOD._read_regular_text(str(bad_utf8))
            self.assertIn("invalid UTF-8", str(cm.exception))

            crlf = root / "crlf.py"
            crlf.write_bytes(b"a = 1\r\nb = 2\rc = 3\r\n")
            self.assertEqual(MOD._read_regular_text(str(crlf)), "a = 1\nb = 2\nc = 3\n")

            ok = root / "ok.py"
            ok.write_text("a = 1\n", encoding="utf-8")
            with mock.patch.object(MOD.os, "read", side_effect=BlockingIOError):
                with self.assertRaises(SystemExit) as cm:
                    MOD._read_regular_text(str(ok))
                self.assertIn("non-blocking read would block", str(cm.exception))

            with mock.patch.object(
                MOD.os, "read", side_effect=OSError(errno.EIO, "io boom")
            ):
                with self.assertRaises(SystemExit) as cm:
                    MOD._read_regular_text(str(ok))
                self.assertIn("cannot read file", str(cm.exception))

            with mock.patch.object(
                MOD.os, "fstat", side_effect=OSError(errno.EIO, "stat boom")
            ):
                with self.assertRaises(SystemExit) as cm:
                    MOD._read_regular_text(str(ok))
                self.assertIn("cannot stat file", str(cm.exception))


class AtomicWriteTests(unittest.TestCase):
    def test_rejects_bad_names_surrogates_and_non_regular_targets(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                for bad_name in ("", ".", "..", "a/b", "a\x00b"):
                    with self.assertRaises(SystemExit) as cm:
                        MOD._write_text_atomic_at(
                            dir_fd, bad_name, "x", display_path="bad"
                        )
                    self.assertIn("target path must name a file", str(cm.exception))

                target = root / "qwen3_5.py"
                target.write_text("orig\n", encoding="utf-8")
                with self.assertRaises(SystemExit) as cm:
                    MOD._write_text_atomic_at(
                        dir_fd, "qwen3_5.py", "\ud800", display_path=str(target)
                    )
                self.assertIn("cannot encode UTF-8", str(cm.exception))

                with self.assertRaises(SystemExit) as cm:
                    MOD._write_text_atomic_at(
                        dir_fd, "missing.py", "x", display_path="missing.py"
                    )
                self.assertIn("target file does not exist", str(cm.exception))

                link = root / "link.py"
                link.symlink_to(target)
                with self.assertRaises(SystemExit) as cm:
                    MOD._write_text_atomic_at(
                        dir_fd, "link.py", "x", display_path=str(link)
                    )
                self.assertIn("refusing to overwrite symlink", str(cm.exception))

                subdir = root / "subdir"
                subdir.mkdir()
                with self.assertRaises(SystemExit) as cm:
                    MOD._write_text_atomic_at(
                        dir_fd, "subdir", "x", display_path=str(subdir)
                    )
                self.assertIn("refusing to overwrite directory", str(cm.exception))

                fifo = root / "afifo"
                os.mkfifo(fifo)
                with self.assertRaises(SystemExit) as cm:
                    MOD._write_text_atomic_at(
                        dir_fd, "afifo", "x", display_path=str(fifo)
                    )
                self.assertIn(
                    "refusing to overwrite non-regular file", str(cm.exception)
                )
            finally:
                os.close(dir_fd)

    def test_short_writes_permissions_fchown_before_fchmod_and_dir_fd_replace(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            target = root / "qwen3_5.py"
            target.write_text("before\n", encoding="utf-8")
            os.chmod(target, 0o640)
            payload = "after = '🚀'\n" * 40
            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            events: list[str] = []
            orig_write = os.write
            orig_fchmod = os.fchmod
            orig_fsync = os.fsync
            orig_close = os.close
            orig_replace = os.replace
            tmp_fd_seen: list[int] = []
            orig_open = os.open

            def wrap_open(path, flags, mode=0o777, *, dir_fd=None):
                fd = orig_open(path, flags, mode, dir_fd=dir_fd)
                if isinstance(path, str) and path.startswith(".gdn-conv-delta."):
                    self.assertEqual(mode, 0o600)
                    self.assertTrue(flags & os.O_EXCL)
                    self.assertTrue(flags & os.O_CREAT)
                    if hasattr(os, "O_NOFOLLOW"):
                        self.assertTrue(flags & os.O_NOFOLLOW)
                    tmp_fd_seen.append(fd)
                return fd

            def short_write(fd, buf):
                return orig_write(fd, bytes(buf)[:7])

            def wrap_fchown(fd, uid, gid):
                events.append("fchown")
                raise PermissionError(errno.EPERM, "not root")

            def wrap_fchmod(fd, mode):
                events.append(f"fchmod:{oct(mode)}")
                return orig_fchmod(fd, mode)

            def wrap_fsync(fd):
                events.append("fsync_dir" if fd == dir_fd else "fsync_tmp")
                if fd == dir_fd:
                    raise OSError(errno.EINVAL, "dir fsync unsupported")
                return orig_fsync(fd)

            def wrap_close(fd):
                if fd in tmp_fd_seen:
                    events.append("close_tmp")
                return orig_close(fd)

            def wrap_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
                self.assertEqual(src_dir_fd, dir_fd)
                self.assertEqual(dst_dir_fd, dir_fd)
                events.append("replace")
                return orig_replace(
                    src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd
                )

            try:
                with (
                    mock.patch.object(MOD.os, "open", side_effect=wrap_open),
                    mock.patch.object(MOD.os, "write", side_effect=short_write),
                    mock.patch.object(MOD.os, "fchown", side_effect=wrap_fchown),
                    mock.patch.object(MOD.os, "fchmod", side_effect=wrap_fchmod),
                    mock.patch.object(MOD.os, "fsync", side_effect=wrap_fsync),
                    mock.patch.object(MOD.os, "close", side_effect=wrap_close),
                    mock.patch.object(MOD.os, "replace", side_effect=wrap_replace),
                ):
                    MOD._write_text_atomic_at(
                        dir_fd, "qwen3_5.py", payload, display_path=str(target)
                    )
            finally:
                os.close(dir_fd)

            self.assertEqual(target.read_text(encoding="utf-8"), payload)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
            self.assertEqual(list(root.iterdir()), [target])
            self.assertEqual(
                events,
                [
                    "fchown",
                    "fchmod:0o640",
                    "fsync_tmp",
                    "close_tmp",
                    "replace",
                    "fsync_dir",
                ],
            )

    def test_zero_write_collision_and_cleanup_on_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            target = root / "qwen3_5.py"
            target.write_text("original\n", encoding="utf-8")
            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
            try:
                # Zero-byte short write fails cleanly and removes temp file
                with mock.patch.object(MOD.os, "write", return_value=0):
                    with self.assertRaises(SystemExit) as cm:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3_5.py", "new\n", display_path=str(target)
                        )
                self.assertIn("atomic write failed", str(cm.exception))
                self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
                self.assertEqual(list(root.iterdir()), [target])

                # os.replace failure cleans up temp file and preserves original error
                with (
                    mock.patch.object(
                        MOD.os, "replace", side_effect=OSError(errno.EROFS, "ro")
                    ),
                ):
                    with self.assertRaises(SystemExit) as cm:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3_5.py", "new\n", display_path=str(target)
                        )
                self.assertIn("atomic write failed", str(cm.exception))
                self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
                self.assertEqual(list(root.iterdir()), [target])

                # os.unlink failure during cleanup never masks the write error
                with (
                    mock.patch.object(
                        MOD.os, "fsync", side_effect=OSError(errno.EIO, "disk full")
                    ),
                    mock.patch.object(
                        MOD.os, "unlink", side_effect=OSError(errno.EACCES, "no unlink")
                    ),
                ):
                    with self.assertRaises(SystemExit) as cm:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3_5.py", "new\n", display_path=str(target)
                        )
                self.assertIn("disk full", str(cm.exception))
                # Clean leftover temp file from the mocked-unlink test
                for entry in root.iterdir():
                    if entry != target:
                        entry.unlink()

                # Staging collision retries then succeeds
                orig_open = os.open
                collisions = [0]

                def collide_twice(path, flags, mode=0o777, *, dir_fd=None):
                    if collisions[0] < 2:
                        collisions[0] += 1
                        raise FileExistsError(errno.EEXIST, "exists")
                    return orig_open(path, flags, mode, dir_fd=dir_fd)

                with mock.patch.object(MOD.os, "open", side_effect=collide_twice):
                    MOD._write_text_atomic_at(
                        dir_fd, "qwen3_5.py", "updated\n", display_path=str(target)
                    )
                self.assertEqual(collisions[0], 2)
                self.assertEqual(target.read_text(encoding="utf-8"), "updated\n")

                # Exhausting all _TMP_ATTEMPTS fails cleanly
                with mock.patch.object(
                    MOD.os, "open", side_effect=FileExistsError(errno.EEXIST, "exists")
                ):
                    with self.assertRaises(SystemExit) as cm:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3_5.py", "x\n", display_path=str(target)
                        )
                self.assertIn(
                    "could not allocate unique staging file", str(cm.exception)
                )
            finally:
                os.close(dir_fd)


class PatchFileAndCliTests(unittest.TestCase):
    def test_patch_file_contract_and_hardening(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            f = root / "sample.py"
            f.write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")

            # Accepts PathLike and generator pairs
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                MOD.patch_file(
                    f,
                    ((a, b) for a, b in [("alpha = 1", "alpha = 10"), ("beta = 2", "beta = 20")]),
                    "MARKER_X",
                )
            self.assertIn("patched:", buf.getvalue())
            self.assertEqual(f.read_text(encoding="utf-8"), "alpha = 10\nbeta = 20\n")

            # Empty marker does not falsely skip
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                MOD.patch_file(str(f), [("alpha = 10", "MARKER_X = 10")], "")
            self.assertIn("patched:", buf2.getvalue())

            # Marker skips write
            with mock.patch.object(MOD, "_write_text_atomic_at") as mock_write:
                buf3 = io.StringIO()
                with contextlib.redirect_stdout(buf3):
                    MOD.patch_file(str(f), [("beta = 20", "beta = 30")], "MARKER_X")
            self.assertIn("already patched:", buf3.getvalue())
            mock_write.assert_not_called()

            # Identity replacement (no-op mutation) also skips write and preserves inode
            before_st = f.stat()
            with mock.patch.object(MOD, "_write_text_atomic_at") as mock_write:
                buf4 = io.StringIO()
                with contextlib.redirect_stdout(buf4):
                    MOD.patch_file(str(f), [("beta = 20", "beta = 20")], "ABSENT_MARKER")
            self.assertIn("already patched:", buf4.getvalue())
            mock_write.assert_not_called()
            after_st = f.stat()
            self.assertEqual(before_st.st_ino, after_st.st_ino)

            # Refuses empty pairs, empty old (even on empty file where "".count("") == 1),
            # missing old, symlink, and invalid paths
            empty_file = root / "empty.py"
            empty_file.write_text("", encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                MOD.patch_file(str(empty_file), [("", "x")], "NO_MATCH")
            self.assertIn("refusing to patch", str(cm.exception))

            for bad_pairs in ([], [("", "x")], [("missing", "y")]):
                with self.assertRaises(SystemExit) as cm:
                    MOD.patch_file(str(f), bad_pairs, "NO_MATCH")
                self.assertIn("refusing to patch", str(cm.exception))

            link = root / "link.py"
            link.symlink_to(f)
            with self.assertRaises(SystemExit) as cm:
                MOD.patch_file(link, [("beta = 20", "beta = 30")], "NO_MATCH")
            self.assertIn("refusing to read symlink", str(cm.exception))

            for bad_path in ("", "a\x00b", str(root) + "/", ".", "..", 123):
                with self.assertRaises(SystemExit):
                    MOD.patch_file(bad_path, [("a", "b")], "M")  # type: ignore[arg-type]

            # Relative filename in current directory works
            orig_cwd = os.getcwd()
            try:
                os.chdir(root)
                rel = root / "rel.py"
                rel.write_text("v = 1\n", encoding="utf-8")
                with contextlib.redirect_stdout(io.StringIO()):
                    MOD.patch_file("rel.py", [("v = 1", "v = 2")], "DONE")
                self.assertEqual(rel.read_text(encoding="utf-8"), "v = 2\n")
            finally:
                os.chdir(orig_cwd)

    def test_cli_help_extra_args_default_cwd_and_crlf(self):
        # -h / --help
        for flag in ("-h", "--help"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main(["prog", flag])
            self.assertEqual(rc, 0)
            self.assertIn("usage:", buf.getvalue())

        # Extra args rejected
        with self.assertRaises(SystemExit) as cm:
            MOD.main(["prog", "a", "b"])
        self.assertIn("usage:", str(cm.exception))

        # Default venv = "." with CRLF source via subprocess
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv, target = _make_venv(
                root, source=_make_qwen35_source(newline="\r\n")
            )
            r = subprocess.run(
                [sys.executable, str(SCRIPT)],
                cwd=str(venv),
                capture_output=True,
                text=True,
            )
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertIn("patched:", r.stdout)
            text = target.read_text(encoding="utf-8")
            self.assertIn(MOD.MARKER, text)
            self.assertNotIn("\r", text)
            ast.parse(text)

            # Subprocess -h exits 0
            r_help = subprocess.run(
                [sys.executable, str(SCRIPT), "--help"],
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_help.returncode, 0)
            self.assertIn("usage:", r_help.stdout)

    def test_zero_fd_leaks_across_success_and_error_paths(self):
        before = _open_fds()
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv, target = _make_venv(root, source=_make_qwen35_source())
            with contextlib.redirect_stdout(io.StringIO()):
                MOD.main(["prog", str(venv)])
                MOD.main(["prog", str(venv)])

            target.write_bytes(b"\xff\xfe")
            with self.assertRaises(SystemExit):
                MOD.main(["prog", str(venv)])

            target.unlink()
            outside = root / "out.py"
            outside.write_text(_make_qwen35_source(), encoding="utf-8")
            target.symlink_to(outside)
            with self.assertRaises(SystemExit):
                MOD.main(["prog", str(venv)])

            with self.assertRaises(SystemExit):
                MOD.main(["prog", str(root / "missing")])

            # Mid-walk candidate failure (python3.11 exists, site-packages missing)
            partial_venv = root / "partial_venv"
            (partial_venv / "lib/python3.11").mkdir(parents=True)
            with self.assertRaises(SystemExit):
                MOD.main(["prog", str(partial_venv)])

            # Also check patch_file error path leaves zero FDs open
            with self.assertRaises(SystemExit):
                MOD.patch_file(str(target), [("a", "b")], "M")

        after = _open_fds()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
