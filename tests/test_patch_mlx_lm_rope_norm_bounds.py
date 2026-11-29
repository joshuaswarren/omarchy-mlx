#!/usr/bin/env python3
"""Bounds, discovery, I/O, and CLI tests for scripts/patch-mlx-lm-rope-norm.py."""
from __future__ import annotations

import ast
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
from contextlib import redirect_stdout
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "patch-mlx-lm-rope-norm.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "patch_mlx_lm_rope_norm", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module()


def _make_qwen3_next_source(
    *,
    include_import_new: bool = False,
    import_line: str | None = None,
    norm_block: str | None = None,
    extra_tail: str = "",
) -> str:
    header = (
        import_line
        if import_line is not None
        else (MOD.IMPORT_NEW if include_import_new else MOD.IMPORT_OLD)
    )
    body = MOD.NORM_OLD if norm_block is None else norm_block
    return (
        header
        + "import mlx.core as mx\n\n"
        + "class Attention:\n"
        + "    def __call__(self, queries, keys, values, cache=None):\n"
        + "        B, L, _ = queries.shape\n"
        + body
        + "        return queries, keys, values\n"
        + extra_tail
    )


def _make_venv(
    root: pathlib.Path,
    *,
    venv_name: str = "venv",
    py_dir: str = "python3.11",
    source: str | None = None,
    create_target: bool = True,
) -> tuple[pathlib.Path, pathlib.Path]:
    venv = root / venv_name
    models = venv / "lib" / py_dir / "site-packages" / "mlx_lm" / "models"
    models.mkdir(parents=True, exist_ok=True)
    target = models / "qwen3_next.py"
    if create_target:
        target.write_text(
            _make_qwen3_next_source() if source is None else source,
            encoding="utf-8",
        )
    return venv, target


def _open_fd_set() -> set[int]:
    if os.path.isdir("/proc/self/fd"):
        return {int(name) for name in os.listdir("/proc/self/fd") if name.isdigit()}
    return set()


class PatchSourceLogicTests(unittest.TestCase):
    def test_valid_patch_without_import_new_and_idempotent(self):
        src = _make_qwen3_next_source(include_import_new=False)
        status, patched = MOD.patch_qwen3_next_source(src, "qwen3_next.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        self.assertIn(MOD.IMPORT_NEW, patched)
        self.assertIn(MOD.NORM_NEW, patched)
        self.assertNotIn(MOD.NORM_OLD, patched)
        tree = ast.parse(patched)
        self.assertTrue(MOD._has_top_level_os_import(tree))

        status2, patched2 = MOD.patch_qwen3_next_source(patched, "qwen3_next.py")
        self.assertEqual(status2, "already_patched")
        self.assertIsNone(patched2)

    def test_valid_patch_with_import_new_already_present(self):
        src = _make_qwen3_next_source(include_import_new=True)
        status, patched = MOD.patch_qwen3_next_source(src, "qwen3_next.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        self.assertEqual(patched.count("import os\n"), 1)
        self.assertIn(MOD.NORM_NEW, patched)
        ast.parse(patched)

    def test_missing_duplicate_and_midline_import_old_refused(self):
        # Missing IMPORT_OLD
        missing = _make_qwen3_next_source(import_line="import math\n")
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_next_source(missing, "q.py")
        self.assertIn("unrecognized import block in q.py; refusing to patch", str(ctx.exception))

        # Duplicate IMPORT_OLD
        dup = _make_qwen3_next_source(import_line=MOD.IMPORT_OLD + MOD.IMPORT_OLD)
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_next_source(dup, "q.py")
        self.assertIn("unrecognized import block in q.py; refusing to patch", str(ctx.exception))

        # Mid-line / commented IMPORT_OLD
        commented = _make_qwen3_next_source(import_line="# " + MOD.IMPORT_OLD)
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_next_source(commented, "q.py")
        self.assertIn("unrecognized import block in q.py; refusing to patch", str(ctx.exception))

        # IMPORT_NEW inside docstring only (no top-level import os)
        fake_import_new = (
            '"""\n'
            + MOD.IMPORT_NEW
            + '"""\n'
            + "import mlx.core as mx\n\n"
            + "class Attention:\n"
            + "    def __call__(self, queries, keys, values, cache=None):\n"
            + "        B, L, _ = queries.shape\n"
            + MOD.NORM_OLD
            + "        return queries, keys, values\n"
        )
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_next_source(fake_import_new, "q.py")
        self.assertIn("missing top-level import os", str(ctx.exception))

    def test_missing_duplicate_and_midline_norm_old_refused(self):
        # Missing NORM_OLD
        missing = _make_qwen3_next_source(norm_block="        pass\n")
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_next_source(missing, "q.py")
        self.assertIn("unrecognized attention block in q.py; refusing to patch", str(ctx.exception))

        # Duplicate NORM_OLD
        dup = _make_qwen3_next_source(norm_block=MOD.NORM_OLD + "\n" + MOD.NORM_OLD)
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_next_source(dup, "q.py")
        self.assertIn("unrecognized attention block in q.py; refusing to patch", str(ctx.exception))

        # Mid-line NORM_OLD (preceded by non-newline character)
        midline = _make_qwen3_next_source(norm_block="        x = 1" + MOD.NORM_OLD)
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_next_source(midline, "q.py")
        self.assertIn("unrecognized attention block in q.py; refusing to patch", str(ctx.exception))

    def test_syntax_error_in_patched_output_refused(self):
        broken = _make_qwen3_next_source(extra_tail="def broken(:\n")
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_next_source(broken, "q.py")
        self.assertIn("failed syntax check", str(ctx.exception))


class PatchFileHardeningTests(unittest.TestCase):
    def test_patch_file_valid_idempotent_and_preserves_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = pathlib.Path(tmp) / "sample.py"
            target.write_text("alpha = 1\nbeta = 2\n", encoding="utf-8")
            target.chmod(0o750)

            buf = io.StringIO()
            with redirect_stdout(buf):
                MOD.patch_file(str(target), "alpha = 1", "alpha = 42  # DONE", "DONE")
            self.assertEqual(buf.getvalue().strip(), f"patched: {target}")
            self.assertEqual(target.read_text(encoding="utf-8"), "alpha = 42  # DONE\nbeta = 2\n")
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o750)

            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                MOD.patch_file(str(target), "alpha = 1", "alpha = 99  # DONE", "DONE")
            self.assertEqual(buf2.getvalue().strip(), f"already patched: {target}")
            self.assertEqual(target.read_text(encoding="utf-8"), "alpha = 42  # DONE\nbeta = 2\n")

    def test_patch_file_relative_cwd_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            orig_cwd = os.getcwd()
            os.chdir(tmp)
            try:
                target = pathlib.Path("local.py")
                target.write_text("x = 1\n", encoding="utf-8")
                buf = io.StringIO()
                with redirect_stdout(buf):
                    MOD.patch_file("local.py", "x = 1", "x = 2  # M", "M")
                self.assertEqual(buf.getvalue().strip(), "patched: local.py")
                self.assertEqual(target.read_text(encoding="utf-8"), "x = 2  # M\n")
            finally:
                os.chdir(orig_cwd)

    def test_patch_file_refuses_missing_duplicate_empty_and_unsafe_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "dup.py"
            target.write_text("foo\nfoo\n", encoding="utf-8")

            # Duplicate match
            with self.assertRaises(SystemExit) as ctx:
                MOD.patch_file(str(target), "foo", "bar", "MARK")
            self.assertIn("unrecognized content", str(ctx.exception))

            # Missing match
            with self.assertRaises(SystemExit) as ctx:
                MOD.patch_file(str(target), "absent", "bar", "MARK")
            self.assertIn("unrecognized content", str(ctx.exception))

            # Empty old string on empty file
            empty_f = root / "empty.py"
            empty_f.write_text("", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                MOD.patch_file(str(empty_f), "", "bar", "MARK")
            self.assertIn("unrecognized content", str(ctx.exception))

            # Invalid paths
            for bad in ("", "bad\x00path", str(root) + "/", "/", ".", "..", str(root / ".")):
                with self.assertRaises(SystemExit):
                    MOD.patch_file(bad, "foo", "bar", "MARK")

            # Symlink target file
            link = root / "link.py"
            link.symlink_to(target)
            with self.assertRaises(SystemExit) as ctx:
                MOD.patch_file(str(link), "foo", "bar", "MARK")
            self.assertIn("symlink", str(ctx.exception))

            # Symlink parent directory
            real_dir = root / "real_dir"
            real_dir.mkdir()
            (real_dir / "f.py").write_text("ok = 1\n", encoding="utf-8")
            sym_dir = root / "sym_dir"
            sym_dir.symlink_to(real_dir)
            with self.assertRaises(SystemExit) as ctx:
                MOD.patch_file(str(sym_dir / "f.py"), "ok = 1", "ok = 2", "M")
            self.assertIn("symlink", str(ctx.exception))

            # Directory target
            sub = root / "subdir"
            sub.mkdir()
            with self.assertRaises(SystemExit) as ctx:
                MOD.patch_file(str(sub), "foo", "bar", "MARK")
            self.assertIn("not a regular file", str(ctx.exception))

            # FIFO target
            fifo = root / "pipe.py"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit) as ctx:
                MOD.patch_file(str(fifo), "foo", "bar", "MARK")
            self.assertIn("not a regular file", str(ctx.exception))

            # Invalid UTF-8 target
            bad_utf8 = root / "bad_utf8.py"
            bad_utf8.write_bytes(b"\xff\xfeinvalid")
            with self.assertRaises(SystemExit) as ctx:
                MOD.patch_file(str(bad_utf8), "foo", "bar", "MARK")
            self.assertIn("invalid UTF-8", str(ctx.exception))


class DiscoveryTests(unittest.TestCase):
    def test_normalize_venv_prefix(self):
        self.assertEqual(MOD._normalize_venv_prefix("/"), "/")
        self.assertEqual(MOD._normalize_venv_prefix("///"), "/")
        self.assertEqual(MOD._normalize_venv_prefix("/tmp/venv/"), "/tmp/venv")
        self.assertEqual(MOD._normalize_venv_prefix("/tmp/venv///"), "/tmp/venv")
        self.assertEqual(MOD._normalize_venv_prefix("."), ".")
        self.assertEqual(MOD._normalize_venv_prefix("./"), ".")

    def test_glob_metacharacter_venv_paths_resolve_literally(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Decoy sibling that a glob like venv[a]*? would match
            decoy_venv, decoy_q = _make_venv(root, venv_name="venvaX")
            literal_venv, literal_q = _make_venv(root, venv_name="venv[a]*?")
            decoy_before = decoy_q.read_text(encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = MOD.main([str(literal_venv) + "//"])
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().strip(), f"patched: {literal_q}")
            self.assertIn(MOD.MARKER, literal_q.read_text(encoding="utf-8"))
            self.assertEqual(decoy_q.read_text(encoding="utf-8"), decoy_before)

            # Missing metacharacter path must NOT match decoy
            missing_glob = root / "venv[a]*"
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(missing_glob)])
            self.assertIn("mlx_lm/models not found under", str(ctx.exception))
            self.assertEqual(decoy_q.read_text(encoding="utf-8"), decoy_before)

    def test_deterministic_numeric_python3_ordering_and_skip_missing(self):
        ordered = sorted(
            [
                "python3.14t",
                "python3.14.2",
                "python3.14",
                "python3.10",
                "python3.9",
                "python3",
                "python39",
                "python3.",
                "python3.\u0660",
            ],
            key=MOD._py_dir_sort_key,
        )
        self.assertEqual(
            ordered,
            [
                "python3",
                "python3.9",
                "python3.10",
                "python3.14",
                "python3.14.2",
                "python3.",
                "python3.14t",
                "python3.\u0660",
                "python39",
            ],
        )

        # Numeric 3.9 wins over lexicographically earlier 3.10
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv = root / "venv"
            _, q10 = _make_venv(root, venv_name="venv", py_dir="python3.10")
            _, q9 = _make_venv(root, venv_name="venv", py_dir="python3.9")
            # Earlier python3 dir with empty models dir is skipped cleanly
            (venv / "lib" / "python3" / "site-packages" / "mlx_lm" / "models").mkdir(
                parents=True
            )
            q10_before = q10.read_text(encoding="utf-8")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = MOD.main([str(venv)])
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().strip(), f"patched: {q9}")
            self.assertIn(MOD.MARKER, q9.read_text(encoding="utf-8"))
            self.assertEqual(q10.read_text(encoding="utf-8"), q10_before)

    def test_symlink_refusal_at_every_hop_including_venv_root(self):
        hops = ("venv", "venv_slash", "lib", "py", "site", "mlx_lm", "models", "file")
        for hop in hops:
            with self.subTest(hop=hop), tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                real_venv, real_q = _make_venv(root, venv_name="real_venv")
                test_venv = root / "test_venv"
                if hop == "venv":
                    test_venv.symlink_to(real_venv)
                    arg = str(test_venv)
                elif hop == "venv_slash":
                    test_venv.symlink_to(real_venv)
                    arg = str(test_venv) + "/"
                elif hop == "lib":
                    test_venv.mkdir()
                    (test_venv / "lib").symlink_to(real_venv / "lib")
                    arg = str(test_venv)
                elif hop == "py":
                    (test_venv / "lib").mkdir(parents=True)
                    (test_venv / "lib" / "python3.11").symlink_to(
                        real_venv / "lib" / "python3.11"
                    )
                    arg = str(test_venv)
                elif hop == "site":
                    (test_venv / "lib" / "python3.11").mkdir(parents=True)
                    (
                        test_venv / "lib" / "python3.11" / "site-packages"
                    ).symlink_to(
                        real_venv / "lib" / "python3.11" / "site-packages"
                    )
                    arg = str(test_venv)
                elif hop == "mlx_lm":
                    (
                        test_venv / "lib" / "python3.11" / "site-packages"
                    ).mkdir(parents=True)
                    (
                        test_venv / "lib" / "python3.11" / "site-packages" / "mlx_lm"
                    ).symlink_to(
                        real_venv / "lib" / "python3.11" / "site-packages" / "mlx_lm"
                    )
                    arg = str(test_venv)
                elif hop == "models":
                    (
                        test_venv
                        / "lib"
                        / "python3.11"
                        / "site-packages"
                        / "mlx_lm"
                    ).mkdir(parents=True)
                    (
                        test_venv
                        / "lib"
                        / "python3.11"
                        / "site-packages"
                        / "mlx_lm"
                        / "models"
                    ).symlink_to(
                        real_venv
                        / "lib"
                        / "python3.11"
                        / "site-packages"
                        / "mlx_lm"
                        / "models"
                    )
                    arg = str(test_venv)
                else:
                    models = (
                        test_venv
                        / "lib"
                        / "python3.11"
                        / "site-packages"
                        / "mlx_lm"
                        / "models"
                    )
                    models.mkdir(parents=True)
                    (models / "qwen3_next.py").symlink_to(real_q)
                    arg = str(test_venv)

                with self.assertRaises(SystemExit) as ctx:
                    MOD.main([arg])
                self.assertIn("symlink", str(ctx.exception))

    def test_fifo_and_wrong_type_refusal_at_every_hop_including_venv_root(self):
        hops = ("venv", "lib", "py", "site", "mlx_lm", "models", "file_dir", "file_fifo")
        for hop in hops:
            with self.subTest(hop=hop), tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                venv = root / "venv"
                if hop == "venv":
                    os.mkfifo(venv)
                elif hop == "lib":
                    venv.mkdir()
                    os.mkfifo(venv / "lib")
                elif hop == "py":
                    (venv / "lib").mkdir(parents=True)
                    os.mkfifo(venv / "lib" / "python3.11")
                elif hop == "site":
                    (venv / "lib" / "python3.11").mkdir(parents=True)
                    (venv / "lib" / "python3.11" / "site-packages").write_text(
                        "not a dir", encoding="utf-8"
                    )
                elif hop == "mlx_lm":
                    (venv / "lib" / "python3.11" / "site-packages").mkdir(
                        parents=True
                    )
                    os.mkfifo(
                        venv / "lib" / "python3.11" / "site-packages" / "mlx_lm"
                    )
                elif hop == "models":
                    (
                        venv / "lib" / "python3.11" / "site-packages" / "mlx_lm"
                    ).mkdir(parents=True)
                    (
                        venv
                        / "lib"
                        / "python3.11"
                        / "site-packages"
                        / "mlx_lm"
                        / "models"
                    ).write_text("not a dir", encoding="utf-8")
                elif hop == "file_dir":
                    models = (
                        venv
                        / "lib"
                        / "python3.11"
                        / "site-packages"
                        / "mlx_lm"
                        / "models"
                    )
                    (models / "qwen3_next.py").mkdir(parents=True)
                else:
                    models = (
                        venv
                        / "lib"
                        / "python3.11"
                        / "site-packages"
                        / "mlx_lm"
                        / "models"
                    )
                    models.mkdir(parents=True)
                    os.mkfifo(models / "qwen3_next.py")

                with self.assertRaises(SystemExit) as ctx:
                    MOD.main([str(venv)])
                msg = str(ctx.exception)
                self.assertTrue(
                    "not a directory" in msg or "not a regular file" in msg,
                    msg,
                )

    def test_enotdir_with_lstat_symlink_reports_symlink_refusal(self):
        # Covers BSD/macOS where O_DIRECTORY|O_NOFOLLOW on a symlink returns ENOTDIR.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            real = root / "real"
            real.mkdir()
            link = root / "link"
            link.symlink_to(real)

            with mock.patch.object(
                MOD.os, "open", side_effect=OSError(errno.ENOTDIR, "Not a directory")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    MOD._open_dir_nofollow(str(link), str(link))
                self.assertIn("refusing to follow symlink", str(ctx.exception))

            root_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with mock.patch.object(
                    MOD.os,
                    "open",
                    side_effect=OSError(errno.ENOTDIR, "Not a directory"),
                ):
                    with self.assertRaises(SystemExit) as ctx:
                        MOD._open_subdir(
                            root_fd,
                            "link",
                            str(link),
                            missing_ok=True,
                            allow_search_only=True,
                        )
                    self.assertIn("refusing to follow symlink", str(ctx.exception))
                with mock.patch.object(
                    MOD.os,
                    "open",
                    side_effect=OSError(errno.ELOOP, "Too many levels of symbolic links"),
                ):
                    fd_out, refusal, is_sym = MOD._try_open_subdir(
                        root_fd, "link", str(link), allow_search_only=True
                    )
                    self.assertIsNone(fd_out)
                    self.assertIn("refusing to follow symlink", refusal or "")
                    self.assertTrue(is_sym)
            finally:
                os.close(root_fd)

    def test_missing_models_and_missing_target_and_invalid_venv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([""])
            self.assertIn("invalid venv path", str(ctx.exception))

            with self.assertRaises(SystemExit) as ctx:
                MOD.main(["bad\x00venv"])
            self.assertIn("invalid venv path", str(ctx.exception))

            # Missing venv
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(root / "nope")])
            self.assertIn("mlx_lm/models not found under", str(ctx.exception))

            # Venv without lib
            empty_venv = root / "empty_venv"
            empty_venv.mkdir()
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(empty_venv)])
            self.assertIn("mlx_lm/models not found under", str(ctx.exception))

            # models dir exists without qwen3_next.py
            no_target_venv, _ = _make_venv(
                root, venv_name="no_target", create_target=False
            )
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(no_target_venv)])
            self.assertIn("qwen3_next.py not found under", str(ctx.exception))

    @unittest.skipIf(os.geteuid() == 0, "root bypasses 0o300/0o100 directory permissions")
    def test_search_only_dirs_end_to_end_via_o_path_or_o_search(self):
        if not (hasattr(os, "O_SEARCH") or hasattr(os, "O_PATH")):
            self.skipTest("platform lacks O_SEARCH/O_PATH")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, q = _make_venv(root)
            models = q.parent
            mlx_lm = models.parent
            try:
                venv.chmod(0o100)
                mlx_lm.chmod(0o100)
                models.chmod(0o300)
                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = MOD.main([str(venv)])
                self.assertEqual(rc, 0)
                self.assertEqual(buf.getvalue().strip(), f"patched: {q}")
            finally:
                venv.chmod(0o700)
                mlx_lm.chmod(0o700)
                models.chmod(0o700)
            self.assertIn(MOD.MARKER, q.read_text(encoding="utf-8"))

    def test_python3_symlink_before_valid_python3_11_patches_valid_sibling(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            decoy_venv, decoy_q = _make_venv(root, venv_name="decoy", py_dir="python3.11")
            decoy_before = decoy_q.read_text(encoding="utf-8")

            venv, q11 = _make_venv(root, venv_name="venv", py_dir="python3.11")
            # lib/python3 sorts before lib/python3.11; symlink must be skipped, not abort scan.
            (venv / "lib" / "python3").symlink_to(decoy_venv / "lib" / "python3.11")

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = MOD.main([str(venv)])
            self.assertEqual(rc, 0)
            self.assertEqual(buf.getvalue().strip(), f"patched: {q11}")
            self.assertIn(MOD.MARKER, q11.read_text(encoding="utf-8"))
            self.assertEqual(decoy_q.read_text(encoding="utf-8"), decoy_before)

    def test_python3_regular_file_fifo_and_unreadable_before_valid_python3_11(self):
        cases = ["regular_file", "fifo"]
        if os.geteuid() != 0:
            cases.append("unreadable_dir")
        for kind in cases:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                venv, q11 = _make_venv(root, venv_name="venv", py_dir="python3.11")
                blocker = venv / "lib" / "python3"
                if kind == "regular_file":
                    blocker.write_text("not a dir", encoding="utf-8")
                elif kind == "fifo":
                    os.mkfifo(blocker)
                else:
                    blocker.mkdir()
                    blocker.chmod(0o000)
                try:
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        rc = MOD.main([str(venv)])
                    self.assertEqual(rc, 0)
                    self.assertEqual(buf.getvalue().strip(), f"patched: {q11}")
                    self.assertIn(MOD.MARKER, q11.read_text(encoding="utf-8"))
                finally:
                    if kind == "unreadable_dir":
                        blocker.chmod(0o700)

    def test_python3_symlink_without_valid_sibling_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            decoy_venv, decoy_q = _make_venv(root, venv_name="decoy", py_dir="python3.11")
            decoy_before = decoy_q.read_text(encoding="utf-8")

            venv = root / "venv"
            (venv / "lib").mkdir(parents=True)
            (venv / "lib" / "python3").symlink_to(decoy_venv / "lib" / "python3.11")

            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(venv)])
            self.assertIn("refusing to follow symlink", str(ctx.exception))
            self.assertEqual(decoy_q.read_text(encoding="utf-8"), decoy_before)

            # Even with an unrelated regular file sorting before a symlinked candidate,
            # symlink refusal must still be reported loudly when no valid sibling exists.
            venv2 = root / "venv2"
            (venv2 / "lib").mkdir(parents=True)
            (venv2 / "lib" / "python3").write_text("regular file", encoding="utf-8")
            (venv2 / "lib" / "python3.11").symlink_to(decoy_venv / "lib" / "python3.11")
            with self.assertRaises(SystemExit) as ctx2:
                MOD.main([str(venv2)])
            self.assertIn("refusing to follow symlink", str(ctx2.exception))
            self.assertEqual(decoy_q.read_text(encoding="utf-8"), decoy_before)

    def test_python3_11_symlinked_inner_hops_skip_to_valid_python3_12(self):
        for hop in ("site-packages", "mlx_lm", "models"):
            with self.subTest(hop=hop), tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                decoy_venv, decoy_q = _make_venv(root, venv_name="decoy", py_dir="python3.11")
                decoy_before = decoy_q.read_text(encoding="utf-8")

                venv, q12 = _make_venv(root, venv_name="venv", py_dir="python3.12")
                py11 = venv / "lib" / "python3.11"
                if hop == "site-packages":
                    py11.mkdir(parents=True)
                    (py11 / "site-packages").symlink_to(
                        decoy_venv / "lib" / "python3.11" / "site-packages"
                    )
                elif hop == "mlx_lm":
                    (py11 / "site-packages").mkdir(parents=True)
                    (py11 / "site-packages" / "mlx_lm").symlink_to(
                        decoy_venv / "lib" / "python3.11" / "site-packages" / "mlx_lm"
                    )
                else:
                    (py11 / "site-packages" / "mlx_lm").mkdir(parents=True)
                    (py11 / "site-packages" / "mlx_lm" / "models").symlink_to(
                        decoy_venv
                        / "lib"
                        / "python3.11"
                        / "site-packages"
                        / "mlx_lm"
                        / "models"
                    )

                buf = io.StringIO()
                with redirect_stdout(buf):
                    rc = MOD.main([str(venv)])
                self.assertEqual(rc, 0)
                self.assertEqual(buf.getvalue().strip(), f"patched: {q12}")
                self.assertIn(MOD.MARKER, q12.read_text(encoding="utf-8"))
                self.assertEqual(decoy_q.read_text(encoding="utf-8"), decoy_before)

    @unittest.skipIf(os.geteuid() == 0, "root bypasses 0o000/0o400 directory permissions")
    def test_unsearchable_models_dir_000_and_400_skips_to_valid_python3_12(self):
        for mode in (0o000, 0o400):
            with self.subTest(mode=oct(mode)), tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                venv, q12 = _make_venv(root, venv_name="venv", py_dir="python3.12")
                bad_models = (
                    venv
                    / "lib"
                    / "python3.11"
                    / "site-packages"
                    / "mlx_lm"
                    / "models"
                )
                bad_models.mkdir(parents=True)
                (bad_models / "qwen3_next.py").write_text(
                    _make_qwen3_next_source(), encoding="utf-8"
                )
                bad_models.chmod(mode)
                try:
                    buf = io.StringIO()
                    with redirect_stdout(buf):
                        rc = MOD.main([str(venv)])
                    self.assertEqual(rc, 0)
                    self.assertEqual(buf.getvalue().strip(), f"patched: {q12}")
                    self.assertIn(MOD.MARKER, q12.read_text(encoding="utf-8"))
                finally:
                    bad_models.chmod(0o700)

            # Fail closed loudly on the unsearchable models dir when no valid sibling exists
            with self.subTest(fail_closed_mode=oct(mode)), tempfile.TemporaryDirectory() as tmp:
                root = pathlib.Path(tmp)
                venv, q11 = _make_venv(root, venv_name="venv", py_dir="python3.11")
                bad_models = q11.parent
                bad_models.chmod(mode)
                try:
                    with self.assertRaises(SystemExit) as ctx:
                        MOD.main([str(venv)])
                    self.assertIn(f"{bad_models}: cannot open directory", str(ctx.exception))
                finally:
                    bad_models.chmod(0o700)


class BoundedReadTests(unittest.TestCase):
    def test_size_cap_st_size_and_streamed_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            exact = root / "exact.py"
            exact.write_bytes(b"a" * 32)
            self.assertEqual(MOD._read_regular_text(str(exact), max_bytes=32), "a" * 32)

            over = root / "over.py"
            over.write_bytes(b"a" * 33)
            with mock.patch.object(
                MOD.os, "read", side_effect=AssertionError("must fail on st_size before read")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    MOD._read_regular_text(str(over), max_bytes=32)
            self.assertIn("exceeds maximum size", str(ctx.exception))

            # Streamed cap when st_size lies (e.g. concurrent growth or 0-size pseudofile)
            real_fstat = os.fstat

            def fake_fstat(fd: int):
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

            with mock.patch.object(MOD.os, "fstat", side_effect=fake_fstat):
                with self.assertRaises(SystemExit) as ctx:
                    MOD._read_regular_text(str(over), max_bytes=32)
                self.assertIn("exceeds maximum size", str(ctx.exception))

    def test_invalid_utf8_blocking_crlf_and_bad_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for bad in ("", "a\x00b"):
                with self.assertRaises(SystemExit):
                    MOD._read_regular_text(bad)

            bad_utf8 = root / "bad.py"
            bad_utf8.write_bytes(b"hello\x80world")
            with self.assertRaises(SystemExit) as ctx:
                MOD._read_regular_text(str(bad_utf8))
            self.assertIn("invalid UTF-8", str(ctx.exception))

            # BlockingIOError converted to clean SystemExit
            ok = root / "ok.py"
            ok.write_text("hi\n", encoding="utf-8")
            with mock.patch.object(MOD.os, "read", side_effect=BlockingIOError):
                with self.assertRaises(SystemExit) as ctx:
                    MOD._read_regular_text(str(ok))
                self.assertIn("would block", str(ctx.exception))

            # CRLF and bare CR normalization end-to-end
            crlf_src = _make_qwen3_next_source().replace("\n", "\r\n")
            venv_crlf, q_crlf = _make_venv(root, venv_name="crlf", source=crlf_src)
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(MOD.main([str(venv_crlf)]), 0)
            patched = q_crlf.read_text(encoding="utf-8")
            self.assertIn(MOD.MARKER, patched)
            self.assertNotIn("\r", patched)

            cr_src = _make_qwen3_next_source().replace("\n", "\r")
            venv_cr, q_cr = _make_venv(root, venv_name="cr", source=cr_src)
            with redirect_stdout(io.StringIO()):
                self.assertEqual(MOD.main([str(venv_cr)]), 0)
            self.assertIn(MOD.MARKER, q_cr.read_text(encoding="utf-8"))


class AtomicWriteTests(unittest.TestCase):
    def test_refuses_invalid_names_missing_symlink_dir_and_fifo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                for bad in ("", ".", "..", "a/b", "a\x00b"):
                    with self.assertRaises(SystemExit):
                        MOD._write_text_atomic_at(dir_fd, bad, "x", display_path=bad)

                with self.assertRaises(SystemExit) as ctx:
                    MOD._write_text_atomic_at(
                        dir_fd, "missing.py", "x", display_path="missing.py"
                    )
                self.assertIn("does not exist", str(ctx.exception))

                real = root / "real.py"
                real.write_text("old", encoding="utf-8")
                link = root / "link.py"
                link.symlink_to(real)
                with self.assertRaises(SystemExit) as ctx:
                    MOD._write_text_atomic_at(
                        dir_fd, "link.py", "new", display_path="link.py"
                    )
                self.assertIn("non-regular", str(ctx.exception))
                self.assertEqual(real.read_text(encoding="utf-8"), "old")

                sub = root / "subdir"
                sub.mkdir()
                with self.assertRaises(SystemExit):
                    MOD._write_text_atomic_at(
                        dir_fd, "subdir", "new", display_path="subdir"
                    )

                fifo = root / "fifo"
                os.mkfifo(fifo)
                with self.assertRaises(SystemExit):
                    MOD._write_text_atomic_at(
                        dir_fd, "fifo", "new", display_path="fifo"
                    )
            finally:
                os.close(dir_fd)

    def test_short_writes_full_mode_fchown_before_fchmod_and_dir_fsync_einval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "qwen3_next.py"
            target.write_text("before", encoding="utf-8")
            target.chmod(0o751)
            payload = "after-" + ("x" * 200)

            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            real_write = os.write
            real_fsync = os.fsync
            real_fchmod = os.fchmod
            events: list[str] = []
            write_calls = 0

            def short_write(fd: int, buf):
                nonlocal write_calls
                write_calls += 1
                chunk = bytes(buf)[:7]
                return real_write(fd, chunk)

            def fake_fchown(fd: int, uid: int, gid: int):
                events.append("fchown")
                raise PermissionError(errno.EPERM, "not permitted")

            def spy_fchmod(fd: int, mode: int):
                events.append(f"fchmod:{oct(mode)}")
                return real_fchmod(fd, mode)

            def spy_fsync(fd: int):
                if fd == dir_fd:
                    events.append("dir_fsync")
                    raise OSError(errno.EINVAL, "fsync unsupported on dir")
                events.append("file_fsync")
                return real_fsync(fd)

            try:
                with (
                    mock.patch.object(MOD.os, "write", side_effect=short_write),
                    mock.patch.object(MOD.os, "fchown", side_effect=fake_fchown),
                    mock.patch.object(MOD.os, "fchmod", side_effect=spy_fchmod),
                    mock.patch.object(MOD.os, "fsync", side_effect=spy_fsync),
                ):
                    MOD._write_text_atomic_at(
                        dir_fd, "qwen3_next.py", payload, display_path=str(target)
                    )
            finally:
                os.close(dir_fd)

            self.assertGreater(write_calls, 5)
            self.assertEqual(target.read_text(encoding="utf-8"), payload)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o751)
            self.assertEqual(events, ["fchown", "fchmod:0o751", "file_fsync", "dir_fsync"])
            # No leftover temp files
            self.assertEqual(sorted(p.name for p in root.iterdir()), ["qwen3_next.py"])

    def test_preserves_full_s_imode_special_bits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "target.py"
            target.write_text("old", encoding="utf-8")
            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            real_lstat = os.lstat
            recorded_modes: list[int] = []

            def fake_lstat(name, *, dir_fd=None):
                st = real_lstat(name, dir_fd=dir_fd)
                return os.stat_result(
                    (
                        stat.S_IFREG | 0o2755,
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

            def spy_fchmod(fd: int, mode: int):
                recorded_modes.append(mode)

            try:
                with (
                    mock.patch.object(MOD.os, "lstat", side_effect=fake_lstat),
                    mock.patch.object(MOD.os, "fchmod", side_effect=spy_fchmod),
                ):
                    MOD._write_text_atomic_at(
                        dir_fd, "target.py", "new", display_path=str(target)
                    )
            finally:
                os.close(dir_fd)

            self.assertEqual(recorded_modes, [0o2755])

    def test_staging_flags_0600_collision_retry_and_close_before_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "qwen3_next.py"
            target.write_text("old", encoding="utf-8")
            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            real_open = os.open
            real_close = os.close
            real_replace = os.replace
            events: list[str] = []
            seen_flags: list[tuple[int, int, str]] = []
            attempts = 0
            staged_fd: int | None = None

            def spy_open(path, flags, mode=0o777, *, dir_fd=None):
                nonlocal attempts, staged_fd
                attempts += 1
                seen_flags.append((flags, mode, path))
                if attempts == 1:
                    raise FileExistsError(errno.EEXIST, "collision")
                fd = real_open(path, flags, mode, dir_fd=dir_fd)
                staged_fd = fd
                return fd

            def spy_close(fd: int):
                if fd == staged_fd:
                    events.append("close_tmp")
                return real_close(fd)

            def spy_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
                events.append("replace")
                return real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

            try:
                with (
                    mock.patch.object(MOD.os, "open", side_effect=spy_open),
                    mock.patch.object(MOD.os, "close", side_effect=spy_close),
                    mock.patch.object(MOD.os, "replace", side_effect=spy_replace),
                ):
                    MOD._write_text_atomic_at(
                        dir_fd, "qwen3_next.py", "new", display_path=str(target)
                    )
            finally:
                os.close(dir_fd)

            self.assertEqual(attempts, 2)
            self.assertEqual(events, ["close_tmp", "replace"])
            expected_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            for flags, mode, name in seen_flags:
                self.assertEqual(flags, expected_flags)
                self.assertEqual(mode, 0o600)
                self.assertTrue(name.isascii())
                self.assertTrue(name.startswith(".rope-norm."))

    def test_write_and_replace_errors_preserve_original_clean_tmp_and_no_masking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "qwen3_next.py"
            target.write_text("keep-me", encoding="utf-8")
            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                # Zero-byte short write
                with mock.patch.object(MOD.os, "write", return_value=0):
                    with self.assertRaises(SystemExit) as ctx:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3_next.py", "new", display_path=str(target)
                        )
                    self.assertIn("atomic write failed", str(ctx.exception))
                self.assertEqual(target.read_text(encoding="utf-8"), "keep-me")
                self.assertEqual([p.name for p in root.iterdir()], ["qwen3_next.py"])

                # Cleanup unlink failure must NOT mask the original write error
                with (
                    mock.patch.object(
                        MOD.os, "write", side_effect=OSError(errno.ENOSPC, "disk full")
                    ),
                    mock.patch.object(
                        MOD.os, "unlink", side_effect=OSError(errno.EIO, "unlink failed")
                    ),
                ):
                    with self.assertRaises(SystemExit) as ctx:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3_next.py", "new", display_path=str(target)
                        )
                    self.assertIn("disk full", str(ctx.exception))
                    self.assertNotIn("unlink failed", str(ctx.exception))
                # Clean up the un-unlinked temp file created under mocked unlink
                for p in root.iterdir():
                    if p.name != "qwen3_next.py":
                        p.unlink()

                # os.replace error cleans up temp file and preserves original
                with mock.patch.object(
                    MOD.os, "replace", side_effect=OSError(errno.EXDEV, "cross-device")
                ):
                    with self.assertRaises(SystemExit) as ctx:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3_next.py", "new", display_path=str(target)
                        )
                    self.assertIn("cross-device", str(ctx.exception))
                self.assertEqual(target.read_text(encoding="utf-8"), "keep-me")
                self.assertEqual([p.name for p in root.iterdir()], ["qwen3_next.py"])

                # Exhausted temp attempts
                with mock.patch.object(
                    MOD.os, "open", side_effect=FileExistsError(errno.EEXIST, "exists")
                ):
                    with self.assertRaises(SystemExit) as ctx:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3_next.py", "new", display_path=str(target)
                        )
                    self.assertIn("could not allocate unique staging file", str(ctx.exception))
                self.assertEqual(target.read_text(encoding="utf-8"), "keep-me")
            finally:
                os.close(dir_fd)


class CliAndLeakTests(unittest.TestCase):
    def _run_cli(self, *args: str, cwd: pathlib.Path | None = None):
        return subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", str(SCRIPT_PATH), *args],
            cwd=str(cwd) if cwd is not None else None,
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_cli_default_cwd_explicit_venv_idempotent_help_and_extra_args(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # 0 positional args defaults to "."
            venv_cwd, q_cwd = _make_venv(root, venv_name="cwd_venv")
            res_cwd = self._run_cli(cwd=venv_cwd)
            self.assertEqual(res_cwd.returncode, 0, res_cwd.stderr)
            self.assertEqual(res_cwd.stderr, "")
            self.assertEqual(
                res_cwd.stdout.strip(),
                "patched: ./lib/python3.11/site-packages/mlx_lm/models/qwen3_next.py",
            )
            self.assertIn(MOD.MARKER, q_cwd.read_text(encoding="utf-8"))

            # Second run via cwd is idempotent
            res_cwd2 = self._run_cli(cwd=venv_cwd)
            self.assertEqual(res_cwd2.returncode, 0, res_cwd2.stderr)
            self.assertEqual(res_cwd2.stderr, "")
            self.assertEqual(
                res_cwd2.stdout.strip(),
                "already patched: ./lib/python3.11/site-packages/mlx_lm/models/qwen3_next.py",
            )

            # Explicit venv path with glob metacharacters
            venv, q = _make_venv(root, venv_name="venv[test]")
            first = self._run_cli(str(venv))
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stderr, "")
            self.assertEqual(first.stdout.strip(), f"patched: {q}")

            second = self._run_cli(str(venv))
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(second.stderr, "")
            self.assertEqual(second.stdout.strip(), f"already patched: {q}")

            # Extra args -> clean usage error, no traceback
            extra = self._run_cli(str(venv), "extra")
            self.assertNotEqual(extra.returncode, 0)
            self.assertIn("usage:", extra.stderr)
            self.assertNotIn("Traceback", extra.stderr)

            # -h and --help -> clean exit 0
            for flag in ("-h", "--help"):
                helped = self._run_cli(flag)
                self.assertEqual(helped.returncode, 0, helped.stderr)
                self.assertEqual(helped.stderr, "")
                self.assertIn("usage:", helped.stdout)

    def test_no_raw_fd_leaks_across_success_and_error_paths(self):
        if not os.path.isdir("/proc/self/fd"):
            self.skipTest("/proc/self/fd not available")
        before = _open_fd_set()
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, q = _make_venv(root)
            with redirect_stdout(io.StringIO()):
                MOD.main([str(venv)])
                MOD.main([str(venv)])

            # Skipped non-traversable candidates before a valid sibling leak zero FDs
            skip_venv, skip_q12 = _make_venv(root, venv_name="skip_venv", py_dir="python3.12")
            (skip_venv / "lib" / "python3").symlink_to(venv / "lib" / "python3.11")
            (skip_venv / "lib" / "python3.11" / "site-packages").mkdir(parents=True)
            (skip_venv / "lib" / "python3.11" / "site-packages" / "mlx_lm").symlink_to(
                venv / "lib" / "python3.11" / "site-packages" / "mlx_lm"
            )
            skip_buf = io.StringIO()
            with redirect_stdout(skip_buf):
                rc = MOD.main([str(skip_venv)])
            self.assertEqual(rc, 0)
            self.assertEqual(skip_buf.getvalue().strip(), f"patched: {skip_q12}")

            # Fail-closed multi-hop symlink refusal with no valid sibling leaks zero FDs
            fail_venv = root / "fail_multihop"
            (fail_venv / "lib" / "python3.11" / "site-packages").mkdir(parents=True)
            (fail_venv / "lib" / "python3.11" / "site-packages" / "mlx_lm").symlink_to(
                venv / "lib" / "python3.11" / "site-packages" / "mlx_lm"
            )
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(fail_venv)])
            self.assertIn("refusing to follow symlink", str(ctx.exception))

            if os.geteuid() != 0:
                unsearch_venv, unsearch_q = _make_venv(
                    root, venv_name="unsearch_leak", py_dir="python3.11"
                )
                unsearch_q.parent.chmod(0o400)
                try:
                    with self.assertRaises(SystemExit) as ctx_u:
                        MOD.main([str(unsearch_venv)])
                    self.assertIn("cannot open directory", str(ctx_u.exception))
                finally:
                    unsearch_q.parent.chmod(0o700)

            # Error paths: missing venv, symlink, invalid syntax, patch_file errors
            with self.assertRaises(SystemExit):
                MOD.main([str(root / "missing")])

            bad_venv, _ = _make_venv(
                root, venv_name="bad", source=_make_qwen3_next_source(extra_tail="def (\n")
            )
            with self.assertRaises(SystemExit):
                MOD.main([str(bad_venv)])

            f = root / "pf.py"
            f.write_text("abc", encoding="utf-8")
            with redirect_stdout(io.StringIO()):
                MOD.patch_file(str(f), "abc", "xyz", "xyz")
            with self.assertRaises(SystemExit):
                MOD.patch_file(str(f), "nope", "xyz", "M")
            with self.assertRaises(SystemExit):
                MOD.patch_file(str(root / "no_such_dir" / "f.py"), "a", "b", "M")

        after = _open_fd_set()
        self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
