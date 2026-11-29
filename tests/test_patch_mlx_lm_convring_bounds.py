# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for scripts/patch-mlx-lm-convring.py."""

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
SCRIPT = REPO / "scripts" / "patch-mlx-lm-convring.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "patch_mlx_lm_convring", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module()


def _make_qwen3_5_source(
    *,
    prefix: str = "import mlx.core as mx\nimport mlx.nn as nn\n",
    trailing: str = "\n        return conv_out\n",
    newline: str = "\n",
) -> str:
    body = (
        f"{prefix}"
        "\nclass GatedDeltaNet(nn.Module):\n"
        "    def __call__(self, inputs, mask=None, cache=None):\n"
        "        B, S, _ = inputs.shape\n"
        "        qkv = inputs\n"
        f"{MOD.OLD_BLOCK}"
        f"{trailing}"
    )
    if newline != "\n":
        body = body.replace("\n", newline)
    return body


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


class PatchSourceTests(unittest.TestCase):
    def test_valid_patch_produces_valid_python_and_is_idempotent(self):
        src = _make_qwen3_5_source()
        status, patched = MOD.patch_qwen3_5_source(src, "qwen3_5.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        ast.parse(patched)
        self.assertIn("class _ConvRing:", patched)
        self.assertIn(MOD.NEW_BLOCK, patched)
        self.assertNotIn(MOD.OLD_BLOCK, patched)
        self.assertIn("\n" + MOD.RING_CLASS + MOD.ANCHOR, patched)

        status2, patched2 = MOD.patch_qwen3_5_source(patched, "qwen3_5.py")
        self.assertEqual(status2, "already_patched")
        self.assertIsNone(patched2)

    def test_missing_and_duplicate_blocks_or_anchors_rejected(self):
        no_block = "\nclass GatedDeltaNet:\n    pass\n"
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_5_source(no_block, "qwen3_5.py")
        self.assertIn(
            "conv block not found (mlx-lm version mismatch?) in qwen3_5.py",
            str(ctx.exception),
        )

        dup_block = _make_qwen3_5_source(
            trailing=f"\n    def other(self):\n{MOD.OLD_BLOCK}\n"
        )
        with self.assertRaises(SystemExit) as ctx2:
            MOD.patch_qwen3_5_source(dup_block, "qwen3_5.py")
        self.assertIn("ambiguous conv block", str(ctx2.exception))

        no_anchor = f"def standalone():\n{MOD.OLD_BLOCK}\n"
        with self.assertRaises(SystemExit) as ctx3:
            MOD.patch_qwen3_5_source(no_anchor, "qwen3_5.py")
        self.assertEqual(str(ctx3.exception), "GatedDeltaNet anchor not found")

        dup_anchor = _make_qwen3_5_source(
            trailing="\nclass GatedDeltaNet(nn.Module):\n    pass\n"
        )
        with self.assertRaises(SystemExit) as ctx4:
            MOD.patch_qwen3_5_source(dup_anchor, "qwen3_5.py")
        self.assertIn("ambiguous GatedDeltaNet anchor", str(ctx4.exception))


class VenvDiscoveryTests(unittest.TestCase):
    def test_glob_metacharacter_venv_paths_resolve_literally(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _, decoy_q = _make_venv(
                root, venv_name="venv1", source=_make_qwen3_5_source()
            )
            decoy_before = decoy_q.read_text(encoding="utf-8")

            venv, q = _make_venv(
                root, venv_name="venv[1]", source=_make_qwen3_5_source()
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                MOD.main(str(venv))
            self.assertIn(f"patched: {q}", buf.getvalue())
            self.assertIn("_ConvRing", q.read_text(encoding="utf-8"))
            self.assertEqual(decoy_q.read_text(encoding="utf-8"), decoy_before)

            star_venv, star_q = _make_venv(
                root, venv_name="venv*", source=_make_qwen3_5_source()
            )
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                MOD.main(str(star_venv))
            self.assertIn("_ConvRing", star_q.read_text(encoding="utf-8"))

            qmark_venv, qmark_q = _make_venv(
                root, venv_name="venv?", source=_make_qwen3_5_source()
            )
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                MOD.main(str(qmark_venv))
            self.assertIn("_ConvRing", qmark_q.read_text(encoding="utf-8"))

            # Non-existent pattern must not match decoy venv1.
            with self.assertRaises(SystemExit) as ctx:
                MOD.main(str(root / "venv[12]"))
            self.assertIn("qwen3_5.py not found under", str(ctx.exception))
            self.assertEqual(decoy_q.read_text(encoding="utf-8"), decoy_before)

    def test_root_and_trailing_slash_normalization(self):
        self.assertEqual(MOD._normalize_venv_prefix("/"), "/")
        self.assertEqual(MOD._normalize_venv_prefix("///"), "/")
        self.assertEqual(MOD._normalize_venv_prefix("/tmp/venv/"), "/tmp/venv")
        self.assertEqual(
            MOD._normalize_venv_prefix("/tmp/venv///"), "/tmp/venv"
        )
        self.assertEqual(MOD._normalize_venv_prefix("venv/"), "venv")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, q = _make_venv(root, source=_make_qwen3_5_source())
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                MOD.main(str(venv) + "///")
            self.assertEqual(buf.getvalue().strip(), f"patched: {q}")
            self.assertNotIn("//", buf.getvalue())

        # Root '/' and '///' must open '/' (never collapse to relative 'lib')
        # without touching the host root filesystem.
        for root_arg in ("/", "///"):
            seen_roots: list[str] = []

            def fake_root_open(path, flags, mode=0o777, *, dir_fd=None):
                seen_roots.append(path)
                raise OSError(errno.ENOENT, "mocked missing root")

            with mock.patch.object(os, "open", side_effect=fake_root_open):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.main(root_arg)
            self.assertEqual(seen_roots, ["/"])
            self.assertEqual(
                str(ctx.exception), f"qwen3_5.py not found under {root_arg}"
            )

    def test_deterministic_version_sorted_selection_and_skip_missing(self):
        self.assertEqual(MOD.MAX_SOURCE_BYTES, 16 * 1024 * 1024)
        expected_dir_bits = os.O_RDONLY
        for flag_name in ("O_DIRECTORY", "O_NONBLOCK", "O_CLOEXEC", "O_NOFOLLOW"):
            expected_dir_bits |= getattr(os, flag_name, 0)
        self.assertEqual(
            MOD._DIR_NOFOLLOW_FLAGS & expected_dir_bits, expected_dir_bits
        )

        names = [
            "python3.14t",
            "python3.14",
            "python3.9",
            "python3.02",
            "python3.",
            "python3.11",
            "python3.10",
            "python3.²",
        ]
        self.assertEqual(
            sorted(names, key=MOD._py_dir_sort_key),
            [
                "python3.02",
                "python3.9",
                "python3.10",
                "python3.11",
                "python3.14",
                "python3.",
                "python3.14t",
                "python3.²",
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv = root / "v"
            # python3.8 exists without qwen3_5.py (must be skipped cleanly).
            (venv / "lib" / "python3.8" / "site-packages" / "mlx_lm" / "models").mkdir(
                parents=True
            )
            # Non-python3.* entries (even containing qwen3_5.py or symlinks) must be ignored.
            (venv / "lib" / "lib64").symlink_to(venv / "lib")
            _, q27 = _make_venv(
                root, venv_name="v", py_dir="python2.7", source=_make_qwen3_5_source()
            )
            _, q3 = _make_venv(
                root, venv_name="v", py_dir="python3", source=_make_qwen3_5_source()
            )
            # Both python3.9 and python3.14 have qwen3_5.py; numeric sort picks python3.9
            # (whereas lexicographical sort would pick python3.14).
            _, q14 = _make_venv(
                root, venv_name="v", py_dir="python3.14", source=_make_qwen3_5_source()
            )
            _, q9 = _make_venv(
                root, venv_name="v", py_dir="python3.9", source=_make_qwen3_5_source()
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                MOD.main(str(venv))
            self.assertEqual(buf.getvalue().strip(), f"patched: {q9}")
            self.assertIn("_ConvRing", q9.read_text(encoding="utf-8"))
            self.assertNotIn("_ConvRing", q14.read_text(encoding="utf-8"))
            self.assertNotIn("_ConvRing", q27.read_text(encoding="utf-8"))
            self.assertNotIn("_ConvRing", q3.read_text(encoding="utf-8"))

    def test_symlink_refusal_at_every_hop(self):
        # Symlinked venv root (both with and without trailing slash) must be refused,
        # while a real venv under a symlinked parent directory still works.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            real_parent = root / "real_parent"
            real_parent.mkdir()
            real_venv, real_q = _make_venv(
                real_parent, venv_name="venv", source=_make_qwen3_5_source()
            )
            before = real_q.read_text(encoding="utf-8")

            link_venv = root / "link_venv"
            link_venv.symlink_to(real_venv)
            for arg in (str(link_venv), str(link_venv) + "/"):
                with self.subTest(hop="venv", arg=arg):
                    with self.assertRaises(SystemExit) as ctx:
                        MOD.main(arg)
                    self.assertIn("refusing to follow symlink", str(ctx.exception))
                    self.assertEqual(real_q.read_text(encoding="utf-8"), before)

            link_parent = root / "link_parent"
            link_parent.symlink_to(real_parent)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                MOD.main(str(link_parent / "venv"))
            self.assertIn("patched:", buf.getvalue())
            self.assertIn("_ConvRing", real_q.read_text(encoding="utf-8"))

        hops = (
            "lib",
            "python3.14",
            "site-packages",
            "mlx_lm",
            "models",
            "qwen3_5.py",
        )
        for hop in hops:
            with self.subTest(hop=hop):
                with tempfile.TemporaryDirectory() as tmp:
                    root = pathlib.Path(tmp)
                    real_venv, real_q = _make_venv(
                        root, venv_name="real", source=_make_qwen3_5_source()
                    )
                    before = real_q.read_text(encoding="utf-8")

                    venv = root / "venv"
                    venv.mkdir()
                    chain = [
                        "lib",
                        "python3.14",
                        "site-packages",
                        "mlx_lm",
                        "models",
                        "qwen3_5.py",
                    ]
                    idx = chain.index(hop)
                    cur = venv
                    real_cur = real_venv
                    for part in chain[:idx]:
                        cur = cur / part
                        real_cur = real_cur / part
                        cur.mkdir()
                    (cur / hop).symlink_to(real_cur / hop)

                    with self.assertRaises(SystemExit) as ctx:
                        MOD.main(str(venv))
                    self.assertIn("symlink", str(ctx.exception))
                    self.assertEqual(real_q.read_text(encoding="utf-8"), before)

    def test_eloop_on_root_and_subdir_open_reports_symlink_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, _ = _make_venv(root, source=_make_qwen3_5_source())
            real_open = os.open

            def eloop_on_root(path, flags, mode=0o777, *, dir_fd=None):
                if dir_fd is None and path == str(venv):
                    raise OSError(errno.ELOOP, "Too many levels of symbolic links")
                return real_open(path, flags, mode, dir_fd=dir_fd)

            with mock.patch.object(os, "open", side_effect=eloop_on_root):
                with self.assertRaises(SystemExit) as ctx_root:
                    MOD.main(str(venv))
            self.assertIn("refusing to follow symlink", str(ctx_root.exception))

            def eloop_on_lib(path, flags, mode=0o777, *, dir_fd=None):
                if path == "lib" and dir_fd is not None:
                    raise OSError(errno.ELOOP, "Too many levels of symbolic links")
                return real_open(path, flags, mode, dir_fd=dir_fd)

            with mock.patch.object(os, "open", side_effect=eloop_on_lib):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.main(str(venv))
            self.assertIn("refusing to follow symlink", str(ctx.exception))

    def test_fifo_and_wrong_file_type_refusal_at_every_hop(self):
        dir_hops = (
            "venv",
            "lib",
            "python3.14",
            "site-packages",
            "mlx_lm",
            "models",
        )
        for kind in ("fifo", "file"):
            for hop in dir_hops:
                with self.subTest(kind=kind, hop=hop):
                    with tempfile.TemporaryDirectory() as tmp:
                        root = pathlib.Path(tmp)
                        chain = [
                            "venv",
                            "lib",
                            "python3.14",
                            "site-packages",
                            "mlx_lm",
                            "models",
                        ]
                        idx = chain.index(hop)
                        cur = root
                        for part in chain[:idx]:
                            cur = cur / part
                            cur.mkdir()
                        target = cur / hop
                        if kind == "fifo":
                            os.mkfifo(target)
                        else:
                            target.write_text("not a dir\n", encoding="utf-8")

                        with self.assertRaises(SystemExit) as ctx:
                            MOD.main(str(root / "venv"))
                        self.assertIn("not a directory", str(ctx.exception))

        # qwen3_5.py as FIFO and as directory.
        for kind in ("fifo", "dir"):
            with self.subTest(kind=kind, hop="qwen3_5.py"):
                with tempfile.TemporaryDirectory() as tmp:
                    root = pathlib.Path(tmp)
                    venv, q = _make_venv(root, source=None)
                    if kind == "fifo":
                        os.mkfifo(q)
                    else:
                        q.mkdir()
                    with self.assertRaises(SystemExit) as ctx:
                        MOD.main(str(venv))
                    self.assertIn("not a regular file", str(ctx.exception))

    def test_missing_and_invalid_venv_paths(self):
        with self.assertRaises(SystemExit):
            MOD.main("")
        with self.assertRaises(SystemExit):
            MOD.main("bad\x00path")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            missing = root / "does_not_exist"
            with self.assertRaises(SystemExit) as ctx:
                MOD.main(str(missing))
            self.assertEqual(
                str(ctx.exception), f"qwen3_5.py not found under {missing}"
            )

            # venv exists, lib missing.
            empty_venv = root / "empty"
            empty_venv.mkdir()
            with self.assertRaises(SystemExit) as ctx2:
                MOD.main(str(empty_venv))
            self.assertEqual(
                str(ctx2.exception), f"qwen3_5.py not found under {empty_venv}"
            )

            # lib exists, no python3.* with qwen3_5.py.
            (empty_venv / "lib").mkdir()
            with self.assertRaises(SystemExit) as ctx3:
                MOD.main(str(empty_venv))
            self.assertEqual(
                str(ctx3.exception), f"qwen3_5.py not found under {empty_venv}"
            )

    def test_search_only_models_dir_0300_end_to_end(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o300 directory permissions")
        if not (hasattr(os, "O_PATH") or hasattr(os, "O_SEARCH")):
            self.skipTest("platform lacks O_PATH and O_SEARCH")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, q = _make_venv(root, source=_make_qwen3_5_source())
            models = q.parent
            os.chmod(models, 0o300)
            os.chmod(venv, 0o300)
            real_open = os.open
            root_flags: list[int] = []
            models_flags: list[int] = []

            def spy_open(path, flags, mode=0o777, *, dir_fd=None):
                if dir_fd is None and path == str(venv):
                    root_flags.append(flags)
                elif path == "models" and dir_fd is not None:
                    models_flags.append(flags)
                return real_open(path, flags, mode, dir_fd=dir_fd)

            try:
                buf = io.StringIO()
                with (
                    mock.patch.object(os, "open", side_effect=spy_open),
                    contextlib.redirect_stdout(buf),
                ):
                    MOD.main(str(venv))
                self.assertIn(f"patched: {q}", buf.getvalue())
            finally:
                os.chmod(venv, 0o700)
                os.chmod(models, 0o700)
            self.assertEqual(len(root_flags), 2)
            self.assertEqual(len(models_flags), 2)
            nofollow = getattr(os, "O_NOFOLLOW", 0)
            for fl in (*root_flags, *models_flags):
                self.assertEqual(fl & nofollow, nofollow)
            self.assertIn("_ConvRing", q.read_text(encoding="utf-8"))


class BoundedReadTests(unittest.TestCase):
    def test_missing_symlink_directory_fifo_invalid_utf8_and_bad_path(self):
        with self.assertRaises(SystemExit):
            MOD._read_regular_text("")
        with self.assertRaises(SystemExit):
            MOD._read_regular_text("bad\x00path")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with self.assertRaises(SystemExit):
                MOD._read_regular_text(str(root / "missing.py"))

            real = root / "real.py"
            real.write_text("x = 1\n", encoding="utf-8")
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

            # Simulated EISDIR/ENXIO from os.open and BlockingIOError from os.read.
            for err in (errno.EISDIR, errno.ENXIO):
                with mock.patch.object(
                    os, "open", side_effect=OSError(err, "not regular")
                ):
                    with self.assertRaises(SystemExit) as ctx5:
                        MOD._read_regular_text(str(real))
                    self.assertIn("not a regular file", str(ctx5.exception))

            with mock.patch.object(
                os, "read", side_effect=BlockingIOError(errno.EAGAIN, "again")
            ):
                with self.assertRaises(SystemExit) as ctx6:
                    MOD._read_regular_text(str(real))
                self.assertIn("would block", str(ctx6.exception))

    def test_size_cap_st_size_and_streamed_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            exact = root / "exact.py"
            exact.write_bytes(b"a" * 64)
            self.assertEqual(
                MOD._read_regular_text(str(exact), max_bytes=64), "a" * 64
            )

            big = root / "big.py"
            big.write_bytes(b"a" * 65)
            with mock.patch.object(
                os, "read", side_effect=AssertionError("os.read should not run when st_size exceeds cap")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    MOD._read_regular_text(str(big), max_bytes=64)
            self.assertIn("exceeds maximum size", str(ctx.exception))

            # Simulate growing/virtual file whose st_size reports 0.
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

            real_read = os.read

            def small_chunk_read(fd, n):
                return real_read(fd, min(n, 16))

            with (
                mock.patch.object(os, "fstat", side_effect=zero_size_fstat),
                mock.patch.object(os, "read", side_effect=small_chunk_read),
            ):
                with self.assertRaises(SystemExit) as ctx2:
                    MOD._read_regular_text(str(big), max_bytes=64)
                self.assertIn("exceeds maximum size", str(ctx2.exception))

    def test_crlf_and_cr_normalized_and_patched(self):
        for nl in ("\r\n", "\r"):
            with self.subTest(newline=repr(nl)):
                with tempfile.TemporaryDirectory() as tmp:
                    root = pathlib.Path(tmp)
                    venv, q = _make_venv(root, source=None)
                    q.write_bytes(
                        _make_qwen3_5_source(newline=nl).encode("utf-8")
                    )
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        MOD.main(str(venv))
                    out_text = q.read_text(encoding="utf-8")
                    self.assertNotIn("\r", out_text)
                    self.assertIn("_ConvRing", out_text)
                    ast.parse(out_text)


class AtomicWriteTests(unittest.TestCase):
    def _write_atomic(self, target: pathlib.Path, text: str) -> None:
        dfd = os.open(
            str(target.parent),
            os.O_RDONLY | os.O_DIRECTORY | getattr(os, "O_CLOEXEC", 0),
        )
        try:
            MOD._write_text_atomic_at(
                dfd, target.name, text, display_path=str(target)
            )
        finally:
            os.close(dfd)

    def test_refuses_symlink_directory_fifo_missing_and_invalid_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            dfd = os.open(tmp, os.O_RDONLY | os.O_DIRECTORY)
            try:
                for bad_rel in ("", ".", "..", "sub/file.py", "a\x00b"):
                    with self.assertRaises(SystemExit) as ctx_rel:
                        MOD._write_text_atomic_at(
                            dfd, bad_rel, "x\n", display_path=bad_rel
                        )
                    self.assertIn("must name a file", str(ctx_rel.exception))
            finally:
                os.close(dfd)
            real = root / "real.py"
            real.write_text("orig\n", encoding="utf-8")
            link = root / "link.py"
            link.symlink_to(real)
            with self.assertRaises(SystemExit):
                self._write_atomic(link, "new\n")
            self.assertEqual(real.read_text(encoding="utf-8"), "orig\n")

            sub = root / "sub"
            sub.mkdir()
            with self.assertRaises(SystemExit):
                self._write_atomic(sub, "new\n")

            fifo = root / "fifo"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit):
                self._write_atomic(fifo, "new\n")

            with self.assertRaises(SystemExit):
                self._write_atomic(root / "missing.py", "new\n")

            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                ["fifo", "link.py", "real.py", "sub"],
            )

    def test_preserves_full_imode_handles_short_writes_and_dir_fsync_einval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "qwen3_5.py"
            target.write_text("before\n", encoding="utf-8")
            os.chmod(target, 0o1640)

            real_write = os.write
            write_calls = 0

            def short_write(fd, data):
                nonlocal write_calls
                write_calls += 1
                return real_write(fd, bytes(data)[:7])

            real_fsync = os.fsync
            fsync_calls = 0

            def fsync_with_dir_einval(fd):
                nonlocal fsync_calls
                fsync_calls += 1
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(errno.EINVAL, "dir fsync unsupported")
                return real_fsync(fd)

            real_fchmod = os.fchmod
            seen_fchmod_modes: list[int] = []

            def spy_fchmod(fd, mode):
                seen_fchmod_modes.append(mode)
                return real_fchmod(fd, mode)

            payload = "after content spanning multiple chunks\n" * 4
            with (
                mock.patch.object(os, "write", side_effect=short_write),
                mock.patch.object(
                    os, "fsync", side_effect=fsync_with_dir_einval
                ),
                mock.patch.object(os, "fchmod", side_effect=spy_fchmod),
            ):
                self._write_atomic(target, payload)

            self.assertGreater(write_calls, 5)
            self.assertEqual(fsync_calls, 2)
            self.assertEqual(seen_fchmod_modes, [0o1640])
            self.assertEqual(target.read_text(encoding="utf-8"), payload)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o1640)
            self.assertEqual([p.name for p in root.iterdir()], ["qwen3_5.py"])

    def test_write_error_preserves_original_and_cleans_temp_without_masking(
        self,
    ):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "qwen3_5.py"
            target.write_text("original\n", encoding="utf-8")
            sibling = root / "keep_me.tmp"
            sibling.write_text("keep\n", encoding="utf-8")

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
                    self._write_atomic(target, "replacement payload\n")
            self.assertIn("atomic write failed", str(ctx.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                ["keep_me.tmp", "qwen3_5.py"],
            )

            # Zero-byte write raises cleanly and cleans temp file.
            with mock.patch.object(os, "write", return_value=0):
                with self.assertRaises(SystemExit):
                    self._write_atomic(target, "replacement\n")
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                ["keep_me.tmp", "qwen3_5.py"],
            )

            # Unlink failure during cleanup must not mask original exception.
            with (
                mock.patch.object(
                    os, "fsync", side_effect=RuntimeError("boom")
                ),
                mock.patch.object(
                    os, "unlink", side_effect=OSError(errno.EPERM, "nope")
                ),
            ):
                with self.assertRaises(RuntimeError) as ctx2:
                    self._write_atomic(target, "replacement\n")
            self.assertEqual(str(ctx2.exception), "boom")
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")

    def test_staging_flags_0600_collision_retry_and_close_before_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "qwen3_5.py"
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
                self._write_atomic(target, "after\n")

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
            target = root / "qwen3_5.py"
            target.write_text("original\n", encoding="utf-8")

            with mock.patch.object(
                os, "replace", side_effect=OSError(errno.EACCES, "denied")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    self._write_atomic(target, "new\n")
            self.assertIn("atomic write failed", str(ctx.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual([p.name for p in root.iterdir()], ["qwen3_5.py"])

            real_open = os.open

            def always_exists(path, flags, mode=0o777, *, dir_fd=None):
                if flags & os.O_CREAT:
                    raise FileExistsError("always collides")
                return real_open(path, flags, mode, dir_fd=dir_fd)

            with mock.patch.object(os, "open", side_effect=always_exists):
                with self.assertRaises(SystemExit) as ctx2:
                    self._write_atomic(target, "new\n")
            self.assertIn(
                "could not allocate unique staging file", str(ctx2.exception)
            )
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")

    def test_fchown_before_fchmod_and_best_effort_fchown_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            long_name = ("é" * 120) + ".py"
            target = root / long_name
            target.write_text("before\n", encoding="utf-8")
            os.chmod(target, 0o640)
            st = target.stat()

            events: list[str] = []
            real_fchmod = os.fchmod

            def track_fchown(fd, uid, gid):
                self.assertEqual((uid, gid), (st.st_uid, st.st_gid))
                events.append("fchown")

            def track_fchmod(fd, mode):
                events.append("fchmod")
                return real_fchmod(fd, mode)

            with (
                mock.patch.object(os, "fchown", side_effect=track_fchown),
                mock.patch.object(os, "fchmod", side_effect=track_fchmod),
            ):
                self._write_atomic(target, "after\n")

            self.assertEqual(events, ["fchown", "fchmod"])
            self.assertEqual(target.read_text(encoding="utf-8"), "after\n")
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)

            with mock.patch.object(
                os, "fchown", side_effect=OSError(errno.EPERM, "unsupported")
            ):
                self._write_atomic(target, "after2\n")
            self.assertEqual(target.read_text(encoding="utf-8"), "after2\n")


class CliAndResourceWarningTests(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", str(SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_cli_patched_idempotent_help_and_arg_errors_zero_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, q = _make_venv(
                root, venv_name="venv[test]", source=_make_qwen3_5_source()
            )
            first = self._run_cli(str(venv))
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stderr, "")
            self.assertEqual(first.stdout.strip(), f"patched: {q}")

            second = self._run_cli(str(venv))
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(second.stderr, "")
            self.assertEqual(second.stdout.strip(), f"already patched: {q}")

            # Missing args: clean usage error, no IndexError traceback.
            no_args = self._run_cli()
            self.assertNotEqual(no_args.returncode, 0)
            self.assertIn("usage:", no_args.stderr)
            self.assertNotIn("Traceback", no_args.stderr)
            self.assertNotIn("IndexError", no_args.stderr)

            # Extra args: clean usage error, no traceback.
            extra_args = self._run_cli(str(venv), "extra")
            self.assertNotEqual(extra_args.returncode, 0)
            self.assertIn("usage:", extra_args.stderr)
            self.assertNotIn("Traceback", extra_args.stderr)

            # Help flag: clean exit 0.
            for flag in ("-h", "--help"):
                helped = self._run_cli(flag)
                self.assertEqual(helped.returncode, 0, helped.stderr)
                self.assertEqual(helped.stderr, "")
                self.assertIn("usage:", helped.stdout)

            # Missing venv: clean non-zero exit, no traceback.
            miss = self._run_cli(str(root / "missing_venv"))
            self.assertNotEqual(miss.returncode, 0)
            self.assertIn("qwen3_5.py not found under", miss.stderr)
            self.assertNotIn("Traceback", miss.stderr)


if __name__ == "__main__":
    unittest.main()
