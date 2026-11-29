# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for scripts/patch-mlx-lm-batch-greedy-head.py."""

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
SCRIPT = REPO / "scripts" / "patch-mlx-lm-batch-greedy-head.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "patch_mlx_lm_batch_greedy_head", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module()


def _make_generate_source(
    *,
    prefix: str = "import sys\n",
    include_trailing_class: bool = True,
    trailing_text: str = "",
    newline: str = "\n",
) -> str:
    body = (
        f"{prefix}"
        "def _greedy_head(model):\n"
        f"{MOD.HEAD_OLD}"
        "\n"
        "class GenerationBatch:\n"
        "    def __init__(self, stop_sequences):\n"
        f"{MOD.INIT_OLD}"
        "\n"
        "    def extend(self, batch):\n"
        f"{MOD.EXTEND_OLD}"
        f"{MOD.STEP_OLD}"
        f"{MOD.EVAL_OLD}"
    )
    if include_trailing_class:
        body += "\nclass BatchGenerator:\n    pass\n"
    body += trailing_text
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
    pkg = venv / "lib" / py_dir / "site-packages" / "mlx_lm"
    pkg.mkdir(parents=True, exist_ok=True)
    gen = pkg / "generate.py"
    if source is not None:
        gen.write_text(source, encoding="utf-8")
    return venv, gen


class PatchGenerationBatchSourceTests(unittest.TestCase):
    def test_last_class_in_file_end_minus_one_at_eof(self):
        # EVAL_OLD sits literally at EOF with no later top-level class.
        src = _make_generate_source(include_trailing_class=False)
        status, patched = MOD.patch_generate_source(src, "generate.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        ast.parse(patched)
        self.assertIn(MOD.MARKER, patched)
        self.assertIn(MOD.EVAL_NEW, patched)
        self.assertTrue(patched.endswith(MOD.EVAL_NEW))

    def test_last_class_followed_by_helper_function(self):
        trailing = "\ndef trailing_helper(x):\n    return x + 1\n"
        src = _make_generate_source(
            include_trailing_class=False, trailing_text=trailing
        )
        status, patched = MOD.patch_generate_source(src, "generate.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        ast.parse(patched)
        self.assertTrue(patched.endswith(trailing))

    def test_trailing_class_is_preserved(self):
        src = _make_generate_source(include_trailing_class=True)
        status, patched = MOD.patch_generate_source(src, "generate.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        ast.parse(patched)
        self.assertIn("\nclass BatchGenerator:\n    pass\n", patched)

    def test_import_on_line_one_inserts_import_os(self):
        src = _make_generate_source(prefix="import sys\n")
        status, patched = MOD.patch_generate_source(src, "generate.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        self.assertTrue(patched.startswith("import os\nimport sys\n"))
        ast.parse(patched)

    def test_existing_import_os_on_line_one_not_duplicated(self):
        src = _make_generate_source(prefix="import os\nimport sys\n")
        status, patched = MOD.patch_generate_source(src, "generate.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        self.assertEqual(patched.count("import os"), 1)
        ast.parse(patched)

    def test_docstring_and_future_import_placement(self):
        prefix = (
            '"""Module docs.\n'
            "import fake_in_docstring\n"
            '"""\n'
            "from __future__ import annotations\n"
            "from typing import List, Tuple\n"
        )
        src = _make_generate_source(prefix=prefix)
        status, patched = MOD.patch_generate_source(src, "generate.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        tree = ast.parse(patched)
        self.assertIsInstance(tree.body[0], ast.Expr)
        self.assertIsInstance(tree.body[1], ast.ImportFrom)
        self.assertEqual(tree.body[1].module, "__future__")
        self.assertIsInstance(tree.body[2], ast.Import)
        self.assertEqual(tree.body[2].names[0].name, "os")
        self.assertIn("import fake_in_docstring\n", patched)

    def test_non_lf_line_separators_in_docstring_and_comment(self):
        for sep_name, sep in (("ff", "\x0c"), ("nel", "\x85"), ("ls", "\u2028")):
            for kind, prefix in (
                ("docstring", f'"""Doc line{sep}more."""\nimport sys\n'),
                ("comment", f"# Comment{sep}more\nimport sys\n"),
                (
                    "docstring_future",
                    f'"""Doc{sep}more"""\nfrom __future__ import annotations\nimport sys\n',
                ),
            ):
                with self.subTest(sep=sep_name, kind=kind):
                    src = _make_generate_source(prefix=prefix)
                    status, patched = MOD.patch_generate_source(src, "generate.py")
                    self.assertEqual(status, "patched")
                    assert patched is not None
                    tree = ast.parse(patched)
                    os_lines = [
                        node.lineno
                        for node in tree.body
                        if isinstance(node, ast.Import)
                        and any(
                            a.name == "os" and (a.asname is None or a.asname == "os")
                            for a in node.names
                        )
                    ]
                    bg_lines = [
                        node.lineno
                        for node in tree.body
                        if isinstance(node, ast.Assign)
                        and any(
                            isinstance(t, ast.Name) and t.id == "_BATCH_GREEDY"
                            for t in node.targets
                        )
                    ]
                    self.assertEqual(len(os_lines), 1)
                    self.assertEqual(len(bg_lines), 1)
                    self.assertLess(os_lines[0], bg_lines[0])

    def test_post_patch_os_import_invariant_and_no_private_hostname(self):
        self.assertNotIn("jw16", MOD.HEAD_NEW)
        src = _make_generate_source(prefix="import sys\n")
        with mock.patch.object(MOD, "_ensure_os_import", side_effect=lambda t, *a, **k: t):
            with self.assertRaises(SystemExit) as ctx:
                MOD.patch_generate_source(src, "generate.py")
        self.assertIn("missing top-level import os", str(ctx.exception))

    def test_decorated_first_statement_without_imports(self):
        prefix = "@lambda fn: fn\n"
        src = _make_generate_source(prefix=prefix)
        status, patched = MOD.patch_generate_source(src, "generate.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        self.assertTrue(patched.startswith("import os\n@lambda fn: fn\n"))
        ast.parse(patched)

    def test_aliased_or_late_import_os_still_adds_top_level_os(self):
        src_alias = _make_generate_source(prefix="import os as _os\n")
        _, patched_alias = MOD.patch_generate_source(src_alias, "generate.py")
        assert patched_alias is not None
        self.assertTrue(patched_alias.startswith("import os\nimport os as _os\n"))

        src_late = _make_generate_source(
            prefix="", trailing_text="\nimport os\n"
        )
        _, patched_late = MOD.patch_generate_source(src_late, "generate.py")
        assert patched_late is not None
        self.assertTrue(patched_late.startswith("import os\n"))

    def test_duplicate_or_indented_generation_batch_rejected(self):
        src = _make_generate_source() + "\nclass GenerationBatch:\n    pass\n"
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_generate_source(src, "generate.py")
        self.assertIn("ambiguous GenerationBatch", str(ctx.exception))

        indented = (
            "def _greedy_head(model):\n"
            f"{MOD.HEAD_OLD}"
            "def wrap():\n"
            "    class GenerationBatch:\n"
            "        pass\n"
        )
        with self.assertRaises(SystemExit) as ctx2:
            MOD.patch_generate_source(indented, "generate.py")
        self.assertIn("unrecognized GenerationBatch in ", str(ctx2.exception))

    def test_missing_greedy_head_and_mismatch_and_syntax_error(self):
        no_head = "class GenerationBatch:\n    pass\n"
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_generate_source(no_head, "generate.py")
        self.assertIn("lacks _greedy_head", str(ctx.exception))

        bad_syntax = (
            "def _greedy_head(model):\n"
            "    return (\n"
            "class GenerationBatch:\n"
            "    pass\n"
        )
        with self.assertRaises(SystemExit) as ctx2:
            MOD.patch_generate_source(bad_syntax, "generate.py")
        self.assertIn("invalid Python syntax", str(ctx2.exception))

        bad_head = _make_generate_source().replace("group_size=64", "group_size=32")
        with self.assertRaises(SystemExit) as ctx3:
            MOD.patch_generate_source(bad_head, "generate.py")
        self.assertIn("unrecognized _greedy_head", str(ctx3.exception))

        dup_head = _make_generate_source(
            prefix=f"import sys\ndef _other():\n{MOD.HEAD_OLD}\n"
        )
        with self.assertRaises(SystemExit) as ctx3b:
            MOD.patch_generate_source(dup_head, "generate.py")
        self.assertIn("unrecognized _greedy_head", str(ctx3b.exception))

        bad_body = _make_generate_source().replace("inputs.tolist()", "inputs.list()")
        with self.assertRaises(SystemExit) as ctx4:
            MOD.patch_generate_source(bad_body, "generate.py")
        self.assertIn("unrecognized GenerationBatch content", str(ctx4.exception))

        dup_body = _make_generate_source(
            include_trailing_class=False,
            trailing_text=f"    def _extra(self, inputs):\n{MOD.EVAL_OLD}",
        )
        with self.assertRaises(SystemExit) as ctx4b:
            MOD.patch_generate_source(dup_body, "generate.py")
        self.assertIn("unrecognized GenerationBatch content", str(ctx4b.exception))


class VenvDiscoveryTests(unittest.TestCase):
    def test_glob_metacharacter_venv_paths_do_not_inject_or_miss(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Create decoy directories that glob expansion would match if unescaped.
            _, decoy_gen = _make_venv(
                root, venv_name="venv1", source=_make_generate_source()
            )
            decoy_before = decoy_gen.read_text(encoding="utf-8")

            venv, gen = _make_venv(
                root,
                venv_name="venv[1]",
                source=_make_generate_source(include_trailing_class=False),
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([str(venv)])
            self.assertEqual(rc, 0)
            self.assertIn("patched:", buf.getvalue())
            self.assertIn(MOD.MARKER, gen.read_text(encoding="utf-8"))
            self.assertEqual(decoy_gen.read_text(encoding="utf-8"), decoy_before)

            # Star and question-mark literal venv names also resolve literally.
            star_venv, star_gen = _make_venv(
                root, venv_name="venv*", source=_make_generate_source()
            )
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                self.assertEqual(MOD.main([str(star_venv)]), 0)
            self.assertIn(MOD.MARKER, star_gen.read_text(encoding="utf-8"))

            # Non-existent glob pattern must NOT match decoy venv1.
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(root / "venv?")])
            self.assertIn("mlx_lm not found", str(ctx.exception))

    def test_deterministic_sorted_python3_selection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv = root / "v"
            _make_venv(root, venv_name="v", py_dir="python3.14", source="")
            _make_venv(root, venv_name="v", py_dir="python3.9", source="")
            _make_venv(root, venv_name="v", py_dir="python3.11", source="")
            _make_venv(root, venv_name="v", py_dir="python3.14t", source="")
            _make_venv(root, venv_name="v", py_dir="python3", source="")
            # A regular file named mlx_lm must be ignored.
            file_site = venv / "lib" / "python3.10" / "site-packages"
            file_site.mkdir(parents=True)
            (file_site / "mlx_lm").write_text("not a dir\n", encoding="utf-8")
            found = MOD._find_mlx_lm_dirs(str(venv))
            self.assertEqual(
                [pathlib.Path(p).parts[-3] for p in found],
                ["python3", "python3.9", "python3.11", "python3.14", "python3.14t"],
            )

    def test_invalid_venv_and_extra_args(self):
        with self.assertRaises(SystemExit) as ctx:
            MOD.main(["a", "b"])
        self.assertIn("usage:", str(ctx.exception))
        with self.assertRaises(SystemExit):
            MOD._find_mlx_lm_dirs("")
        with self.assertRaises(SystemExit):
            MOD._find_mlx_lm_dirs("bad\x00path")


class BoundedReadTests(unittest.TestCase):
    def test_missing_symlink_directory_fifo_invalid_utf8_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Missing
            with self.assertRaises(SystemExit):
                MOD._read_regular_text(str(root / "missing.py"))

            # Symlink
            real = root / "real.py"
            real.write_text("x = 1\n", encoding="utf-8")
            link = root / "link.py"
            link.symlink_to(real)
            with self.assertRaises(SystemExit) as ctx:
                MOD._read_regular_text(str(link))
            self.assertIn("symlink", str(ctx.exception))

            # Directory
            sub = root / "adir"
            sub.mkdir()
            with self.assertRaises(SystemExit) as ctx2:
                MOD._read_regular_text(str(sub))
            self.assertIn("not a regular file", str(ctx2.exception))

            # FIFO (non-blocking)
            fifo = root / "pipe.py"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit) as ctx3:
                MOD._read_regular_text(str(fifo))
            self.assertIn("not a regular file", str(ctx3.exception))

            # Invalid UTF-8
            bad = root / "bad.py"
            bad.write_bytes(b"\xff\xfe\x80\n")
            with self.assertRaises(SystemExit) as ctx4:
                MOD._read_regular_text(str(bad))
            self.assertIn("invalid UTF-8", str(ctx4.exception))

    def test_size_cap_st_size_and_streamed_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            exact = root / "exact.py"
            exact.write_bytes(b"a" * 64)
            self.assertEqual(MOD._read_regular_text(str(exact), max_bytes=64), "a" * 64)

            big = root / "big.py"
            big.write_bytes(b"a" * 65)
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

    def test_crlf_source_normalized_and_patched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, gen = _make_venv(root, source=None)
            gen.write_bytes(
                _make_generate_source(
                    include_trailing_class=False, newline="\r\n"
                ).encode("utf-8")
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([str(venv)])
            self.assertEqual(rc, 0)
            out_text = gen.read_text(encoding="utf-8")
            self.assertNotIn("\r", out_text)
            self.assertIn(MOD.MARKER, out_text)
            ast.parse(out_text)


class AtomicWriteTests(unittest.TestCase):
    def test_refuses_symlink_directory_fifo_and_missing_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            real = root / "real.py"
            real.write_text("orig\n", encoding="utf-8")
            link = root / "link.py"
            link.symlink_to(real)
            with self.assertRaises(SystemExit):
                MOD._write_text_atomic(str(link), "new\n")
            self.assertEqual(real.read_text(encoding="utf-8"), "orig\n")

            sub = root / "sub"
            sub.mkdir()
            with self.assertRaises(SystemExit):
                MOD._write_text_atomic(str(sub), "new\n")

            fifo = root / "fifo"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit):
                MOD._write_text_atomic(str(fifo), "new\n")

            with self.assertRaises(SystemExit):
                MOD._write_text_atomic(str(root / "missing.py"), "new\n")

            # No stray temp files created in any refusal case.
            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                ["fifo", "link.py", "real.py", "sub"],
            )

    def test_preserves_mode_handles_short_writes_and_dir_fsync_einval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "generate.py"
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
                MOD._write_text_atomic(str(target), payload)

            self.assertGreater(write_calls, 5)
            self.assertEqual(fsync_calls, 2)
            self.assertEqual(target.read_text(encoding="utf-8"), payload)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
            self.assertEqual([p.name for p in root.iterdir()], ["generate.py"])

    def test_write_error_preserves_original_and_cleans_temp_without_masking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "generate.py"
            target.write_text("original\n", encoding="utf-8")

            # Partial write then ENOSPC -> SystemExit, original preserved, temp removed.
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
                    MOD._write_text_atomic(str(target), "replacement payload\n")
            self.assertIn("atomic write failed", str(ctx.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual([p.name for p in root.iterdir()], ["generate.py"])

            # Zero-byte write raises cleanly and cleans temp file.
            with mock.patch.object(os, "write", return_value=0):
                with self.assertRaises(SystemExit):
                    MOD._write_text_atomic(str(target), "replacement\n")
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual([p.name for p in root.iterdir()], ["generate.py"])

            # Unlink failure during cleanup must not mask the original exception.
            with (
                mock.patch.object(os, "fsync", side_effect=RuntimeError("boom")),
                mock.patch.object(os, "unlink", side_effect=OSError(errno.EPERM, "nope")),
            ):
                with self.assertRaises(RuntimeError) as ctx2:
                    MOD._write_text_atomic(str(target), "replacement\n")
            self.assertEqual(str(ctx2.exception), "boom")
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")

    def test_staging_file_uses_0600_and_retries_on_file_exists(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "generate.py"
            target.write_text("before\n", encoding="utf-8")
            os.chmod(target, 0o644)

            real_open = os.open
            real_close = os.close
            real_replace = os.replace
            seen_modes: list[int] = []
            seen_flags: list[int] = []
            events: list[str] = []
            staging_fd: list[int] = []
            attempts = 0

            def open_with_collision(path, flags, mode=0o777, *, dir_fd=None):
                nonlocal attempts
                if flags & os.O_CREAT:
                    attempts += 1
                    seen_modes.append(mode)
                    seen_flags.append(flags)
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
                MOD._write_text_atomic(str(target), "after\n")

            self.assertEqual(attempts, 2)
            self.assertEqual(seen_modes, [0o600, 0o600])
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
            target = root / "generate.py"
            target.write_text("original\n", encoding="utf-8")

            with mock.patch.object(
                os, "replace", side_effect=OSError(errno.EACCES, "denied")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    MOD._write_text_atomic(str(target), "new\n")
            self.assertIn("atomic write failed", str(ctx.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual([p.name for p in root.iterdir()], ["generate.py"])

            real_open = os.open

            def always_exists(path, flags, mode=0o777, *, dir_fd=None):
                if flags & os.O_CREAT:
                    raise FileExistsError("always collides")
                return real_open(path, flags, mode, dir_fd=dir_fd)

            with mock.patch.object(os, "open", side_effect=always_exists):
                with self.assertRaises(SystemExit) as ctx2:
                    MOD._write_text_atomic(str(target), "new\n")
            self.assertIn("could not allocate unique staging file", str(ctx2.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")

    def test_search_only_parent_dir_0300_atomic_write(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o300 directory permissions")
        if not (hasattr(os, "O_PATH") or hasattr(os, "O_SEARCH")):
            self.skipTest("platform lacks O_PATH and O_SEARCH")
        with tempfile.TemporaryDirectory() as tmp:
            parent = pathlib.Path(tmp) / "wx_only"
            parent.mkdir()
            target = parent / "generate.py"
            target.write_text("before\n", encoding="utf-8")
            os.chmod(parent, 0o300)
            try:
                MOD._write_text_atomic(str(target), "after\n")
            finally:
                os.chmod(parent, 0o700)
            self.assertEqual(target.read_text(encoding="utf-8"), "after\n")

    def test_long_multibyte_filename_and_root_fchown_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # 120 2-byte UTF-8 chars = 240 bytes (+ ".py" = 243 bytes <= NAME_MAX 255).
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
                mock.patch.object(os, "geteuid", return_value=0),
                mock.patch.object(os, "fchown", side_effect=fake_fchown),
                mock.patch.object(os, "fchmod", side_effect=track_fchmod),
            ):
                MOD._write_text_atomic(str(target), "after\n")

            self.assertEqual(events, ["fchown", "fchmod"])
            self.assertEqual(target.read_text(encoding="utf-8"), "after\n")
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)

            # Best-effort fchown OSError under root must not fail the atomic write.
            with (
                mock.patch.object(os, "geteuid", return_value=0),
                mock.patch.object(
                    os, "fchown", side_effect=OSError(errno.EPERM, "unsupported")
                ),
            ):
                MOD._write_text_atomic(str(target), "after2\n")
            self.assertEqual(target.read_text(encoding="utf-8"), "after2\n")


class CliFlowsAndResourceWarningTests(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", str(SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=30,
        )

    def test_patched_idempotent_and_031_skip_with_zero_resource_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, gen = _make_venv(
                root,
                venv_name="venv[test]",
                source=_make_generate_source(include_trailing_class=False),
            )
            # First run patches cleanly.
            first = self._run_cli(str(venv))
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stderr, "")
            self.assertIn(f"patched: {gen}", first.stdout)

            # Second run is idempotent.
            second = self._run_cli(str(venv))
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(second.stderr, "")
            self.assertIn(f"already patched: {gen}", second.stdout)

            # 0.31-line generate.py (no GenerationBatch) exits 0 without touching file.
            venv031, gen031 = _make_venv(
                root,
                venv_name="venv031",
                source="# mlx-lm 0.31 line\nx = 1\n",
            )
            skip = self._run_cli(str(venv031))
            self.assertEqual(skip.returncode, 0, skip.stderr)
            self.assertEqual(skip.stderr, "")
            self.assertIn(
                f"no GenerationBatch (mlx-lm 0.31 line); nothing to patch: {gen031}",
                skip.stdout,
            )
            self.assertEqual(
                gen031.read_text(encoding="utf-8"), "# mlx-lm 0.31 line\nx = 1\n"
            )

            # Missing mlx_lm exits non-zero cleanly.
            miss = self._run_cli(str(root / "missing_venv"))
            self.assertNotEqual(miss.returncode, 0)
            self.assertIn("mlx_lm not found under", miss.stderr)
            self.assertNotIn("Traceback", miss.stderr)


if __name__ == "__main__":
    unittest.main()
