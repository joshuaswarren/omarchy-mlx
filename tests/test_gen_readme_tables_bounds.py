"""Bounded regular-file I/O, TSV validation, and atomic dir_fd writes for scripts/gen_readme_tables.py."""

from __future__ import annotations

import contextlib
import errno
import io
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import gen_readme_tables as grt  # noqa: E402

SCRIPT = SCRIPTS_DIR / "gen_readme_tables.py"

HEADER = (
    "chip\tmodel\tmetric\tlinux\tmacos\tgovernor\tdriver_name\tdriver_commit\twheel_commit\truns\t"
    "start_load_max\tane_busy\tcontrol_spread_pct\tp_spread_pct\tnoisy\tinterleaved\tdate\tcaption\t"
    "pv_decode\tpv_prefill"
)
README_MARKED = (
    "# omarchy-mlx\n\n## How close to macOS\n\n<!-- BEGIN GENERATED: bench-main -->\nold\n"
    "<!-- END GENERATED: bench-main -->\n\nafter\n"
)
BENCHMARKS = "# How close to macOS\n"


def _make_row(**overrides: str) -> str:
    row = {
        "chip": "M1 Max (G13C)",
        "model": "gemma-4-26B-A4B",
        "metric": "decode",
        "linux": "17.5",
        "macos": "20.0",
        "governor": "performance (filler off)",
        "driver_name": "package",
        "driver_commit": "69bde15340",
        "wheel_commit": "18059c80",
        "runs": "2",
        "start_load_max": "",
        "ane_busy": "",
        "control_spread_pct": "",
        "p_spread_pct": "",
        "noisy": "",
        "interleaved": "",
        "date": "",
        "caption": "",
        "pv_decode": "",
        "pv_prefill": "",
    }
    row.update(overrides)
    cols = HEADER.split("\t")
    return "\t".join(row[c] for c in cols) + "\n"


def _run_cli(tsv: str, readme: str, benchmarks: str, *extra: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), tsv, "--readme", readme, "--benchmarks", benchmarks, *extra],
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
    )


class ReadRegularTextBoundsTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)

    def test_exact_limit_succeeds_and_limit_plus_one_fails(self):
        p = self.tmp / "exact.txt"
        p.write_bytes(b"a" * 16)
        self.assertEqual(grt._read_regular_text(p, max_bytes=16), "a" * 16)
        with mock.patch("os.read", side_effect=AssertionError("os.read should not run after st_size rejection")):
            with self.assertRaises(SystemExit) as cm:
                grt._read_regular_text(p, max_bytes=15)
        self.assertIn("exceeds 15 bytes", str(cm.exception))

    def test_read_open_flags_include_nonblock_cloexec_nofollow_noctty(self):
        p = self.tmp / "flags.txt"
        p.write_text("ok", encoding="utf-8")
        real_open = os.open
        seen_flags: list[int] = []

        def spy_open(path, flags, *args, **kwargs):
            seen_flags.append(flags)
            return real_open(path, flags, *args, **kwargs)

        with mock.patch("os.open", side_effect=spy_open):
            self.assertEqual(grt._read_regular_text(p, max_bytes=64), "ok")
        self.assertEqual(len(seen_flags), 1)
        expected = (
            getattr(os, "O_NONBLOCK", 0)
            | getattr(os, "O_CLOEXEC", 0)
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_NOCTTY", 0)
        )
        self.assertEqual(seen_flags[0] & expected, expected)

    def test_zero_byte_limit_allows_empty_and_rejects_one_byte(self):
        empty = self.tmp / "empty.txt"
        empty.write_bytes(b"")
        self.assertEqual(grt._read_regular_text(empty, max_bytes=0), "")
        one = self.tmp / "one.txt"
        one.write_bytes(b"x")
        with self.assertRaises(SystemExit) as cm:
            grt._read_regular_text(one, max_bytes=0)
        self.assertIn("exceeds 0 bytes", str(cm.exception))

    def test_streamed_limit_enforced_when_st_size_underreports(self):
        p = self.tmp / "growing.txt"
        p.write_bytes(b"0123456789ABCDEF")
        real_fstat = os.fstat

        def fake_fstat(fd: int):
            st = real_fstat(fd)
            return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                                   st.st_uid, st.st_gid, 0, st.st_atime, st.st_mtime, st.st_ctime))

        with mock.patch("os.fstat", side_effect=fake_fstat):
            self.assertEqual(grt._read_regular_text(p, max_bytes=16), "0123456789ABCDEF")
            with self.assertRaises(SystemExit) as cm:
                grt._read_regular_text(p, max_bytes=15)
            self.assertIn("exceeds 15 bytes", str(cm.exception))

    def test_rejects_missing_symlink_dangling_dir_fifo_devnull_and_bad_utf8(self):
        real = self.tmp / "real.txt"
        real.write_text("ok\n", encoding="utf-8")

        with self.assertRaises(SystemExit) as cm:
            grt._read_regular_text(self.tmp / "missing.txt", max_bytes=64)
        self.assertIn("does not exist", str(cm.exception))

        live_link = self.tmp / "live.link"
        live_link.symlink_to(real)
        with self.assertRaises(SystemExit) as cm:
            grt._read_regular_text(live_link, max_bytes=64)
        self.assertIn("symlink", str(cm.exception))

        dangling = self.tmp / "dangling.link"
        dangling.symlink_to(self.tmp / "nowhere")
        with self.assertRaises(SystemExit) as cm:
            grt._read_regular_text(dangling, max_bytes=64)
        self.assertIn("symlink", str(cm.exception))

        subdir = self.tmp / "subdir"
        subdir.mkdir()
        with self.assertRaises(SystemExit) as cm:
            grt._read_regular_text(subdir, max_bytes=64)
        self.assertIn("non-regular", str(cm.exception))

        dir_link = self.tmp / "dir.link"
        dir_link.symlink_to(subdir)
        with mock.patch("os.open", side_effect=AssertionError("os.open should not run on trailing slash")):
            with self.assertRaises(SystemExit) as cm:
                grt._read_regular_text(f"{dir_link}/", max_bytes=64)
        self.assertIn("directory path", str(cm.exception))

        fifo = self.tmp / "pipe.fifo"
        os.mkfifo(fifo)
        with self.assertRaises(SystemExit) as cm:
            grt._read_regular_text(fifo, max_bytes=64)
        self.assertIn("FIFO", str(cm.exception))

        if Path("/dev/null").exists():
            with self.assertRaises(SystemExit) as cm:
                grt._read_regular_text("/dev/null", max_bytes=64)
            self.assertIn("non-regular", str(cm.exception))

        bad_utf8 = self.tmp / "bad.bin"
        bad_utf8.write_bytes(b"ok\xff\xfe\n")
        with self.assertRaises(SystemExit) as cm:
            grt._read_regular_text(bad_utf8, max_bytes=64)
        self.assertIn("invalid UTF-8", str(cm.exception))

    def test_unreadable_file_raises_clean_system_exit(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o000 read permissions")
        secret = self.tmp / "unreadable.txt"
        secret.write_text("hi\n", encoding="utf-8")
        secret.chmod(0o000)
        self.addCleanup(lambda: secret.chmod(0o600))
        with self.assertRaises(SystemExit) as cm:
            grt._read_regular_text(secret, max_bytes=64)
        self.assertIn("cannot open", str(cm.exception))

    def test_invalid_path_and_invalid_max_bytes(self):
        for bad_path in ("", "foo\x00bar", 123):
            with self.assertRaises(SystemExit):
                grt._read_regular_text(bad_path, max_bytes=64)  # type: ignore[arg-type]
        for bad_limit in (-1, True, False, "10"):
            with self.assertRaises(ValueError):
                grt._read_regular_text(self.tmp / "x", max_bytes=bad_limit)  # type: ignore[arg-type]

    def test_eintr_retry_and_blocking_io_handling(self):
        p = self.tmp / "hello.txt"
        p.write_text("hello", encoding="utf-8")
        real_read = os.read
        calls = {"n": 0}

        def flaky_read(fd: int, n: int) -> bytes:
            calls["n"] += 1
            if calls["n"] == 1:
                raise InterruptedError(errno.EINTR, "interrupted")
            return real_read(fd, n)

        with mock.patch("os.read", side_effect=flaky_read):
            self.assertEqual(grt._read_regular_text(p, max_bytes=64), "hello")
        self.assertGreaterEqual(calls["n"], 2)

        with mock.patch("os.read", side_effect=BlockingIOError(errno.EAGAIN, "would block")):
            with self.assertRaises(SystemExit) as cm:
                grt._read_regular_text(p, max_bytes=64)
            self.assertIn("would block", str(cm.exception))

    def test_close_failure_preserves_active_error_and_wraps_standalone_error(self):
        p = self.tmp / "close_err.txt"
        p.write_text("hello", encoding="utf-8")
        real_close = os.close

        def fail_close(fd: int):
            real_close(fd)
            raise OSError(errno.EIO, "close failed")

        with (
            mock.patch("os.fstat", side_effect=OSError(errno.EACCES, "stat denied")),
            mock.patch("os.close", side_effect=fail_close),
        ):
            with self.assertRaises(SystemExit) as cm:
                grt._read_regular_text(p, max_bytes=64)
            self.assertIn("cannot stat", str(cm.exception))
            self.assertNotIn("close failed", str(cm.exception))

        with mock.patch("os.close", side_effect=fail_close):
            with self.assertRaises(SystemExit) as cm:
                grt._read_regular_text(p, max_bytes=64)
            self.assertIn(str(p), str(cm.exception))
            self.assertIn("cannot close file", str(cm.exception))


class LoadRowsValidationTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)

    def test_rejects_empty_tsv_and_whitespace_only_header(self):
        for name, content in (("zero.tsv", ""), ("blank.tsv", "\n\n"), ("spaces.tsv", "  \t  \n")):
            p = self.tmp / name
            p.write_text(content, encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                grt.load_rows(p)
            self.assertIn("empty TSV", str(cm.exception))

    def test_rejects_empty_duplicate_and_missing_required_headers(self):
        cases = [
            ("empty_col.tsv", "chip\t\tmodel\tmetric\n", "empty header column"),
            ("trailing_tab.tsv", "chip\tmodel\tmetric\t\n", "empty header column"),
            ("dup.tsv", "chip\tmodel\tmetric\tchip\n", "duplicate header columns: chip"),
            ("dup_order.tsv", "chip\tmodel\tmetric\tmodel\tchip\tmodel\n", "duplicate header columns: model, chip"),
            ("no_chip.tsv", "model\tmetric\tlinux\n", "missing required header columns: chip"),
            ("no_model.tsv", "chip\tmetric\tlinux\n", "missing required header columns: model"),
            ("no_metric.tsv", "chip\tmodel\tlinux\n", "missing required header columns: metric"),
        ]
        for name, content, expected in cases:
            p = self.tmp / name
            p.write_text(content, encoding="utf-8")
            with self.assertRaises(SystemExit) as cm:
                grt.load_rows(p)
            self.assertIn(expected, str(cm.exception), name)

    def test_minimal_required_header_and_crlf_parse_cleanly(self):
        p = self.tmp / "crlf.tsv"
        p.write_bytes(b"chip\tmodel\tmetric\tlinux\r\nM1 Max (G13C)\tfoo\tdecode\t12.5\r\n")
        rows = grt.load_rows(p)
        self.assertEqual(rows, [{"chip": "M1 Max (G13C)", "model": "foo", "metric": "decode", "linux": "12.5"}])

    def test_rejects_non_finite_values_in_all_numeric_columns(self):
        bad_values = ("nan", "NaN", "-nan", "inf", "+inf", "-inf", "Infinity", "-Infinity", "1e309")
        for col in grt.NUMERIC_COLUMNS:
            for val in bad_values:
                p = self.tmp / f"nonfinite_{col}.tsv"
                p.write_text(HEADER + "\n" + _make_row(**{col: val}), encoding="utf-8")
                with self.assertRaises(SystemExit) as cm:
                    grt.load_rows(p)
                msg = str(cm.exception)
                self.assertIn(f"column {col} is not finite: {val}", msg)

    def test_tsv_size_cap_enforced(self):
        p = self.tmp / "big.tsv"
        p.write_text(HEADER + "\n" + _make_row(), encoding="utf-8")
        with mock.patch.object(grt, "MAX_TSV_BYTES", 32):
            with self.assertRaises(SystemExit) as cm:
                grt.load_rows(p)
            self.assertIn("exceeds 32 bytes", str(cm.exception))


class WriteTextAtomicTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)

    def test_replaces_atomically_preserves_mode_and_leaves_no_tmp(self):
        target = self.tmp / "README.md"
        target.write_text("old\n", encoding="utf-8")
        target.chmod(0o640)
        old_ino = target.stat().st_ino

        grt.write_text_atomic(target, "new content\n")

        self.assertEqual(target.read_text(encoding="utf-8"), "new content\n")
        st = target.stat()
        self.assertEqual(stat.S_IMODE(st.st_mode), 0o640)
        self.assertNotEqual(st.st_ino, old_ino)
        self.assertEqual(list(self.tmp.glob(".gen_readme_tables.*.tmp")), [])

    def test_new_file_created_with_0600_mode(self):
        target = self.tmp / "fresh.md"
        grt.write_text_atomic(target, "fresh\n")
        self.assertEqual(target.read_text(encoding="utf-8"), "fresh\n")
        self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)

    def test_refuses_symlink_dir_fifo_and_invalid_targets(self):
        real = self.tmp / "real.md"
        real.write_text("original\n", encoding="utf-8")

        live_link = self.tmp / "link.md"
        live_link.symlink_to(real)
        with self.assertRaises(SystemExit) as cm:
            grt.write_text_atomic(live_link, "overwrite\n")
        self.assertIn("symlink", str(cm.exception))
        self.assertEqual(real.read_text(encoding="utf-8"), "original\n")

        dangling = self.tmp / "dangling.md"
        dangling.symlink_to(self.tmp / "target_missing.md")
        with self.assertRaises(SystemExit) as cm:
            grt.write_text_atomic(dangling, "overwrite\n")
        self.assertIn("symlink", str(cm.exception))
        self.assertFalse((self.tmp / "target_missing.md").exists())

        subdir = self.tmp / "adir"
        subdir.mkdir()
        with self.assertRaises(SystemExit) as cm:
            grt.write_text_atomic(subdir, "overwrite\n")
        self.assertIn("directory", str(cm.exception))

        fifo = self.tmp / "out.fifo"
        os.mkfifo(fifo)
        with self.assertRaises(SystemExit) as cm:
            grt.write_text_atomic(fifo, "overwrite\n")
        self.assertIn("FIFO", str(cm.exception))

        for bad in ("", ".", "..", f"{subdir}/", f"{self.tmp}/..", "bad\x00name"):
            with self.assertRaises(SystemExit):
                grt.write_text_atomic(bad, "x\n")

        with self.assertRaises(SystemExit) as cm:
            grt.write_text_atomic(real / "child.md", "x\n")
        self.assertIn("parent directory", str(cm.exception))

        self.assertEqual(list(self.tmp.glob(".gen_readme_tables.*.tmp")), [])

    def test_unencodable_text_fails_before_creating_tmp(self):
        target = self.tmp / "surrogate.md"
        target.write_text("keep\n", encoding="utf-8")
        with self.assertRaises(SystemExit) as cm:
            grt.write_text_atomic(target, "bad\ud800text")
        self.assertIn("cannot encode", str(cm.exception))
        self.assertEqual(target.read_text(encoding="utf-8"), "keep\n")
        self.assertEqual(list(self.tmp.glob(".gen_readme_tables.*.tmp")), [])

    def test_short_write_loop_eintr_collision_retry_and_order_of_ops(self):
        target = self.tmp / "order.md"
        target.write_text("old\n", encoding="utf-8")
        target.chmod(0o644)

        events: list[str] = []
        real_open = os.open
        real_write = os.write
        real_fsync = os.fsync
        real_close = os.close
        real_replace = os.replace
        tmp_open_calls = {"n": 0}
        staged_fd = {"fd": None}
        write_calls = {"n": 0}

        def spy_open(path, flags, mode=0o777, *, dir_fd=None):
            if dir_fd is None and str(path) == str(self.tmp):
                expected_dir_flags = (
                    getattr(os, "O_DIRECTORY", 0)
                    | getattr(os, "O_NONBLOCK", 0)
                    | getattr(os, "O_CLOEXEC", 0)
                )
                self.assertEqual(flags & expected_dir_flags, expected_dir_flags)
            if dir_fd is not None and isinstance(path, str) and path.startswith(".gen_readme_tables."):
                self.assertTrue(flags & os.O_CREAT)
                self.assertTrue(flags & os.O_EXCL)
                self.assertTrue(flags & getattr(os, "O_NOFOLLOW", 0))
                self.assertTrue(flags & getattr(os, "O_CLOEXEC", 0))
                self.assertEqual(mode, 0o600)
                tmp_open_calls["n"] += 1
                if tmp_open_calls["n"] == 1:
                    raise FileExistsError(errno.EEXIST, "exists")
                fd = real_open(path, flags, mode, dir_fd=dir_fd)
                staged_fd["fd"] = fd
                return fd
            return real_open(path, flags, mode, dir_fd=dir_fd)

        def spy_write(fd, data):
            if fd == staged_fd["fd"]:
                write_calls["n"] += 1
                if write_calls["n"] == 1:
                    raise InterruptedError(errno.EINTR, "interrupted")
                chunk = bytes(data)[:3]
                return real_write(fd, chunk)
            return real_write(fd, data)

        def spy_fsync(fd):
            if fd == staged_fd["fd"]:
                events.append("fsync_file")
                return real_fsync(fd)
            events.append("fsync_dir")
            raise OSError(errno.EINVAL, "dir fsync unsupported")

        def spy_close(fd):
            if fd == staged_fd["fd"]:
                events.append("close_file")
            return real_close(fd)

        def spy_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
            self.assertIsNotNone(src_dir_fd)
            self.assertEqual(src_dir_fd, dst_dir_fd)
            events.append("replace")
            return real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

        with (
            mock.patch("os.open", side_effect=spy_open),
            mock.patch("os.write", side_effect=spy_write),
            mock.patch("os.fsync", side_effect=spy_fsync),
            mock.patch("os.close", side_effect=spy_close),
            mock.patch("os.replace", side_effect=spy_replace),
        ):
            grt.write_text_atomic(target, "abcdefghij")

        self.assertEqual(target.read_text(encoding="utf-8"), "abcdefghij")
        self.assertEqual(tmp_open_calls["n"], 2)
        self.assertEqual(events, ["fsync_file", "close_file", "replace", "fsync_dir"])

    def test_zero_write_and_cleanup_error_do_not_mask_original_exception(self):
        target = self.tmp / "fail.md"
        target.write_text("keep\n", encoding="utf-8")
        unrelated_tmp = self.tmp / ".gen_readme_tables.unrelated.tmp"
        unrelated_tmp.write_text("other\n", encoding="utf-8")

        with mock.patch("os.write", return_value=0):
            with self.assertRaises(SystemExit) as cm:
                grt.write_text_atomic(target, "new\n")
            self.assertIn("short write", str(cm.exception))
        self.assertEqual(target.read_text(encoding="utf-8"), "keep\n")
        self.assertTrue(unrelated_tmp.exists())
        self.assertEqual(
            [p.name for p in self.tmp.glob(".gen_readme_tables.*.tmp")],
            [unrelated_tmp.name],
        )

        # Unlink failure must not mask the original OSError or non-OSError.
        with (
            mock.patch("os.replace", side_effect=OSError(errno.EIO, "disk failure")),
            mock.patch("os.unlink", side_effect=OSError(errno.EPERM, "unlink blocked")),
        ):
            with self.assertRaises(SystemExit) as cm:
                grt.write_text_atomic(target, "new\n")
            self.assertIn("disk failure", str(cm.exception))
            self.assertNotIn("unlink blocked", str(cm.exception))

        with (
            mock.patch("os.fsync", side_effect=RuntimeError("boom")),
            mock.patch("os.unlink", side_effect=OSError(errno.EPERM, "unlink blocked")),
        ):
            with self.assertRaises(RuntimeError) as cm:
                grt.write_text_atomic(target, "new\n")
            self.assertEqual(str(cm.exception), "boom")

    def test_exhausting_temp_name_attempts_fails_cleanly(self):
        target = self.tmp / "exhaust.md"
        target.write_text("keep\n", encoding="utf-8")
        real_open = os.open

        def always_exists(path, flags, mode=0o777, *, dir_fd=None):
            if dir_fd is not None and (flags & os.O_CREAT):
                raise FileExistsError(errno.EEXIST, "exists")
            return real_open(path, flags, mode, dir_fd=dir_fd)

        with mock.patch("os.open", side_effect=always_exists):
            with self.assertRaises(SystemExit) as cm:
                grt.write_text_atomic(target, "new\n")
            self.assertIn("unique temporary file", str(cm.exception))
        self.assertEqual(target.read_text(encoding="utf-8"), "keep\n")

    def test_dir_fd_close_failure_preserves_active_error_and_wraps_standalone_error(self):
        target = self.tmp / "dir_close.md"
        target.write_text("keep\n", encoding="utf-8")
        real_open = os.open
        real_close = os.close
        dir_fds: set[int] = set()

        def track_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            if kwargs.get("dir_fd") is None and str(path) == str(self.tmp):
                dir_fds.add(fd)
            return fd

        def fail_dir_close(fd: int):
            real_close(fd)
            if fd in dir_fds:
                dir_fds.discard(fd)
                raise OSError(errno.EIO, "dir close failed")

        with (
            mock.patch("os.open", side_effect=track_open),
            mock.patch("os.lstat", side_effect=OSError(errno.EACCES, "lstat denied")),
            mock.patch("os.close", side_effect=fail_dir_close),
        ):
            with self.assertRaises(SystemExit) as cm:
                grt.write_text_atomic(target, "new\n")
            self.assertIn("cannot stat target", str(cm.exception))
            self.assertNotIn("dir close failed", str(cm.exception))

        with (
            mock.patch("os.open", side_effect=track_open),
            mock.patch("os.close", side_effect=fail_dir_close),
        ):
            with self.assertRaises(SystemExit) as cm:
                grt.write_text_atomic(target, "updated\n")
            self.assertIn(str(target), str(cm.exception))
            self.assertIn("cannot close parent directory", str(cm.exception))

    def test_refuses_readonly_existing_target_and_checks_effective_access(self):
        writable = self.tmp / "writable.md"
        writable.write_text("old\n", encoding="utf-8")
        real_access = os.access
        calls: list[tuple[tuple, dict]] = []

        def spy_access(*args, **kwargs):
            calls.append((args, dict(kwargs)))
            return real_access(*args, **kwargs)

        with mock.patch("os.access", side_effect=spy_access):
            grt.write_text_atomic(writable, "new\n")
        self.assertEqual(writable.read_text(encoding="utf-8"), "new\n")
        self.assertEqual(len(calls), 1)
        args, kwargs = calls[0]
        self.assertEqual(args, ("writable.md", os.W_OK))
        self.assertIsNotNone(kwargs.get("dir_fd"))
        if real_access in os.supports_effective_ids:
            self.assertTrue(kwargs.get("effective_ids"))
        if real_access in os.supports_follow_symlinks:
            self.assertIs(kwargs.get("follow_symlinks"), False)

        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o444 write permissions")
        readonly = self.tmp / "readonly.md"
        readonly.write_text("keep\n", encoding="utf-8")
        readonly.chmod(0o444)
        self.addCleanup(lambda: readonly.chmod(0o600))
        with self.assertRaises(SystemExit) as cm:
            grt.write_text_atomic(readonly, "overwrite\n")
        self.assertIn("not writable", str(cm.exception))
        self.assertEqual(readonly.read_text(encoding="utf-8"), "keep\n")
        self.assertEqual(list(self.tmp.glob(".gen_readme_tables.*.tmp")), [])

    def test_dir_fsync_eio_reports_replacement_and_sync_failure(self):
        target = self.tmp / "sync.md"
        target.write_text("old\n", encoding="utf-8")
        real_fstat = os.fstat
        real_fsync = os.fsync

        def fail_dir_fsync(err_no: int, msg: str):
            def _fsync(fd: int):
                if stat.S_ISDIR(real_fstat(fd).st_mode):
                    raise OSError(err_no, msg)
                return real_fsync(fd)
            return _fsync

        # Unsupported directory sync errno is suppressed cleanly.
        with mock.patch("os.fsync", side_effect=fail_dir_fsync(errno.EOPNOTSUPP, "unsupported")):
            grt.write_text_atomic(target, "v1\n")
        self.assertEqual(target.read_text(encoding="utf-8"), "v1\n")

        # Genuine I/O and read-only filesystem errors report replacement + sync failure.
        for err_no, msg, content in (
            (errno.EIO, "I/O error", "v2\n"),
            (errno.EROFS, "Read-only file system", "v3\n"),
        ):
            with mock.patch("os.fsync", side_effect=fail_dir_fsync(err_no, msg)):
                with self.assertRaises(SystemExit) as cm:
                    grt.write_text_atomic(target, content)
                err = str(cm.exception)
                self.assertIn("file was replaced", err)
                self.assertIn("parent directory sync failed", err)
                self.assertIn(msg, err)
            self.assertEqual(target.read_text(encoding="utf-8"), content)
            self.assertEqual(list(self.tmp.glob(".gen_readme_tables.*.tmp")), [])

    def test_preserves_posix_acl_and_effective_access_without_broadening_group(self):
        if not (hasattr(os, "getxattr") and hasattr(os, "setxattr")):
            self.skipTest("Linux POSIX ACL xattrs unavailable on this platform")
        setfacl = shutil.which("setfacl")
        if not setfacl:
            self.skipTest("setfacl not installed")

        doc = self.tmp / "acl.md"
        doc.write_text("old\n", encoding="utf-8")
        doc.chmod(0o600)
        res = subprocess.run(
            [setfacl, "-m", "u:0:r", "-m", "g::---", str(doc)],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            self.skipTest(f"filesystem lacks POSIX ACL support: {res.stderr.strip()}")

        # Mode group bits now mirror ACL_MASK (r--) while owning group is denied (---).
        self.assertEqual(stat.S_IMODE(doc.stat().st_mode), 0o640)
        before_acl = os.getxattr(doc, "system.posix_acl_access")
        old_ino = doc.stat().st_ino

        grt.write_text_atomic(doc, "updated\n")

        self.assertEqual(doc.read_text(encoding="utf-8"), "updated\n")
        self.assertNotEqual(doc.stat().st_ino, old_ino)
        after_acl = os.getxattr(doc, "system.posix_acl_access")
        self.assertEqual(after_acl, before_acl)

        # Verify parsed POSIX ACL entries and effective permissions (perm & mask).
        entries: list[tuple[int, int, int]] = []
        for off in range(4, len(after_acl), 8):
            entries.append(struct.unpack_from("<HHI", after_acl, off))
        by_tag = {tag: perm for tag, perm, _ident in entries if tag != 0x02}
        mask = by_tag[0x10]
        self.assertEqual(by_tag[0x01], 0o6)  # ACL_USER_OBJ: rw-
        self.assertEqual(by_tag[0x04] & mask, 0o0)  # ACL_GROUP_OBJ effective: ---
        self.assertEqual(by_tag[0x20], 0o0)  # ACL_OTHER: ---
        named_users = {ident: perm & mask for tag, perm, ident in entries if tag == 0x02}
        self.assertEqual(named_users.get(0), 0o4)  # named uid 0 effective: r--
        self.assertTrue(os.access(doc, os.R_OK | os.W_OK))

        getfacl = shutil.which("getfacl")
        if getfacl:
            gf = subprocess.run(
                [getfacl, "-p", "--omit-header", str(doc)],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
            self.assertIn("group::---", gf)
            self.assertIn("mask::r--", gf)

        # A plain file in a directory with a default ACL must not inherit extra ACL entries.
        defdir = self.tmp / "defacl"
        defdir.mkdir()
        dres = subprocess.run(
            [setfacl, "-d", "-m", "u:0:r", str(defdir)],
            capture_output=True,
            text=True,
            check=False,
        )
        if dres.returncode == 0:
            plain = defdir / "plain.md"
            plain.write_text("old\n", encoding="utf-8")
            subprocess.run([setfacl, "-b", str(plain)], check=True)
            plain.chmod(0o600)
            grt.write_text_atomic(plain, "new\n")
            self.assertEqual(plain.read_text(encoding="utf-8"), "new\n")
            self.assertEqual(stat.S_IMODE(plain.stat().st_mode), 0o600)
            with self.assertRaises(OSError) as cm:
                os.getxattr(plain, "system.posix_acl_access")
            self.assertEqual(cm.exception.errno, errno.ENODATA)

    def test_preserves_owner_group_and_refuses_unpreservable_owner_or_acl(self):
        target = self.tmp / "owned.md"
        target.write_text("keep\n", encoding="utf-8")
        target.chmod(0o640)

        real_lstat = os.lstat
        real_fstat = os.fstat
        other_uid = os.geteuid() + 1000
        other_gid = os.getegid() + 1000
        events: list[tuple] = []

        def with_other_owner(st: os.stat_result) -> os.stat_result:
            return os.stat_result((
                st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                other_uid, other_gid, st.st_size,
                st.st_atime, st.st_mtime, st.st_ctime,
            ))

        def make_stat_hooks():
            orig_ino = target.stat().st_ino

            def fake_lstat(path, *args, **kwargs):
                st = real_lstat(path, *args, **kwargs)
                return with_other_owner(st) if st.st_ino == orig_ino else st

            def fake_fstat(fd: int):
                st = real_fstat(fd)
                return with_other_owner(st) if st.st_ino == orig_ino else st

            return fake_lstat, fake_fstat

        real_fchmod = os.fchmod

        def spy_fchown(fd: int, uid: int, gid: int):
            events.append(("fchown", uid, gid))

        def spy_fchmod(fd: int, mode: int):
            events.append(("fchmod", mode))
            return real_fchmod(fd, mode)

        fake_lstat, fake_fstat = make_stat_hooks()
        with (
            mock.patch("os.lstat", side_effect=fake_lstat),
            mock.patch("os.fstat", side_effect=fake_fstat),
            mock.patch("os.fchown", side_effect=spy_fchown),
            mock.patch("os.fchmod", side_effect=spy_fchmod),
        ):
            grt.write_text_atomic(target, "chowned\n")
        self.assertEqual(target.read_text(encoding="utf-8"), "chowned\n")
        self.assertEqual(events, [("fchown", other_uid, other_gid), ("fchmod", 0o640)])

        # If fchown fails, replacement is refused without altering target or leaving tmp files.
        fake_lstat, fake_fstat = make_stat_hooks()
        with (
            mock.patch("os.lstat", side_effect=fake_lstat),
            mock.patch("os.fstat", side_effect=fake_fstat),
            mock.patch("os.fchown", side_effect=PermissionError(errno.EPERM, "Operation not permitted")),
        ):
            with self.assertRaises(SystemExit) as cm:
                grt.write_text_atomic(target, "blocked\n")
            self.assertIn("cannot preserve target owner/group", str(cm.exception))
        self.assertEqual(target.read_text(encoding="utf-8"), "chowned\n")
        self.assertEqual(list(self.tmp.glob(".gen_readme_tables.*.tmp")), [])

        if hasattr(os, "getxattr") and hasattr(os, "setxattr"):
            # If reading target ACL hits an unexpected I/O error, refuse replacement.
            with mock.patch("os.getxattr", side_effect=OSError(errno.EIO, "xattr io error")):
                with self.assertRaises(SystemExit) as cm:
                    grt.write_text_atomic(target, "blocked\n")
                self.assertIn("cannot read target ACL", str(cm.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "chowned\n")

            # If applying target ACL onto the staged file fails, refuse replacement cleanly.
            with (
                mock.patch("os.getxattr", return_value=b"\x02\x00\x00\x00"),
                mock.patch("os.setxattr", side_effect=OSError(errno.EOPNOTSUPP, "not supported")),
            ):
                with self.assertRaises(SystemExit) as cm:
                    grt.write_text_atomic(target, "blocked\n")
                self.assertIn("cannot preserve target ACL", str(cm.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "chowned\n")
            self.assertEqual(list(self.tmp.glob(".gen_readme_tables.*.tmp")), [])

            # Write-only (0o200) target still inspects ACL via O_WRONLY fallback and replaces cleanly.
            if os.geteuid() != 0:
                wo = self.tmp / "writeonly.md"
                wo.write_text("old\n", encoding="utf-8")
                wo.chmod(0o200)
                self.addCleanup(lambda: wo.chmod(0o600))
                grt.write_text_atomic(wo, "new\n")
                self.assertEqual(stat.S_IMODE(wo.stat().st_mode), 0o200)
                wo.chmod(0o600)
                self.assertEqual(wo.read_text(encoding="utf-8"), "new\n")


class CliIntegrationBoundsTests(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)
        self.tsv = self.tmp / "rows.tsv"
        self.readme = self.tmp / "README.md"
        self.benchmarks = self.tmp / "BENCHMARKS.md"
        self.tsv.write_text(HEADER + "\n" + _make_row(), encoding="utf-8")
        self.readme.write_text(README_MARKED, encoding="utf-8")
        self.benchmarks.write_text(BENCHMARKS, encoding="utf-8")

    def test_cli_updates_atomically_preserves_mode_and_cleans_up(self):
        self.readme.chmod(0o640)
        self.benchmarks.chmod(0o600)
        r = _run_cli(str(self.tsv), str(self.readme), str(self.benchmarks))
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertEqual(stat.S_IMODE(self.readme.stat().st_mode), 0o640)
        self.assertEqual(stat.S_IMODE(self.benchmarks.stat().st_mode), 0o600)
        self.assertEqual(list(self.tmp.glob(".gen_readme_tables.*.tmp")), [])
        chk = _run_cli(str(self.tsv), str(self.readme), str(self.benchmarks), "--check")
        self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)

    def test_cli_refuses_fifo_symlink_nonfinite_and_invalid_utf8_without_traceback(self):
        fifo = self.tmp / "in.fifo"
        os.mkfifo(fifo)
        for tsv, readme, bench, expect in (
            (str(fifo), str(self.readme), str(self.benchmarks), "FIFO"),
            (str(self.tsv), str(fifo), str(self.benchmarks), "FIFO"),
            (str(self.tsv), str(self.readme), str(fifo), "FIFO"),
        ):
            r = _run_cli(tsv, readme, bench)
            self.assertNotEqual(r.returncode, 0)
            self.assertNotIn("Traceback", r.stderr)
            self.assertIn(expect, r.stderr)

        link_bench = self.tmp / "bench.link"
        link_bench.symlink_to(self.benchmarks)
        r = _run_cli(str(self.tsv), str(self.readme), str(link_bench))
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("symlink", r.stderr)
        self.assertEqual(self.benchmarks.read_text(encoding="utf-8"), BENCHMARKS)

        link_readme = self.tmp / "readme.link"
        link_readme.symlink_to(self.readme)
        r = _run_cli(str(self.tsv), str(link_readme), str(self.benchmarks))
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("symlink", r.stderr)
        self.assertEqual(self.readme.read_text(encoding="utf-8"), README_MARKED)

        self.tsv.write_text(HEADER + "\n" + _make_row(linux="nan"), encoding="utf-8")
        r = _run_cli(str(self.tsv), str(self.readme), str(self.benchmarks))
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("not finite", r.stderr)
        self.assertEqual(self.readme.read_text(encoding="utf-8"), README_MARKED)
        self.assertEqual(self.benchmarks.read_text(encoding="utf-8"), BENCHMARKS)

        self.benchmarks.write_bytes(b"# broken\xff\n")
        self.tsv.write_text(HEADER + "\n" + _make_row(), encoding="utf-8")
        r = _run_cli(str(self.tsv), str(self.readme), str(self.benchmarks))
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("invalid UTF-8", r.stderr)

        self.benchmarks.write_text(BENCHMARKS, encoding="utf-8")
        r = _run_cli(str(self.tmp / "missing.tsv"), str(self.readme), str(self.benchmarks))
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("does not exist", r.stderr)

    def test_main_enforces_max_doc_bytes_for_benchmarks_and_readme(self):
        argv = [
            "gen_readme_tables.py",
            str(self.tsv),
            "--readme",
            str(self.readme),
            "--benchmarks",
            str(self.benchmarks),
        ]
        with mock.patch.object(sys, "argv", argv), mock.patch.object(grt, "MAX_DOC_BYTES", 8):
            with self.assertRaises(SystemExit) as cm:
                grt.main()
            self.assertIn(str(self.benchmarks), str(cm.exception))
            self.assertIn("exceeds 8 bytes", str(cm.exception))

        # Benchmarks fits under 64 bytes, README exceeds 64 bytes.
        with mock.patch.object(sys, "argv", argv), mock.patch.object(grt, "MAX_DOC_BYTES", 64):
            with self.assertRaises(SystemExit) as cm:
                grt.main()
            self.assertIn(str(self.readme), str(cm.exception))
            self.assertIn("exceeds 64 bytes", str(cm.exception))

    def test_main_rejects_generated_output_over_max_doc_bytes_before_writing_any_file(self):
        argv = [
            "gen_readme_tables.py",
            str(self.tsv),
            "--readme",
            str(self.readme),
            "--benchmarks",
            str(self.benchmarks),
        ]
        rows = [r for r in grt.load_rows(self.tsv) if grt.keep_row(r)]
        readme_len = len(
            grt.replace_region(
                README_MARKED, grt.README_KEY, grt.render_readme_main(rows)
            ).encode("utf-8")
        )
        bench_len = len(
            grt.append_missing_chip_blocks(
                BENCHMARKS, {"g13c": grt.render_chip("g13c", rows)}
            ).encode("utf-8")
        )
        input_max = max(len(README_MARKED.encode("utf-8")), len(BENCHMARKS.encode("utf-8")))
        self.assertGreater(bench_len, max(input_max, readme_len) + 1)
        limit = bench_len - 1
        # Both inputs and generated README fit under limit; generated BENCHMARKS exceeds it.
        with mock.patch.object(sys, "argv", argv), mock.patch.object(grt, "MAX_DOC_BYTES", limit):
            with self.assertRaises(SystemExit) as cm:
                grt.main()
            msg = str(cm.exception)
            self.assertIn(str(self.benchmarks), msg)
            self.assertIn(f"generated output exceeds {limit} bytes", msg)
        self.assertEqual(self.readme.read_text(encoding="utf-8"), README_MARKED)
        self.assertEqual(self.benchmarks.read_text(encoding="utf-8"), BENCHMARKS)

    def test_cli_refuses_readonly_document_and_preserves_contents(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o444 write permissions")
        self.readme.chmod(0o444)
        self.addCleanup(lambda: self.readme.chmod(0o644))
        r = _run_cli(str(self.tsv), str(self.readme), str(self.benchmarks))
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("not writable", r.stderr)
        self.assertEqual(self.readme.read_text(encoding="utf-8"), README_MARKED)
        self.assertEqual(self.benchmarks.read_text(encoding="utf-8"), BENCHMARKS)
        self.assertEqual(list(self.tmp.glob(".gen_readme_tables.*.tmp")), [])

        self.readme.chmod(0o644)
        self.benchmarks.chmod(0o444)
        self.addCleanup(lambda: self.benchmarks.chmod(0o644))
        r2 = _run_cli(str(self.tsv), str(self.readme), str(self.benchmarks))
        self.assertNotEqual(r2.returncode, 0)
        self.assertNotIn("Traceback", r2.stderr)
        self.assertIn("not writable", r2.stderr)
        self.assertEqual(self.readme.read_text(encoding="utf-8"), README_MARKED)
        self.assertEqual(self.benchmarks.read_text(encoding="utf-8"), BENCHMARKS)
        self.assertEqual(list(self.tmp.glob(".gen_readme_tables.*.tmp")), [])

    def test_cli_refuses_readonly_parent_dir_and_sticky_foreign_owner_before_any_write(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o555 directory and sticky-bit ownership checks")
        docs_dir = self.tmp / "docs"
        docs_dir.mkdir()
        bench = docs_dir / "BENCHMARKS.md"
        bench.write_text(BENCHMARKS, encoding="utf-8")
        bench.chmod(0o644)
        docs_dir.chmod(0o555)
        self.addCleanup(lambda: docs_dir.chmod(0o755))

        r = _run_cli(str(self.tsv), str(self.readme), str(bench))
        self.assertNotEqual(r.returncode, 0)
        self.assertNotIn("Traceback", r.stderr)
        self.assertIn("parent directory is not writable", r.stderr)
        self.assertEqual(self.readme.read_text(encoding="utf-8"), README_MARKED)
        self.assertEqual(bench.read_text(encoding="utf-8"), BENCHMARKS)

        # Sticky parent directory owned by another user with target owned by another user.
        docs_dir.chmod(0o755)
        real_lstat = os.lstat
        real_fstat = os.fstat
        other_uid = os.geteuid() + 1000
        dir_ino = docs_dir.stat().st_ino
        bench_ino = bench.stat().st_ino

        def with_sticky_foreign(st: os.stat_result) -> os.stat_result:
            mode = st.st_mode | stat.S_ISVTX if st.st_ino == dir_ino else st.st_mode
            return os.stat_result((
                mode, st.st_ino, st.st_dev, st.st_nlink,
                other_uid, st.st_gid, st.st_size,
                st.st_atime, st.st_mtime, st.st_ctime,
            ))

        def fake_lstat(path, *args, **kwargs):
            st = real_lstat(path, *args, **kwargs)
            return with_sticky_foreign(st) if st.st_ino == bench_ino else st

        def fake_fstat(fd: int):
            st = real_fstat(fd)
            return with_sticky_foreign(st) if st.st_ino in (dir_ino, bench_ino) else st

        argv = [
            "gen_readme_tables.py",
            str(self.tsv),
            "--readme",
            str(self.readme),
            "--benchmarks",
            str(bench),
        ]
        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch("os.lstat", side_effect=fake_lstat),
            mock.patch("os.fstat", side_effect=fake_fstat),
        ):
            with self.assertRaises(SystemExit) as cm:
                grt.main()
            self.assertIn("sticky directory", str(cm.exception))
        self.assertEqual(self.readme.read_text(encoding="utf-8"), README_MARKED)
        self.assertEqual(bench.read_text(encoding="utf-8"), BENCHMARKS)

        # Sticky parent owned by another user, but target owned by caller -> succeeds.
        def with_sticky_caller_owned(st: os.stat_result) -> os.stat_result:
            if st.st_ino == dir_ino:
                return os.stat_result((
                    st.st_mode | stat.S_ISVTX, st.st_ino, st.st_dev, st.st_nlink,
                    other_uid, st.st_gid, st.st_size,
                    st.st_atime, st.st_mtime, st.st_ctime,
                ))
            return st

        with (
            mock.patch.object(sys, "argv", argv),
            mock.patch("os.fstat", side_effect=lambda fd: with_sticky_caller_owned(real_fstat(fd))),
            contextlib.redirect_stdout(io.StringIO()),
        ):
            self.assertEqual(grt.main(), 0)
        self.assertNotEqual(self.readme.read_text(encoding="utf-8"), README_MARKED)
        self.assertNotEqual(bench.read_text(encoding="utf-8"), BENCHMARKS)

        # Non-sticky foreign-owned target or foreign-group target is rejected in preflight
        # before README.md is modified.
        self.readme.write_text(README_MARKED, encoding="utf-8")
        bench.write_text(BENCHMARKS, encoding="utf-8")
        bench_ino = bench.stat().st_ino
        other_gid = max({os.getegid(), *os.getgroups()}) + 1000
        for uid, gid in ((other_uid, os.getegid()), (os.geteuid(), other_gid)):
            def with_owner(st: os.stat_result, _u=uid, _g=gid) -> os.stat_result:
                if st.st_ino == bench_ino:
                    return os.stat_result((
                        st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                        _u, _g, st.st_size,
                        st.st_atime, st.st_mtime, st.st_ctime,
                    ))
                return st

            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch("os.lstat", side_effect=lambda p, *a, **kw: with_owner(real_lstat(p, *a, **kw))),
                mock.patch("os.fstat", side_effect=lambda fd: with_owner(real_fstat(fd))),
            ):
                with self.assertRaises(SystemExit) as cm:
                    grt.main()
                self.assertIn("cannot preserve target owner/group", str(cm.exception))
            self.assertEqual(self.readme.read_text(encoding="utf-8"), README_MARKED)
            self.assertEqual(bench.read_text(encoding="utf-8"), BENCHMARKS)

        # Setgid parent carrying the target's group passes preflight (temp inherits parent gid).
        def with_setgid_parent(st: os.stat_result) -> os.stat_result:
            if st.st_ino == dir_ino:
                return os.stat_result((
                    st.st_mode | stat.S_ISGID, st.st_ino, st.st_dev, st.st_nlink,
                    st.st_uid, other_gid, st.st_size,
                    st.st_atime, st.st_mtime, st.st_ctime,
                ))
            if st.st_ino == bench_ino:
                return os.stat_result((
                    st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                    st.st_uid, other_gid, st.st_size,
                    st.st_atime, st.st_mtime, st.st_ctime,
                ))
            return st

        with (
            mock.patch("os.lstat", side_effect=lambda p, *a, **kw: with_setgid_parent(real_lstat(p, *a, **kw))),
            mock.patch("os.fstat", side_effect=lambda fd: with_setgid_parent(real_fstat(fd))),
        ):
            grt._preflight_output_target(bench)

    def test_updates_inside_write_execute_only_0300_parent_directory(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o300 directory read restrictions")
        if not (getattr(os, "O_SEARCH", 0) or getattr(os, "O_PATH", 0)):
            self.skipTest("platform lacks O_SEARCH and O_PATH")
        wx_dir = self.tmp / "wxonly"
        wx_dir.mkdir(mode=0o700)
        readme = wx_dir / "README.md"
        bench = wx_dir / "BENCHMARKS.md"
        readme.write_text(README_MARKED, encoding="utf-8")
        bench.write_text(BENCHMARKS, encoding="utf-8")
        wx_dir.chmod(0o300)
        self.addCleanup(lambda: wx_dir.chmod(0o700))

        # Direct atomic write succeeds inside a write/execute-only (0o300) directory.
        direct = wx_dir / "direct.md"
        grt.write_text_atomic(direct, "created\n")
        self.assertEqual(direct.read_text(encoding="utf-8"), "created\n")
        grt.write_text_atomic(direct, "replaced\n")
        self.assertEqual(direct.read_text(encoding="utf-8"), "replaced\n")

        # Full CLI preflight + regeneration + --check succeed in the 0o300 directory.
        r = _run_cli(str(self.tsv), str(readme), str(bench))
        self.assertEqual(r.returncode, 0, r.stderr)
        chk = _run_cli(str(self.tsv), str(readme), str(bench), "--check")
        self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)
        wx_dir.chmod(0o700)
        self.assertEqual(list(wx_dir.glob(".gen_readme_tables.*.tmp")), [])

    def test_main_dir_fsync_eio_and_erofs_do_not_print_updated(self):
        argv = [
            "gen_readme_tables.py",
            str(self.tsv),
            "--readme",
            str(self.readme),
            "--benchmarks",
            str(self.benchmarks),
        ]
        real_fstat = os.fstat
        real_fsync = os.fsync

        for err_no, msg in ((errno.EIO, "I/O error"), (errno.EROFS, "Read-only file system")):
            self.readme.write_text(README_MARKED, encoding="utf-8")
            self.benchmarks.write_text(BENCHMARKS, encoding="utf-8")

            def fail_on_dir(fd: int, _err=err_no, _msg=msg):
                if stat.S_ISDIR(real_fstat(fd).st_mode):
                    raise OSError(_err, _msg)
                return real_fsync(fd)

            buf = io.StringIO()
            with (
                mock.patch.object(sys, "argv", argv),
                mock.patch("os.fsync", side_effect=fail_on_dir),
                contextlib.redirect_stdout(buf),
            ):
                with self.assertRaises(SystemExit) as cm:
                    grt.main()
                self.assertIn("parent directory sync failed", str(cm.exception))
            self.assertNotIn("updated", buf.getvalue())

    def test_crlf_markdown_check_and_regeneration_preserve_universal_newlines(self):
        # Generate once to get up-to-date LF docs.
        r = _run_cli(str(self.tsv), str(self.readme), str(self.benchmarks))
        self.assertEqual(r.returncode, 0, r.stderr)
        # Convert both docs to CRLF; --check must see no drift.
        self.readme.write_bytes(self.readme.read_bytes().replace(b"\n", b"\r\n"))
        self.benchmarks.write_bytes(self.benchmarks.read_bytes().replace(b"\n", b"\r\n"))
        chk = _run_cli(str(self.tsv), str(self.readme), str(self.benchmarks), "--check")
        self.assertEqual(chk.returncode, 0, chk.stdout + chk.stderr)

        # Regenerating after a TSV change must emit uniform LF (no mixed CRLF/LF).
        self.tsv.write_text(HEADER + "\n" + _make_row(linux="19.0"), encoding="utf-8")
        upd = _run_cli(str(self.tsv), str(self.readme), str(self.benchmarks))
        self.assertEqual(upd.returncode, 0, upd.stderr)
        self.assertNotIn(b"\r", self.readme.read_bytes())
        self.assertNotIn(b"\r", self.benchmarks.read_bytes())


if __name__ == "__main__":
    unittest.main()
