"""Bounded regular-file I/O, JSONL validation, and --layers checks for
scripts/sdpa_counts.py.

Every input is finite: oversized inputs are sparse or run against a lowered
cap, and each FIFO test runs under a SIGALRM watchdog so a regression fails
instead of hanging the test run.
"""
from __future__ import annotations

import builtins
import contextlib
import errno
import importlib.util
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import tracemalloc
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"


def _load_sdpa_counts():
    path = SCRIPTS_DIR / "sdpa_counts.py"
    spec = importlib.util.spec_from_file_location("sdpa_counts", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


sdpa_counts = _load_sdpa_counts()

DEEP_JSON = "[" * 200_000 + "]" * 200_000

SAMPLE_HEADER = (
    "enum class ComputeKernel : uint16_t {\n"
    "  CopyGeneralF16,\n"
    "  CastF32F16, // trailing comment\n"
    "  // comment with brace }\n"
    "  CastF16F32,\n"
    "  CastI32F32,\n"
    "  MatmulF32,\n"
    "  MatmulF16,\n"
    "  SoftmaxF32,\n"
    "  SoftmaxF16,\n"
    "  ElementwiseF32,\n"
    "  ElementwiseF16,\n"
    "  Count,\n"
    "};\n"
)


class Hung(BaseException):
    """Raised by the watchdog; BaseException so no except Exception swallows it."""


@contextlib.contextmanager
def watchdog(seconds: float = 5.0):
    def fire(signum, frame):
        raise Hung(f"blocked for {seconds} s")

    previous = signal.signal(signal.SIGALRM, fire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def sparse_file(path: Path, size: int) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as stream:
        stream.truncate(size)
    return path


def make_fifo(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    os.mkfifo(path)
    return path


@contextlib.contextmanager
def forbid_unbounded_io():
    """Fail on any builtins.open or Path.read_* call during sdpa_counts execution."""
    def fail(*args, **kwargs):
        raise AssertionError(f"unbounded file I/O called with {args!r}")

    with (
        mock.patch.object(builtins, "open", fail),
        mock.patch.object(Path, "read_bytes", fail),
        mock.patch.object(Path, "read_text", fail),
    ):
        yield


def run_cli(argv: list[str]) -> tuple[int, str, str]:
    out = io.StringIO()
    err = io.StringIO()
    rc = 0
    with redirect_stdout(out), redirect_stderr(err):
        try:
            sdpa_counts.main(argv)
        except SystemExit as exc:
            rc = exc.code if isinstance(exc.code, int) else 1
    return rc, out.getvalue(), err.getvalue()


class TempDirCase(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write_valid_fixture(self) -> tuple[Path, Path, Path]:
        header = self.root / "compute.h"
        header.write_text(SAMPLE_HEADER, encoding="utf-8")
        profile = self.root / "profile.jsonl"
        profile_lines = [
            {"k": "meta", "device": "test", "period_ns": 1.0},
            {"k": "kn", "names": ["CopyGeneralF16"]},
            {"note": "row without k is ignored"},
            # Dispatches appear before their submissions (delayed flush order).
            {"k": "d", "s": 2, "e": 0},
            {"k": "d", "s": 2, "e": 0},
            {"k": "d", "s": 2, "e": 4},
            {"k": "d", "s": 1, "e": 0},
            {"k": "d", "s": 1, "e": 1},
            {"k": "s", "s": 1, "t": 1000},
            {"k": "s", "s": 2, "t": 2000},
            {"k": "end", "dispatches": 5},
        ]
        profile.write_text(
            "\n".join(json.dumps(r) for r in profile_lines) + "\n",
            encoding="utf-8",
        )
        markers = self.root / "markers.jsonl"
        marker_lines = [
            {"t": 500, "p": "load_start"},
            {"p": "note_without_t"},
            {"t": 900, "p": "decode_start"},
            {"t": 1500, "p": "tok"},
            {"t": 2500, "p": "tok"},
            {"t": 3000, "p": "decode_done"},
        ]
        markers.write_text(
            "\n".join(json.dumps(r) for r in marker_lines) + "\n",
            encoding="utf-8",
        )
        return profile, header, markers


class BoundedRegularLineReaderTests(TempDirCase):
    def test_reads_universal_newlines_up_to_exact_caps_and_zero_caps(self) -> None:
        # Universal newlines: \r\n, \n, bare \r, and EOF without terminator.
        p = self.root / "lines.txt"
        p.write_bytes(b"alpha\r\nbeta\ngamma\rdelta")
        expected = [(1, "alpha"), (2, "beta"), (3, "gamma"), (4, "delta")]
        with sdpa_counts._open_regular_lines(p, max_bytes=23, max_line_bytes=5) as it:
            self.assertEqual(list(it), expected)

        # Multi-chunk assembly across \r\n, \n, and bare \r chunk boundaries.
        for chunk_size in (1, 2, 6):
            with self.subTest(chunk_size=chunk_size):
                with mock.patch.object(sdpa_counts, "_READ_CHUNK", chunk_size):
                    with sdpa_counts._open_regular_lines(
                        p, max_bytes=23, max_line_bytes=5
                    ) as it:
                        self.assertEqual(list(it), expected)

        # Bare \r followed immediately by \r\n yields an empty line between them.
        mixed = self.root / "mixed.txt"
        mixed.write_bytes(b"a\r\r\nb\r")
        for chunk_size in (1, 2, 8):
            with self.subTest(mixed_chunk=chunk_size):
                with mock.patch.object(sdpa_counts, "_READ_CHUNK", chunk_size):
                    with sdpa_counts._open_regular_lines(
                        mixed, max_bytes=16, max_line_bytes=1
                    ) as it:
                        self.assertEqual(list(it), [(1, "a"), (2, ""), (3, "b")])

        # Empty file with zero caps succeeds.
        empty = self.root / "empty.txt"
        empty.write_bytes(b"")
        with sdpa_counts._open_regular_lines(empty, max_bytes=0, max_line_bytes=0) as it:
            self.assertEqual(list(it), [])

        # Blank \r\n line allowed with max_line_bytes=0 even when split across chunks.
        crlf = self.root / "crlf.txt"
        crlf.write_bytes(b"\r\n")
        with mock.patch.object(sdpa_counts, "_READ_CHUNK", 1):
            with sdpa_counts._open_regular_lines(crlf, max_bytes=2, max_line_bytes=0) as it:
                self.assertEqual(list(it), [(1, "")])

    def test_universal_newline_scanner_avoids_quadratic_rescanning(self) -> None:
        class CountingBytes(bytes):
            find_calls = 0

            def find(self, sub, *args):
                CountingBytes.find_calls += 1
                return super().find(sub, *args)

        real_read = os.read

        def counting_read(fd: int, n: int) -> bytes:
            data = real_read(fd, n)
            return CountingBytes(data) if data else data

        # 500 LF-only lines in one chunk: '\r' is searched once and not found.
        lf_file = self.root / "lf_only.txt"
        lf_file.write_bytes(b"line\n" * 500)
        CountingBytes.find_calls = 0
        with mock.patch.object(sdpa_counts.os, "read", side_effect=counting_read):
            with sdpa_counts._open_regular_lines(lf_file, max_bytes=65536) as it:
                rows = list(it)
        self.assertEqual(len(rows), 500)
        self.assertLessEqual(CountingBytes.find_calls, 505)

        # 500 CR-only lines in one chunk: '\n' is searched once and not found.
        cr_file = self.root / "cr_only.txt"
        cr_file.write_bytes(b"line\r" * 500)
        CountingBytes.find_calls = 0
        with mock.patch.object(sdpa_counts.os, "read", side_effect=counting_read):
            with sdpa_counts._open_regular_lines(cr_file, max_bytes=65536) as it:
                rows = list(it)
        self.assertEqual(len(rows), 500)
        self.assertLessEqual(CountingBytes.find_calls, 505)

        # Far trailing '\r' after 500 LF lines: cached cr must not be re-searched.
        lf_far_cr = self.root / "lf_far_cr.txt"
        lf_far_cr.write_bytes(b"line\n" * 500 + b"\r")
        CountingBytes.find_calls = 0
        with mock.patch.object(sdpa_counts.os, "read", side_effect=counting_read):
            with sdpa_counts._open_regular_lines(lf_far_cr, max_bytes=65536) as it:
                rows = list(it)
        self.assertEqual(len(rows), 501)
        self.assertLessEqual(CountingBytes.find_calls, 505)

        # Far trailing '\n' after 500 CR lines: cached nl must not be re-searched.
        cr_far_lf = self.root / "cr_far_lf.txt"
        cr_far_lf.write_bytes(b"line\r" * 500 + b"last\n")
        CountingBytes.find_calls = 0
        with mock.patch.object(sdpa_counts.os, "read", side_effect=counting_read):
            with sdpa_counts._open_regular_lines(cr_far_lf, max_bytes=65536) as it:
                rows = list(it)
        self.assertEqual(len(rows), 501)
        self.assertLessEqual(CountingBytes.find_calls, 505)

        # Mixed \r\n, \r, \n in one chunk keeps cached nl/cr synchronized in O(N).
        mixed_file = self.root / "mixed_sync.txt"
        mixed_file.write_bytes(b"a\r\nb\rc\nd\r\n" * 50)
        CountingBytes.find_calls = 0
        with mock.patch.object(sdpa_counts.os, "read", side_effect=counting_read):
            with sdpa_counts._open_regular_lines(mixed_file, max_bytes=65536) as it:
                rows = list(it)
        self.assertEqual(
            [text for _no, text in rows], ["a", "b", "c", "d"] * 50
        )
        self.assertLessEqual(CountingBytes.find_calls, 310)

    def test_rejects_oversized_lines_across_chunk_and_terminator_cases(self) -> None:
        # Line exceeding max_line_bytes with newline.
        p = self.root / "long.txt"
        p.write_bytes(b"ok\n123456\n")
        with self.assertRaisesRegex(ValueError, "long.txt:2 line exceeds 5 bytes"):
            with sdpa_counts._open_regular_lines(p, max_bytes=64, max_line_bytes=5) as it:
                list(it)

        # Oversized line terminated by bare \r is rejected.
        cr_long = self.root / "cr_long.txt"
        cr_long.write_bytes(b"123456\r")
        with self.assertRaisesRegex(ValueError, "cr_long.txt:1 line exceeds 5 bytes"):
            with sdpa_counts._open_regular_lines(cr_long, max_bytes=64, max_line_bytes=5) as it:
                list(it)

        # Single-line file without newline fails fast before reading the whole file.
        huge_line = self.root / "huge_line.txt"
        huge_line.write_bytes(b"x" * 200)
        read_calls = 0
        real_read = os.read

        def spy_read(fd: int, n: int) -> bytes:
            nonlocal read_calls
            read_calls += 1
            return real_read(fd, n)

        with (
            mock.patch.object(sdpa_counts, "_READ_CHUNK", 16),
            mock.patch.object(sdpa_counts.os, "read", side_effect=spy_read),
            self.assertRaisesRegex(ValueError, "huge_line.txt:1 line exceeds 10 bytes"),
        ):
            with sdpa_counts._open_regular_lines(
                huge_line, max_bytes=1024, max_line_bytes=10
            ) as it:
                list(it)
        self.assertEqual(read_calls, 1)

        # Final line without newline exceeding max_line_bytes is rejected.
        eof_long = self.root / "eof_long.txt"
        eof_long.write_bytes(b"123456")
        with mock.patch.object(sdpa_counts, "_READ_CHUNK", 64):
            with self.assertRaisesRegex(ValueError, "eof_long.txt:1 line exceeds 5 bytes"):
                with sdpa_counts._open_regular_lines(
                    eof_long, max_bytes=64, max_line_bytes=5
                ) as it:
                    list(it)

    def test_open_uses_rdonly_nonblock_cloexec_and_noctty(self) -> None:
        p = self.root / "flags.txt"
        p.write_bytes(b"ok\n")
        seen_flags: list[int] = []
        real_open = os.open

        def spy_open(path, flags, *args, **kwargs):
            seen_flags.append(flags)
            return real_open(path, flags, *args, **kwargs)

        with mock.patch.object(sdpa_counts.os, "open", side_effect=spy_open):
            with sdpa_counts._open_regular_lines(p, max_bytes=64) as it:
                self.assertEqual(list(it), [(1, "ok")])
        self.assertEqual(len(seen_flags), 1)
        flags = seen_flags[0]
        if hasattr(os, "O_ACCMODE"):
            self.assertEqual(flags & os.O_ACCMODE, os.O_RDONLY)
        for name in ("O_NONBLOCK", "O_CLOEXEC", "O_NOCTTY"):
            bit = getattr(os, name, 0)
            if bit:
                self.assertEqual(flags & bit, bit, f"missing os.{name}")

    def test_saved_iterator_refuses_reads_after_context_exit(self) -> None:
        p = self.root / "multi.txt"
        p.write_bytes(b"line1\nline2\nline3\n")

        # Never stepped inside with block.
        with sdpa_counts._open_regular_lines(p, max_bytes=64) as saved_unstarted:
            pass
        with (
            mock.patch.object(
                sdpa_counts.os,
                "read",
                side_effect=AssertionError("os.read called on closed reader"),
            ),
            self.assertRaisesRegex(ValueError, "reader closed"),
        ):
            next(saved_unstarted)

        # Stepped once inside with block, then resumed after exit.
        with sdpa_counts._open_regular_lines(p, max_bytes=64) as saved_mid:
            self.assertEqual(next(saved_mid), (1, "line1"))
        with (
            mock.patch.object(
                sdpa_counts.os,
                "read",
                side_effect=AssertionError("os.read called on closed reader"),
            ),
            self.assertRaisesRegex(ValueError, "reader closed"),
        ):
            next(saved_mid)

    def test_follows_symlink_to_regular_file(self) -> None:
        real = self.root / "real.txt"
        real.write_text("hello\n", encoding="utf-8")
        link = self.root / "link.txt"
        link.symlink_to(real)
        with sdpa_counts._open_regular_lines(link, max_bytes=64) as it:
            self.assertEqual(list(it), [(1, "hello")])

    def test_refuses_fifo_directory_device_and_symlinks_to_them(self) -> None:
        pipe = make_fifo(self.root / "pipe")
        pipe_link = self.root / "pipe_link"
        pipe_link.symlink_to(pipe)
        for target in (pipe, pipe_link):
            with watchdog(), self.assertRaisesRegex(ValueError, "non-regular"):
                with sdpa_counts._open_regular_lines(target, max_bytes=64) as it:
                    list(it)

        dir_link = self.root / "dir_link"
        dir_link.symlink_to(self.root)
        for target in (self.root, dir_link):
            with self.assertRaisesRegex(ValueError, "non-regular"):
                with sdpa_counts._open_regular_lines(target, max_bytes=64) as it:
                    list(it)

        devnull = Path("/dev/null")
        if devnull.exists():
            dev_link = self.root / "dev_link"
            dev_link.symlink_to(devnull)
            for target in (devnull, dev_link):
                with self.assertRaisesRegex(ValueError, "non-regular"):
                    with sdpa_counts._open_regular_lines(target, max_bytes=64) as it:
                        list(it)

    def test_refuses_oversized_and_3gib_sparse_file_before_any_read(self) -> None:
        over = sparse_file(self.root / "over.bin", 1025)
        with (
            mock.patch.object(
                sdpa_counts.os,
                "read",
                side_effect=AssertionError("os.read called past st_size cap"),
            ),
            self.assertRaisesRegex(ValueError, "exceeds 1024 bytes"),
        ):
            with sdpa_counts._open_regular_lines(over, max_bytes=1024) as it:
                list(it)

        huge = sparse_file(self.root / "huge.jsonl", 3 << 30)
        with (
            mock.patch.object(
                sdpa_counts.os,
                "read",
                side_effect=AssertionError("os.read called on 3 GiB sparse file"),
            ),
            self.assertRaisesRegex(ValueError, "exceeds"),
        ):
            with sdpa_counts._open_regular_lines(
                huge, max_bytes=sdpa_counts.MAX_PROFILE_BYTES
            ) as it:
                list(it)

    def test_default_profile_cap_admits_real_profiles_above_128_mib(self) -> None:
        self.assertGreaterEqual(sdpa_counts.MAX_PROFILE_BYTES, 2 << 30)
        profile, _header, _markers = self.write_valid_fixture()
        real_fstat = os.fstat

        def large_profile_fstat(fd: int):
            st = real_fstat(fd)
            return os.stat_result((
                st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid,
                st.st_gid, 200 << 20, st.st_atime, st.st_mtime, st.st_ctime,
            ))

        with mock.patch.object(sdpa_counts.os, "fstat", side_effect=large_profile_fstat):
            sub_t, dispatches = sdpa_counts.load_profile(profile)
        self.assertEqual(sub_t, {1: 1000, 2: 2000})
        self.assertEqual(len(dispatches), 5)

    def test_understated_st_size_is_capped_by_chunked_read(self) -> None:
        f = self.root / "growing.txt"
        f.write_bytes(b"a\n" * 50)
        real_fstat = os.fstat

        def zero_size_fstat(fd: int):
            st = real_fstat(fd)
            return os.stat_result((
                st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid,
                st.st_gid, 0, st.st_atime, st.st_mtime, st.st_ctime,
            ))

        with (
            mock.patch.object(sdpa_counts, "_READ_CHUNK", 16),
            mock.patch.object(sdpa_counts.os, "fstat", side_effect=zero_size_fstat),
            self.assertRaisesRegex(ValueError, "exceeds 32 bytes"),
        ):
            with sdpa_counts._open_regular_lines(f, max_bytes=32) as it:
                list(it)

        proc_status = Path("/proc/self/status")
        if proc_status.exists():
            with self.assertRaisesRegex(ValueError, "exceeds 8 bytes"):
                with sdpa_counts._open_regular_lines(proc_status, max_bytes=8) as it:
                    list(it)

    def test_refuses_invalid_utf8_paths_missing_and_negative_caps(self) -> None:
        bad = self.root / "bad.txt"
        bad.write_bytes(b"ok\n\xff\xfe\n")
        with self.assertRaisesRegex(ValueError, "bad.txt:2 is not valid UTF-8"):
            with sdpa_counts._open_regular_lines(bad, max_bytes=64) as it:
                list(it)

        bad_eof = self.root / "bad_eof.txt"
        bad_eof.write_bytes(b"ok\n\xff")
        with self.assertRaisesRegex(ValueError, "bad_eof.txt:2 is not valid UTF-8"):
            with sdpa_counts._open_regular_lines(bad_eof, max_bytes=64) as it:
                list(it)

        with self.assertRaisesRegex(OSError, "cannot read"):
            with sdpa_counts._open_regular_lines(self.root / "missing.txt", max_bytes=64) as it:
                list(it)

        for invalid_path in ("", b"", str(self.root / "a\x00b"), b"a\x00b", 123, None):
            with self.subTest(invalid_path=invalid_path):
                with self.assertRaisesRegex(ValueError, "invalid input path"):
                    with sdpa_counts._open_regular_lines(invalid_path, max_bytes=64) as it:
                        list(it)

        with self.assertRaisesRegex(ValueError, "max_bytes must be non-negative"):
            with sdpa_counts._open_regular_lines(bad, max_bytes=-1) as it:
                list(it)

        with self.assertRaisesRegex(ValueError, "max_line_bytes must be non-negative"):
            with sdpa_counts._open_regular_lines(bad, max_bytes=64, max_line_bytes=-1) as it:
                list(it)

    def test_closes_fd_on_every_success_early_break_and_error_path(self) -> None:
        p = self.root / "f.txt"
        p.write_bytes(b"line1\nline2\nline3\n")
        closed: list[int] = []
        real_close = os.close

        def track_close(fd: int) -> None:
            closed.append(fd)
            real_close(fd)

        # 1. normal full read
        with mock.patch.object(sdpa_counts.os, "close", side_effect=track_close):
            with sdpa_counts._open_regular_lines(p, max_bytes=64) as it:
                self.assertEqual(len(list(it)), 3)
        self.assertEqual(len(closed), 1)

        # 2. early break (like kernel_names stopping at '}')
        with mock.patch.object(sdpa_counts.os, "close", side_effect=track_close):
            with sdpa_counts._open_regular_lines(p, max_bytes=64) as it:
                for _no, line in it:
                    if line == "line1":
                        break
        self.assertEqual(len(closed), 2)

        # 3. fstat failure
        with (
            mock.patch.object(sdpa_counts.os, "close", side_effect=track_close),
            mock.patch.object(
                sdpa_counts.os, "fstat", side_effect=OSError(errno.EIO, "io")
            ),
            self.assertRaisesRegex(OSError, "cannot read"),
        ):
            with sdpa_counts._open_regular_lines(p, max_bytes=64) as it:
                list(it)
        self.assertEqual(len(closed), 3)

        # 4. non-regular file (FIFO)
        pipe = make_fifo(self.root / "p.fifo")
        with (
            watchdog(),
            mock.patch.object(sdpa_counts.os, "close", side_effect=track_close),
            self.assertRaisesRegex(ValueError, "non-regular"),
        ):
            with sdpa_counts._open_regular_lines(pipe, max_bytes=64) as it:
                list(it)
        self.assertEqual(len(closed), 4)

        # 5. oversized st_size
        with (
            mock.patch.object(sdpa_counts.os, "close", side_effect=track_close),
            self.assertRaisesRegex(ValueError, "exceeds 4 bytes"),
        ):
            with sdpa_counts._open_regular_lines(p, max_bytes=4) as it:
                list(it)
        self.assertEqual(len(closed), 5)

        # 6. os.read failure
        with (
            mock.patch.object(sdpa_counts.os, "close", side_effect=track_close),
            mock.patch.object(
                sdpa_counts.os, "read", side_effect=OSError(errno.EIO, "read err")
            ),
            self.assertRaisesRegex(OSError, "cannot read"),
        ):
            with sdpa_counts._open_regular_lines(p, max_bytes=64) as it:
                list(it)
        self.assertEqual(len(closed), 6)

        # 7. chunked-read overflow with understated st_size
        real_fstat = os.fstat

        def zero_size(fd: int):
            st = real_fstat(fd)
            return os.stat_result((
                st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid,
                st.st_gid, 0, st.st_atime, st.st_mtime, st.st_ctime,
            ))

        with (
            mock.patch.object(sdpa_counts.os, "close", side_effect=track_close),
            mock.patch.object(sdpa_counts.os, "fstat", side_effect=zero_size),
            self.assertRaisesRegex(ValueError, "exceeds 4 bytes"),
        ):
            with sdpa_counts._open_regular_lines(p, max_bytes=4) as it:
                list(it)
        self.assertEqual(len(closed), 7)

        # 8. line-length overflow
        with (
            mock.patch.object(sdpa_counts.os, "close", side_effect=track_close),
            self.assertRaisesRegex(ValueError, "line exceeds 3 bytes"),
        ):
            with sdpa_counts._open_regular_lines(p, max_bytes=64, max_line_bytes=3) as it:
                list(it)
        self.assertEqual(len(closed), 8)


class JsonDepthAndParseTests(TempDirCase):
    def test_enforces_exact_depth_cap_repeated_keys_and_wide_siblings(self) -> None:
        # Depth 32 nested dicts: outer (1) + 31 inner = 32 (plus a sibling dict
        # so total '{' count exceeds 32 and exercises the lexical scanner path).
        ok_nested: dict = {"leaf": 1}
        for _ in range(sdpa_counts.MAX_JSON_DEPTH - 2):
            ok_nested = {"a": ok_nested}
        ok_nested = {"a": ok_nested, "b": {}}
        self.assertIsInstance(
            sdpa_counts._parse_json_object(json.dumps(ok_nested), "profile", "p", 1),
            dict,
        )

        # Depth 33 dict rejected.
        too_deep_dict = {"a": ok_nested}
        with self.assertRaisesRegex(ValueError, "profile p:1 nests deeper than 32 levels"):
            sdpa_counts._parse_json_object(json.dumps(too_deep_dict), "profile", "p", 1)

        # Depth 33 list inside dict rejected.
        too_deep_list = '{"x": ' + "[" * 32 + "]" * 32 + "}"
        with self.assertRaisesRegex(ValueError, "nests deeper than 32 levels"):
            sdpa_counts._parse_json_object(too_deep_list, "profile", "p", 2)

        # Repeated-key over-depth value followed by shallow duplicate key rejected.
        dup_over = '{"x": ' + "[" * 32 + "]" * 32 + ', "x": 1}'
        with self.assertRaisesRegex(ValueError, "nests deeper than 32 levels"):
            sdpa_counts._parse_json_object(dup_over, "profile", "p", 3)

        # Wide siblings pass.
        wide = {"items": [{"i": i} for i in range(2000)]}
        parsed = sdpa_counts._parse_json_object(json.dumps(wide), "profile", "p", 4)
        self.assertEqual(len(parsed["items"]), 2000)

        # max_depth=0 accepts scalar and rejects container; negative max_depth fails.
        sdpa_counts._check_json_depth("123", max_depth=0)
        with self.assertRaisesRegex(ValueError, "nests deeper than 0 levels"):
            sdpa_counts._check_json_depth("{}", max_depth=0)
        with self.assertRaisesRegex(ValueError, "max_depth must be non-negative"):
            sdpa_counts._check_json_depth("{}", max_depth=-1)
        with self.assertRaisesRegex(ValueError, "max_depth must be non-negative"):
            sdpa_counts._parse_json_object("{}", "profile", "p", 1, max_depth=-1)

    def test_depth_scanner_escapes_and_constant_space(self) -> None:
        quoted = json.dumps({
            "s1": "[" * 100 + "]" * 100,
            "s2": 'escaped \\" and trailing \\',
        })
        self.assertIsInstance(
            sdpa_counts._parse_json_object(quoted, "profile", "p", 1), dict
        )

        after_escaped_bs = (
            '{"s": "trailing \\\\", "x": ' + "[" * 32 + "]" * 32 + "}"
        )
        with self.assertRaisesRegex(ValueError, "nests deeper than 32 levels"):
            sdpa_counts._parse_json_object(after_escaped_bs, "profile", "p", 2)

        # Unterminated string ending in lone backslash scans cleanly.
        sdpa_counts._check_json_depth('{"a": "unterminated\\')

        # Bare backslash outside strings does not decrement depth.
        with self.assertRaisesRegex(ValueError, "nests deeper than 32 levels"):
            sdpa_counts._check_json_depth("[" * 16 + "\\" * 20 + "[" * 17)

        # Peak extra allocation stays O(1) across many escape sequences.
        many_escapes = json.dumps({
            "notes": "\n".join(f'line {i} "[[[" \\' for i in range(4096)),
        })
        was_tracing = tracemalloc.is_tracing()
        if not was_tracing:
            tracemalloc.start()
        try:
            baseline, _ = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            sdpa_counts._check_json_depth(many_escapes)
            _cur, peak = tracemalloc.get_traced_memory()
        finally:
            if not was_tracing:
                tracemalloc.stop()
        self.assertLess(peak - baseline, 64 << 10)

    def test_catches_recursion_error_refuses_200k_deep_non_dict_and_nonfinite_json(self) -> None:
        with (
            mock.patch.object(
                sdpa_counts.json,
                "loads",
                side_effect=RecursionError("simulated recursion limit"),
            ),
            self.assertRaisesRegex(ValueError, "is not valid JSON: simulated recursion limit"),
        ):
            sdpa_counts._parse_json_object("{}", "profile", "p", 1)

        # 200k-deep JSON rejected before json.loads is called.
        with (
            mock.patch.object(
                sdpa_counts.json,
                "loads",
                side_effect=AssertionError("json.loads called past depth cap"),
            ),
            self.assertRaisesRegex(ValueError, "nests deeper than 32 levels"),
        ):
            sdpa_counts._parse_json_object(DEEP_JSON, "profile", "p", 1)

        for payload in ("[1, 2, 3]", '"hello"', "42", "true", "null"):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "must be a JSON object"):
                    sdpa_counts._parse_json_object(payload, "profile", "p", 1)

        for bad in ("", "   ", "{bad"):
            with self.subTest(bad=bad):
                with self.assertRaisesRegex(ValueError, "is not valid JSON"):
                    sdpa_counts._parse_json_object(bad, "profile", "p", 1)

        for nonfinite in (
            '{"k": "meta", "period_ns": NaN}',
            '{"k": "meta", "period_ns": Infinity}',
            '{"k": "meta", "period_ns": -Infinity}',
        ):
            with self.subTest(nonfinite=nonfinite):
                with self.assertRaisesRegex(ValueError, "invalid JSON constant"):
                    sdpa_counts._parse_json_object(nonfinite, "profile", "p", 1)


class SchemaAndSinglePassTests(TempDirCase):
    def test_kernel_names_parses_repo_header_and_respects_bounds(self) -> None:
        repo_header = REPO_ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "compute.h"
        with forbid_unbounded_io():
            names = sdpa_counts.kernel_names(repo_header)
            names_from_bytes = sdpa_counts.kernel_names(os.fsencode(repo_header))
        self.assertEqual(names_from_bytes, names)
        self.assertIn("CopyGeneralF16", names)
        self.assertIn("CastF32F16", names)
        self.assertNotIn("Count", names)

        with self.assertRaisesRegex(ValueError, "exceeds 16 bytes"):
            sdpa_counts.kernel_names(repo_header, max_bytes=16)

    def test_load_profile_reads_once_and_validates_schema(self) -> None:
        profile, _header, _markers = self.write_valid_fixture()
        open_calls = 0
        real_open = os.open

        def spy_open(path, flags, *args, **kwargs):
            nonlocal open_calls
            open_calls += 1
            return real_open(path, flags, *args, **kwargs)

        with (
            forbid_unbounded_io(),
            mock.patch.object(sdpa_counts.os, "open", side_effect=spy_open),
        ):
            sub_t, dispatches = sdpa_counts.load_profile(profile)
        self.assertEqual(open_calls, 1)
        self.assertEqual(sub_t, {1: 1000, 2: 2000})
        # Sorted by submission host timestamp (sub 1 @ 1000 before sub 2 @ 2000).
        self.assertEqual(dispatches, [(1, 0), (1, 1), (2, 0), (2, 0), (2, 4)])

        bad_cases = [
            ('{"k": null}', "field 'k' must be a string, got NoneType"),
            ('{"k": 1, "s": 1, "t": 1000}', "field 'k' must be a string"),
            ('{"k": "s", "t": 1000}', "missing required field 's'"),
            ('{"k": "s", "s": 1}', "missing required field 't'"),
            ('{"k": "s", "s": true, "t": 1000}', "field 's' must be an integer, got bool"),
            ('{"k": "s", "s": 1, "t": false}', "field 't' must be an integer, got bool"),
            ('{"k": "s", "s": 1, "t": 10.5}', "field 't' must be an integer, got float"),
            ('{"k": "s", "s": "1", "t": 1000}', "field 's' must be an integer, got str"),
            ('{"k": "d", "e": 0}', "missing required field 's'"),
            ('{"k": "d", "s": 1}', "missing required field 'e'"),
            ('{"k": "d", "s": true, "e": 0}', "field 's' must be an integer, got bool"),
            ('{"k": "d", "s": 1, "e": true}', "field 'e' must be an integer, got bool"),
            ('{"k": "d", "s": 1, "e": 1.0}', "field 'e' must be an integer, got float"),
            ('{"k": "d", "s": 1, "e": "0"}', "field 'e' must be an integer, got str"),
            ('{"k": "d", "s": 1, "e": -1}', "field 'e' must be non-negative, got -1"),
            ('{"k": "d", "s": 1, "e": -100}', "field 'e' must be non-negative, got -100"),
            ('{"k": "meta", "period_ns": NaN}', "invalid JSON constant 'NaN'"),
            ("[1, 2, 3]", "must be a JSON object, got list"),
        ]
        for idx, (row, expected) in enumerate(bad_cases):
            with self.subTest(row=row):
                p = self.root / f"bad_prof_{idx}.jsonl"
                p.write_text(row + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, expected):
                    sdpa_counts.load_profile(p)

    def test_load_markers_validates_schema(self) -> None:
        _profile, _header, markers = self.write_valid_fixture()
        with forbid_unbounded_io():
            bounds = sdpa_counts.load_markers(markers)
        self.assertEqual(bounds, [(900, 1500), (1500, 2500), (2500, None)])

        bad_cases = [
            ('{"t": 1000}', "missing required field 'p'"),
            ('{"p": 1, "t": 1000}', "field 'p' must be a string, got int"),
            ('{"p": "decode_start"}', "missing required field 't'"),
            ('{"p": "decode_start", "t": true}', "field 't' must be an integer, got bool"),
            ('{"p": "tok", "t": 12.5}', "field 't' must be an integer, got float"),
            ('{"p": "tok", "t": "1000"}', "field 't' must be an integer, got str"),
            ('{"p": "tok", "t": null}', "field 't' must be an integer, got NoneType"),
            ('{"p": "load_start", "t": Infinity}', "invalid JSON constant 'Infinity'"),
            ("[1, 2]", "must be a JSON object, got list"),
        ]
        for idx, (row, expected) in enumerate(bad_cases):
            with self.subTest(row=row):
                p = self.root / f"bad_mark_{idx}.jsonl"
                p.write_text(row + "\n", encoding="utf-8")
                with self.assertRaisesRegex(ValueError, expected):
                    sdpa_counts.load_markers(p)


class CliContractAndParityTests(TempDirCase):
    def test_valid_output_parity_and_median_behavior(self) -> None:
        profile, header, markers = self.write_valid_fixture()
        with forbid_unbounded_io():
            rc, out, err = run_cli([
                str(profile),
                "--compute-h", str(header),
                "--markers", str(markers),
                "--layers", "2",
            ])
        self.assertEqual(rc, 0, err)
        self.assertEqual(err, "")
        expected = (
            "decode tokens: 2; median token dispatches: 3\n"
            "  CopyGeneralF16            2  (= 1 per layer at 2 layers)\n"
            "  CastF32F16                0\n"
            "  CastF16F32                0\n"
            "  CastI32F32                0\n"
            "  MatmulF32                 1\n"
            "  MatmulF16                 0\n"
            "  SoftmaxF32                0\n"
            "  SoftmaxF16                0\n"
            "  ElementwiseF32            0\n"
            "  ElementwiseF16            0\n"
            "  casts total               0\n"
        )
        self.assertEqual(out, expected)

        # --layers 1 is the smallest valid positive layer count.
        rc1, out1, err1 = run_cli([
            str(profile),
            "--compute-h", str(header),
            "--markers", str(markers),
            "--layers", "1",
        ])
        self.assertEqual(rc1, 0, err1)
        self.assertEqual(err1, "")
        self.assertIn("CopyGeneralF16            2  (= 2 per layer at 1 layers)\n", out1)

        # CR-only compute.h produces identical counts (universal-newline parity).
        cr_header = self.root / "compute_cr.h"
        cr_header.write_bytes(SAMPLE_HEADER.replace("\n", "\r").encode("utf-8"))
        rc_cr, out_cr, err_cr = run_cli([
            str(profile),
            "--compute-h", str(cr_header),
            "--markers", str(markers),
            "--layers", "2",
        ])
        self.assertEqual(rc_cr, 0, err_cr)
        self.assertEqual(err_cr, "")
        self.assertEqual(out_cr, expected)

    def test_positive_out_of_range_enum_and_tie_breaking_parity(self) -> None:
        header = self.root / "compute.h"
        header.write_text(SAMPLE_HEADER, encoding="utf-8")
        # Two tokens with identical dispatch counts (2 each):
        # token 0 (sub 1 @ 1000): CopyGeneralF16 + K999
        # token 1 (sub 2 @ 2000): CastF32F16 + CastF16F32
        # Dispatches appear in reverse file order; sorting by sub_t puts token 0
        # first and token 1 second, so len(counts)//2 == 1 selects token 1.
        profile = self.root / "tie.jsonl"
        rows = [
            {"k": "d", "s": 2, "e": 1},
            {"k": "d", "s": 2, "e": 2},
            {"k": "d", "s": 1, "e": 0},
            {"k": "d", "s": 1, "e": 999},
            {"k": "s", "s": 1, "t": 1000},
            {"k": "s", "s": 2, "t": 2000},
        ]
        profile.write_text(
            "\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8"
        )
        markers = self.root / "markers.jsonl"
        markers.write_text(
            '{"t": 900, "p": "decode_start"}\n{"t": 1500, "p": "tok"}\n',
            encoding="utf-8",
        )
        rc, out, err = run_cli([
            str(profile),
            "--compute-h", str(header),
            "--markers", str(markers),
        ])
        self.assertEqual(rc, 0, err)
        self.assertEqual(err, "")
        self.assertIn("decode tokens: 2; median token dispatches: 2\n", out)
        self.assertIn("  CastF32F16                1\n", out)
        self.assertIn("  CastF16F32                1\n", out)
        self.assertIn("  casts total               2\n", out)

    def test_rejects_zero_and_negative_layers_before_opening_inputs(self) -> None:
        pipe = make_fifo(self.root / "pipe")
        for bad_layers in ("0", "-1", "-24"):
            with self.subTest(layers=bad_layers), watchdog():
                rc, out, err = run_cli([
                    str(pipe),
                    "--compute-h", str(pipe),
                    "--markers", str(pipe),
                    "--layers", bad_layers,
                ])
                self.assertEqual(rc, 1)
                self.assertEqual(out, "")
                self.assertEqual(len(err.splitlines()), 1)
                self.assertRegex(err, r"^sdpa_counts: --layers must be a positive integer")

    def test_refuses_fifo_and_3gib_sparse_on_all_three_inputs(self) -> None:
        profile, header, markers = self.write_valid_fixture()
        pipe = make_fifo(self.root / "pipe")
        huge = sparse_file(self.root / "huge.bin", 3 << 30)

        fifo_cases = [
            ("profile", [str(pipe), "--compute-h", str(header), "--markers", str(markers)]),
            ("compute-h", [str(profile), "--compute-h", str(pipe), "--markers", str(markers)]),
            ("markers", [str(profile), "--compute-h", str(header), "--markers", str(pipe)]),
        ]
        for name, argv in fifo_cases:
            with self.subTest(fifo=name), watchdog():
                rc, out, err = run_cli(argv)
                self.assertEqual(rc, 1)
                self.assertEqual(out, "")
                self.assertEqual(len(err.splitlines()), 1)
                self.assertRegex(err, r"^sdpa_counts: refusing non-regular file:")

        sparse_cases = [
            ("profile", [str(huge), "--compute-h", str(header), "--markers", str(markers)]),
            ("compute-h", [str(profile), "--compute-h", str(huge), "--markers", str(markers)]),
            ("markers", [str(profile), "--compute-h", str(header), "--markers", str(huge)]),
        ]
        for name, argv in sparse_cases:
            with self.subTest(sparse=name):
                rc, out, err = run_cli(argv)
                self.assertEqual(rc, 1)
                self.assertEqual(out, "")
                self.assertEqual(len(err.splitlines()), 1)
                self.assertRegex(err, r"^sdpa_counts: file exceeds ")

    def test_cli_reports_single_line_errors_without_tracebacks(self) -> None:
        profile, header, markers = self.write_valid_fixture()

        deep_file = self.root / "deep.jsonl"
        deep_file.write_text(DEEP_JSON + "\n", encoding="utf-8")
        neg_e = self.root / "neg_e.jsonl"
        neg_e.write_text(
            '{"k":"s","s":1,"t":1000}\n{"k":"d","s":1,"e":-1}\n',
            encoding="utf-8",
        )
        null_k = self.root / "null_k.jsonl"
        null_k.write_text(
            '{"k":null}\n{"k":"s","s":1,"t":1000}\n{"k":"d","s":1,"e":0}\n',
            encoding="utf-8",
        )
        nan_meta = self.root / "nan_meta.jsonl"
        nan_meta.write_text(
            '{"k":"meta","period_ns":NaN}\n'
            '{"k":"s","s":1,"t":1000}\n{"k":"d","s":1,"e":0}\n',
            encoding="utf-8",
        )
        bad_utf8 = self.root / "bad_utf8.jsonl"
        bad_utf8.write_bytes(b"\xff\xfe\n")
        empty_profile = self.root / "empty.jsonl"
        empty_profile.write_text("", encoding="utf-8")
        nl_name = self.root / "missing\nfile.jsonl"

        cases = [
            ("deep", [str(deep_file), "--compute-h", str(header), "--markers", str(markers)],
             r"nests deeper than 32 levels"),
            ("neg-e", [str(neg_e), "--compute-h", str(header), "--markers", str(markers)],
             r"field 'e' must be non-negative, got -1"),
            ("null-k", [str(null_k), "--compute-h", str(header), "--markers", str(markers)],
             r"field 'k' must be a string, got NoneType"),
            ("nan-meta", [str(nan_meta), "--compute-h", str(header), "--markers", str(markers)],
             r"invalid JSON constant 'NaN'"),
            ("bad-utf8", [str(bad_utf8), "--compute-h", str(header), "--markers", str(markers)],
             r"is not valid UTF-8"),
            ("dir", [str(self.root), "--compute-h", str(header), "--markers", str(markers)],
             r"refusing non-regular file:"),
            ("missing", [str(self.root / "missing.jsonl"), "--compute-h", str(header), "--markers", str(markers)],
             r"cannot read "),
            ("newline-path", [str(nl_name), "--compute-h", str(header), "--markers", str(markers)],
             r"cannot read "),
            ("empty-dispatches", [str(empty_profile), "--compute-h", str(header), "--markers", str(markers)],
             r"no decode-token dispatches found"),
        ]
        for name, argv, pattern in cases:
            with self.subTest(case=name):
                rc, out, err = run_cli(argv)
                self.assertEqual(rc, 1)
                self.assertEqual(out, "")
                self.assertEqual(len(err.splitlines()), 1)
                self.assertTrue(err.startswith("sdpa_counts: "), err)
                self.assertNotIn("Traceback", err)
                self.assertRegex(err, pattern)

        if os.geteuid() != 0:
            unreadable = self.root / "unreadable.jsonl"
            unreadable.write_text("{}\n", encoding="utf-8")
            unreadable.chmod(0)
            self.addCleanup(lambda: unreadable.chmod(0o600))
            rc, out, err = run_cli([
                str(unreadable),
                "--compute-h", str(header),
                "--markers", str(markers),
            ])
            self.assertEqual(rc, 1)
            self.assertEqual(out, "")
            self.assertEqual(len(err.splitlines()), 1)
            self.assertRegex(err, r"^sdpa_counts: cannot read ")

    def test_subprocess_cli_end_to_end(self) -> None:
        profile, header, markers = self.write_valid_fixture()
        proc = subprocess.run(
            [
                sys.executable, "-B", str(SCRIPTS_DIR / "sdpa_counts.py"),
                str(profile), "--compute-h", str(header), "--markers", str(markers),
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stderr, "")
        self.assertIn("decode tokens: 2; median token dispatches: 3\n", proc.stdout)


if __name__ == "__main__":
    unittest.main()
