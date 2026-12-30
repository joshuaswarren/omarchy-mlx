"""Focused tests for bounded reads and fail-closed traversal in
scripts/check_compute_kernel_wiring.py.

Stdlib only; no compiler, no network, no GPU.
"""

import contextlib
import errno
import importlib.util
import io
import os
import pathlib
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parent.parent
GATE = REPO / "scripts" / "check_compute_kernel_wiring.py"

HEADER = """#pragma once
#include <cstdint>
namespace mlx::core::omarchy {
enum class ComputeKernel : uint16_t {
  @VALUES@,
};
} // namespace mlx::core::omarchy
"""

CPP = """#include "mlx/backend/omarchy/compute.h"
namespace mlx::core::omarchy {{
namespace {{
using ShaderBytes = std::pair<const unsigned char*, size_t>;
ShaderBytes shader_bytes(ComputeKernel kernel) {{
  using namespace shaders;
  switch (kernel) {{
@ROWS@
    case ComputeKernel::Custom:
    case ComputeKernel::Count:
      break;
  }}
  throw std::invalid_argument("[omarchy] invalid compute kernel.");
}}
}} // namespace
}} // namespace mlx::core::omarchy
"""


def _load_module():
    spec = importlib.util.spec_from_file_location("check_compute_kernel_wiring_mod", GATE)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module()


def _row(value, symbol):
    return "    case ComputeKernel::%s:\n      return {%s, %s_size};" % (
        value, symbol, symbol)


def _make_tree(root, values=None, rows=None, targets=None, extra_src="", newline="\n"):
    values = list(values) if values is not None else ["ThingF32", "Custom", "Count"]
    rows = list(rows) if rows is not None else [_row("ThingF32", "thing_f32")]
    targets = list(targets) if targets is not None else [
        "omarchy_shader(thing_f32 shaders/thing.comp)"
    ]
    omarchy = pathlib.Path(root) / "overlay" / "mlx" / "backend" / "omarchy"
    omarchy.mkdir(parents=True)
    header_text = HEADER.replace("@VALUES@", ",\n  ".join(values)).replace("\n", newline)
    cpp_text = CPP.replace("@ROWS@", "\n".join(rows)).replace("\n", newline)
    cmake_text = ("\n".join(targets) + "\n").replace("\n", newline)
    (omarchy / "compute.h").write_bytes(header_text.encode("utf-8"))
    (omarchy / "compute.cpp").write_bytes(cpp_text.encode("utf-8"))
    (omarchy / "CMakeLists.txt").write_bytes(cmake_text.encode("utf-8"))
    for target in targets:
        source = target.split(maxsplit=2)[1].rstrip(")")
        if source.startswith("shaders/"):
            shader = omarchy / source
            shader.parent.mkdir(parents=True, exist_ok=True)
            shader.touch()
    if extra_src:
        (omarchy / "user.cpp").write_bytes(extra_src.encode("utf-8"))
    return pathlib.Path(root), omarchy


def _run_gate(arg, timeout=5):
    return subprocess.run(
        [sys.executable, str(GATE), str(arg)],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=timeout,
    )


def _skip_if_root(case):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        case.skipTest("running as root bypasses chmod permission checks")


@contextlib.contextmanager
def _alarm_timeout(seconds=2):
    """Fail fast instead of hanging CI if a non-blocking open regresses."""
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _on_alarm(_signum, _frame):
        raise TimeoutError("non-blocking operation timed out after %ds" % seconds)

    prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
    prev_alarm = signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev_handler)
        if prev_alarm:
            signal.alarm(prev_alarm)


class BoundedReaderTests(unittest.TestCase):
    def test_exact_size_and_zero_byte_limits(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "sample.h"
            p.write_bytes(b"0123456789")
            self.assertEqual(MOD._read_regular_bytes(p, max_bytes=10), b"0123456789")
            with self.assertRaisesRegex(ValueError, "file exceeds 9 bytes"):
                MOD._read_regular_bytes(p, max_bytes=9)

            empty = pathlib.Path(d) / "empty.h"
            empty.write_bytes(b"")
            self.assertEqual(MOD._read_regular_bytes(empty, max_bytes=0), b"")
            with self.assertRaisesRegex(ValueError, "file exceeds 0 bytes"):
                MOD._read_regular_bytes(p, max_bytes=0)

    def test_oversized_st_size_refused_before_any_read(self):
        with tempfile.TemporaryDirectory() as d:
            big = pathlib.Path(d) / "oversized.cpp"
            with open(big, "wb") as fh:
                fh.truncate(MOD.MAX_SOURCE_BYTES + 1)
            with mock.patch.object(MOD.os, "read", side_effect=AssertionError("read should not run")):
                with self.assertRaisesRegex(ValueError, "file exceeds"):
                    MOD._read_regular_bytes(big, max_bytes=MOD.MAX_SOURCE_BYTES)

    def test_chunked_read_and_understated_st_size(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "grow.cpp"
            p.write_bytes(b"abcdefghij")
            real_read = os.read
            requested = []

            def spy_read(fd, n):
                requested.append(n)
                return real_read(fd, n)

            with mock.patch.object(MOD, "_READ_CHUNK", 3), \
                 mock.patch.object(MOD.os, "read", side_effect=spy_read):
                self.assertEqual(MOD._read_regular_bytes(p, max_bytes=10), b"abcdefghij")
            # Expect 3-byte chunks, remaining 2-byte read, and final 1-byte overflow probe.
            self.assertEqual(requested, [3, 3, 3, 2, 1])

            # Simulate understated st_size (e.g. procfs or concurrently growing file).
            real_fstat = os.fstat

            def fake_fstat(fd):
                st = real_fstat(fd)
                return os.stat_result((
                    st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                    st.st_uid, st.st_gid, 0, st.st_atime, st.st_mtime, st.st_ctime,
                ))

            requested.clear()
            with mock.patch.object(MOD, "_READ_CHUNK", 4), \
                 mock.patch.object(MOD.os, "fstat", side_effect=fake_fstat), \
                 mock.patch.object(MOD.os, "read", side_effect=spy_read):
                with self.assertRaisesRegex(ValueError, "file exceeds 9 bytes"):
                    MOD._read_regular_bytes(p, max_bytes=9)
            self.assertEqual(requested, [4, 4, 2])

            requested.clear()
            with mock.patch.object(MOD, "_READ_CHUNK", 4), \
                 mock.patch.object(MOD.os, "fstat", side_effect=fake_fstat), \
                 mock.patch.object(MOD.os, "read", side_effect=spy_read):
                self.assertEqual(MOD._read_regular_bytes(p, max_bytes=10), b"abcdefghij")
            self.assertEqual(requested, [4, 4, 3, 1])

    def test_short_reads_accumulate_until_eof(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "short.cpp"
            p.write_bytes(b"hello world")
            chunks = iter([b"he", b"llo ", b"world", b""])
            with mock.patch.object(MOD.os, "read", side_effect=lambda fd, n: next(chunks)):
                self.assertEqual(MOD._read_regular_bytes(p, max_bytes=11), b"hello world")

    def test_invalid_max_bytes_and_paths(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "ok.h"
            p.write_bytes(b"x")
            for bad_cap in (-1, True, False, 1.5, "10"):
                with self.assertRaises(ValueError):
                    MOD._read_regular_bytes(p, max_bytes=bad_cap)
            for bad_path in ("", "bad\x00path.h"):
                with self.assertRaises(ValueError):
                    MOD._read_regular_bytes(bad_path, max_bytes=16)

    def test_refuses_non_regular_files_without_blocking(self):
        with tempfile.TemporaryDirectory() as d:
            base = pathlib.Path(d)
            fifo = base / "pipe.cpp"
            os.mkfifo(fifo)
            with _alarm_timeout(2):
                with self.assertRaisesRegex(ValueError, "refusing non-regular file"):
                    MOD._read_regular_bytes(fifo, max_bytes=1024)

            sym_fifo = base / "sym_pipe.cpp"
            os.symlink(fifo, sym_fifo)
            with _alarm_timeout(2):
                with self.assertRaisesRegex(ValueError, "refusing non-regular file"):
                    MOD._read_regular_bytes(sym_fifo, max_bytes=1024)

            sub = base / "adir.cpp"
            sub.mkdir()
            with self.assertRaisesRegex(ValueError, "refusing non-regular file"):
                MOD._read_regular_bytes(sub, max_bytes=1024)

            if os.path.exists("/dev/null"):
                with self.assertRaisesRegex(ValueError, "refusing non-regular file"):
                    MOD._read_regular_bytes("/dev/null", max_bytes=1024)

    def test_symlinks_dangling_loop_and_regular(self):
        with tempfile.TemporaryDirectory() as d:
            base = pathlib.Path(d)
            real = base / "real.cpp"
            real.write_bytes(b"ComputeKernel::ThingF32")
            link = base / "link.cpp"
            os.symlink(real, link)
            self.assertEqual(MOD._read_regular_bytes(link, max_bytes=1024), b"ComputeKernel::ThingF32")

            dangling = base / "dangling.cpp"
            os.symlink(base / "does-not-exist.cpp", dangling)
            with self.assertRaises(FileNotFoundError):
                MOD._read_regular_bytes(dangling, max_bytes=1024)

            loop = base / "loop.cpp"
            os.symlink(loop, loop)
            with self.assertRaises(OSError) as ctx:
                MOD._read_regular_bytes(loop, max_bytes=1024)
            self.assertEqual(ctx.exception.errno, errno.ELOOP)

    def test_closes_fd_on_fstat_and_read_errors(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "err.cpp"
            p.write_bytes(b"abc")
            closed = []
            real_close = os.close

            def track_close(fd):
                closed.append(fd)
                return real_close(fd)

            with mock.patch.object(MOD.os, "close", side_effect=track_close), \
                 mock.patch.object(MOD.os, "fstat", side_effect=OSError(errno.EIO, "bad fstat")):
                with self.assertRaises(OSError) as ctx:
                    MOD._read_regular_bytes(p, max_bytes=64)
            self.assertEqual(ctx.exception.errno, errno.EIO)
            self.assertEqual(len(closed), 1)

            closed.clear()
            with mock.patch.object(MOD.os, "close", side_effect=track_close), \
                 mock.patch.object(MOD.os, "read", side_effect=OSError(errno.EIO, "bad read")):
                with self.assertRaises(OSError) as ctx:
                    MOD._read_regular_bytes(p, max_bytes=64)
            self.assertEqual(ctx.exception.errno, errno.EIO)
            self.assertEqual(len(closed), 1)

    def test_read_regular_text_replacement_and_newlines(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d) / "mix.h"
            p.write_bytes(b"line1\r\nline2\rbad:\xff\n")
            text = MOD._read_regular_text(p, max_bytes=64)
            self.assertEqual(text, "line1\nline2\nbad:\ufffd\n")

    def test_dir_fd_and_display_path(self):
        with tempfile.TemporaryDirectory() as d:
            base = pathlib.Path(d)
            (base / "a.cpp").write_bytes(b"12345")
            seen_flags = []
            real_open = os.open

            def spy_open(path, flags, *args, **kwargs):
                seen_flags.append(flags)
                return real_open(path, flags, *args, **kwargs)

            dir_fd = os.open(base, os.O_RDONLY)
            try:
                with mock.patch.object(MOD.os, "open", side_effect=spy_open):
                    self.assertEqual(
                        MOD._read_regular_bytes("a.cpp", max_bytes=5, dir_fd=dir_fd, display_path="custom/a.cpp"),
                        b"12345",
                    )
                for flag in (MOD._O_NONBLOCK, MOD._O_CLOEXEC, MOD._O_NOCTTY):
                    if flag:
                        self.assertTrue(seen_flags[0] & flag)
                with self.assertRaisesRegex(ValueError, "custom/a.cpp"):
                    MOD._read_regular_bytes("a.cpp", max_bytes=4, dir_fd=dir_fd, display_path="custom/a.cpp")
            finally:
                os.close(dir_fd)


class ParseReferencesTraversalTests(unittest.TestCase):
    def _expect_die(self, fn, *args, **kwargs):
        buf = io.StringIO()
        with mock.patch.object(MOD.sys, "stderr", buf):
            with self.assertRaises(SystemExit) as ctx:
                fn(*args, **kwargs)
        self.assertEqual(ctx.exception.code, 1)
        err = buf.getvalue()
        self.assertTrue(err.startswith("compute-kernel-wiring: "), err)
        return err

    def test_missing_non_dir_and_invalid_overlay_root(self):
        with tempfile.TemporaryDirectory() as d:
            base = pathlib.Path(d)
            err = self._expect_die(MOD.parse_references, base / "missing")
            self.assertIn("missing", err)

            reg = base / "file_overlay"
            reg.write_text("hi")
            err = self._expect_die(MOD.parse_references, reg)
            self.assertIn("not a directory", err)

            fifo = base / "fifo_overlay"
            os.mkfifo(fifo)
            with _alarm_timeout(2):
                err = self._expect_die(MOD.parse_references, fifo)
            self.assertIn("not a directory", err)

            sym_fifo = base / "sym_fifo_overlay"
            os.symlink(fifo, sym_fifo)
            with _alarm_timeout(2):
                err = self._expect_die(MOD.parse_references, sym_fifo)
            self.assertIn("not a directory", err)

            err = self._expect_die(MOD.parse_references, "")
            self.assertIn("invalid directory path", err)

            err = self._expect_die(MOD.parse_references, "bad\x00dir")
            self.assertIn("invalid directory path", err)

            with self.assertRaises(ValueError):
                MOD.parse_references(base, max_bytes=-1)

    def test_open_directory_defensive_fstat_checks_close_fd(self):
        with tempfile.TemporaryDirectory() as d:
            reg = pathlib.Path(d) / "plain.txt"
            reg.write_text("x")
            closed = []
            real_close = os.close

            def track_close(fd):
                closed.append(fd)
                return real_close(fd)

            # Simulate platform where O_DIRECTORY is 0: fstat must still reject non-dir and close fd.
            with mock.patch.object(MOD, "_O_DIRECTORY", 0), \
                 mock.patch.object(MOD.os, "close", side_effect=track_close):
                err = self._expect_die(MOD._open_directory, reg, follow_symlinks=True)
            self.assertIn("not a directory", err)
            self.assertEqual(len(closed), 1)

            closed.clear()
            with mock.patch.object(MOD.os, "close", side_effect=track_close), \
                 mock.patch.object(MOD.os, "fstat", side_effect=OSError(errno.EIO, "fstat boom")):
                err = self._expect_die(MOD._open_directory, d, follow_symlinks=True)
            self.assertIn("cannot traverse", err)
            self.assertEqual(len(closed), 1)

            # follow_symlinks=False must refuse a symlinked directory via O_NOFOLLOW.
            # Linux returns ENOTDIR ("not a directory"); macOS returns ELOOP ("cannot traverse").
            real_sub = pathlib.Path(d) / "real_sub"
            real_sub.mkdir()
            sym_sub = pathlib.Path(d) / "sym_sub"
            os.symlink(real_sub, sym_sub)
            err = self._expect_die(MOD._open_directory, sym_sub, follow_symlinks=False)
            self.assertTrue(
                "not a directory" in err or "cannot traverse" in err, err
            )

    def test_parse_references_dir_open_flags_and_path_sort_order(self):
        with tempfile.TemporaryDirectory() as d:
            overlay = pathlib.Path(d) / "overlay"
            sub = overlay / "a"
            sub.mkdir(parents=True)
            (sub / "x.cpp").write_text("ComputeKernel::Shared\n")
            (overlay / "b.cpp").write_text("ComputeKernel::Shared\n")

            dir_opens = []
            real_open = os.open

            def spy_open(path, flags, *args, **kwargs):
                if kwargs.get("dir_fd") is None:
                    dir_opens.append((path, flags))
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(MOD.os, "open", side_effect=spy_open):
                refs = MOD.parse_references(overlay)

            # Exact sorted(rglob("*")) path ordering parity: overlay/a/x.cpp before overlay/b.cpp.
            self.assertEqual(
                refs["Shared"],
                [f"{sub / 'x.cpp'}:1", f"{overlay / 'b.cpp'}:1"],
            )
            self.assertEqual(len(dir_opens), 2)
            root_flags = dir_opens[0][1]
            sub_flags = dir_opens[1][1]
            for flag in (MOD._O_DIRECTORY, MOD._O_NONBLOCK, MOD._O_CLOEXEC, MOD._O_NOCTTY):
                if flag:
                    self.assertTrue(root_flags & flag, f"missing flag {flag} on root open")
                    self.assertTrue(sub_flags & flag, f"missing flag {flag} on subdir open")
            if MOD._O_NOFOLLOW:
                self.assertFalse(root_flags & MOD._O_NOFOLLOW)
                self.assertTrue(sub_flags & MOD._O_NOFOLLOW)

    def test_emacs_lockfile_ignored_while_prefixed_files_and_dirs_scanned(self):
        with tempfile.TemporaryDirectory() as d:
            base = pathlib.Path(d)
            overlay = base / "overlay"
            overlay.mkdir()
            # Emacs lock files are dangling symlinks named '.#<file>'; pre-push must not break.
            os.symlink("user@host.12345", overlay / ".#compute.cpp")

            # Real files and real directories with a '.#' prefix must still be scanned.
            (overlay / ".#reg.cpp").write_text("ComputeKernel::FromPrefixedFile\n")
            prefixed_dir = overlay / ".#dir"
            prefixed_dir.mkdir()
            (prefixed_dir / "x.cpp").write_text("ComputeKernel::FromPrefixedDir\n")

            hidden_dir = overlay / ".hidden"
            hidden_dir.mkdir()
            (hidden_dir / "real.cpp").write_text("ComputeKernel::HiddenRef\n")

            refs = MOD.parse_references(overlay)
            self.assertEqual(
                refs,
                {
                    "FromPrefixedDir": [f"{prefixed_dir / 'x.cpp'}:1"],
                    "FromPrefixedFile": [f"{overlay / '.#reg.cpp'}:1"],
                    "HiddenRef": [f"{hidden_dir / 'real.cpp'}:1"],
                },
            )

            # A '.#' symlink to a FIFO or symlink loop must still fail closed.
            fifo = base / "p.fifo"
            os.mkfifo(fifo)
            sym_fifo = overlay / ".#fifo.cpp"
            os.symlink(fifo, sym_fifo)
            with _alarm_timeout(2):
                err = self._expect_die(MOD.parse_references, overlay)
            self.assertIn("refusing non-regular file", err)
            sym_fifo.unlink()

            sym_loop = overlay / ".#loop.cpp"
            os.symlink(sym_loop, sym_loop)
            err = self._expect_die(MOD.parse_references, overlay)
            self.assertIn("cannot read", err)

    def test_parse_references_closes_dir_fd_on_error(self):
        with tempfile.TemporaryDirectory() as d:
            overlay = pathlib.Path(d) / "overlay"
            overlay.mkdir()
            os.mkfifo(overlay / "bad.cpp")
            closed = []
            real_close = os.close

            def track_close(fd):
                closed.append(fd)
                return real_close(fd)

            with mock.patch.object(MOD.os, "close", side_effect=track_close):
                err = self._expect_die(MOD.parse_references, overlay)
            self.assertIn("refusing non-regular file", err)
            self.assertEqual(len(closed), 1)

    def test_unreadable_and_unsearchable_dirs_fail_closed(self):
        _skip_if_root(self)
        with tempfile.TemporaryDirectory() as d:
            overlay = pathlib.Path(d) / "overlay"
            overlay.mkdir()
            secret = overlay / "secret"
            secret.mkdir()
            (secret / "ghost.cpp").write_text("ComputeKernel::GhostF32\n")
            os.chmod(secret, 0)
            try:
                err = self._expect_die(MOD.parse_references, overlay)
                self.assertIn("cannot traverse", err)
            finally:
                os.chmod(secret, 0o755)

            # Readable (0444) but unsearchable empty directory must also fail closed.
            empty_no_x = overlay / "empty_no_x"
            empty_no_x.mkdir()
            os.chmod(empty_no_x, 0o444)
            try:
                err = self._expect_die(MOD.parse_references, overlay)
                self.assertIn("cannot traverse", err)
            finally:
                os.chmod(empty_no_x, 0o755)
            empty_no_x.rmdir()

            # Non-source symlink pointing into an unreadable directory cannot be
            # classified and must fail closed.
            ext_locked = pathlib.Path(d) / "ext_locked"
            ext_locked.mkdir()
            (ext_locked / "target").mkdir()
            os.chmod(ext_locked, 0)
            os.symlink(ext_locked / "target", overlay / "mystery")
            try:
                err = self._expect_die(MOD.parse_references, overlay)
                self.assertIn("cannot inspect", err)
            finally:
                os.chmod(ext_locked, 0o755)

    def test_symlinked_dir_and_loops_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            base = pathlib.Path(d)
            overlay = base / "overlay"
            overlay.mkdir()
            outside = base / "outside"
            outside.mkdir()
            (outside / "ghost.cpp").write_text("ComputeKernel::GhostF32\n")

            os.symlink(outside, overlay / "sublink")
            err = self._expect_die(MOD.parse_references, overlay)
            self.assertIn("refusing symlinked directory", err)
            (overlay / "sublink").unlink()

            os.symlink(overlay, overlay / "loopdir")
            err = self._expect_die(MOD.parse_references, overlay)
            self.assertIn("refusing symlinked directory", err)
            (overlay / "loopdir").unlink()

            # Mutual symlink loop without source suffix must also fail closed.
            os.symlink(overlay / "b", overlay / "a")
            os.symlink(overlay / "a", overlay / "b")
            err = self._expect_die(MOD.parse_references, overlay)
            self.assertIn("cannot inspect", err)

    def test_non_source_entries_and_source_named_real_dir(self):
        with tempfile.TemporaryDirectory() as d:
            base = pathlib.Path(d)
            overlay = base / "overlay"
            overlay.mkdir()
            # Non-source FIFO, non-source symlink, and dangling non-source symlink are ignored.
            os.mkfifo(overlay / "ignored.fifo")
            note = base / "note.txt"
            note.write_text("ComputeKernel::Ignored\n")
            os.symlink(note, overlay / "note.txt")
            os.symlink(base / "no-such-note.txt", overlay / "broken.txt")

            # A real directory whose name ends with .cpp is traversed normally.
            dir_cpp = overlay / "dir.cpp"
            dir_cpp.mkdir()
            (dir_cpp / "real.hpp").write_text("ComputeKernel::InsideDir\n")

            # A normal symlink to a regular source file is followed and scanned.
            ext_src = base / "ext.cu"
            ext_src.write_text("ComputeKernel::FromSymlink\n")
            os.symlink(ext_src, overlay / "link.cu")

            refs = MOD.parse_references(overlay)
            self.assertIn("InsideDir", refs)
            self.assertIn("FromSymlink", refs)
            self.assertNotIn("Ignored", refs)

    def test_source_suffix_non_regular_dangling_loop_oversized(self):
        with tempfile.TemporaryDirectory() as d:
            base = pathlib.Path(d)
            overlay = base / "overlay"
            overlay.mkdir()

            # 1. FIFO with source suffix
            fifo = overlay / "a.cpp"
            os.mkfifo(fifo)
            with _alarm_timeout(2):
                err = self._expect_die(MOD.parse_references, overlay)
            self.assertIn("refusing non-regular file", err)
            fifo.unlink()

            # 2. Symlink to FIFO with source suffix
            ext_fifo = base / "ext.fifo"
            os.mkfifo(ext_fifo)
            sym = overlay / "a.cc"
            os.symlink(ext_fifo, sym)
            with _alarm_timeout(2):
                err = self._expect_die(MOD.parse_references, overlay)
            self.assertIn("refusing non-regular file", err)
            sym.unlink()

            # 3. Symlink to directory with source suffix
            sub = base / "somedir"
            sub.mkdir()
            sym_dir = overlay / "a.h"
            os.symlink(sub, sym_dir)
            err = self._expect_die(MOD.parse_references, overlay)
            self.assertIn("refusing non-regular file", err)
            sym_dir.unlink()

            # 4. UNIX socket with source suffix
            if hasattr(socket, "AF_UNIX"):
                sock_path = overlay / "a.hpp"
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                try:
                    s.bind(str(sock_path))
                    err = self._expect_die(MOD.parse_references, overlay)
                    self.assertIn("refusing non-regular file", err)
                finally:
                    s.close()
                    if sock_path.exists():
                        sock_path.unlink()

            # 5. Dangling symlink with source suffix
            dangling = overlay / "dangling.cpp"
            os.symlink(base / "nope.cpp", dangling)
            err = self._expect_die(MOD.parse_references, overlay)
            self.assertIn("cannot read", err)
            dangling.unlink()

            # 6. Symlink loop with source suffix
            loop = overlay / "loop.cpp"
            os.symlink(loop, loop)
            err = self._expect_die(MOD.parse_references, overlay)
            self.assertIn("cannot read", err)
            loop.unlink()

            # 7. Oversized source file via max_bytes parameter
            over = overlay / "over.cpp"
            over.write_bytes(b"a" * 65)
            err = self._expect_die(MOD.parse_references, overlay, max_bytes=64)
            self.assertIn("file exceeds 64 bytes", err)
            self.assertEqual(MOD.parse_references(overlay, max_bytes=65), {})

    def test_unreadable_source_file_fails_closed(self):
        _skip_if_root(self)
        with tempfile.TemporaryDirectory() as d:
            overlay = pathlib.Path(d) / "overlay"
            overlay.mkdir()
            f = overlay / "locked.cpp"
            f.write_text("ComputeKernel::GhostF32\n")
            os.chmod(f, 0)
            try:
                err = self._expect_die(MOD.parse_references, overlay)
                self.assertIn("cannot read", err)
            finally:
                os.chmod(f, 0o644)


class ComputeKernelWiringCLIBoundsTests(unittest.TestCase):
    def _assert_clean_fail(self, proc, expected_substr):
        self.assertEqual(proc.returncode, 1, f"stdout={proc.stdout!r} stderr={proc.stderr!r}")
        self.assertEqual(proc.stdout, "")
        self.assertNotIn("Traceback", proc.stderr)
        self.assertTrue(proc.stderr.startswith("compute-kernel-wiring: "), proc.stderr)
        self.assertIn(expected_substr, proc.stderr)

    def test_real_repo_tree_parity(self):
        p = _run_gate(REPO)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(p.stderr, "")
        self.assertIn("compute-kernel-wiring: ok", p.stdout)

    def test_empty_root_argument_fails_closed(self):
        p = _run_gate("")
        self._assert_clean_fail(p, "invalid repo root")

    def test_fifo_at_required_and_overlay_paths(self):
        for rel in ("compute.h", "compute.cpp", "CMakeLists.txt"):
            with self.subTest(required=rel):
                with tempfile.TemporaryDirectory() as d:
                    r, om = _make_tree(d)
                    (om / rel).unlink()
                    os.mkfifo(om / rel)
                    p = _run_gate(r)
                self._assert_clean_fail(p, "refusing non-regular file")

        with tempfile.TemporaryDirectory() as d:
            r, _ = _make_tree(d)
            os.mkfifo(r / "overlay" / "a.cpp")
            p = _run_gate(r)
        self._assert_clean_fail(p, "refusing non-regular file")

    def test_symlink_to_fifo_at_compute_h_and_overlay(self):
        with tempfile.TemporaryDirectory() as d:
            r, om = _make_tree(d)
            fifo = r / "p.fifo"
            os.mkfifo(fifo)
            (om / "compute.h").unlink()
            os.symlink(fifo, om / "compute.h")
            p = _run_gate(r)
        self._assert_clean_fail(p, "refusing non-regular file")

        with tempfile.TemporaryDirectory() as d:
            r, _ = _make_tree(d)
            fifo = r / "p.fifo"
            os.mkfifo(fifo)
            os.symlink(fifo, r / "overlay" / "a.cpp")
            p = _run_gate(r)
        self._assert_clean_fail(p, "refusing non-regular file")

    def test_unreadable_files_and_subdir_fail_closed(self):
        _skip_if_root(self)
        for rel in ("compute.h", "compute.cpp", "CMakeLists.txt"):
            with self.subTest(required=rel):
                with tempfile.TemporaryDirectory() as d:
                    r, om = _make_tree(d)
                    target = om / rel
                    os.chmod(target, 0)
                    try:
                        p = _run_gate(r)
                    finally:
                        os.chmod(target, 0o644)
                self._assert_clean_fail(p, "cannot read")

        with tempfile.TemporaryDirectory() as d:
            r, _ = _make_tree(d)
            src = r / "overlay" / "a.cpp"
            src.write_text("ComputeKernel::GhostF32\n")
            os.chmod(src, 0)
            try:
                p = _run_gate(r)
            finally:
                os.chmod(src, 0o644)
        self._assert_clean_fail(p, "cannot read")

        with tempfile.TemporaryDirectory() as d:
            r, _ = _make_tree(d)
            sub = r / "overlay" / "secret_dir"
            sub.mkdir()
            (sub / "ghost.cpp").write_text("ComputeKernel::GhostF32\n")
            os.chmod(sub, 0)
            try:
                p = _run_gate(r)
            finally:
                os.chmod(sub, 0o755)
        self._assert_clean_fail(p, "cannot traverse")

    def test_oversized_sparse_files_fail_closed(self):
        with tempfile.TemporaryDirectory() as d:
            r, om = _make_tree(d)
            with open(om / "compute.h", "wb") as fh:
                fh.truncate(MOD.MAX_SOURCE_BYTES + 1)
            p = _run_gate(r)
        self._assert_clean_fail(p, "file exceeds")

        with tempfile.TemporaryDirectory() as d:
            r, _ = _make_tree(d)
            with open(r / "overlay" / "big.cpp", "wb") as fh:
                fh.truncate(MOD.MAX_SOURCE_BYTES + 1)
            p = _run_gate(r)
        self._assert_clean_fail(p, "file exceeds")

    def test_missing_and_non_dir_overlay(self):
        with tempfile.TemporaryDirectory() as d:
            p = _run_gate(d)
        self._assert_clean_fail(p, "missing")

        with tempfile.TemporaryDirectory() as d:
            (pathlib.Path(d) / "overlay").write_text("not a dir")
            p = _run_gate(d)
        self._assert_clean_fail(p, "cannot read")

    def test_symlinked_repo_root_symlinked_source_and_crlf(self):
        with tempfile.TemporaryDirectory() as d:
            base = pathlib.Path(d)
            real_repo = base / "real_repo"
            real_repo.mkdir()
            _make_tree(real_repo, newline="\r\n")
            sym_repo = base / "sym_repo"
            os.symlink(real_repo, sym_repo)
            p = _run_gate(sym_repo)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("compute-kernel-wiring: ok", p.stdout)

            # Symlink to a regular source file with an undeclared reference is caught.
            ext = base / "ext.cpp"
            ext.write_text("int x = sizeof(ComputeKernel::GhostF32);\n")
            os.symlink(ext, real_repo / "overlay" / "ext_link.cpp")
            p = _run_gate(sym_repo)
            self.assertEqual(p.returncode, 1)
            self.assertIn("GhostF32", p.stderr)


if __name__ == "__main__":
    unittest.main()
