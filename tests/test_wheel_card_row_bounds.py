"""Bounded I/O, atomic receipt write, and CLI flag bounds for scripts/wheel_card_row.py."""
from __future__ import annotations

import errno
import hashlib
import importlib.util
import io
import json
import os
import resource
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import contextmanager, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "wheel_card_row.py"
spec = importlib.util.spec_from_file_location("wheel_card_row_bounds_target", SCRIPT)
wheel_card_row = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wheel_card_row)


class _TestAlarmTimeout(BaseException):
    """Non-OSError sentinel so alarm timeouts cannot be masked by except OSError."""


@contextmanager
def _alarm_guard(seconds: int = 3):
    if not hasattr(signal, "SIGALRM"):
        yield
        return

    def _handle(_signum, _frame):
        raise _TestAlarmTimeout(f"operation blocked past {seconds}s")

    prev = signal.signal(signal.SIGALRM, _handle)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, prev)


def _open_fd_count() -> int | None:
    for proc_fd in ("/proc/self/fd", "/dev/fd"):
        if os.path.isdir(proc_fd):
            try:
                return len(os.listdir(proc_fd))
            except OSError:
                continue
    return None


def _fake_result(extra: dict | None = None) -> dict:
    res = {
        "decode": {
            "median_tok_s": 65.123,
            "output_sha256": ["efb521ae04af" + "0" * 52],
        },
        "prefill": {"median_tok_s": 551.72},
    }
    if extra:
        res.update(extra)
    return res


def _require_posix_perm_enforcement(tmp_dir: Path) -> bool:
    probe = tmp_dir / "_perm_probe"
    probe.mkdir()
    os.chmod(probe, 0o555)
    try:
        try:
            fd = os.open(probe / "x", os.O_WRONLY | os.O_CREAT, 0o600)
        except PermissionError:
            return True
        else:
            os.close(fd)
            return False
    finally:
        os.chmod(probe, 0o700)


class Sha256FileBoundsTest(unittest.TestCase):
    def _assert_no_fd_leak(self, before: int | None) -> None:
        after = _open_fd_count()
        if before is not None and after is not None:
            self.assertEqual(after, before)

    def test_streams_regular_and_multi_chunk_files(self):
        with tempfile.TemporaryDirectory() as td:
            p_empty = Path(td) / "empty.bin"
            p_empty.write_bytes(b"")
            p_small = Path(td) / "small.bin"
            p_small.write_bytes(b"hello wheel card")
            # Multi-chunk (> 1 MiB) payload exercises streaming loop iterations.
            big_payload = (b"0123456789abcdef" * (65536 + 17))
            p_big = Path(td) / "big.bin"
            p_big.write_bytes(big_payload)
            p_link = Path(td) / "small.link"
            p_link.symlink_to(p_small)

            before = _open_fd_count()
            self.assertEqual(
                wheel_card_row.sha256_file(p_empty, max_bytes=0),
                hashlib.sha256(b"").hexdigest(),
            )
            self.assertEqual(
                wheel_card_row.sha256_file(p_small, max_bytes=len(b"hello wheel card")),
                hashlib.sha256(b"hello wheel card").hexdigest(),
            )
            real_read = os.read
            chunk_requests: list[int] = []

            def spy_read(fd, n):
                chunk_requests.append(n)
                return real_read(fd, n)

            with mock.patch.object(wheel_card_row.os, "read", side_effect=spy_read):
                self.assertEqual(
                    wheel_card_row.sha256_file(p_big),
                    hashlib.sha256(big_payload).hexdigest(),
                )
            self.assertGreaterEqual(len(chunk_requests), 2)
            self.assertTrue(
                all(n <= wheel_card_row._HASH_READ_CHUNK for n in chunk_requests)
            )
            self.assertEqual(
                wheel_card_row.sha256_file(p_link),
                hashlib.sha256(b"hello wheel card").hexdigest(),
            )
            self._assert_no_fd_leak(before)

    def test_refuses_exact_cap_plus_one_and_sparse_oversized(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "exact.bin"
            p.write_bytes(b"abcde")
            before = _open_fd_count()
            self.assertEqual(
                wheel_card_row.sha256_file(p, max_bytes=5),
                hashlib.sha256(b"abcde").hexdigest(),
            )
            with self.assertRaises(ValueError):
                wheel_card_row.sha256_file(p, max_bytes=4)

            sparse = Path(td) / "sparse.bin"
            with open(sparse, "wb") as f:
                f.truncate(wheel_card_row.MAX_HASH_FILE_BYTES + 1)
            with mock.patch.object(
                wheel_card_row.os,
                "read",
                side_effect=AssertionError("must fail fast on st_size before reading"),
            ):
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    wheel_card_row.sha256_file(sparse)
            self._assert_no_fd_leak(before)

    def test_refuses_understated_st_size_exceeding_cap(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "growing.bin"
            p.write_bytes(b"1234567890")
            real_fstat = os.fstat

            def fake_fstat(fd):
                st = real_fstat(fd)
                vals = list(st)
                vals[stat.ST_SIZE] = 0
                return os.stat_result(vals)

            before = _open_fd_count()
            real_read = os.read
            req_sizes: list[int] = []

            def spy_read(fd, n):
                req_sizes.append(n)
                return real_read(fd, n)

            with (
                mock.patch.object(wheel_card_row.os, "fstat", side_effect=fake_fstat),
                mock.patch.object(wheel_card_row.os, "read", side_effect=spy_read),
            ):
                with self.assertRaises(ValueError):
                    wheel_card_row.sha256_file(p, max_bytes=5)
            self.assertTrue(req_sizes)
            self.assertTrue(all(n <= 6 for n in req_sizes))
            self._assert_no_fd_leak(before)

    def test_refuses_fifo_symlink_to_fifo_dir_device_and_socket_without_blocking(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fifo = td_path / "in.fifo"
            os.mkfifo(fifo)
            fifo_link = td_path / "link.fifo"
            fifo_link.symlink_to(fifo)
            subdir = td_path / "sub"
            subdir.mkdir()

            before = _open_fd_count()
            for target in (fifo, fifo_link, subdir, Path("/dev/null")):
                with self.subTest(target=str(target)):
                    with _alarm_guard(3):
                        with self.assertRaises(ValueError):
                            wheel_card_row.sha256_file(target)

            # Unix domain socket: os.open raises OSError (ENXIO) non-blockingly.
            sock_path = td_path / "s.sock"
            srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                srv.bind(str(sock_path))
                with _alarm_guard(3):
                    with self.assertRaises((OSError, ValueError)):
                        wheel_card_row.sha256_file(sock_path)
            finally:
                srv.close()
            self._assert_no_fd_leak(before)

    def test_refuses_invalid_paths_and_invalid_max_bytes(self):
        class _BrokenPathLike:
            def __fspath__(self):
                return None

        for bad_path in ("", "a\x00b", "bad\ud800path", b"bytes", 123, _BrokenPathLike()):
            with self.subTest(bad_path=repr(bad_path)):
                with self.assertRaises(ValueError):
                    wheel_card_row.sha256_file(bad_path)  # type: ignore[arg-type]

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "empty.bin"
            p.write_bytes(b"")
            for bad_max in (-1, True, False, 1.5, "10"):
                with self.subTest(bad_max=repr(bad_max)):
                    with self.assertRaisesRegex(ValueError, "non-negative integer"):
                        wheel_card_row.sha256_file(p, max_bytes=bad_max)  # type: ignore[arg-type]

    def test_closes_fd_when_read_or_fstat_raises(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ok.bin"
            p.write_bytes(b"payload")
            before = _open_fd_count()
            with mock.patch.object(wheel_card_row.os, "fstat", side_effect=OSError(errno.EIO, "boom")):
                with self.assertRaises(OSError):
                    wheel_card_row.sha256_file(p)
            with mock.patch.object(wheel_card_row.os, "read", side_effect=OSError(errno.EIO, "boom")):
                with self.assertRaises(OSError):
                    wheel_card_row.sha256_file(p)
            self._assert_no_fd_leak(before)


class LiveBootIdBoundsTest(unittest.TestCase):
    def test_reads_valid_regular_and_procfs_zero_st_size_file(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "boot_id"
            uid = "12345678-1234-5678-9abc-def012345678"
            p.write_text(f"  {uid}\n", encoding="utf-8")
            self.assertEqual(wheel_card_row.live_boot_id(p), uid)

            # Exact cap passes; cap + 1 returns "".
            exact = Path(td) / "exact"
            exact.write_text("a" * 256, encoding="utf-8")
            self.assertEqual(wheel_card_row.live_boot_id(exact), "a" * 256)

            over = Path(td) / "over"
            over.write_text("a" * 257, encoding="utf-8")
            self.assertEqual(wheel_card_row.live_boot_id(over), "")

            # Understated st_size == 0 (procfs) within cap passes; over cap returns "".
            real_fstat = os.fstat

            def zero_size_fstat(fd):
                st = real_fstat(fd)
                vals = list(st)
                vals[stat.ST_SIZE] = 0
                return os.stat_result(vals)

            with mock.patch.object(wheel_card_row.os, "fstat", side_effect=zero_size_fstat):
                self.assertEqual(wheel_card_row.live_boot_id(p), uid)
                self.assertEqual(wheel_card_row.live_boot_id(over), "")

        # Real Linux /proc/sys/kernel/random/boot_id works when present.
        if wheel_card_row.BOOT_ID_PATH.exists():
            self.assertTrue(len(wheel_card_row.live_boot_id()) > 0)

    def test_returns_empty_on_fifo_dir_device_missing_invalid_utf8_and_bad_args(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            fifo = td_path / "boot.fifo"
            os.mkfifo(fifo)
            bad_utf8 = td_path / "bad.bin"
            bad_utf8.write_bytes(b"\xff\xfe\xfd")
            subdir = td_path / "sub"
            subdir.mkdir()

            class _BrokenPathLike:
                def __fspath__(self):
                    return None

            before = _open_fd_count()
            for target in (
                fifo,
                subdir,
                Path("/dev/null"),
                td_path / "missing",
                bad_utf8,
                "",
                "a\x00b",
                _BrokenPathLike(),
            ):
                with self.subTest(target=repr(target)):
                    with _alarm_guard(3):
                        self.assertEqual(wheel_card_row.live_boot_id(target), "")
            self.assertEqual(wheel_card_row.live_boot_id(bad_utf8, max_bytes=-1), "")
            after = _open_fd_count()
            if before is not None and after is not None:
                self.assertEqual(after, before)


class AtomicReceiptWriteTest(unittest.TestCase):
    def _assert_no_fd_leak(self, before: int | None) -> None:
        after = _open_fd_count()
        if before is not None and after is not None:
            self.assertEqual(after, before)

    def test_writes_atomically_and_replaces_existing_regular_file_with_umask_mode(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            out.mkdir()
            dest = out / "cardrow-4b-ctx512.json"
            unrelated = out / ".keep.tmp"
            unrelated.write_text("unrelated\n", encoding="utf-8")

            old_umask = os.umask(0o022)
            try:
                before = _open_fd_count()
                wheel_card_row._write_receipt(dest, _fake_result())
                self._assert_no_fd_leak(before)
            finally:
                os.umask(old_umask)

            st1 = os.lstat(dest)
            self.assertEqual(stat.S_IMODE(st1.st_mode), 0o644)
            self.assertEqual(json.loads(dest.read_text(encoding="utf-8"))["decode"]["median_tok_s"], 65.123)
            self.assertEqual(sorted(p.name for p in out.iterdir()), [".keep.tmp", "cardrow-4b-ctx512.json"])

            # Replacing an existing regular file atomically swaps inode and preserves unrelated files.
            wheel_card_row._write_receipt(dest, _fake_result({"ctx": 2048}))
            st2 = os.lstat(dest)
            self.assertNotEqual(st1.st_ino, st2.st_ino)
            self.assertEqual(json.loads(dest.read_text(encoding="utf-8"))["ctx"], 2048)
            self.assertEqual(unrelated.read_text(encoding="utf-8"), "unrelated\n")
            self.assertEqual(sorted(p.name for p in out.iterdir()), [".keep.tmp", "cardrow-4b-ctx512.json"])
            self.assertTrue(stat.S_ISREG(st2.st_mode))

    def test_refuses_symlinks_directories_and_fifos_before_staging(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            out.mkdir()
            victim = Path(td) / "victim.txt"
            victim.write_text("keep\n", encoding="utf-8")

            link = out / "sym.json"
            link.symlink_to(victim)
            dangling = out / "dangling.json"
            dangling.symlink_to(Path(td) / "nonexistent")
            sub = out / "dir.json"
            sub.mkdir()
            fifo = out / "fifo.json"
            os.mkfifo(fifo)

            before = _open_fd_count()
            for target, expected_errno in (
                (link, errno.ELOOP),
                (dangling, errno.ELOOP),
                (sub, errno.EISDIR),
                (fifo, errno.EINVAL),
            ):
                with self.subTest(target=target.name):
                    with _alarm_guard(3):
                        with self.assertRaises(OSError) as cm:
                            wheel_card_row._write_text_atomic(target, "{}\n")
                    self.assertEqual(cm.exception.errno, expected_errno)

            self.assertEqual(victim.read_text(encoding="utf-8"), "keep\n")
            self.assertTrue(link.is_symlink())
            self.assertTrue(dangling.is_symlink())
            self.assertTrue(sub.is_dir())
            self.assertTrue(fifo.is_fifo())
            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                ["dangling.json", "dir.json", "fifo.json", "sym.json"],
            )
            self._assert_no_fd_leak(before)

    def test_parent_fifo_fails_without_blocking(self):
        with tempfile.TemporaryDirectory() as td:
            fifo = Path(td) / "parent.fifo"
            os.mkfifo(fifo)
            before = _open_fd_count()
            with _alarm_guard(3):
                with self.assertRaises(NotADirectoryError):
                    wheel_card_row._write_text_atomic(fifo / "out.json", "{}\n")
            self._assert_no_fd_leak(before)

    def test_dir_fd_and_temp_open_flags_contract(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "cardrow-4b-ctx512.json"
            real_open = os.open
            recorded = []

            def spy_open(path, flags, mode=0o777, *, dir_fd=None):
                recorded.append((path, flags, mode, dir_fd))
                if dir_fd is None:
                    return real_open(path, flags, mode)
                return real_open(path, flags, mode, dir_fd=dir_fd)

            with mock.patch.object(wheel_card_row.os, "open", side_effect=spy_open):
                wheel_card_row._write_text_atomic(dest, "{}\n")

            self.assertEqual(len(recorded), 2)
            _p_dir, dir_flags, _dir_mode, p_dir_fd = recorded[0]
            self.assertIsNone(p_dir_fd)
            expected_dir_flags = (
                os.O_RDONLY
                | wheel_card_row._O_DIRECTORY
                | wheel_card_row._O_NONBLOCK
                | wheel_card_row._O_CLOEXEC
            )
            self.assertEqual(dir_flags, expected_dir_flags)

            _tmp_name, tmp_flags, tmp_mode, tmp_dir_fd = recorded[1]
            self.assertIsNotNone(tmp_dir_fd)
            expected_tmp_flags = (
                os.O_WRONLY
                | os.O_CREAT
                | os.O_EXCL
                | wheel_card_row._O_NOFOLLOW
                | wheel_card_row._O_CLOEXEC
            )
            self.assertEqual(tmp_flags, expected_tmp_flags)
            self.assertEqual(tmp_mode, 0o666)

    def test_refuses_invalid_output_paths_and_non_str_text(self):
        class _BrokenPathLike:
            def __fspath__(self):
                return None

        for bad_path in (
            "",
            ".",
            "..",
            "/",
            "/tmp/out/",
            "/tmp/out/.",
            "/tmp/out/..",
            "bad\x00path.json",
            "bad\ud800.json",
            b"bytes.json",
            123,
            _BrokenPathLike(),
        ):
            with self.subTest(bad_path=repr(bad_path)):
                with self.assertRaises(OSError) as cm:
                    wheel_card_row._write_text_atomic(bad_path, "{}\n")  # type: ignore[arg-type]
                self.assertEqual(cm.exception.errno, errno.EINVAL)

        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "out.json"
            with self.assertRaises(TypeError):
                wheel_card_row._write_text_atomic(dest, b"{}\n")  # type: ignore[arg-type]
            with self.assertRaises(UnicodeEncodeError):
                wheel_card_row._write_text_atomic(dest, "\ud800")
            self.assertEqual(list(Path(td).iterdir()), [])

    def test_rejects_nan_and_infinity_json_without_touching_disk(self):
        with tempfile.TemporaryDirectory() as td:
            dest = Path(td) / "cardrow-4b-ctx512.json"
            dest.write_text('{"keep": true}\n', encoding="utf-8")
            for bad_val in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(bad_val=bad_val):
                    with self.assertRaises(ValueError):
                        wheel_card_row._write_receipt(dest, _fake_result({"bad": bad_val}))
            self.assertEqual(dest.read_text(encoding="utf-8"), '{"keep": true}\n')
            self.assertEqual([p.name for p in Path(td).iterdir()], ["cardrow-4b-ctx512.json"])

    def test_handles_short_writes_and_retries_temp_collision(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            dest = out / "cardrow-4b-ctx512.json"
            real_write = os.write
            write_calls = []

            def partial_write(fd, buf):
                mv = memoryview(buf)
                write_calls.append(len(mv))
                return real_write(fd, mv[:3])

            tokens = iter(["aaaaaaaaaaaaaaaa", "bbbbbbbbbbbbbbbb"])
            # Pre-plant the first temp name to exercise O_EXCL retry without clobbering it.
            planted = out / ".wheel_card_row.aaaaaaaaaaaaaaaa.tmp"
            planted.write_text("preexisting\n", encoding="utf-8")

            before = _open_fd_count()
            with (
                mock.patch.object(wheel_card_row.secrets, "token_hex", side_effect=lambda _n: next(tokens)),
                mock.patch.object(wheel_card_row.os, "write", side_effect=partial_write),
            ):
                wheel_card_row._write_text_atomic(dest, '{"ok": 123456}\n')
            self._assert_no_fd_leak(before)

            self.assertGreater(len(write_calls), 1)
            self.assertEqual(dest.read_text(encoding="utf-8"), '{"ok": 123456}\n')
            self.assertEqual(planted.read_text(encoding="utf-8"), "preexisting\n")
            self.assertEqual(
                sorted(p.name for p in out.iterdir()),
                [".wheel_card_row.aaaaaaaaaaaaaaaa.tmp", "cardrow-4b-ctx512.json"],
            )

    def test_temp_exhaustion_zero_write_nonreg_fstat_fsync_close_and_replace_errors_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td)
            dest = out / "cardrow-4b-ctx512.json"
            dest.write_text('{"keep": 1}\n', encoding="utf-8")
            unrelated = out / ".other.tmp"
            unrelated.write_text("keep\n", encoding="utf-8")
            orig_ino = dest.stat().st_ino

            def assert_clean():
                self.assertEqual(dest.read_text(encoding="utf-8"), '{"keep": 1}\n')
                self.assertEqual(dest.stat().st_ino, orig_ino)
                self.assertEqual(unrelated.read_text(encoding="utf-8"), "keep\n")
                self.assertEqual(
                    sorted(p.name for p in out.iterdir()),
                    [".other.tmp", "cardrow-4b-ctx512.json"],
                )

            before = _open_fd_count()

            # 16 collisions -> EEXIST
            with mock.patch.object(
                wheel_card_row.secrets, "token_hex", return_value="cccccccccccccccc"
            ):
                colliding = out / ".wheel_card_row.cccccccccccccccc.tmp"
                colliding.write_text("x", encoding="utf-8")
                try:
                    with self.assertRaises(OSError) as cm:
                        wheel_card_row._write_text_atomic(dest, "{}\n")
                    self.assertEqual(cm.exception.errno, errno.EEXIST)
                finally:
                    colliding.unlink()
            assert_clean()

            # Non-regular fstat on staged fd -> EINVAL + cleanup
            real_fstat = os.fstat

            def nonreg_fstat(fd):
                st = real_fstat(fd)
                vals = list(st)
                vals[stat.ST_MODE] = stat.S_IFIFO | 0o600
                return os.stat_result(vals)

            with mock.patch.object(wheel_card_row.os, "fstat", side_effect=nonreg_fstat):
                with self.assertRaises(OSError) as cm:
                    wheel_card_row._write_text_atomic(dest, "{}\n")
                self.assertEqual(cm.exception.errno, errno.EINVAL)
            assert_clean()

            # Zero-byte write -> EIO + cleanup
            with mock.patch.object(wheel_card_row.os, "write", return_value=0):
                with self.assertRaises(OSError) as cm:
                    wheel_card_row._write_text_atomic(dest, "{}\n")
                self.assertEqual(cm.exception.errno, errno.EIO)
            assert_clean()

            # fsync failure -> EIO + cleanup
            with mock.patch.object(
                wheel_card_row.os, "fsync", side_effect=OSError(errno.EIO, "fsync failed")
            ):
                with self.assertRaises(OSError) as cm:
                    wheel_card_row._write_text_atomic(dest, "{}\n")
                self.assertEqual(cm.exception.errno, errno.EIO)
            assert_clean()

            # Delayed close error aborts before os.replace + cleanup
            real_close = os.close
            closed_once = {"hit": False}

            def failing_close(fd):
                if not closed_once["hit"]:
                    closed_once["hit"] = True
                    real_close(fd)
                    raise OSError(errno.EIO, "delayed close error")
                return real_close(fd)

            with (
                mock.patch.object(wheel_card_row.os, "close", side_effect=failing_close),
                mock.patch.object(wheel_card_row.os, "replace") as mock_replace,
            ):
                with self.assertRaises(OSError) as cm:
                    wheel_card_row._write_text_atomic(dest, "{}\n")
                self.assertEqual(cm.exception.errno, errno.EIO)
                mock_replace.assert_not_called()
            assert_clean()

            # os.replace failure cleans up temp file and preserves dest
            with mock.patch.object(
                wheel_card_row.os, "replace", side_effect=OSError(errno.EACCES, "replace denied")
            ):
                with self.assertRaises(OSError) as cm:
                    wheel_card_row._write_text_atomic(dest, "{}\n")
                self.assertEqual(cm.exception.errno, errno.EACCES)
            assert_clean()

            self._assert_no_fd_leak(before)

    def test_rlimit_fsize_preserves_existing_receipt_and_leaves_no_temp_files(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out"
            out.mkdir()
            dest = out / "cardrow-4b-ctx512.json"
            original = '{"keep": true}\n'
            dest.write_text(original, encoding="utf-8")
            orig_ino = dest.stat().st_ino

            child_code = (
                "import importlib.util, resource, signal, sys\n"
                "from pathlib import Path\n"
                "spec = importlib.util.spec_from_file_location('w', sys.argv[1])\n"
                "m = importlib.util.module_from_spec(spec)\n"
                "spec.loader.exec_module(m)\n"
                "signal.signal(signal.SIGXFSZ, signal.SIG_IGN)\n"
                "resource.setrlimit(resource.RLIMIT_FSIZE, (64, 64))\n"
                "m.run_cell = lambda *a, **kw: {\n"
                "  'decode': {'median_tok_s': 65.1, 'output_sha256': ['a'*64]},\n"
                "  'prefill': {'median_tok_s': 500.0}, 'pad': 'x'*2048\n"
                "}\n"
                "m.mesa_pin = lambda: '53ad9af196f5'\n"
                "m.main(['--installed', '--machine', 'M1', '--model', '4b', '--ctx', '512', '--out', sys.argv[2]])\n"
            )
            proc = subprocess.run(
                [sys.executable, "-c", child_code, str(SCRIPT), str(out)],
                stdin=subprocess.DEVNULL,
                env={**os.environ, "MLX_OMARCHY_DEFER_TOKENS": "0"},
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(os.strerror(errno.EFBIG), proc.stderr)
            self.assertIn(str(dest), proc.stderr)
            self.assertEqual(dest.read_text(encoding="utf-8"), original)
            self.assertEqual(dest.stat().st_ino, orig_ino)
            self.assertEqual([p.name for p in out.iterdir()], ["cardrow-4b-ctx512.json"])

    def test_unwritable_output_dir_fails_cleanly_in_main(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            if not _require_posix_perm_enforcement(td_path):
                self.skipTest("POSIX directory permissions not enforced (e.g. root)")
            ro = td_path / "ro"
            ro.mkdir()
            os.chmod(ro, 0o555)
            try:
                err_buf = io.StringIO()
                with (
                    mock.patch.dict(os.environ, {"MLX_OMARCHY_DEFER_TOKENS": "0"}),
                    mock.patch.object(wheel_card_row, "run_cell", return_value=_fake_result()),
                    mock.patch.object(wheel_card_row, "mesa_pin", return_value="53ad9af196f5"),
                    redirect_stderr(err_buf),
                ):
                    with self.assertRaises(SystemExit) as cm:
                        wheel_card_row.main([
                            "--installed", "--machine", "M1",
                            "--model", "4b", "--ctx", "512", "--out", str(ro),
                        ])
                self.assertIn("ERROR: cannot write receipt", str(cm.exception))
            finally:
                os.chmod(ro, 0o700)


class CliAndNumericBoundsTest(unittest.TestCase):
    def test_cli_rejects_bad_out_paths(self):
        for bad_out in ("", "bad\x00dir", "bad\ud800dir"):
            with self.subTest(bad_out=repr(bad_out)):
                err = io.StringIO()
                with redirect_stderr(err):
                    with self.assertRaises(SystemExit) as cm:
                        wheel_card_row.build_parser().parse_args([
                            "--installed", "--machine", "M1", "--out", bad_out,
                        ])
                self.assertEqual(cm.exception.code, 2)
                self.assertIn("--out", err.getvalue())

    def test_cli_accepts_valid_out_and_positive_finite_macos_numbers(self):
        a = wheel_card_row.build_parser().parse_args([
            "--installed", "--machine", "M1", "--out", "out-dir/",
            "--macos-decode", "104.53", "--macos-prefill", "660.26",
        ])
        self.assertEqual(a.out, Path("out-dir/"))
        self.assertAlmostEqual(a.macos_decode, 104.53)
        self.assertAlmostEqual(a.macos_prefill, 660.26)

    def test_cli_rejects_non_finite_and_non_positive_macos_flags(self):
        bad_vals = ("nan", "NaN", "inf", "-inf", "Infinity", "0", "0.0", "-0.0", "-1", "-0.01", "1e-324", "1e309", "abc")
        for flag in ("--macos-decode", "--macos-prefill"):
            for bad in bad_vals:
                with self.subTest(flag=flag, bad=bad):
                    err = io.StringIO()
                    with redirect_stderr(err):
                        with self.assertRaises(SystemExit) as cm:
                            wheel_card_row.build_parser().parse_args([
                                "--installed", "--machine", "M1", f"{flag}={bad}",
                            ])
                    self.assertEqual(cm.exception.code, 2)
                    self.assertIn(flag, err.getvalue())

    def test_print_row_validates_macos_decode_and_prefill(self):
        bad_vals = (float("nan"), float("inf"), float("-inf"), 0.0, -0.0, -1.0, True, False, "nan")
        for bad in bad_vals:
            with self.subTest(field="macos_decode", bad=repr(bad)):
                with self.assertRaises(ValueError):
                    wheel_card_row.print_row(
                        "M1", "4b", 512, _fake_result(), bad, None, "53ad9af196f5", ""  # type: ignore[arg-type]
                    )
            with self.subTest(field="macos_prefill", bad=repr(bad)):
                with self.assertRaises(ValueError):
                    wheel_card_row.print_row(
                        "M1", "4b", 512, _fake_result(), None, bad, "53ad9af196f5", ""  # type: ignore[arg-type]
                    )

    def test_main_happy_path_writes_receipt_and_prints_row(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "nested" / "out"
            stdout_buf = io.StringIO()
            saved_defer = os.environ.get("MLX_OMARCHY_DEFER_TOKENS")
            os.environ["MLX_OMARCHY_DEFER_TOKENS"] = "0"
            try:
                with (
                    mock.patch.object(wheel_card_row, "run_cell", return_value=_fake_result()),
                    mock.patch.object(wheel_card_row, "mesa_pin", return_value="53ad9af196f5"),
                    redirect_stdout(stdout_buf),
                ):
                    wheel_card_row.main([
                        "--installed", "--machine", "M1", "--model", "4b", "--ctx", "512",
                        "--out", str(out), "--macos-decode", "104.53", "--macos-prefill", "660.26",
                    ])
            finally:
                if saved_defer is None:
                    os.environ.pop("MLX_OMARCHY_DEFER_TOKENS", None)
                else:
                    os.environ["MLX_OMARCHY_DEFER_TOKENS"] = saved_defer

            receipt = out / "cardrow-4b-ctx512.json"
            self.assertTrue(receipt.is_file())
            self.assertEqual(json.loads(receipt.read_text(encoding="utf-8"))["decode"]["median_tok_s"], 65.123)
            self.assertIn("62.3% (−37.7%)", stdout_buf.getvalue())

    def test_main_refuses_file_as_out_directory_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            blocker = Path(td) / "not-a-dir"
            blocker.write_text("file\n", encoding="utf-8")
            saved_defer = os.environ.get("MLX_OMARCHY_DEFER_TOKENS")
            os.environ["MLX_OMARCHY_DEFER_TOKENS"] = "0"
            try:
                with self.assertRaises(SystemExit) as cm:
                    wheel_card_row.main([
                        "--installed", "--machine", "M1", "--out", str(blocker),
                    ])
                self.assertIn("ERROR: cannot create output directory", str(cm.exception))
            finally:
                if saved_defer is None:
                    os.environ.pop("MLX_OMARCHY_DEFER_TOKENS", None)
                else:
                    os.environ["MLX_OMARCHY_DEFER_TOKENS"] = saved_defer


if __name__ == "__main__":
    unittest.main()
