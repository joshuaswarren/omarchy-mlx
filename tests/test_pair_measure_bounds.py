"""Bounded I/O, atomic output, and HTTP/SSE lifecycle tests for scripts/pair_measure.py."""
from __future__ import annotations

import errno
import http.client
import http.server
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import tracemalloc
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "pair_measure.py"


def _load_pair_measure():
    spec = importlib.util.spec_from_file_location("pair_measure_under_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pm = _load_pair_measure()


class _ServerContext:
    """Context manager running a ThreadingHTTPServer on an ephemeral loopback port."""

    def __init__(self, handler_cls):
        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        self.server.daemon_threads = True
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class _TrackingHTTPConnection(http.client.HTTPConnection):
    """Subclass of HTTPConnection that records open/close counts for leak checks."""

    created = 0
    closed = 0

    def __init__(self, *args, **kwargs):
        type(self).created += 1
        self._tracked_closed = False
        super().__init__(*args, **kwargs)

    def close(self):
        if not self._tracked_closed:
            self._tracked_closed = True
            type(self).closed += 1
        super().close()

    @classmethod
    def reset(cls):
        cls.created = 0
        cls.closed = 0


class TestCountDispatchBounds(unittest.TestCase):
    def test_missing_empty_directory_and_invalid_paths_return_zero(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertEqual(pm.count_dispatch(""), 0)
            self.assertEqual(pm.count_dispatch(None), 0)
            self.assertEqual(pm.count_dispatch(os.path.join(td, "missing.log")), 0)
            self.assertEqual(pm.count_dispatch(td), 0)
            self.assertEqual(pm.count_dispatch("bad\x00path"), 0)
            self.assertEqual(pm.count_dispatch("bad\ud800path"), 0)
            self.assertEqual(pm.count_dispatch(12345), 0)

    def test_fifo_and_symlink_to_fifo_do_not_block(self):
        with tempfile.TemporaryDirectory() as td:
            fifo = os.path.join(td, "worker.fifo")
            os.mkfifo(fifo)
            link = os.path.join(td, "link.fifo")
            os.symlink(fifo, link)
            self.assertEqual(pm.count_dispatch(fifo), 0)
            self.assertEqual(pm.count_dispatch(link), 0)

    def test_symlink_to_regular_file_counts_matches(self):
        with tempfile.TemporaryDirectory() as td:
            real = os.path.join(td, "real.log")
            link = os.path.join(td, "latest.log")
            with open(real, "wb") as f:
                f.write(b"a [rtmod] DISPATCH b [rtmod] DISPATCH\n")
            os.symlink(real, link)
            self.assertEqual(pm.count_dispatch(link, chunk_size=7), 2)

    def test_unreadable_file_returns_zero(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses chmod 0o000")
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "no_read.log")
            with open(p, "wb") as f:
                f.write(b"[rtmod] DISPATCH\n")
            os.chmod(p, 0o000)
            try:
                self.assertEqual(pm.count_dispatch(p), 0)
            finally:
                os.chmod(p, 0o600)

    def test_chunk_boundary_carryover_and_binary_bytes(self):
        payload = (
            b"prefix"
            + b"[rtmod] DISPATCH"
            + b"[rtmod] DISPATC"  # partial near-miss
            + b"[rtmod] DISPATCH" * 3  # back-to-back
            + b"\xff\xfe\x00[rtmod] DISPATCH\x80"
            + b"x" * 13
            + b"[rtmod] DISPATCH"
        )
        expected = payload.count(pm.DISPATCH_MARKER)
        self.assertEqual(expected, 6)
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "chat.log")
            with open(log, "wb") as f:
                f.write(payload)
            for chunk_size in (1, 2, 3, 7, 15, 16, 17, 31, 64, 1024):
                with self.subTest(chunk_size=chunk_size):
                    self.assertEqual(pm.count_dispatch(log, chunk_size=chunk_size), expected)

            # Self-overlapping marker verifies non-overlapping greedy carryover (max(pos, len-overlap))
            overlap_log = os.path.join(td, "overlap.log")
            overlap_data = b"abababa_ababa_aba"
            with open(overlap_log, "wb") as f:
                f.write(overlap_data)
            with mock.patch.object(pm, "DISPATCH_MARKER", b"aba"):
                want = overlap_data.count(b"aba")
                for chunk_size in (1, 2, 3, 4, 5):
                    with self.subTest(self_overlap_chunk=chunk_size):
                        self.assertEqual(pm.count_dispatch(overlap_log, chunk_size=chunk_size), want)

    def test_sparse_large_file_streams_with_bounded_memory(self):
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "sparse.log")
            size = 64 * 1024 * 1024  # 64 MiB sparse regular file
            with open(log, "wb") as f:
                f.write(b"[rtmod] DISPATCH\n")
                f.seek(size - len(b"[rtmod] DISPATCH\n"))
                f.write(b"[rtmod] DISPATCH\n")
            tracemalloc.start()
            try:
                count = pm.count_dispatch(log, chunk_size=65536)
                _, peak = tracemalloc.get_traced_memory()
            finally:
                tracemalloc.stop()
            self.assertEqual(count, 2)
            self.assertLess(peak, 4 * 1024 * 1024)

    def test_invalid_chunk_size_raises(self):
        for bad in (0, -1, True, False, "16", 1.5):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    pm.count_dispatch("", chunk_size=bad)

    def test_read_error_closes_fd_and_returns_zero(self):
        with tempfile.TemporaryDirectory() as td:
            log = os.path.join(td, "err.log")
            with open(log, "wb") as f:
                f.write(b"[rtmod] DISPATCH\n")
            real_close = os.close
            closed_fds: list[int] = []

            def track_close(fd):
                closed_fds.append(fd)
                return real_close(fd)

            with (
                mock.patch.object(pm.os, "read", side_effect=OSError(errno.EIO, "io err")),
                mock.patch.object(pm.os, "close", side_effect=track_close),
            ):
                self.assertEqual(pm.count_dispatch(log), 0)
            self.assertEqual(len(closed_fds), 1)


class TestLoadRuntimeJsonAndPorts(unittest.TestCase):
    def test_valid_runtime_json_and_extra_fields(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "runtime.json"
            p.write_text(json.dumps({
                "port": 1,
                "cookie": "sid=abc",
                "csrf": "tok-1",
                "extra": "kept",
            }))
            rt = pm.load_runtime_json(p)
            self.assertEqual(rt["port"], 1)
            self.assertEqual(rt["cookie"], "sid=abc")
            self.assertEqual(rt["csrf"], "tok-1")
            self.assertEqual(rt["extra"], "kept")

            p.write_text(json.dumps({"port": 65535, "cookie": "c=1", "csrf": "x"}))
            self.assertEqual(pm.load_runtime_json(p)["port"], 65535)

    def test_fifo_and_directory_rejected_without_blocking(self):
        with tempfile.TemporaryDirectory() as td:
            fifo = os.path.join(td, "rt.fifo")
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, "non-regular"):
                pm.load_runtime_json(fifo)
            with self.assertRaisesRegex(ValueError, "non-regular"):
                pm.load_runtime_json(td)

    def test_size_cap_boundary_and_understated_st_size(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rt.json"
            payload = json.dumps({"port": 8080, "cookie": "a=b", "csrf": "c"}).encode()
            p.write_bytes(payload)
            # Exact boundary succeeds
            rt = pm.load_runtime_json(p, max_bytes=len(payload))
            self.assertEqual(rt["port"], 8080)
            # One byte over fails via st_size check before any os.read
            with mock.patch.object(pm.os, "read", side_effect=AssertionError("should not read oversized st_size")):
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    pm.load_runtime_json(p, max_bytes=len(payload) - 1)
            # Understated st_size (e.g. growing file) still fails during read loop
            real_fstat = os.fstat

            def fake_fstat(fd):
                st = real_fstat(fd)
                return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                                       st.st_uid, st.st_gid, 0, st.st_atime, st.st_mtime, st.st_ctime))

            with mock.patch.object(pm.os, "fstat", side_effect=fake_fstat):
                with self.assertRaisesRegex(ValueError, "exceeds"):
                    pm.load_runtime_json(p, max_bytes=len(payload) - 1)

    def test_invalid_json_encoding_constants_nesting_and_schema(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "rt.json"
            # Valid exact depth boundary (32 levels: root object + 31 nested arrays) and string-with-brackets
            at_limit = (
                b'{"port": 8080, "cookie": "sid=a\\tb", "csrf": "c", '
                b'"str_brackets": "' + b"[" * 80 + b'\\"\\\\", "deep": '
                + b"[" * (pm.MAX_JSON_DEPTH - 1) + b"1" + b"]" * (pm.MAX_JSON_DEPTH - 1)
                + b"}"
            )
            p.write_bytes(at_limit)
            self.assertEqual(pm.load_runtime_json(p)["port"], 8080)

            too_deep_valid_obj = (
                b'{"port": 8080, "cookie": "a=b", "csrf": "c", "deep": '
                + b"[" * pm.MAX_JSON_DEPTH + b"1" + b"]" * pm.MAX_JSON_DEPTH
                + b"}"
            )
            unmatched_close_bypass = b"}" * 40 + b"[" * 40 + b"]" * 40
            with self.assertRaisesRegex(ValueError, "unexpected closing"):
                pm._check_json_depth(unmatched_close_bypass.decode("ascii"))
            bad_raws = [
                b"\xff\xfe",
                b"{not json",
                b'{"port": 8080, "cookie": "a=b", "csrf": "c", "x": NaN}',
                b'{"port": 8080, "cookie": "a=b", "csrf": "c", "x": Infinity}',
                b'{"port": 8080, "cookie": "a=b", "csrf": "c", "x": 1e999}',
                b'{"port": 8080, "cookie": "a=b", "csrf": "c", "x": -1e999}',
                too_deep_valid_obj,
                unmatched_close_bypass,
                b"[" * 5000 + b"]" * 5000,
                b"[]",
                b"null",
                json.dumps({"cookie": "a=b", "csrf": "c"}).encode(),
                json.dumps({"port": True, "cookie": "a=b", "csrf": "c"}).encode(),
                json.dumps({"port": False, "cookie": "a=b", "csrf": "c"}).encode(),
                json.dumps({"port": 0, "cookie": "a=b", "csrf": "c"}).encode(),
                json.dumps({"port": -1, "cookie": "a=b", "csrf": "c"}).encode(),
                json.dumps({"port": 65536, "cookie": "a=b", "csrf": "c"}).encode(),
                json.dumps({"port": "8080", "cookie": "a=b", "csrf": "c"}).encode(),
                json.dumps({"port": 8080, "csrf": "c"}).encode(),
                json.dumps({"port": 8080, "cookie": "", "csrf": "c"}).encode(),
                json.dumps({"port": 8080, "cookie": "   ", "csrf": "c"}).encode(),
                json.dumps({"port": 8080, "cookie": "a=b\r\nX: 1", "csrf": "c"}).encode(),
                json.dumps({"port": 8080, "cookie": "a=b\x01c", "csrf": "c"}).encode(),
                json.dumps({"port": 8080, "cookie": "a=b\x7fc", "csrf": "c"}).encode(),
                json.dumps({"port": 8080, "cookie": "sid=\u2603", "csrf": "c"}).encode(),
                json.dumps({"port": 8080, "cookie": "a=b"}).encode(),
                json.dumps({"port": 8080, "cookie": "a=b", "csrf": ""}).encode(),
                json.dumps({"port": 8080, "cookie": "a=b", "csrf": "   "}).encode(),
                json.dumps({"port": 8080, "cookie": "a=b", "csrf": "t\n1"}).encode(),
                json.dumps({"port": 8080, "cookie": "a=b", "csrf": "t\x0b1"}).encode(),
                json.dumps({"port": 8080, "cookie": "a=b", "csrf": "t\u01001"}).encode(),
                json.dumps({"port": 8080, "cookie": "a=b", "csrf": 123}).encode(),
            ]
            # Overflow float must not interpolate a huge token into ValueError
            with self.assertRaises(ValueError) as ov_ctx:
                pm._loads_json_bytes(b"1" + b"0" * 1000 + b"e999")
            self.assertEqual(str(ov_ctx.exception), "non-finite JSON number")

            for idx, raw in enumerate(bad_raws):
                with self.subTest(idx=idx):
                    p.write_bytes(raw)
                    with self.assertRaises(ValueError):
                        pm.load_runtime_json(p)

    def test_validate_port_bounds(self):
        self.assertEqual(pm.validate_port(1), 1)
        self.assertEqual(pm.validate_port(65535), 65535)
        self.assertEqual(pm.validate_port(0, allow_zero=True), 0)
        self.assertEqual(pm.validate_port(1, allow_zero=True), 1)
        self.assertEqual(pm.validate_port(65535, allow_zero=True), 65535)
        for bad in (0, -1, 65536, True, False, "80", 80.0, None):
            with self.subTest(allow_zero=False, bad=bad):
                with self.assertRaises(ValueError):
                    pm.validate_port(bad, allow_zero=False)
        for bad in (-1, 65536, True, False, "0", None):
            with self.subTest(allow_zero=True, bad=bad):
                with self.assertRaises(ValueError):
                    pm.validate_port(bad, allow_zero=True)

    def test_invalid_path_and_max_bytes(self):
        for bad_path in ("", "a\x00b", "a\ud800b", None):
            with self.assertRaises(ValueError):
                pm.load_runtime_json(bad_path)
        for bad_cap in (-1, True, False, "10"):
            with self.assertRaises(ValueError):
                pm.load_runtime_json("/nonexistent", max_bytes=bad_cap)


class TestWriteJsonAtomic(unittest.TestCase):
    def test_creates_parent_and_replaces_atomically(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "sub" / "nested" / "out.json"
            pm.write_json_atomic(out, {"a": 1})
            self.assertEqual(json.loads(out.read_text()), {"a": 1})
            ino1 = out.stat().st_ino
            self.assertEqual(list(out.parent.glob(".pair_measure.*.tmp")), [])

            pm.write_json_atomic(out, {"a": 2})
            self.assertEqual(json.loads(out.read_text()), {"a": 2})
            ino2 = out.stat().st_ino
            self.assertNotEqual(ino1, ino2)
            self.assertEqual(list(out.parent.glob(".pair_measure.*.tmp")), [])

    def test_preserves_existing_0600_mode_and_stages_owner_only(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "secret.json"
            out.write_text('{"old": 1}')
            os.chmod(out, 0o600)
            old_umask = os.umask(0o022)
            created_modes: list[int] = []
            real_open = os.open

            def spy_open(path, flags, mode=0o777, *a, **kw):
                if "dir_fd" in kw and (flags & os.O_CREAT):
                    created_modes.append(mode)
                return real_open(path, flags, mode, *a, **kw)

            try:
                with mock.patch.object(pm.os, "open", side_effect=spy_open):
                    pm.write_json_atomic(out, {"new": 2})
            finally:
                os.umask(old_umask)
            self.assertEqual(created_modes, [0o600])
            self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o600)
            self.assertEqual(json.loads(out.read_text()), {"new": 2})

            # Also verify existing 0o640 mode is preserved via fchmod while still staging at 0o600
            out640 = Path(td) / "group.json"
            out640.write_text('{"old": 1}')
            os.chmod(out640, 0o640)
            created_modes.clear()
            old_umask = os.umask(0o022)
            try:
                with mock.patch.object(pm.os, "open", side_effect=spy_open):
                    pm.write_json_atomic(out640, {"new": 3})
            finally:
                os.umask(old_umask)
            self.assertEqual(created_modes, [0o600])
            self.assertEqual(stat.S_IMODE(out640.stat().st_mode), 0o640)

    def test_refuses_symlink_directory_fifo_and_bad_paths(self):
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            real = td_path / "real.json"
            real.write_text("keep-me")
            sym = td_path / "sym.json"
            os.symlink(real, sym)
            with self.assertRaises(OSError) as ctx:
                pm.write_json_atomic(sym, {"x": 1})
            self.assertEqual(ctx.exception.errno, errno.ELOOP)
            self.assertEqual(real.read_text(), "keep-me")
            self.assertEqual(list(td_path.glob(".pair_measure.*.tmp")), [])

            dangling = td_path / "dangling.json"
            os.symlink(td_path / "nowhere.json", dangling)
            with self.assertRaises(OSError) as ctx:
                pm.write_json_atomic(dangling, {"x": 1})
            self.assertEqual(ctx.exception.errno, errno.ELOOP)
            self.assertFalse((td_path / "nowhere.json").exists())

            sub = td_path / "adir"
            sub.mkdir()
            with self.assertRaises(IsADirectoryError):
                pm.write_json_atomic(sub, {"x": 1})

            fifo = td_path / "out.fifo"
            os.mkfifo(fifo)
            with self.assertRaises(OSError) as ctx:
                pm.write_json_atomic(fifo, {"x": 1})
            self.assertEqual(ctx.exception.errno, errno.EINVAL)

            for bad in ("", "a\x00b", "a\ud800b", ".", "..", f"{td}/", f"{td}/.", f"{td}/..", "/"):
                with self.subTest(bad=bad):
                    with self.assertRaises(OSError) as ctx:
                        pm.write_json_atomic(bad, {"x": 1})
                    self.assertEqual(ctx.exception.errno, errno.EINVAL)

    def test_rejects_non_finite_before_touching_disk(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "uncreated" / "out.json"
            for bad in (float("nan"), float("inf"), float("-inf")):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        pm.write_json_atomic(out, {"v": bad})
            self.assertFalse(out.parent.exists())

    def test_short_writes_and_order_fsync_close_replace(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.json"
            events: list[str] = []
            real_write = os.write
            real_fsync = os.fsync
            real_close = os.close
            real_replace = os.replace

            def short_write(fd, data):
                chunk = bytes(data)[:5]
                return real_write(fd, chunk)

            def track_fsync(fd):
                events.append("fsync")
                return real_fsync(fd)

            def track_close(fd):
                events.append("close")
                return real_close(fd)

            def track_replace(*a, **kw):
                events.append("replace")
                return real_replace(*a, **kw)

            with (
                mock.patch.object(pm.os, "write", side_effect=short_write),
                mock.patch.object(pm.os, "fsync", side_effect=track_fsync),
                mock.patch.object(pm.os, "close", side_effect=track_close),
                mock.patch.object(pm.os, "replace", side_effect=track_replace),
            ):
                pm.write_json_atomic(out, {"hello": "world", "nums": [1, 2, 3]})
            self.assertEqual(json.loads(out.read_text()), {"hello": "world", "nums": [1, 2, 3]})
            self.assertEqual(events[:4], ["fsync", "close", "replace", "fsync"])

            # Directory fsync errors after replace are suppressed cleanly
            fsync_calls = [0]

            def fail_second_fsync(fd):
                fsync_calls[0] += 1
                if fsync_calls[0] == 2:
                    raise OSError(errno.EINVAL, "dir fsync unsupported")
                return real_fsync(fd)

            with mock.patch.object(pm.os, "fsync", side_effect=fail_second_fsync):
                pm.write_json_atomic(out, {"after_dir_fsync_err": True})
            self.assertEqual(json.loads(out.read_text()), {"after_dir_fsync_err": True})

    def test_mid_write_and_replace_errors_cleanup_temp_and_preserve_target(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.json"
            out.write_text('{"old": true}')

            with mock.patch.object(pm.os, "write", return_value=0):
                with self.assertRaises(OSError) as ctx:
                    pm.write_json_atomic(out, {"new": True})
                self.assertEqual(ctx.exception.errno, errno.EIO)
            self.assertEqual(out.read_text(), '{"old": true}')
            self.assertEqual(list(Path(td).glob(".pair_measure.*.tmp")), [])

            with mock.patch.object(pm.os, "fsync", side_effect=OSError(errno.ENOSPC, "no space")):
                with self.assertRaises(OSError) as ctx:
                    pm.write_json_atomic(out, {"new": True})
                self.assertEqual(ctx.exception.errno, errno.ENOSPC)
            self.assertEqual(out.read_text(), '{"old": true}')
            self.assertEqual(list(Path(td).glob(".pair_measure.*.tmp")), [])

            with mock.patch.object(pm.os, "replace", side_effect=OSError(errno.EACCES, "denied")):
                with self.assertRaises(OSError) as ctx:
                    pm.write_json_atomic(out, {"new": True})
                self.assertEqual(ctx.exception.errno, errno.EACCES)
                self.assertEqual(ctx.exception.filename, str(out))
            self.assertEqual(out.read_text(), '{"old": true}')
            self.assertEqual(list(Path(td).glob(".pair_measure.*.tmp")), [])

            # Non-regular staged fstat refuses with EINVAL and cleans up temp file
            real_fstat = os.fstat

            def non_reg_fstat(fd):
                st = real_fstat(fd)
                return os.stat_result((stat.S_IFIFO | 0o600, st.st_ino, st.st_dev, st.st_nlink,
                                       st.st_uid, st.st_gid, st.st_size, st.st_atime, st.st_mtime, st.st_ctime))

            with mock.patch.object(pm.os, "fstat", side_effect=non_reg_fstat):
                with self.assertRaises(OSError) as ctx:
                    pm.write_json_atomic(out, {"new": True})
                self.assertEqual(ctx.exception.errno, errno.EINVAL)
            self.assertEqual(out.read_text(), '{"old": true}')
            self.assertEqual(list(Path(td).glob(".pair_measure.*.tmp")), [])

    def test_temp_name_collision_retry_and_exhaustion(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "out.json"
            existing_tmp = Path(td) / ".pair_measure.deadbeefcafebabe.tmp"
            existing_tmp.write_text("do-not-touch")
            tokens = iter(["deadbeefcafebabe", "1122334455667788"])
            with mock.patch.object(pm.secrets, "token_hex", side_effect=lambda _n: next(tokens)):
                pm.write_json_atomic(out, {"ok": 1})
            # Real kernel O_EXCL refused overwriting the pre-existing colliding temp file
            self.assertEqual(existing_tmp.read_text(), "do-not-touch")
            self.assertEqual(json.loads(out.read_text()), {"ok": 1})

            with mock.patch.object(pm.secrets, "token_hex", return_value="deadbeefcafebabe"):
                with self.assertRaises(OSError) as ctx:
                    pm.write_json_atomic(out, {"ok": 2})
                self.assertEqual(ctx.exception.errno, errno.EEXIST)
            self.assertEqual(existing_tmp.read_text(), "do-not-touch")


class TestHttpGetAndPostBounds(unittest.TestCase):
    def test_http_get_bounds_errors_and_connection_close(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/ok;p=1?x=1":
                    body = json.dumps({"peak": 42, "cookie": self.headers.get("Cookie"), "path": self.path}).encode()
                    self.send_response(200)
                elif self.path == "/exact":
                    body = b'{"a":1234}'  # 10 bytes
                    self.send_response(200)
                elif self.path == "/huge":
                    body = b"{" + b" " * 2048 + b"}"
                    self.send_response(200)
                elif self.path == "/badjson":
                    body = b"not-json"
                    self.send_response(200)
                elif self.path == "/nan":
                    body = b'{"x": NaN}'
                    self.send_response(200)
                elif self.path == "/overflow":
                    body = b'{"peak": 1e999}'
                    self.send_response(200)
                elif self.path == "/badutf8":
                    body = b"\xff\xfe"
                    self.send_response(200)
                elif self.path == "/err":
                    body = b"x" * 10000
                    self.send_response(503)
                else:
                    body = b"{}"
                    self.send_response(404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass

        _TrackingHTTPConnection.reset()
        with _ServerContext(Handler) as srv, mock.patch.object(pm.http.client, "HTTPConnection", _TrackingHTTPConnection):
            base = f"http://127.0.0.1:{srv.port}"
            self.assertEqual(
                pm.http_get(f"{base}/ok;p=1?x=1", cookies="k=v"),
                {"peak": 42, "cookie": "k=v", "path": "/ok;p=1?x=1"},
            )
            self.assertEqual(pm.http_get(f"{base}/exact", max_bytes=10), {"a": 1234})
            with self.assertRaisesRegex(RuntimeError, "exceeded 9 bytes"):
                pm.http_get(f"{base}/exact", max_bytes=9)
            with self.assertRaisesRegex(RuntimeError, "exceeded 128 bytes"):
                pm.http_get(f"{base}/huge", max_bytes=128)
            self.assertIsNone(pm.http_get(f"{base}/badjson"))
            self.assertIsNone(pm.http_get(f"{base}/nan"))
            self.assertIsNone(pm.http_get(f"{base}/overflow"))
            self.assertIsNone(pm.http_get(f"{base}/badutf8"))
            self.assertIsNone(pm.http_get(f"{base}/err", max_bytes=10))
        self.assertGreater(_TrackingHTTPConnection.created, 0)
        self.assertEqual(_TrackingHTTPConnection.created, _TrackingHTTPConnection.closed)

    def test_http_post_bounds_non_json_errors_and_connection_close(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/ok":
                    body = json.dumps({
                        "id": "c1",
                        "origin": self.headers.get("Origin"),
                        "cookie": self.headers.get("Cookie"),
                        "csrf": self.headers.get("X-Assistant-CSRF"),
                    }).encode()
                    self.send_response(200)
                elif self.path == "/err_html":
                    body = b"<html>502 Bad Gateway\x1b[31m\r\n</html>"
                    self.send_response(502)
                elif self.path == "/err_empty":
                    body = b""
                    self.send_response(500)
                elif self.path == "/err_json":
                    body = json.dumps({"detail": "bad input"}).encode()
                    self.send_response(400)
                elif self.path == "/err_json_long":
                    body = json.dumps({"detail": "\u00e9" * (pm.MAX_ERROR_SNIPPET_BYTES + 200)}).encode()
                    self.send_response(400)
                elif self.path == "/err_nuls":
                    body = b"\x00" * pm.MAX_ERROR_SNIPPET_BYTES
                    self.send_response(500)
                elif self.path == "/err_surrogate":
                    body = b'{"err": "\\ud800"}'
                    self.send_response(400)
                elif self.path == "/err_huge":
                    body = b"E" * 2048
                    self.send_response(500)
                elif self.path == "/ok_html":
                    body = b"<html>unexpected</html>"
                    self.send_response(200)
                elif self.path == "/ok_huge":
                    body = b'{"x":"' + b"A" * 2048 + b'"}'
                    self.send_response(200)
                else:
                    body = b"{}"
                    self.send_response(404)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                try:
                    self.wfile.write(body)
                except OSError:
                    pass

        _TrackingHTTPConnection.reset()
        with _ServerContext(Handler) as srv, mock.patch.object(pm.http.client, "HTTPConnection", _TrackingHTTPConnection):
            base = f"http://127.0.0.1:{srv.port}"
            res = pm.http_post(f"{base}/ok", {"save": False}, cookies="s=1", csrf="tok")
            self.assertEqual(res["id"], "c1")
            self.assertEqual(res["origin"], f"http://127.0.0.1:{srv.port}")
            self.assertEqual(res["cookie"], "s=1")
            self.assertEqual(res["csrf"], "tok")

            with self.assertRaises(RuntimeError) as ctx_html:
                pm.http_post(f"{base}/err_html", {})
            msg_html = str(ctx_html.exception)
            self.assertIn("POST /err_html: 502", msg_html)
            self.assertIn("Bad Gateway", msg_html)
            self.assertNotIn("\x1b", msg_html)
            self.assertNotIn("\n", msg_html)
            with self.assertRaisesRegex(RuntimeError, r"POST /err_empty: 500 \(empty body\)"):
                pm.http_post(f"{base}/err_empty", {})
            with self.assertRaisesRegex(RuntimeError, r"POST /err_json: 400 .*bad input"):
                pm.http_post(f"{base}/err_json", {})
            with self.assertRaises(RuntimeError) as ctx_long:
                pm.http_post(f"{base}/err_json_long", {})
            msg_long = str(ctx_long.exception)
            self.assertTrue(msg_long.endswith("..."))
            # Escape first, then cap to exact MAX_ERROR_SNIPPET_BYTES (including '...')
            self.assertLessEqual(
                len(msg_long.split("400 ", 1)[1].encode("utf-8")),
                pm.MAX_ERROR_SNIPPET_BYTES,
            )
            with self.assertRaises(RuntimeError) as ctx_nuls:
                pm.http_post(f"{base}/err_nuls", {})
            self.assertLessEqual(
                len(str(ctx_nuls.exception).split("500 ", 1)[1].encode("utf-8")),
                pm.MAX_ERROR_SNIPPET_BYTES,
            )
            with self.assertRaisesRegex(RuntimeError, r"POST /err_surrogate: 400 .*ud800"):
                pm.http_post(f"{base}/err_surrogate", {})
            with self.assertRaisesRegex(RuntimeError, r"POST /err_huge: 500 .*truncated, >64 bytes"):
                pm.http_post(f"{base}/err_huge", {}, max_bytes=64)
            with self.assertRaisesRegex(RuntimeError, r"POST /ok_html: 200 invalid JSON"):
                pm.http_post(f"{base}/ok_html", {})
            with self.assertRaisesRegex(RuntimeError, r"POST /ok_huge: response exceeded 64 bytes"):
                pm.http_post(f"{base}/ok_huge", {}, max_bytes=64)

        self.assertGreater(_TrackingHTTPConnection.created, 0)
        self.assertEqual(_TrackingHTTPConnection.created, _TrackingHTTPConnection.closed)

    def test_http_closes_connection_on_timeout_and_validates_inputs(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        accepted = []
        stop_ev = threading.Event()

        def hold_open():
            for _ in range(2):
                try:
                    conn, _ = sock.accept()
                    accepted.append(conn)
                    conn.recv(4096)
                except OSError:
                    break
            stop_ev.wait(1.0)

        t = threading.Thread(target=hold_open, daemon=True)
        t.start()
        _TrackingHTTPConnection.reset()
        try:
            with mock.patch.object(pm.http.client, "HTTPConnection", _TrackingHTTPConnection):
                with self.assertRaises(TimeoutError):
                    pm.http_get(f"http://127.0.0.1:{port}/slow", timeout=0.1)
                with self.assertRaises(TimeoutError):
                    pm.http_post(f"http://127.0.0.1:{port}/slow", {"a": 1}, timeout=0.1)
            self.assertEqual(_TrackingHTTPConnection.created, 2)
            self.assertEqual(_TrackingHTTPConnection.closed, 2)
        finally:
            stop_ev.set()
            for conn in accepted:
                conn.close()
            sock.close()
            t.join(timeout=2)

        # Input validations (never open connection)
        with self.assertRaises(ValueError):
            pm.http_get("https://127.0.0.1:80/x")
        with self.assertRaises(ValueError):
            pm.http_get("http://127.0.0.1:80/x", timeout=0)
        with self.assertRaises(ValueError):
            pm.http_get("http://127.0.0.1:80/x", timeout=float("nan"))
        with self.assertRaises(ValueError):
            pm.http_get("http://127.0.0.1:80/x", cookies="a\r\nb")
        with self.assertRaises(ValueError):
            pm.http_get("http://127.0.0.1:80/x", cookies="a\x01b")
        with self.assertRaises(ValueError):
            pm.http_get("http://127.0.0.1:80/x", cookies="sid=\u2603")
        with self.assertRaises(ValueError):
            pm.http_post("http://127.0.0.1:80/x", {}, csrf="tok\x7f1")
        with self.assertRaises(ValueError):
            pm.http_post("http://127.0.0.1:80/x", {"v": float("nan")})

    def test_http_get_and_post_enforce_absolute_deadline_on_trickled_headers(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(2)
        port = sock.getsockname()[1]
        accepted = []
        stop_ev = threading.Event()

        def trickle_headers():
            for _ in range(2):
                try:
                    conn, _ = sock.accept()
                    accepted.append(conn)
                    conn.recv(4096)
                    hdr = b"HTTP/1.1 200 OK\r\nX-Pad: " + b"a" * 200 + b"\r\n\r\n{}"
                    for b in hdr:
                        if stop_ev.is_set():
                            break
                        conn.sendall(bytes([b]))
                        stop_ev.wait(0.01)
                except OSError:
                    pass

        t = threading.Thread(target=trickle_headers, daemon=True)
        t.start()
        _TrackingHTTPConnection.reset()
        try:
            with mock.patch.object(pm.http.client, "HTTPConnection", _TrackingHTTPConnection):
                t0 = pm.time.monotonic()
                with self.assertRaises(TimeoutError):
                    pm.http_get(f"http://127.0.0.1:{port}/slow", timeout=0.18)
                self.assertLess(pm.time.monotonic() - t0, 0.75)

                t1 = pm.time.monotonic()
                with self.assertRaises(TimeoutError):
                    pm.http_post(f"http://127.0.0.1:{port}/slow", {"a": 1}, timeout=0.18)
                self.assertLess(pm.time.monotonic() - t1, 0.75)
            self.assertEqual(_TrackingHTTPConnection.created, 2)
            self.assertEqual(_TrackingHTTPConnection.closed, 2)
        finally:
            stop_ev.set()
            for conn in accepted:
                conn.close()
            sock.close()
            t.join(timeout=2)


class TestWaitForSseTextBounds(unittest.TestCase):
    def test_valid_stream_reconnect_monotonic_ts_and_malformed_skip(self):
        requests_seen: list[str] = []

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                requests_seen.append(self.path)
                if len(requests_seen) == 1:
                    # First attempt returns 503 with large body; client must not hang or leak
                    self.send_response(503)
                    self.send_header("Content-Length", "100000")
                    self.end_headers()
                    return
                if len(requests_seen) == 2:
                    # Second attempt sends malformed frames, other turn, one valid text, then EOF
                    lines = [
                        b": keepalive\n",
                        b"data: not-json\n",
                        b"data: [1, 2, 3]\n",
                        b'data: {"sequence": true, "turn_id": "t1", "type": "text", "data": {"text": "bad"}}\n',
                        b'data: {"sequence": -1, "turn_id": "t1", "type": "text", "data": {"text": "bad"}}\n',
                        b'data: {"sequence": 1, "turn_id": "t1", "type": "text", "data": {"text": 123}}\n',
                        b'data: {"sequence": 2, "turn_id": "other", "type": "text", "data": {"text": "skip"}}\n',
                        b'data: {"sequence": 3, "turn_id": "t1", "type": "text", "data": {"text": "Hel"}}\n',
                        # Out-of-order lower sequence must not rewind cursor below 3
                        b'data: {"sequence": 1, "turn_id": "other", "type": "text", "data": {"text": "old"}}\n',
                    ]
                    body = b"".join(lines)
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                # Third attempt replays seq=3 for the same turn (must be skipped!) then completes
                lines = [
                    b'data: {"sequence": 3, "turn_id": "t1", "type": "text", "data": {"text": "Hel"}}\n',
                    b'data: {"sequence": 4, "turn_id": "t1", "type": "text", "data": {"text": "lo"}}\n',
                    b'data: {"sequence": 5, "turn_id": "t1", "type": "done", "data": {"ok": true, "harness_error": true}}\n',
                ]
                body = b"".join(lines)
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        class _NoWallTimeProxy:
            monotonic = staticmethod(pm.time.monotonic)
            sleep = staticmethod(lambda _s: None)

            @staticmethod
            def time():
                raise AssertionError("wait_for_sse_text must not call time.time")

        _TrackingHTTPConnection.reset()
        mono_before = pm.time.monotonic()
        with (
            _ServerContext(Handler) as srv,
            mock.patch.object(pm.http.client, "HTTPConnection", _TrackingHTTPConnection),
            mock.patch.object(pm, "time", _NoWallTimeProxy),
        ):
            text, fvt, done = pm.wait_for_sse_text(
                {"port": srv.port, "cookie": "sid=1"},
                "conv-1",
                "t1",
                deadline_s=5,
            )
        mono_after = pm.time.monotonic()
        self.assertEqual(text, "Hello")
        self.assertIsNotNone(fvt)
        self.assertGreaterEqual(fvt, mono_before)
        self.assertLessEqual(fvt, mono_after)
        self.assertEqual(done, {"ok": True, "harness_error": True})
        # Server-controlled done payload containing harness_error=True must NOT trip _check_sse_harness_error
        pm._check_sse_harness_error(done, "test_phase")
        self.assertEqual(requests_seen, [
            "/api/conversations/conv-1/events?after=0",
            "/api/conversations/conv-1/events?after=0",
            "/api/conversations/conv-1/events?after=3",
        ])
        self.assertEqual(_TrackingHTTPConnection.created, 3)
        self.assertEqual(_TrackingHTTPConnection.closed, 3)

    def test_sse_error_event_and_missing_data_key(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = b'data: {"sequence": 1, "turn_id": "t1", "type": "error"}\n'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        _TrackingHTTPConnection.reset()
        with _ServerContext(Handler) as srv, mock.patch.object(pm.http.client, "HTTPConnection", _TrackingHTTPConnection):
            text, fvt, done = pm.wait_for_sse_text({"port": srv.port, "cookie": "s=1"}, "c", "t1", deadline_s=5)
        self.assertEqual(text, "")
        self.assertIsNone(fvt)
        self.assertEqual(done, {"error": None})
        self.assertEqual(_TrackingHTTPConnection.created, _TrackingHTTPConnection.closed)

    def test_sse_oversized_line_chunked_partial_aborts_immediately(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]

        def runaway_server():
            conn = None
            try:
                conn, _ = sock.accept()
                conn.recv(4096)
                # Declare a 16 MiB chunk with no newline and send only 200 bytes.
                conn.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n1000000\r\n")
                conn.sendall(b"data: " + b"A" * 200)
                conn.recv(1)
            except OSError:
                pass
            finally:
                if conn is not None:
                    conn.close()

        t = threading.Thread(target=runaway_server, daemon=True)
        t.start()
        _TrackingHTTPConnection.reset()
        try:
            with mock.patch.object(pm.http.client, "HTTPConnection", _TrackingHTTPConnection):
                text, fvt, done = pm.wait_for_sse_text(
                    {"port": port, "cookie": "s=1"},
                    "c1",
                    "t1",
                    deadline_s=5,
                    max_line_bytes=64,
                )
            self.assertEqual(text, "")
            self.assertIsNone(fvt)
            self.assertIn("sse_line_too_long", done["error"])
            self.assertEqual(_TrackingHTTPConnection.created, 1)
            self.assertEqual(_TrackingHTTPConnection.closed, 1)
        finally:
            sock.close()
            t.join(timeout=2)

    def test_sse_text_limit_stream_limit_and_malformed_limit(self):
        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if "textlim" in self.path:
                    body = (
                        b'data: {"sequence": 1, "turn_id": "t1", "type": "text", "data": {"text": "abcde"}}\n'
                        b'data: {"sequence": 2, "turn_id": "t1", "type": "text", "data": {"text": "fghij"}}\n'
                    )
                elif "streamlim" in self.path:
                    body = b": keepalive\n" * 50
                elif "malformed" in self.path:
                    body = b"data: {bad}\n" * 10
                else:
                    body = b""
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        _TrackingHTTPConnection.reset()
        with _ServerContext(Handler) as srv, mock.patch.object(pm.http.client, "HTTPConnection", _TrackingHTTPConnection):
            rt = {"port": srv.port, "cookie": "s=1"}
            text, fvt, done = pm.wait_for_sse_text(rt, "textlim", "t1", deadline_s=5, max_text_chars=7)
            self.assertEqual(text, "abcde")
            self.assertIsNotNone(fvt)
            self.assertIn("sse_text_limit_exceeded", done["error"])

            _, _, done2 = pm.wait_for_sse_text(rt, "streamlim", "t1", deadline_s=5, max_stream_bytes=50)
            self.assertIn("sse_stream_limit_exceeded", done2["error"])

            _, _, done3 = pm.wait_for_sse_text(rt, "malformed", "t1", deadline_s=5, max_malformed_frames=3)
            self.assertIn("too_many_malformed_sse_frames", done3["error"])
        self.assertEqual(_TrackingHTTPConnection.created, _TrackingHTTPConnection.closed)

    def test_sse_stalled_server_honors_deadline_and_closes_socket(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        accepted = []
        stop_ev = threading.Event()

        def stall():
            try:
                conn, _ = sock.accept()
                accepted.append(conn)
                conn.recv(4096)
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
                stop_ev.wait(1.0)
            except OSError:
                pass

        t = threading.Thread(target=stall, daemon=True)
        t.start()
        _TrackingHTTPConnection.reset()
        try:
            with mock.patch.object(pm.http.client, "HTTPConnection", _TrackingHTTPConnection):
                text, fvt, done = pm.wait_for_sse_text(
                    {"port": port, "cookie": "s=1"},
                    "c1",
                    "t1",
                    deadline_s=0.15,
                )
            self.assertEqual(text, "")
            self.assertIsNone(fvt)
            self.assertEqual(done, {"error": "timeout", "harness_error": True})
            self.assertEqual(_TrackingHTTPConnection.created, _TrackingHTTPConnection.closed)
        finally:
            stop_ev.set()
            for c in accepted:
                c.close()
            sock.close()
            t.join(timeout=2)

    def test_sse_midstream_stall_tightens_socket_timeout_to_deadline(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        accepted = []
        stop_ev = threading.Event()

        def emit_then_stall():
            try:
                conn, _ = sock.accept()
                accepted.append(conn)
                conn.recv(4096)
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
                stop_ev.wait(0.35)
                conn.sendall(
                    b'data: {"sequence": 1, "turn_id": "t1", "type": "text", "data": {"text": "hi"}}\n'
                )
                stop_ev.wait(2.5)
            except OSError:
                pass

        timeouts_seen: list[float] = []
        raw_sockets: list[socket.socket] = []
        real_response_socket = pm._response_socket

        def spy_response_socket(conn, resp):
            sock = real_response_socket(conn, resp)
            if sock is None:
                return None
            if not raw_sockets:
                raw_sockets.append(sock)

            class _TimeoutSpy:
                def settimeout(self, val):
                    timeouts_seen.append(val)
                    return sock.settimeout(val)

            return _TimeoutSpy()

        t = threading.Thread(target=emit_then_stall, daemon=True)
        t.start()
        _TrackingHTTPConnection.reset()
        t0 = pm.time.monotonic()
        try:
            with (
                mock.patch.object(pm.http.client, "HTTPConnection", _TrackingHTTPConnection),
                mock.patch.object(pm, "_response_socket", side_effect=spy_response_socket),
            ):
                text, fvt, done = pm.wait_for_sse_text(
                    {"port": port, "cookie": "s=1"},
                    "c1",
                    "t1",
                    deadline_s=0.70,
                )
            elapsed = pm.time.monotonic() - t0
            self.assertEqual(text, "hi")
            self.assertIsNotNone(fvt)
            self.assertEqual(done, {"error": "timeout", "harness_error": True})
            # Must tighten timeout for the second read rather than waiting another 0.70s
            self.assertGreaterEqual(len(timeouts_seen), 2)
            self.assertLess(timeouts_seen[-1], 0.45)
            self.assertLess(elapsed, 1.15)
            self.assertEqual(_TrackingHTTPConnection.created, _TrackingHTTPConnection.closed)
            # Underlying close-delimited response socket must be closed immediately (no FD leak)
            self.assertEqual(len(raw_sockets), 1)
            self.assertEqual(raw_sockets[0].fileno(), -1)
        finally:
            stop_ev.set()
            for c in accepted:
                c.close()
            sock.close()
            t.join(timeout=2)

    def test_sse_trickled_line_and_expired_done_honor_deadline(self):
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        sock.listen(1)
        port = sock.getsockname()[1]
        accepted = []
        stop_ev = threading.Event()

        def trickle():
            try:
                conn, _ = sock.accept()
                accepted.append(conn)
                conn.recv(4096)
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n")
                # Trickle 1 byte every 4ms (faster than the 10ms socket timeout floor)
                for _ in range(400):
                    if stop_ev.is_set():
                        break
                    conn.sendall(b"a")
                    stop_ev.wait(0.004)
            except OSError:
                pass

        t = threading.Thread(target=trickle, daemon=True)
        t.start()
        t0 = pm.time.monotonic()
        try:
            text, fvt, done = pm.wait_for_sse_text(
                {"port": port, "cookie": "s=1"},
                "c1",
                "t1",
                deadline_s=0.20,
            )
            elapsed = pm.time.monotonic() - t0
            self.assertEqual(text, "")
            self.assertIsNone(fvt)
            self.assertEqual(done, {"error": "timeout", "harness_error": True})
            self.assertLess(elapsed, 0.70)
        finally:
            stop_ev.set()
            for c in accepted:
                c.close()
            sock.close()
            t.join(timeout=2)

        # A 'done' event whose line finishes just before deadline but expires before accept
        class LateDoneHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                body = b'data: {"sequence": 1, "turn_id": "t1", "type": "done", "data": {"ok": true}}\n'
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        # Ticks: deadline=0+1.0, outer remaining, guard.arm remaining, after getresponse,
        # _read_sse_line remaining, _read_sse_line before returning line -> 0.9, then at etype=='done' -> 10.0
        ticks = iter([0.0, 0.0, 0.01, 0.05, 0.05, 0.9, 10.0, 10.0])

        class _LateClock:
            monotonic = staticmethod(lambda: next(ticks, 10.0))
            sleep = staticmethod(lambda _s: None)

        with _ServerContext(LateDoneHandler) as srv, mock.patch.object(pm, "time", _LateClock):
            _, _, done = pm.wait_for_sse_text(
                {"port": srv.port, "cookie": "s=1"},
                "c1",
                "t1",
                deadline_s=1.0,
            )
        self.assertEqual(done, {"error": "timeout", "harness_error": True})

    def test_sse_slow_headers_and_slow_chunk_framing_honor_deadline(self):
        # 1) Trickled HTTP response headers (1 byte / 10ms) must abort at deadline_s=0.20
        sock1 = socket.socket()
        sock1.bind(("127.0.0.1", 0))
        sock1.listen(1)
        port1 = sock1.getsockname()[1]
        stop1 = threading.Event()
        conns1 = []

        def slow_headers():
            try:
                conn, _ = sock1.accept()
                conns1.append(conn)
                conn.recv(4096)
                hdr = b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nX-Slow: " + b"x" * 200 + b"\r\n\r\n"
                for b in hdr:
                    if stop1.is_set():
                        break
                    conn.sendall(bytes([b]))
                    stop1.wait(0.01)
            except OSError:
                pass

        t1 = threading.Thread(target=slow_headers, daemon=True)
        t1.start()
        t0 = pm.time.monotonic()
        try:
            text, fvt, done = pm.wait_for_sse_text(
                {"port": port1, "cookie": "s=1"},
                "c1",
                "t1",
                deadline_s=0.20,
            )
            elapsed1 = pm.time.monotonic() - t0
            self.assertEqual(text, "")
            self.assertIsNone(fvt)
            self.assertEqual(done, {"error": "timeout", "harness_error": True})
            self.assertLess(elapsed1, 0.70)
        finally:
            stop1.set()
            for c in conns1:
                c.close()
            sock1.close()
            t1.join(timeout=2)

        # 2) Trickled Transfer-Encoding: chunked framing header (1 byte / 10ms) must abort at deadline_s=0.20
        sock2 = socket.socket()
        sock2.bind(("127.0.0.1", 0))
        sock2.listen(1)
        port2 = sock2.getsockname()[1]
        stop2 = threading.Event()
        conns2 = []

        def slow_chunk_framing():
            try:
                conn, _ = sock2.accept()
                conns2.append(conn)
                conn.recv(4096)
                conn.sendall(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n")
                # Trickle chunk-size line with leading zeros + chunk-ext slowly (1 byte / 10ms)
                framing = b"0" * 100 + b";ext=" + b"y" * 100 + b"\r\n"
                for b in framing:
                    if stop2.is_set():
                        break
                    conn.sendall(bytes([b]))
                    stop2.wait(0.01)
            except OSError:
                pass

        t2 = threading.Thread(target=slow_chunk_framing, daemon=True)
        t2.start()
        t0 = pm.time.monotonic()
        try:
            text, fvt, done = pm.wait_for_sse_text(
                {"port": port2, "cookie": "s=1"},
                "c1",
                "t1",
                deadline_s=0.20,
            )
            elapsed2 = pm.time.monotonic() - t0
            self.assertEqual(text, "")
            self.assertIsNone(fvt)
            self.assertEqual(done, {"error": "timeout", "harness_error": True})
            self.assertLess(elapsed2, 0.70)
        finally:
            stop2.set()
            for c in conns2:
                c.close()
            sock2.close()
            t2.join(timeout=2)

    def test_sse_validates_arguments(self):
        with self.assertRaises(ValueError):
            pm.wait_for_sse_text("not-a-dict", "c", "t")
        with self.assertRaises(ValueError):
            pm.wait_for_sse_text({"port": 0, "cookie": "s=1"}, "c", "t")
        with self.assertRaises(ValueError):
            pm.wait_for_sse_text({"port": 80, "cookie": ""}, "c", "t")
        with self.assertRaises(ValueError):
            pm.wait_for_sse_text({"port": 80, "cookie": "s=1"}, "c", "t", after_seq=-1)
        with self.assertRaises(ValueError):
            pm.wait_for_sse_text({"port": 80, "cookie": "s=1"}, "c", "t", deadline_s=float("nan"))
        with self.assertRaises(ValueError):
            pm.wait_for_sse_text({"port": 80, "cookie": "s=1"}, "c", "t", deadline_s=True)
        with self.assertRaises(ValueError):
            pm.wait_for_sse_text({"port": 80, "cookie": "s=1"}, "c", "t", max_line_bytes=-1)


class TestCliAndEndToEnd(unittest.TestCase):
    def test_cli_rejects_invalid_ports_pid_out_and_fifo_runtime(self):
        with tempfile.TemporaryDirectory() as td:
            rt = Path(td) / "rt.json"
            rt.write_text(json.dumps({"port": 8080, "cookie": "a=b", "csrf": "c"}))
            out = str(Path(td) / "out.json")
            base = [
                sys.executable, str(SCRIPT_PATH),
                "--assistant-app-json", str(rt),
                "--assistant-pid", str(os.getpid()),
                "--label", "t",
            ]
            bad_cli_cases = [
                ["--chat-port", "0", "--out", out],
                ["--chat-port", "-1", "--out", out],
                ["--chat-port", "65536", "--out", out],
                ["--chat-port", "8000", "--decision-port", "-1", "--out", out],
                ["--chat-port", "8000", "--decision-port", "65536", "--out", out],
                ["--chat-port", "8000", "--out", ""],
                ["--chat-port", "8000", "--out", f"{td}/"],
                ["--chat-port", "8000", "--out", "."],
            ]
            for extra in bad_cli_cases:
                with self.subTest(extra=extra):
                    r = subprocess.run(base + extra, capture_output=True, text=True, timeout=5)
                    self.assertEqual(r.returncode, 2)

            r_pid = subprocess.run([
                sys.executable, str(SCRIPT_PATH),
                "--assistant-app-json", str(rt),
                "--assistant-pid", "0",
                "--chat-port", "8000",
                "--label", "t",
                "--out", out,
            ], capture_output=True, text=True, timeout=5)
            self.assertEqual(r_pid.returncode, 2)

            # FIFO runtime JSON fails immediately with exit 1 and single-line error
            fifo = os.path.join(td, "rt.fifo")
            os.mkfifo(fifo)
            r_fifo = subprocess.run([
                sys.executable, str(SCRIPT_PATH),
                "--assistant-app-json", fifo,
                "--assistant-pid", str(os.getpid()),
                "--chat-port", "8000",
                "--label", "t",
                "--out", out,
            ], capture_output=True, text=True, timeout=3)
            self.assertEqual(r_fifo.returncode, 1)
            self.assertIn("pair_measure:", r_fifo.stderr)
            self.assertNotIn("Traceback", r_fifo.stderr)

    def test_end_to_end_schema_monotonic_timing_and_symlink_out_refusal(self):
        turn_counter = [0]
        mem_probe_calls = [0]

        class MockServer(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                if self.path == "/v1/internal/memory":
                    mem_probe_calls[0] += 1
                    # Exercise non-numeric, huge overflowing int (10**400), and valid int peak values
                    if mem_probe_calls[0] == 1:
                        peak_val = "err"
                    elif mem_probe_calls[0] == 2:
                        peak_val = 10 ** 400
                    else:
                        peak_val = 123456
                    body = json.dumps({"peak": peak_val}).encode()
                elif self.path == "/v1/models":
                    body = json.dumps({"data": [{"id": "laya"}]}).encode()
                elif self.path.startswith("/api/conversations/conv-42/events"):
                    tid = f"turn-{turn_counter[0]}"
                    if turn_counter[0] == 2:
                        lines = [
                            f'data: {{"sequence": 1, "turn_id": "{tid}", "type": "error", "data": "budget"}}\n'.encode(),
                        ]
                    else:
                        lines = [
                            f'data: {{"sequence": 1, "turn_id": "{tid}", "type": "text", "data": {{"text": "ok"}}}}\n'.encode(),
                            f'data: {{"sequence": 2, "turn_id": "{tid}", "type": "done", "data": {{}}}}\n'.encode(),
                        ]
                    body = b"".join(lines)
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                if self.path == "/api/conversations":
                    body = json.dumps({"id": "conv-42"}).encode()
                elif self.path == "/api/conversations/conv-42/turns":
                    turn_counter[0] += 1
                    body = json.dumps({"turn_id": f"turn-{turn_counter[0]}"}).encode()
                else:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        with tempfile.TemporaryDirectory() as td, _ServerContext(MockServer) as srv:
            td_path = Path(td)
            rt_file = td_path / "runtime.json"
            rt_file.write_text(json.dumps({"port": srv.port, "cookie": "sid=xyz", "csrf": "csrf-1"}))
            chat_log = td_path / "chat.log"
            chat_log.write_text("[rtmod] DISPATCH\n[rtmod] DISPATCH\n")
            dec_log = td_path / "decision.log"
            dec_log.write_text("[rtmod] DISPATCH\n")
            out_file = td_path / "nested" / "measure.json"

            # Deterministic monotonic clock: stays at 0.0 through phase 1's fvt (proving
            # fvt == 0.0 is NOT dropped by truthiness), then advances monotonically while
            # wall-clock time.time() jumps backward by 3600s on every call!
            mono_val = [0.0]

            def fake_mono():
                if turn_counter[0] <= 1:
                    return 0.0
                mono_val[0] += 0.05
                return mono_val[0]

            wall_calls = [0]

            def backward_wall_time():
                wall_calls[0] += 1
                return 1700000000.0 - wall_calls[0] * 3600.0

            class _ClockProxy:
                monotonic = staticmethod(fake_mono)
                time = staticmethod(backward_wall_time)
                sleep = staticmethod(lambda _s: None)

            stdout_buf = io.StringIO()
            with (
                mock.patch.object(pm, "time", _ClockProxy),
                mock.patch.object(sys, "stdout", stdout_buf),
            ):
                pm.main([
                    "--assistant-app-json", str(rt_file),
                    "--assistant-pid", str(os.getpid()),
                    "--chat-port", str(srv.port),
                    "--decision-port", str(srv.port),
                    "--chat-log", str(chat_log),
                    "--decision-log", str(dec_log),
                    "--label", "pair-test",
                    "--out", str(out_file),
                ])

            data = json.loads(out_file.read_text())
            self.assertEqual(data["label"], "pair-test")
            self.assertEqual(data["assistant_pid"], os.getpid())
            self.assertEqual(data["chat_port"], srv.port)
            self.assertEqual(data["decision_port"], srv.port)
            self.assertEqual(data["backend_peak_bytes"], 123456)
            phases = [s["phase"] for s in data["samples"]]
            self.assertEqual(phases, [
                "idle_before", "after_plain_chat", "after_long_context",
                "after_compare", "after_card", "idle_after",
            ])
            # Wall-clock "t" comes from time.time()
            self.assertLess(data["samples"][1]["t"], data["samples"][0]["t"])
            # Elapsed wall_s and first_visible_text_s come from monotonic (non-negative!)
            self.assertGreaterEqual(data["samples"][1]["wall_s"], 0.0)
            self.assertEqual(data["samples"][1]["first_visible_text_s"], 0.0)
            self.assertTrue(data["samples"][2]["prompt_rejected"])
            self.assertIsNone(data["samples"][2]["first_visible_text_s"])
            self.assertGreater(data["samples"][3]["wall_s"], 0.0)
            self.assertIsNotNone(data["samples"][3]["first_visible_text_s"])
            self.assertEqual(data["samples"][0]["dispatch_lines_chat_total"], 2)
            self.assertEqual(data["samples"][0]["dispatch_lines_decision_total"], 1)
            self.assertEqual(data["samples"][0]["decision_probe"], {"data": [{"id": "laya"}]})

            # Symlink --out fails fast BEFORE loading runtime JSON or running turns, target untouched
            target = td_path / "target.json"
            target.write_text("do-not-overwrite")
            sym_out = td_path / "sym_out.json"
            os.symlink(target, sym_out)
            turn_counter[0] = 0
            stderr_buf = io.StringIO()
            with (
                mock.patch.object(pm, "load_runtime_json", side_effect=AssertionError("must fail fast before load_runtime_json")),
                mock.patch.object(sys, "stderr", stderr_buf),
            ):
                with self.assertRaises(SystemExit) as cm:
                    pm.main([
                        "--assistant-app-json", str(rt_file),
                        "--assistant-pid", str(os.getpid()),
                        "--chat-port", str(srv.port),
                        "--decision-port", "0",
                        "--label", "sym-test",
                        "--out", str(sym_out),
                    ])
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(turn_counter[0], 0)
            self.assertEqual(target.read_text(), "do-not-overwrite")
            self.assertIn("pair_measure:", stderr_buf.getvalue())

            # Harness-level SSE failure aborts main() before writing --out (not recorded as success/refusal)
            harness_out = td_path / "should_not_exist.json"
            stderr_buf2 = io.StringIO()
            with (
                mock.patch.object(
                    pm,
                    "wait_for_sse_text",
                    return_value=(
                        "partial",
                        1.0,
                        pm._HarnessSseError(error="sse_line_too_long: >10 bytes", harness_error=True),
                    ),
                ),
                mock.patch.object(pm.time, "sleep", return_value=None),
                mock.patch.object(sys, "stderr", stderr_buf2),
            ):
                with self.assertRaises(SystemExit) as cm2:
                    pm.main([
                        "--assistant-app-json", str(rt_file),
                        "--assistant-pid", str(os.getpid()),
                        "--chat-port", str(srv.port),
                        "--decision-port", "0",
                        "--label", "harness-fail",
                        "--out", str(harness_out),
                    ])
            self.assertEqual(cm2.exception.code, 1)
            self.assertFalse(harness_out.exists())
            self.assertIn("SSE failure in after_plain_chat", stderr_buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
