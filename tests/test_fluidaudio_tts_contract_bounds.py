#!/usr/bin/env python3
"""Focused stdlib-only tests for bounded I/O, scheme/redirect checks,
single-read corpus verification, British-map JSON validation, and anchor
hardening in scripts/check_fluidaudio_tts_contract.py.
"""
import contextlib
import errno
import http.client
import io
import os
import socket
import ssl
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "check_fluidaudio_tts_contract.py"
FIXTURES = REPO / "tests" / "fixtures" / "fluidaudio_tts"

sys.path.insert(0, str(REPO / "scripts"))
import check_fluidaudio_tts_contract as contract  # noqa: E402


def _wait_until(predicate, timeout: float = 1.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if predicate():
            return True
        time.sleep(0.01)
    return bool(predicate())


def _open_fd_count() -> int | None:
    fd_dir = Path("/proc/self/fd")
    if not fd_dir.is_dir():
        return None
    return len(list(fd_dir.iterdir()))


def _populate_valid_anchors(root: Path) -> None:
    by_rel: dict[str, list[str]] = {}
    for rel, needle in contract.ANCHORS:
        by_rel.setdefault(rel, []).append(needle)
    for rel, needles in by_rel.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(needles) + "\n", encoding="utf-8")


class _FakeHeaders:
    def __init__(self, items: list[tuple[str, str]] | None = None) -> None:
        self._items = list(items or [])

    def get(self, name: str, default=None):
        low = name.lower()
        for k, v in self._items:
            if k.lower() == low:
                return v
        return default

    def get_all(self, name: str):
        low = name.lower()
        return [v for k, v in self._items if k.lower() == low]


class _TrackingResponse:
    """Fake streaming HTTP response that tracks bytes read and close()."""

    def __init__(
        self,
        payload: bytes | None = None,
        *,
        infinite_chunk: bytes | None = None,
        headers: _FakeHeaders | None = None,
        final_url: str = contract.MINIMAX_ENGLISH_URL,
        read_error: Exception | None = None,
        return_non_bytes: bool = False,
    ) -> None:
        self._buf = io.BytesIO(payload or b"")
        self._infinite_chunk = infinite_chunk
        self.headers = headers or _FakeHeaders()
        self._final_url = final_url
        self._read_error = read_error
        self._return_non_bytes = return_non_bytes
        self.bytes_read = 0
        self.read_calls = 0
        self.closed = False

    def geturl(self) -> str:
        return self._final_url

    def read(self, n: int = -1):
        self.read_calls += 1
        if self._read_error is not None:
            raise self._read_error
        if self._return_non_bytes:
            return "not-bytes"
        if self._infinite_chunk is not None:
            size = len(self._infinite_chunk) if n < 0 else n
            chunk = (self._infinite_chunk * ((size // len(self._infinite_chunk)) + 1))[:size]
            self.bytes_read += len(chunk)
            return chunk
        chunk = self._buf.read(n)
        self.bytes_read += len(chunk)
        return chunk

    def close(self) -> None:
        self.closed = True


class _FakeOpener:
    def __init__(self, result) -> None:
        self._result = result
        self.calls: list[tuple[str, float]] = []

    def open(self, url, timeout=None):
        self.calls.append((url, timeout))
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


class RegularFileReaderTests(unittest.TestCase):
    def test_exact_cap_and_plus_one_boundary(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "exact.bin"
            p.write_bytes(b"a" * 128)
            self.assertEqual(contract._read_regular_bytes(p, max_bytes=128), b"a" * 128)
            with mock.patch.object(os, "read", side_effect=AssertionError("st_size must reject before read")):
                with self.assertRaisesRegex(contract.ContractReadError, "exceeds 127 bytes"):
                    contract._read_regular_bytes(p, max_bytes=127)

    def test_understated_st_size_still_bounded(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "grow.bin"
            p.write_bytes(b"x" * 500)
            real_fstat = os.fstat
            real_read = os.read
            read_total = 0

            def fake_fstat(fd: int):
                st = real_fstat(fd)
                vals = list(st)
                vals[stat.ST_SIZE] = 0
                return os.stat_result(vals)

            def spy_read(fd: int, n: int) -> bytes:
                nonlocal read_total
                chunk = real_read(fd, n)
                read_total += len(chunk)
                return chunk

            with (
                mock.patch.object(os, "fstat", side_effect=fake_fstat),
                mock.patch.object(os, "read", side_effect=spy_read),
            ):
                with self.assertRaisesRegex(contract.ContractReadError, "exceeds 100 bytes"):
                    contract._read_regular_bytes(p, max_bytes=100)
            self.assertLessEqual(read_total, 101)

    def test_sparse_3gib_rejected_before_read(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sparse.txt"
            with open(p, "wb") as fh:
                fh.truncate(3 * 1024 * 1024 * 1024)
            with mock.patch.object(os, "read", side_effect=AssertionError("should not read")):
                with self.assertRaisesRegex(contract.ContractReadError, "exceeds"):
                    contract._read_regular_bytes(p, max_bytes=contract.MAX_CORPUS_BYTES)

    def test_refuses_symlinks_fifo_directory_device_empty_nul(self) -> None:
        before_fds = _open_fd_count()
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            real = d / "real.txt"
            real.write_text("hello", encoding="utf-8")
            sym_file = d / "sym_file"
            sym_file.symlink_to(real)
            sym_dangling = d / "sym_dangling"
            sym_dangling.symlink_to(d / "nope")
            subdir = d / "sub"
            subdir.mkdir()
            fifo = d / "pipe.fifo"
            os.mkfifo(fifo)

            with self.assertRaisesRegex(contract.ContractReadError, "symlink"):
                contract._read_regular_bytes(sym_file, max_bytes=1024)
            with self.assertRaisesRegex(contract.ContractReadError, "symlink"):
                contract._read_regular_bytes(sym_dangling, max_bytes=1024)
            with self.assertRaisesRegex(contract.ContractReadError, "fifo"):
                contract._read_regular_bytes(fifo, max_bytes=1024)
            with self.assertRaisesRegex(contract.ContractReadError, "directory"):
                contract._read_regular_bytes(subdir, max_bytes=1024)
            with mock.patch.object(os, "open", side_effect=AssertionError("trailing slash must reject before open")):
                with self.assertRaisesRegex(contract.ContractReadError, "directory path"):
                    contract._read_regular_bytes(str(real) + "/", max_bytes=1024)
            if Path("/dev/null").exists():
                with self.assertRaisesRegex(contract.ContractReadError, "non-regular"):
                    contract._read_regular_bytes("/dev/null", max_bytes=1024)
            with self.assertRaisesRegex(contract.ContractReadError, "empty path"):
                contract._read_regular_bytes("", max_bytes=1024)
            with self.assertRaisesRegex(contract.ContractReadError, "NUL"):
                contract._read_regular_bytes("bad\x00path", max_bytes=1024)
            with self.assertRaises(ValueError):
                contract._read_regular_bytes(real, max_bytes=-1)

        after_fds = _open_fd_count()
        if before_fds is not None:
            self.assertEqual(before_fds, after_fds)

    def test_missing_unreadable_and_invalid_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            with self.assertRaises(contract.ContractReadError) as ctx:
                contract._read_regular_text(d / "missing.txt", max_bytes=1024)
            self.assertTrue(ctx.exception.missing)

            bad = d / "bad.txt"
            bad.write_bytes(b"ok\xff\xfebad")
            with self.assertRaisesRegex(contract.ContractReadError, "invalid UTF-8"):
                contract._read_regular_text(bad, max_bytes=1024)

            if os.geteuid() != 0:
                unreadable = d / "secret.txt"
                unreadable.write_text("hi", encoding="utf-8")
                unreadable.chmod(0)
                try:
                    with self.assertRaisesRegex(contract.ContractReadError, "unreadable"):
                        contract._read_regular_text(unreadable, max_bytes=1024)
                finally:
                    unreadable.chmod(0o600)

    def test_read_eintr_retry_and_blocking_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ok.txt"
            p.write_bytes(b"abc")
            real_read = os.read
            state = {"first": True}

            def eintr_once(fd: int, n: int) -> bytes:
                if state["first"]:
                    state["first"] = False
                    raise InterruptedError(errno.EINTR, "interrupted")
                return real_read(fd, n)

            with mock.patch.object(os, "read", side_effect=eintr_once):
                self.assertEqual(contract._read_regular_bytes(p, max_bytes=1024), b"abc")

            with mock.patch.object(os, "read", side_effect=BlockingIOError(errno.EAGAIN, "again")):
                with self.assertRaisesRegex(contract.ContractReadError, "would block"):
                    contract._read_regular_bytes(p, max_bytes=1024)


class CorpusSingleReadAndFailureTests(unittest.TestCase):
    def test_default_mode_reads_vendored_fixture_once(self) -> None:
        real_reader = contract._read_regular_bytes
        calls: list[Path | str] = []

        def spy(path, **kwargs):
            calls.append(path)
            return real_reader(path, **kwargs)

        buf = io.StringIO()
        with (
            mock.patch.object(contract, "_read_regular_bytes", side_effect=spy),
            contextlib.redirect_stdout(buf),
        ):
            rc = contract.check_corpus(None, fetch=False)
        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        self.assertIn("PASS corpus: 100 MiniMax English phrases in pinned order", buf.getvalue())

    def test_corpus_file_bad_inputs_return_fail_no_traceback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fifo = d / "corpus.fifo"
            os.mkfifo(fifo)
            sym = d / "corpus.sym"
            sym.symlink_to(FIXTURES / "minimax_english_cb416f0.txt")
            subdir = d / "dir"
            subdir.mkdir()
            bad_utf8 = d / "bad.txt"
            bad_utf8.write_bytes(b"\x80\xff")
            sparse = d / "big.txt"
            with open(sparse, "wb") as fh:
                fh.truncate(contract.MAX_CORPUS_BYTES + 1)

            for bad_input, expected_token in [
                (fifo, "fifo"),
                (sym, "symlink"),
                (subdir, "directory"),
                (bad_utf8, "invalid UTF-8"),
                (sparse, "exceeds"),
                (d / "does_not_exist.txt", "missing"),
            ]:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = contract.check_corpus(bad_input, fetch=False)
                self.assertEqual(rc, 1, f"expected FAIL for {bad_input}")
                out = buf.getvalue()
                self.assertIn("FAIL corpus", out)
                self.assertIn(expected_token, out)

    def test_broken_vendored_fixture_returns_fail(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            # Missing vendored fixture in default mode
            buf = io.StringIO()
            with (
                mock.patch.object(contract, "FIXTURES", d),
                contextlib.redirect_stdout(buf),
            ):
                rc = contract.check_corpus(None, fetch=False)
            self.assertEqual(rc, 1)
            self.assertIn("FAIL corpus", buf.getvalue())

            # Missing vendored fixture when valid --corpus-file is provided
            buf2 = io.StringIO()
            with (
                mock.patch.object(contract, "FIXTURES", d),
                contextlib.redirect_stdout(buf2),
            ):
                rc2 = contract.check_corpus(FIXTURES / "minimax_english_cb416f0.txt", fetch=False)
            self.assertEqual(rc2, 1)
            self.assertIn("FAIL corpus (vendored fixture)", buf2.getvalue())


class BoundedHttpsFetchTests(unittest.TestCase):
    def test_scheme_and_url_validation_rejects_unsafe_urls(self) -> None:
        bad_urls = [
            "",
            "http://huggingface.co/datasets/x",
            "file:///etc/passwd",
            "ftp://huggingface.co/file.txt",
            "https://",
            "https:///path/only",
            "https://example.com:notaport/file.txt",
            "https://huggingface.co/a\r\nX-Injected: 1",
            "https://huggingface.co/has space",
        ]
        for url in bad_urls:
            buf = io.StringIO()
            with (
                mock.patch.object(contract, "MINIMAX_ENGLISH_URL", url),
                mock.patch.object(
                    contract,
                    "_build_https_opener",
                    side_effect=AssertionError("must not open unsafe URL"),
                ),
                contextlib.redirect_stdout(buf),
            ):
                rc = contract.check_corpus(None, fetch=True)
            self.assertEqual(rc, 1, f"expected FAIL for URL {url!r}")
            self.assertIn("FAIL corpus", buf.getvalue())

    def test_opener_has_only_https_no_http_file_ftp_data(self) -> None:
        with mock.patch.dict(
            os.environ,
            {"http_proxy": "http://127.0.0.1:8888", "ftp_proxy": "http://127.0.0.1:8888"},
        ):
            opener = contract._build_https_opener()
        self.assertIn("https", opener.handle_open)
        for forbidden in ("http", "file", "ftp", "data"):
            self.assertNotIn(forbidden, opener.handle_open)

    def test_redirect_handler_blocks_downgrade_and_closes_fp(self) -> None:
        handler = contract._HttpsOnlyRedirectHandler()
        req = urllib.request.Request(contract.MINIMAX_ENGLISH_URL)
        for target in ("http://evil.example/x", "ftp://evil.example/x", "file:///etc/passwd", "https://"):
            fp = _TrackingResponse(b"redirect")
            with self.assertRaises(contract.ContractReadError):
                handler.redirect_request(req, fp, 302, "Found", {}, target)
            self.assertTrue(fp.closed, f"fp must close when rejecting redirect to {target}")

        fp_ok = _TrackingResponse(b"ok")
        redirected = handler.redirect_request(
            req, fp_ok, 302, "Found", {}, "https://cdn.example.com/english.txt"
        )
        self.assertEqual(redirected.full_url, "https://cdn.example.com/english.txt")

    def test_redirect_http_error_3xx_never_drains_body_and_validates_raw_location(self) -> None:
        handler = contract._HttpsOnlyRedirectHandler()
        opened: list[tuple[str, float]] = []

        class _StubParent:
            def open(self, new_req, timeout=None):
                opened.append((new_req.full_url, timeout))
                return "followed"

        handler.add_parent(_StubParent())

        # Every 3xx code closes fp WITHOUT calling fp.read(), and resolves relative Location.
        for code, method_name, loc, want_url in [
            (301, "http_error_301", "https://cdn.example.com/v1.txt", "https://cdn.example.com/v1.txt"),
            (302, "http_error_302", "/datasets/MiniMaxAI/v2.txt", "https://huggingface.co/datasets/MiniMaxAI/v2.txt"),
            (303, "http_error_303", "https://cdn.example.com/v3.txt", "https://cdn.example.com/v3.txt"),
            (307, "http_error_307", "https://cdn.example.com/v7.txt", "https://cdn.example.com/v7.txt"),
            (308, "http_error_308", "https://cdn.example.com/v8.txt", "https://cdn.example.com/v8.txt"),
        ]:
            opened.clear()
            req = urllib.request.Request(contract.MINIMAX_ENGLISH_URL)
            req.timeout = 15
            fp = _TrackingResponse(
                read_error=AssertionError("redirect body must never be drained")
            )
            res = getattr(handler, method_name)(
                req, fp, code, "Redirect", _FakeHeaders([("Location", loc)])
            )
            self.assertEqual(res, "followed")
            self.assertTrue(fp.closed)
            self.assertEqual(fp.read_calls, 0)
            self.assertEqual(opened, [(want_url, 15)])

        # Malformed raw Location headers (spaces, tabs, CR/LF, non-https, empty, hostless)
        # must be rejected BEFORE urllib normalization/joining and without draining fp.
        opened.clear()
        for bad_loc in [
            "",
            "https://cdn.example.com/has space",
            "https://cdn.example.com/has\ttab",
            "https://cdn.example.com/a\r\nX-Injected: 1",
            " http://cdn.example.com/lead",
            "http://downgrade.example/file",
            "ftp://downgrade.example/file",
            "file:///etc/passwd",
            "//",
            "https://",
            "https:///only-path",
        ]:
            req = urllib.request.Request(contract.MINIMAX_ENGLISH_URL)
            req.timeout = 15
            fp = _TrackingResponse(
                read_error=AssertionError("rejected redirect must not drain body")
            )
            with self.assertRaises(contract.ContractReadError, msg=f"loc={bad_loc!r}"):
                handler.http_error_302(
                    req, fp, 302, "Found", _FakeHeaders([("Location", bad_loc)])
                )
            self.assertTrue(fp.closed)
            self.assertEqual(fp.read_calls, 0)
        self.assertEqual(opened, [])

        # Non-ASCII redirect path uses urllib's byte-preserving ISO-8859-1 quoting
        opened.clear()
        req_utf = urllib.request.Request(contract.MINIMAX_ENGLISH_URL)
        req_utf.timeout = 15
        fp_utf = _TrackingResponse(
            read_error=AssertionError("redirect body must never be drained")
        )
        res_utf = handler.http_error_302(
            req_utf, fp_utf, 302, "Found", _FakeHeaders([("Location", "/café")])
        )
        self.assertEqual(res_utf, "followed")
        self.assertTrue(fp_utf.closed)
        self.assertEqual(fp_utf.read_calls, 0)
        self.assertEqual(opened, [("https://huggingface.co/caf%E9", 15)])

        # Non-Latin-1 redirect Location fails cleanly and closes fp without draining
        fp_emoji = _TrackingResponse(
            read_error=AssertionError("rejected redirect must not drain body")
        )
        with self.assertRaisesRegex(contract.ContractReadError, "non-Latin-1"):
            handler.http_error_302(
                req_utf, fp_emoji, 302, "Found", _FakeHeaders([("Location", "/\u2603")])
            )
        self.assertTrue(fp_emoji.closed)
        self.assertEqual(fp_emoji.read_calls, 0)

        # Cumulative deadline clamps each redirect hop timeout and rejects once expired
        dl_opened: list[tuple[str, float]] = []

        class _DlStubParent:
            def open(self, new_req, timeout=None):
                dl_opened.append((new_req.full_url, timeout))
                return "followed"

        dl_handler = contract._HttpsOnlyRedirectHandler(deadline=105.0)
        dl_handler.add_parent(_DlStubParent())
        req_dl = urllib.request.Request(contract.MINIMAX_ENGLISH_URL)
        req_dl.timeout = 60
        fp_dl1 = _TrackingResponse(
            read_error=AssertionError("redirect body must never be drained")
        )
        with mock.patch.object(contract.time, "monotonic", return_value=102.0):
            dl_handler.http_error_302(
                req_dl,
                fp_dl1,
                302,
                "Found",
                _FakeHeaders([("Location", "https://cdn.example.com/hop1")]),
            )
        self.assertEqual(dl_opened, [("https://cdn.example.com/hop1", 3.0)])
        self.assertTrue(fp_dl1.closed)

        fp_dl2 = _TrackingResponse(
            read_error=AssertionError("expired redirect must not drain body")
        )
        with mock.patch.object(contract.time, "monotonic", return_value=105.5):
            with self.assertRaisesRegex(contract.ContractReadError, "deadline exceeded"):
                dl_handler.http_error_302(
                    req_dl,
                    fp_dl2,
                    302,
                    "Found",
                    _FakeHeaders([("Location", "https://cdn.example.com/hop2")]),
                )
        self.assertTrue(fp_dl2.closed)
        self.assertEqual(fp_dl2.read_calls, 0)

        # Missing Location and URI returns None so HTTPErrorProcessor handles it
        req_noloc = urllib.request.Request(contract.MINIMAX_ENGLISH_URL)
        fp_noloc = _TrackingResponse(b"")
        self.assertIsNone(
            handler.http_error_302(req_noloc, fp_noloc, 302, "Found", _FakeHeaders([]))
        )

        # Redirect loop and total-hop detection close fp and raise ContractReadError
        for label, redirect_dict in [
            ("repeat_limit", {"https://cdn.example.com/loop": handler.max_repeats}),
            (
                "total_hops",
                {
                    "https://cdn.example.com/a": 3,
                    "https://cdn.example.com/b": 3,
                    "https://cdn.example.com/c": 4,
                },
            ),
        ]:
            req_loop = urllib.request.Request(contract.MINIMAX_ENGLISH_URL)
            req_loop.timeout = 15
            req_loop.redirect_dict = dict(redirect_dict)
            fp_loop = _TrackingResponse(
                read_error=AssertionError("looped redirect must not drain body")
            )
            with self.assertRaisesRegex(
                contract.ContractReadError, "too many redirects", msg=label
            ):
                handler.http_error_302(
                    req_loop,
                    fp_loop,
                    302,
                    "Found",
                    _FakeHeaders([("Location", "https://cdn.example.com/loop")]),
                )
            self.assertTrue(fp_loop.closed)
            self.assertEqual(fp_loop.read_calls, 0)

    def test_fetch_exact_cap_and_oversize_streaming_abort(self) -> None:
        # Exact cap passes
        resp_ok = _TrackingResponse(b"a" * 128)
        with mock.patch.object(contract, "_build_https_opener", return_value=_FakeOpener(resp_ok)):
            data = contract._fetch_https_bytes(contract.MINIMAX_ENGLISH_URL, max_bytes=128)
        self.assertEqual(data, b"a" * 128)
        self.assertTrue(resp_ok.closed)

        # Runaway stream with lying Content-Length aborts at <= max_bytes + 1
        resp_big = _TrackingResponse(
            infinite_chunk=b"z" * 4096,
            headers=_FakeHeaders([("Content-Length", "10")]),
        )
        with mock.patch.object(contract, "_build_https_opener", return_value=_FakeOpener(resp_big)):
            with self.assertRaisesRegex(contract.ContractReadError, "exceeds 100000 bytes"):
                contract._fetch_https_bytes(contract.MINIMAX_ENGLISH_URL, max_bytes=100_000)
        self.assertLessEqual(resp_big.bytes_read, 100_001)
        self.assertTrue(resp_big.closed)

        # Oversize Content-Length rejected before any read()
        resp_cl = _TrackingResponse(
            b"small",
            headers=_FakeHeaders([("Content-Length", str(contract.MAX_CORPUS_BYTES + 1))]),
        )
        with mock.patch.object(contract, "_build_https_opener", return_value=_FakeOpener(resp_cl)):
            with self.assertRaisesRegex(contract.ContractReadError, "Content-Length"):
                contract._fetch_https_bytes(contract.MINIMAX_ENGLISH_URL)
        self.assertEqual(resp_cl.read_calls, 0)
        self.assertTrue(resp_cl.closed)

        # Malformed Content-Length falls back to bounded streaming read
        resp_bogus_cl = _TrackingResponse(
            b"hello", headers=_FakeHeaders([("Content-Length", "not-a-number")])
        )
        with mock.patch.object(
            contract, "_build_https_opener", return_value=_FakeOpener(resp_bogus_cl)
        ):
            self.assertEqual(
                contract._fetch_https_bytes(contract.MINIMAX_ENGLISH_URL, max_bytes=64), b"hello"
            )

        # Non-https or empty final URL from geturl() rejected
        for bad_final, expected_msg in [
            ("http://downgraded.example/file", "non-https"),
            ("", "empty fetch URL"),
        ]:
            resp_downgrade = _TrackingResponse(b"hi", final_url=bad_final)
            with mock.patch.object(
                contract, "_build_https_opener", return_value=_FakeOpener(resp_downgrade)
            ):
                with self.assertRaisesRegex(contract.ContractReadError, expected_msg):
                    contract._fetch_https_bytes(contract.MINIMAX_ENGLISH_URL)
            self.assertTrue(resp_downgrade.closed)

        # Overall monotonic deadline updates socket timeout and aborts slow trickle stream
        class _SlowTrickleResponse(_TrackingResponse):
            def __init__(self) -> None:
                super().__init__()
                self.timeouts: list[float] = []

            def settimeout(self, t: float) -> None:
                self.timeouts.append(t)

            def read(self, n: int = -1):
                self.read_calls += 1
                self.bytes_read += 1
                return b"a"

        resp_slow = _SlowTrickleResponse()
        # Deterministic sync test (no cross-thread monotonic race):
        # post-open=100.5, pre-read1=101.0 (rem=4.0), post-read1=102.0, pre-read2=106.0 (abort)
        ticks = iter([100.5, 101.0, 102.0, 106.0])
        with (
            mock.patch.object(contract, "_build_https_opener", return_value=_FakeOpener(resp_slow)),
            mock.patch.object(contract.time, "monotonic", side_effect=lambda: next(ticks)),
        ):
            with self.assertRaisesRegex(contract.ContractReadError, "deadline exceeded"):
                contract._fetch_https_bytes_sync(
                    contract.MINIMAX_ENGLISH_URL,
                    max_bytes=1024,
                    timeout=5,
                    deadline=105.0,
                    watchdog=contract._FetchWatchdog(),
                )
        self.assertEqual(resp_slow.timeouts, [4.0])
        self.assertTrue(resp_slow.closed)

        # Delayed EOF arriving past deadline must fail instead of returning success
        resp_late_eof = _TrackingResponse(b"")
        eof_ticks = iter([100.5, 101.0, 106.0])
        with (
            mock.patch.object(
                contract, "_build_https_opener", return_value=_FakeOpener(resp_late_eof)
            ),
            mock.patch.object(contract.time, "monotonic", side_effect=lambda: next(eof_ticks)),
        ):
            with self.assertRaisesRegex(contract.ContractReadError, "deadline exceeded"):
                contract._fetch_https_bytes_sync(
                    contract.MINIMAX_ENGLISH_URL,
                    max_bytes=1024,
                    timeout=5,
                    deadline=105.0,
                    watchdog=contract._FetchWatchdog(),
                )
        self.assertTrue(resp_late_eof.closed)

        # Real HTTPResponse over socketpair (Content-Length): read1() + watchdog +
        # fp.raw._sock.settimeout() aborts a trickling sender near the deadline.
        client_sock, server_sock = socket.socketpair()
        stop_sender = threading.Event()

        def _trickle_sender() -> None:
            try:
                server_sock.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 30\r\n\r\n")
                for _ in range(30):
                    if stop_sender.is_set():
                        break
                    try:
                        server_sock.sendall(b"x")
                    except OSError:
                        break
                    stop_sender.wait(0.08)
            finally:
                server_sock.close()

        sender = threading.Thread(target=_trickle_sender, daemon=True)
        sender.start()
        try:
            real_resp = http.client.HTTPResponse(client_sock)
            real_resp.begin()
            real_resp.url = contract.MINIMAX_ENGLISH_URL
            client_sock.settimeout(30.0)
            t0 = time.monotonic()
            with mock.patch.object(
                contract, "_build_https_opener", return_value=_FakeOpener(real_resp)
            ):
                with self.assertRaisesRegex(
                    contract.ContractReadError, "deadline exceeded"
                ):
                    contract._fetch_https_bytes(
                        contract.MINIMAX_ENGLISH_URL, max_bytes=1024, timeout=0.25
                    )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 1.2, f"read1 trickle overran deadline: {elapsed:.2f}s")
            sock_timeout = client_sock.gettimeout()
            self.assertIsNotNone(sock_timeout)
            self.assertLessEqual(sock_timeout, 0.25)
            self.assertTrue(_wait_until(lambda: real_resp.closed))
        finally:
            stop_sender.set()
            client_sock.close()
            sender.join(timeout=2.0)

        # Real HTTPResponse over socketpair (Transfer-Encoding: chunked):
        # trickling chunk-size line OR trickling trailers after a completed
        # chunk + zero-length terminator is aborted at the wall-clock deadline.
        for label, eager_prefix, delayed_tail in [
            ("chunk_framing", b"", b"000000000000000000000004\r\nabcd\r\n0\r\n\r\n"),
            (
                "chunk_trailer",
                b"4\r\nabcd\r\n0\r\nX-Slow: ",
                b"0123456789abcdefghijklmnop\r\n\r\n",
            ),
        ]:
            c_sock, s_sock = socket.socketpair()
            prefix_sent = threading.Event()
            stop_chunked = threading.Event()

            def _chunked_sender(
                sock=s_sock,
                prefix=eager_prefix,
                tail=delayed_tail,
                ready=prefix_sent,
                stop=stop_chunked,
            ) -> None:
                try:
                    sock.sendall(
                        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n" + prefix
                    )
                    ready.set()
                    for idx in range(len(tail)):
                        if stop.is_set():
                            break
                        try:
                            sock.sendall(tail[idx : idx + 1])
                        except OSError:
                            break
                        stop.wait(0.08)
                finally:
                    ready.set()
                    sock.close()

            th = threading.Thread(target=_chunked_sender, daemon=True)
            th.start()
            try:
                prefix_sent.wait(timeout=2.0)
                chunked_resp = http.client.HTTPResponse(c_sock)
                chunked_resp.begin()
                chunked_resp.url = contract.MINIMAX_ENGLISH_URL
                c_sock.settimeout(30.0)
                t0 = time.monotonic()
                with mock.patch.object(
                    contract, "_build_https_opener", return_value=_FakeOpener(chunked_resp)
                ):
                    with self.assertRaisesRegex(
                        contract.ContractReadError, "deadline exceeded", msg=label
                    ):
                        contract._fetch_https_bytes(
                            contract.MINIMAX_ENGLISH_URL, max_bytes=1024, timeout=0.25
                        )
                elapsed = time.monotonic() - t0
                self.assertLess(
                    elapsed, 1.2, f"chunked {label} overran deadline: {elapsed:.2f}s"
                )
                self.assertTrue(_wait_until(lambda: chunked_resp.closed))
            finally:
                stop_chunked.set()
                c_sock.close()
                th.join(timeout=2.0)

    def test_deadline_https_handler_connect_tls_proxy_headers_and_dns(self) -> None:
        # 1. Slow HTTP response headers over real loopback socket through
        # _DeadlineHTTPSHandler.https_open; asserts instance-bound
        # _create_bounded_connection is actually called.
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(1)
        stop_srv = threading.Event()

        def _slow_header_server() -> None:
            srv.settimeout(3.0)
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            try:
                conn.settimeout(1.0)
                try:
                    conn.recv(4096)
                except OSError:
                    pass
                slow_headers = (
                    b"HTTP/1.1 200 OK\r\n"
                    b"X-Slow-Header: " + (b"a" * 60) + b"\r\n\r\nhello"
                )
                for idx in range(len(slow_headers)):
                    if stop_srv.is_set():
                        break
                    try:
                        conn.sendall(slow_headers[idx : idx + 1])
                    except OSError:
                        break
                    stop_srv.wait(0.05)
            finally:
                conn.close()

        th = threading.Thread(target=_slow_header_server, daemon=True)
        th.start()
        real_create = contract._create_bounded_connection
        create_calls: list[tuple] = []

        def _spy_create(*args, **kwargs):
            create_calls.append(args)
            return real_create(*args, **kwargs)

        try:
            t0 = time.monotonic()
            with (
                mock.patch.object(
                    contract, "_create_bounded_connection", side_effect=_spy_create
                ),
                mock.patch.object(
                    contract,
                    "_wrap_tls_socket",
                    side_effect=lambda ctx, sock, host, **kw: sock,
                ),
            ):
                with self.assertRaisesRegex(contract.ContractReadError, "deadline exceeded"):
                    contract._fetch_https_bytes(
                        f"https://127.0.0.1:{port}/english.txt",
                        max_bytes=1024,
                        timeout=0.25,
                    )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 1.2, f"slow headers overran deadline: {elapsed:.2f}s")
            self.assertGreaterEqual(len(create_calls), 1)
        finally:
            stop_srv.set()
            srv.close()
            th.join(timeout=2.0)

        # 2. Stalled TLS handshake: real _wrap_tls_socket(do_handshake_on_connect=False)
        # registers the SSLSocket before do_handshake() so watchdog cancellation
        # terminates the handshake worker promptly.
        tls_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        tls_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        tls_srv.bind(("127.0.0.1", 0))
        tls_port = tls_srv.getsockname()[1]
        tls_srv.listen(2)
        stop_tls = threading.Event()

        def _stalled_tls_server() -> None:
            tls_srv.settimeout(3.0)
            for _ in range(2):
                if stop_tls.is_set():
                    break
                try:
                    conn, _ = tls_srv.accept()
                except OSError:
                    break
                try:
                    conn.settimeout(1.0)
                    try:
                        conn.recv(4096)
                    except OSError:
                        pass
                    # Trickle an incomplete 16 KiB TLS ServerHello record so OpenSSL
                    # keeps reading and per-recv timeout never expires; only
                    # pre-handshake SSLSocket registration cancels the worker promptly.
                    trickle = b"\x16\x03\x03\x40\x00" + (b"\x02\x00\x3f\xfc") + (b"\x00" * 80)
                    for idx in range(len(trickle)):
                        if stop_tls.is_set():
                            break
                        try:
                            conn.sendall(trickle[idx : idx + 1])
                        except OSError:
                            break
                        stop_tls.wait(0.05)
                finally:
                    conn.close()

        tls_th = threading.Thread(target=_stalled_tls_server, daemon=True)
        tls_th.start()
        real_sync = contract._fetch_https_bytes_sync
        tls_worker_done = threading.Event()

        def _spy_sync(*args, **kwargs):
            try:
                return real_sync(*args, **kwargs)
            finally:
                tls_worker_done.set()

        try:
            t0 = time.monotonic()
            with mock.patch.object(contract, "_fetch_https_bytes_sync", side_effect=_spy_sync):
                with self.assertRaisesRegex(contract.ContractReadError, "deadline exceeded"):
                    contract._fetch_https_bytes(
                        f"https://127.0.0.1:{tls_port}/english.txt",
                        max_bytes=1024,
                        timeout=0.25,
                    )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 1.2, f"stalled TLS overran deadline: {elapsed:.2f}s")
            self.assertTrue(
                tls_worker_done.wait(timeout=1.0),
                "TLS handshake worker did not exit after watchdog abort",
            )
            # Also prove _wrap_tls_socket registers the live SSLSocket BEFORE
            # do_handshake() so watchdog.abort() cancels even a long-timeout handshake.
            wd_tls = contract._FetchWatchdog()
            raw_tls = socket.create_connection(("127.0.0.1", tls_port), timeout=5.0)
            abort_timer = threading.Timer(0.15, wd_tls.abort)
            abort_timer.daemon = True
            abort_timer.start()
            t_tls = time.monotonic()
            try:
                with self.assertRaises(OSError):
                    contract._wrap_tls_socket(
                        ssl.create_default_context(),
                        raw_tls,
                        "example.com",
                        deadline=None,
                        watchdog=wd_tls,
                    )
            finally:
                abort_timer.cancel()
            self.assertLess(time.monotonic() - t_tls, 1.0)
        finally:
            stop_tls.set()
            tls_srv.close()
            tls_th.join(timeout=2.0)

        # 3. Trickling https_proxy CONNECT tunnel is cancelled by watchdog and
        # its worker exits promptly.
        px_srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        px_srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        px_srv.bind(("127.0.0.1", 0))
        px_port = px_srv.getsockname()[1]
        px_srv.listen(1)
        stop_px = threading.Event()

        def _trickling_proxy() -> None:
            px_srv.settimeout(3.0)
            try:
                conn, _ = px_srv.accept()
            except OSError:
                return
            try:
                conn.settimeout(1.0)
                try:
                    conn.recv(4096)
                except OSError:
                    pass
                slow_connect = b"HTTP/1.1 200 Connection Established\r\nX-Pad: " + (b"p" * 40) + b"\r\n\r\n"
                for idx in range(len(slow_connect)):
                    if stop_px.is_set():
                        break
                    try:
                        conn.sendall(slow_connect[idx : idx + 1])
                    except OSError:
                        break
                    stop_px.wait(0.05)
            finally:
                conn.close()

        px_th = threading.Thread(target=_trickling_proxy, daemon=True)
        px_th.start()
        px_worker_done = threading.Event()

        def _spy_px_sync(*args, **kwargs):
            try:
                return real_sync(*args, **kwargs)
            finally:
                px_worker_done.set()

        try:
            t0 = time.monotonic()
            with (
                mock.patch.dict(os.environ, {"https_proxy": f"http://127.0.0.1:{px_port}"}),
                mock.patch.object(contract, "_fetch_https_bytes_sync", side_effect=_spy_px_sync),
            ):
                with self.assertRaisesRegex(contract.ContractReadError, "deadline exceeded"):
                    contract._fetch_https_bytes(
                        "https://proxy-target.invalid/english.txt",
                        max_bytes=1024,
                        timeout=0.25,
                    )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 1.2, f"trickling proxy CONNECT overran: {elapsed:.2f}s")
            self.assertTrue(
                px_worker_done.wait(timeout=1.0),
                "proxy CONNECT worker did not exit after watchdog abort",
            )
        finally:
            stop_px.set()
            px_srv.close()
            px_th.join(timeout=2.0)

        # 4. Multi-address TCP retries clamp to remaining deadline and stop once expired.
        attempts: list[tuple] = []

        class _FailingSock:
            def __init__(self, *args) -> None:
                self.timeout = None
                self.closed = False

            def settimeout(self, t) -> None:
                self.timeout = t

            def connect(self, sa) -> None:
                attempts.append((sa, self.timeout))
                raise OSError("refused")

            def close(self) -> None:
                self.closed = True

        addr_infos = [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 1)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.2", 1)),
        ]
        mono_vals = iter([100.0, 106.0])
        with (
            mock.patch.object(socket, "getaddrinfo", return_value=addr_infos),
            mock.patch.object(socket, "socket", side_effect=_FailingSock),
            mock.patch.object(contract.time, "monotonic", side_effect=lambda: next(mono_vals)),
        ):
            with self.assertRaisesRegex(TimeoutError, "deadline exceeded"):
                contract._create_bounded_connection(
                    ("example.com", 443),
                    60,
                    None,
                    deadline=105.0,
                    watchdog=contract._FetchWatchdog(),
                )
        self.assertEqual(attempts, [(("127.0.0.1", 1), 5.0)])

        # 5. Expired deadline at _DeadlineHTTPSHandler.https_open fails immediately.
        expired_handler = contract._DeadlineHTTPSHandler(deadline=time.monotonic() - 1.0)
        req = urllib.request.Request("https://127.0.0.1:1/english.txt")
        req.timeout = 5
        with self.assertRaisesRegex(urllib.error.URLError, "deadline exceeded"):
            expired_handler.https_open(req)

        # 6. Stalled DNS resolution (getaddrinfo) returns immediately at deadline.
        release_dns = threading.Event()

        def _stalled_getaddrinfo(*args, **kwargs):
            release_dns.wait(5.0)
            raise socket.gaierror("stalled")

        try:
            t0 = time.monotonic()
            with mock.patch.object(socket, "getaddrinfo", side_effect=_stalled_getaddrinfo):
                with self.assertRaisesRegex(contract.ContractReadError, "deadline exceeded"):
                    contract._fetch_https_bytes(
                        "https://dns-stall.invalid/english.txt",
                        max_bytes=1024,
                        timeout=0.20,
                    )
            elapsed = time.monotonic() - t0
            self.assertLess(elapsed, 0.8, f"stalled DNS overran deadline: {elapsed:.2f}s")
        finally:
            release_dns.set()

    def test_fetch_error_paths_and_valid_corpus(self) -> None:
        http_fp = _TrackingResponse(b"not found")
        http_err = urllib.error.HTTPError(
            contract.MINIMAX_ENGLISH_URL, 404, "Not Found", {}, http_fp
        )
        for err_or_resp, token in [
            (http_err, "HTTP 404"),
            (urllib.error.URLError("dns failure"), "network error"),
            (TimeoutError("timed out"), "fetch error"),
            (_TrackingResponse(read_error=http.client.IncompleteRead(b"part")), "read error"),
            (_TrackingResponse(b"\xff\xfe"), "invalid UTF-8"),
            (_TrackingResponse(infinite_chunk=b"a" * 8192), "exceeds"),
        ]:
            buf = io.StringIO()
            with (
                mock.patch.object(
                    contract, "_build_https_opener", return_value=_FakeOpener(err_or_resp)
                ),
                contextlib.redirect_stdout(buf),
            ):
                rc = contract.check_corpus(None, fetch=True)
            self.assertEqual(rc, 1)
            self.assertIn("FAIL corpus", buf.getvalue())
            self.assertIn(token, buf.getvalue())
        self.assertTrue(http_fp.closed)

        # Valid fetched corpus passes
        pinned = (FIXTURES / "minimax_english_cb416f0.txt").read_bytes()
        resp_valid = _TrackingResponse(pinned)
        buf_ok = io.StringIO()
        with (
            mock.patch.object(contract, "_build_https_opener", return_value=_FakeOpener(resp_valid)),
            contextlib.redirect_stdout(buf_ok),
        ):
            rc_ok = contract.check_corpus(None, fetch=True)
        self.assertEqual(rc_ok, 0)
        self.assertTrue(resp_valid.closed)
        self.assertIn("PASS corpus: 100 MiniMax English phrases in pinned order", buf_ok.getvalue())


class BritishMapValidationTests(unittest.TestCase):
    def test_valid_british_map_loads(self) -> None:
        m = contract.load_british_map()
        self.assertIsInstance(m, dict)
        self.assertGreater(len(m), 1000)
        self.assertEqual(m.get("colour"), "color")

    def test_rejects_bad_json_types_constants_and_depth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            cases = [
                ("array.json", '["a", "b"]', "JSON object"),
                ("null.json", "null", "JSON object"),
                ("int_val.json", '{"a": 1}', "str -> str"),
                ("bool_val.json", '{"a": true}', "str -> str"),
                ("null_val.json", '{"a": null}', "str -> str"),
                ("nested_val.json", '{"a": {"b": "c"}}', "str -> str"),
                ("nan.json", '{"a": NaN}', "invalid JSON"),
                ("inf.json", '{"a": Infinity}', "invalid JSON"),
                ("syntax.json", "{bad", "invalid JSON"),
                ("deep.json", "[" * (contract.MAX_JSON_DEPTH + 2) + "]" * (contract.MAX_JSON_DEPTH + 2), "nesting depth"),
            ]
            for name, content, expected in cases:
                p = d / name
                p.write_text(content, encoding="utf-8")
                with self.assertRaisesRegex(contract.ContractReadError, expected, msg=name):
                    contract.load_british_map(p)

            # Braces and escaped quotes inside string values do not trip depth check
            ok_braces = d / "braces_in_str.json"
            ok_braces.write_text(
                '{"a": "' + ('{\\"' * 50) + '"}',
                encoding="utf-8",
            )
            loaded = contract.load_british_map(ok_braces)
            self.assertEqual(list(loaded.keys()), ["a"])

    def test_run_scorer_handles_broken_fixture_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "english.json").write_text('{"a": 123}', encoding="utf-8")
            buf = io.StringIO()
            with (
                mock.patch.object(contract, "FIXTURES", d),
                contextlib.redirect_stdout(buf),
            ):
                rc = contract.run_scorer()
            self.assertEqual(rc, 1)
            self.assertIn("FAIL scorer:", buf.getvalue())

            # FIFO fixture
            (d / "english.json").unlink()
            os.mkfifo(d / "english.json")
            buf2 = io.StringIO()
            with (
                mock.patch.object(contract, "FIXTURES", d),
                contextlib.redirect_stdout(buf2),
            ):
                rc2 = contract.run_scorer()
            self.assertEqual(rc2, 1)
            self.assertIn("fifo", buf2.getvalue())


class CheckAnchorsTests(unittest.TestCase):
    def test_valid_anchors_pass_and_cache_per_file(self) -> None:
        before_fds = _open_fd_count()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "FluidAudio"
            root.mkdir()
            _populate_valid_anchors(root)
            real_reader = contract._read_regular_text_under
            seen: list[str] = []

            def spy(root_fd: int, rel: str, *, max_bytes: int) -> str:
                seen.append(rel)
                return real_reader(root_fd, rel, max_bytes=max_bytes)

            buf = io.StringIO()
            with (
                mock.patch.object(contract, "_read_regular_text_under", side_effect=spy),
                contextlib.redirect_stdout(buf),
            ):
                rc = contract.check_anchors(root)
            self.assertEqual(rc, 0)
            self.assertEqual(len(seen), len({rel for rel, _ in contract.ANCHORS}))
            self.assertIn(f"PASS anchors: {len(contract.ANCHORS)} source anchors", buf.getvalue())
        after_fds = _open_fd_count()
        if before_fds is not None:
            self.assertEqual(before_fds, after_fds)

    def test_anchor_root_refusals(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            real = d / "real_root"
            real.mkdir()
            _populate_valid_anchors(real)
            sym_root = d / "sym_root"
            sym_root.symlink_to(real)
            fifo_root = d / "fifo_root"
            os.mkfifo(fifo_root)
            file_root = d / "file_root"
            file_root.write_text("x", encoding="utf-8")

            for bad_root, token in [
                (d / "missing_root", "missing"),
                (sym_root, "symlink"),
                (str(sym_root) + "/", "symlink"),
                (fifo_root, "fifo"),
                (file_root, "regular file"),
            ]:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = contract.check_anchors(bad_root)
                self.assertEqual(rc, 1, f"expected FAIL for root {bad_root}")
                self.assertIn("FAIL anchor root:", buf.getvalue())
                self.assertIn(token, buf.getvalue())

    def test_anchor_leaf_and_intermediate_refusals(self) -> None:
        before_fds = _open_fd_count()
        first_rel, first_needle = contract.ANCHORS[0]
        with tempfile.TemporaryDirectory() as tmp:
            # Missing anchor file
            root_miss = Path(tmp) / "miss"
            root_miss.mkdir()
            _populate_valid_anchors(root_miss)
            (root_miss / first_rel).unlink()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(contract.check_anchors(root_miss), 1)
            self.assertIn(f"FAIL anchor missing file: {first_rel}", buf.getvalue())

            # Drifted anchor
            root_drift = Path(tmp) / "drift"
            root_drift.mkdir()
            _populate_valid_anchors(root_drift)
            (root_drift / first_rel).write_text("something else\n", encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(contract.check_anchors(root_drift), 1)
            self.assertIn(f"FAIL anchor drifted: {first_rel}: {first_needle!r}", buf.getvalue())

            # Leaf symlink
            root_sym = Path(tmp) / "leaf_sym"
            root_sym.mkdir()
            _populate_valid_anchors(root_sym)
            external = Path(tmp) / "external.swift"
            external.write_text(first_needle, encoding="utf-8")
            (root_sym / first_rel).unlink()
            (root_sym / first_rel).symlink_to(external)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(contract.check_anchors(root_sym), 1)
            self.assertIn("refusing symlink", buf.getvalue())

            # Leaf FIFO
            root_fifo = Path(tmp) / "leaf_fifo"
            root_fifo.mkdir()
            _populate_valid_anchors(root_fifo)
            (root_fifo / first_rel).unlink()
            os.mkfifo(root_fifo / first_rel)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(contract.check_anchors(root_fifo), 1)
            self.assertIn("fifo", buf.getvalue())

            # Leaf directory
            root_dir = Path(tmp) / "leaf_dir"
            root_dir.mkdir()
            _populate_valid_anchors(root_dir)
            (root_dir / first_rel).unlink()
            (root_dir / first_rel).mkdir()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(contract.check_anchors(root_dir), 1)
            self.assertIn("directory", buf.getvalue())

            # Leaf oversize
            root_big = Path(tmp) / "leaf_big"
            root_big.mkdir()
            _populate_valid_anchors(root_big)
            with open(root_big / first_rel, "wb") as fh:
                fh.truncate(contract.MAX_ANCHOR_BYTES + 1)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(contract.check_anchors(root_big), 1)
            self.assertIn("exceeds", buf.getvalue())

            # Leaf invalid UTF-8
            root_utf8 = Path(tmp) / "leaf_utf8"
            root_utf8.mkdir()
            _populate_valid_anchors(root_utf8)
            (root_utf8 / first_rel).write_bytes(b"\xff\xfe" + first_needle.encode("utf-8"))
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(contract.check_anchors(root_utf8), 1)
            self.assertIn("invalid UTF-8", buf.getvalue())

            # Intermediate symlink directory
            root_idir = Path(tmp) / "inter_sym"
            root_idir.mkdir()
            _populate_valid_anchors(root_idir)
            real_sources = Path(tmp) / "moved_sources"
            (root_idir / "Sources").rename(real_sources)
            (root_idir / "Sources").symlink_to(real_sources)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(contract.check_anchors(root_idir), 1)
            self.assertIn("refusing symlink", buf.getvalue())

        after_fds = _open_fd_count()
        if before_fds is not None:
            self.assertEqual(before_fds, after_fds)


class CliSubprocessTests(unittest.TestCase):
    def _run_cli(self, *args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, str(SCRIPT), *args],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )

    def test_cli_corpus_refuses_fifo_sparse_symlink_missing_utf8(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            fifo = d / "f.fifo"
            os.mkfifo(fifo)
            sparse = d / "big.txt"
            with open(sparse, "wb") as fh:
                fh.truncate(3 * 1024 * 1024 * 1024)
            sym = d / "sym.txt"
            sym.symlink_to(FIXTURES / "minimax_english_cb416f0.txt")
            bad = d / "bad.txt"
            bad.write_bytes(b"\xff\xfe")

            for target, token in [
                (fifo, "fifo"),
                (sparse, "exceeds"),
                (sym, "symlink"),
                (d / "missing.txt", "missing"),
                (bad, "invalid UTF-8"),
            ]:
                proc = self._run_cli("corpus", "--corpus-file", str(target))
                self.assertEqual(proc.returncode, 1, f"{target}: {proc.stdout} {proc.stderr}")
                self.assertEqual(proc.stderr, "")
                self.assertIn("FAIL corpus", proc.stdout)
                self.assertIn(token, proc.stdout)

    def test_cli_anchors_valid_and_bad_roots(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            valid = d / "checkout"
            valid.mkdir()
            _populate_valid_anchors(valid)
            proc_ok = self._run_cli("anchors", "--fluidaudio-src", str(valid))
            self.assertEqual(proc_ok.returncode, 0)
            self.assertEqual(proc_ok.stderr, "")
            self.assertIn("PASS anchors:", proc_ok.stdout)

            fifo = d / "root.fifo"
            os.mkfifo(fifo)
            proc_fifo = self._run_cli("anchors", "--fluidaudio-src", str(fifo))
            self.assertEqual(proc_fifo.returncode, 1)
            self.assertEqual(proc_fifo.stderr, "")
            self.assertIn("FAIL anchor root:", proc_fifo.stdout)
            self.assertIn("fifo", proc_fifo.stdout)

            # Missing --fluidaudio-src keeps exit code 2
            proc_arg = self._run_cli("anchors")
            self.assertEqual(proc_arg.returncode, 2)


if __name__ == "__main__":
    unittest.main()
