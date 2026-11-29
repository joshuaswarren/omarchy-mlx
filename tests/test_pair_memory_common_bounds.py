#!/usr/bin/env python3
"""Focused stdlib regression tests for bounded I/O, validation, and atomic
writes in scripts/pair_memory_common.py.
"""

import errno
import gc
import http.client
import http.server
import json
import os
import socket
import stat
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import pair_memory_common as pmc  # noqa: E402


def _open_fd_count():
    return len(os.listdir("/proc/self/fd"))


class _StubHandler(http.server.BaseHTTPRequestHandler):
    routes = {}
    recorded = []

    def log_message(self, format, *args):  # noqa: A002
        return

    def _handle(self):
        length = int(self.headers.get("Content-Length") or 0)
        req_body = self.rfile.read(length) if length else b""
        self.recorded.append(
            {
                "method": self.command,
                "path": self.path,
                "headers": dict(self.headers.items()),
                "body": req_body,
            }
        )
        spec = self.routes.get(self.path)
        if spec is None:
            self.send_response(404)
            self.end_headers()
            return
        status, body, extra_headers, omit_cl = spec
        self.send_response(status)
        for k, v in (extra_headers or {}).items():
            self.send_header(k, v)
        if not omit_cl:
            self.send_header("Content-Length", str(len(body)))
        else:
            self.send_header("Connection", "close")
        self.end_headers()
        if body:
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                pass
        if omit_cl:
            self.close_connection = True

    def do_GET(self):
        self._handle()

    def do_POST(self):
        self._handle()


class _LocalServer:
    def __init__(self, routes):
        handler = type(
            "_BoundHandler",
            (_StubHandler,),
            {"routes": dict(routes), "recorded": []},
        )
        self.handler = handler
        self.httpd = http.server.HTTPServer(("127.0.0.1", 0), handler)
        self.port = self.httpd.server_address[1]
        self.thread = threading.Thread(
            target=self.httpd.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True
        )

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.thread.join(timeout=5)


def _write_runtime(path, payload):
    Path(path).write_text(
        payload if isinstance(payload, str) else json.dumps(payload),
        encoding="utf-8",
    )


class PairIdValidationTests(unittest.TestCase):
    BAD_IDS = ("", ".", "..", "../escape", "a/b", "a\\b", "bad\x00id", None, 123)

    def test_find_chat_port_rejects_unsafe_pair_ids(self):
        with tempfile.TemporaryDirectory() as td:
            for bad in self.BAD_IDS:
                with self.subTest(pair_id=bad):
                    with self.assertRaises(ValueError):
                        pmc.find_chat_port(td, bad, timeout_s=0)

    def test_read_context_tokens_rejects_unsafe_pair_ids(self):
        with tempfile.TemporaryDirectory() as td:
            for bad in self.BAD_IDS:
                with self.subTest(pair_id=bad):
                    with self.assertRaises(ValueError):
                        pmc.read_context_tokens(td, bad)


class BoundedLocalFileReadTests(unittest.TestCase):
    def test_find_chat_port_rejects_symlink_and_dangling_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            logdir = Path(td) / "assistant" / "logs"
            logdir.mkdir(parents=True)
            real = logdir / "real.log"
            real.write_text("Starting httpd at 127.0.0.1:8917.\n", encoding="utf-8")
            os.symlink(real, logdir / "sym-chat.log")
            os.symlink(logdir / "missing.log", logdir / "dangling-chat.log")

            for pid in ("sym", "dangling"):
                with self.subTest(pair_id=pid):
                    with self.assertRaises(OSError) as ctx:
                        pmc.find_chat_port(td, pid, timeout_s=1)
                    self.assertEqual(ctx.exception.errno, errno.ELOOP)

    def test_find_chat_port_rejects_fifo_and_directory_without_blocking(self):
        with tempfile.TemporaryDirectory() as td:
            logdir = Path(td) / "assistant" / "logs"
            logdir.mkdir(parents=True)
            os.mkfifo(logdir / "fifo-chat.log")
            (logdir / "dir-chat.log").mkdir()

            with self.assertRaises(ValueError):
                pmc.find_chat_port(td, "fifo", timeout_s=1)
            with self.assertRaises(ValueError):
                pmc.find_chat_port(td, "dir", timeout_s=1)

    def test_find_chat_port_chunk_boundary_crlf_and_invalid_utf8(self):
        with tempfile.TemporaryDirectory() as td:
            logdir = Path(td) / "assistant" / "logs"
            logdir.mkdir(parents=True)
            # Place the match so it straddles the 64 KiB chunk boundary.
            prefix = b"x" * (pmc._READ_CHUNK_BYTES - 10)
            payload = (
                prefix
                + b"Starting httpd at 127.0.0.1:8901.\r\n"
                + b"\xff\xfeStarting httpd at 127.0.0.1:8917."
            )
            (logdir / "chunked-chat.log").write_bytes(payload)
            self.assertEqual(
                pmc.find_chat_port(td, "chunked", timeout_s=2), "127.0.0.1:8917"
            )

    def test_find_chat_port_tail_window_on_large_append_only_log(self):
        with tempfile.TemporaryDirectory() as td:
            logdir = Path(td) / "assistant" / "logs"
            logdir.mkdir(parents=True)
            old_line = b"Starting httpd at 127.0.0.1 on port 18001...\n"
            new_line = b"Starting httpd at 127.0.0.1 on port 18702...\n"
            limit = 128

            # Match inside the tail window of a log > MAX_LOG_BYTES succeeds.
            (logdir / "tailhit-chat.log").write_bytes(
                old_line + (b"x" * 200) + b"\n" + new_line
            )
            # Match only before the tail window returns None.
            (logdir / "tailmiss-chat.log").write_bytes(
                old_line + (b"y" * 200) + b"\n"
            )
            # Partial line cut across the tail-window start is discarded even if
            # the surviving suffix contains "Starting httpd at".
            partial = b"PREFIX Starting httpd at 127.0.0.1 on port 18999...\n"
            # Place start 3 bytes into `partial` so the suffix still holds the marker.
            pad_after = b"z" * (limit - (len(partial) - 3) - 1) + b"\n"
            (logdir / "splitstart-chat.log").write_bytes(b"p" * 100 + partial + pad_after)
            # Complete line starting at the exact tail-window boundary (preceded by \n or \r) is kept.
            exact_line = b"Starting httpd at 127.0.0.1 on port 18777...\n"
            exact_pad = b"q" * (limit - len(exact_line) - 1) + b"\n"
            (logdir / "exactnl-chat.log").write_bytes(b"a" * 99 + b"\n" + exact_line + exact_pad)
            (logdir / "exactcr-chat.log").write_bytes(b"a" * 99 + b"\r" + exact_line + exact_pad)
            # Bare CR-delimited log still finds the last entry.
            (logdir / "cr-chat.log").write_bytes(
                b"Starting httpd at 127.0.0.1:8901.\rStarting httpd at 127.0.0.1:8919."
            )

            with mock.patch.object(pmc, "MAX_LOG_BYTES", limit):
                self.assertEqual(
                    pmc.find_chat_port(td, "tailhit", timeout_s=2), "18702"
                )
                self.assertIsNone(pmc.find_chat_port(td, "tailmiss", timeout_s=0.05))
                self.assertIsNone(pmc.find_chat_port(td, "splitstart", timeout_s=0.05))
                self.assertEqual(
                    pmc.find_chat_port(td, "exactnl", timeout_s=2), "18777"
                )
                self.assertEqual(
                    pmc.find_chat_port(td, "exactcr", timeout_s=2), "18777"
                )
                self.assertEqual(
                    pmc.find_chat_port(td, "cr", timeout_s=2), "127.0.0.1:8919"
                )

    def test_read_context_tokens_bounds_symlink_fifo_and_strict_json(self):
        with tempfile.TemporaryDirectory() as td:
            lockdir = Path(td) / "assistant" / "pair-locks"
            lockdir.mkdir(parents=True)

            # Exact 64 KiB passes; 64 KiB + 1 returns None.
            base_obj = '{"context_tokens": 8192, "pad": "'
            suffix = '"}'
            exact = base_obj + ("a" * (pmc.MAX_JSON_BYTES - len(base_obj) - len(suffix))) + suffix
            self.assertEqual(len(exact.encode("utf-8")), pmc.MAX_JSON_BYTES)
            (lockdir / "exact.json").write_text(exact, encoding="utf-8")
            (lockdir / "over.json").write_text(exact + " ", encoding="utf-8")
            self.assertEqual(pmc.read_context_tokens(td, "exact"), 8192)
            self.assertIsNone(pmc.read_context_tokens(td, "over"))

            # Symlink, FIFO, directory, NaN, deep JSON, non-object JSON return None.
            os.symlink(lockdir / "exact.json", lockdir / "sym.json")
            os.mkfifo(lockdir / "fifo.json")
            (lockdir / "dir.json").mkdir()
            (lockdir / "nan.json").write_text('{"context_tokens": NaN}', encoding="utf-8")
            (lockdir / "deep.json").write_text(
                "[" * (pmc.MAX_JSON_DEPTH + 1) + "]" * (pmc.MAX_JSON_DEPTH + 1),
                encoding="utf-8",
            )
            (lockdir / "list.json").write_text("[1, 2, 3]", encoding="utf-8")

            for pid in ("sym", "fifo", "dir", "nan", "deep", "list"):
                with self.subTest(pair_id=pid):
                    self.assertIsNone(pmc.read_context_tokens(td, pid))

    def test_no_fd_leaks_on_repeated_reads(self):
        with tempfile.TemporaryDirectory() as td:
            logdir = Path(td) / "assistant" / "logs"
            lockdir = Path(td) / "assistant" / "pair-locks"
            logdir.mkdir(parents=True)
            lockdir.mkdir(parents=True)
            (logdir / "ok-chat.log").write_text(
                "Starting httpd at 127.0.0.1:8917.\n", encoding="utf-8"
            )
            (lockdir / "ok.json").write_text('{"context_tokens": 4096}', encoding="utf-8")
            os.mkfifo(lockdir / "fifo.json")

            before = _open_fd_count()
            for _ in range(30):
                self.assertEqual(pmc.find_chat_port(td, "ok", timeout_s=1), "127.0.0.1:8917")
                self.assertEqual(pmc.read_context_tokens(td, "ok"), 4096)
                self.assertIsNone(pmc.read_context_tokens(td, "fifo"))
            after = _open_fd_count()
            self.assertEqual(before, after)

    def test_read_regular_bytes_enforces_limit_even_if_fstat_underreports(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "grow.bin"
            p.write_bytes(b"0123456789")
            real_fstat = os.fstat

            def fake_fstat(fd):
                st = real_fstat(fd)
                return os.stat_result(
                    (st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid,
                     st.st_gid, 0, st.st_atime, st.st_mtime, st.st_ctime)
                )

            with mock.patch("os.fstat", side_effect=fake_fstat):
                self.assertEqual(pmc._read_regular_bytes(str(p), 10), b"0123456789")
                with self.assertRaises(ValueError):
                    pmc._read_regular_bytes(str(p), 9)


class StrictJsonAndRuntimeValidationTests(unittest.TestCase):
    def test_json_depth_boundary_and_escaped_strings(self):
        exact = "[" * pmc.MAX_JSON_DEPTH + "1" + "]" * pmc.MAX_JSON_DEPTH
        self.assertIsInstance(pmc._loads_json_strict(exact), list)

        too_deep = "[" * (pmc.MAX_JSON_DEPTH + 1) + "1" + "]" * (pmc.MAX_JSON_DEPTH + 1)
        with self.assertRaises(ValueError):
            pmc._loads_json_strict(too_deep)

        brackets_in_str = json.dumps({"s": "[" * 80 + '\\"' + "{" * 80, "bs": "\\\\"})
        parsed = pmc._loads_json_strict(brackets_in_str)
        self.assertEqual(parsed["bs"], "\\\\")

        for bad in (
            "}{",
            "\\[1]",
            '{"x": NaN}',
            '{"x": Infinity}',
            '{"x": -Infinity}',
            '{"x": 1e400}',
            '{"x": -1e400}',
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    pmc._loads_json_strict(bad)
        self.assertEqual(
            pmc._loads_json_strict('{"a": 1.5, "b": -0.0, "c": 1e10}'),
            {"a": 1.5, "b": -0.0, "c": 1e10},
        )

    def test_call_rejects_invalid_runtime_json_and_special_files(self):
        with tempfile.TemporaryDirectory() as td:
            rt = Path(td) / "application.json"
            bad_payloads = [
                "[]",
                '{"port": true, "cookie": "c=1", "csrf": "tok"}',
                '{"port": false, "cookie": "c=1", "csrf": "tok"}',
                '{"port": 0, "cookie": "c=1", "csrf": "tok"}',
                '{"port": 65536, "cookie": "c=1", "csrf": "tok"}',
                '{"port": "8080", "cookie": "c=1", "csrf": "tok"}',
                '{"port": 8080.0, "cookie": "c=1", "csrf": "tok"}',
                '{"port": 8080, "cookie": "", "csrf": "tok"}',
                '{"port": 8080, "cookie": "   ", "csrf": "tok"}',
                '{"port": 8080, "cookie": " c=1", "csrf": "tok"}',
                '{"port": 8080, "cookie": "c=1\\r\\nX-Bad: 1", "csrf": "tok"}',
                '{"port": 8080, "cookie": "c=1\\x00", "csrf": "tok"}',
                '{"port": 8080, "cookie": "c=1", "csrf": "tok\\n"}',
                '{"port": 8080, "cookie": "c=1", "csrf": "tok\\t1"}',
                '{"port": 8080, "cookie": "c=1", "csrf": "tok\\u007f"}',
                '{"port": 8080, "cookie": "c=1", "csrf": "tok\\u00e9"}',
                '{"port": 8080, "cookie": "c=1", "csrf": "tok", "x": NaN}',
                "{" + '"a":' * 33 + "1" + "}" * 33,
            ]
            for payload in bad_payloads:
                with self.subTest(payload=payload[:60]):
                    _write_runtime(rt, payload)
                    with self.assertRaises(ValueError):
                        pmc.call("GET", "/api/status", runtime_path=str(rt))

            # Oversized runtime JSON (> 64 KiB)
            big = '{"port": 8080, "cookie": "c=1", "csrf": "tok", "p": "' + ("x" * pmc.MAX_JSON_BYTES) + '"}'
            _write_runtime(rt, big)
            with self.assertRaises(ValueError):
                pmc.call("GET", "/api/status", runtime_path=str(rt))

            # Symlink and FIFO runtime_path
            good = Path(td) / "good.json"
            _write_runtime(good, {"port": 8080, "cookie": "c=1", "csrf": "tok"})
            sym = Path(td) / "sym.json"
            os.symlink(good, sym)
            with self.assertRaises(OSError) as ctx:
                pmc.call("GET", "/api/status", runtime_path=str(sym))
            self.assertEqual(ctx.exception.errno, errno.ELOOP)

            fifo = Path(td) / "fifo.json"
            os.mkfifo(fifo)
            with self.assertRaises(ValueError):
                pmc.call("GET", "/api/status", runtime_path=str(fifo))

            # Invalid method, path, or non-finite body
            with self.assertRaises(ValueError):
                pmc.call("GET /", "/api/status", runtime_path=str(good))
            with self.assertRaises(ValueError):
                pmc.call("GET", "http://127.0.0.1:8080/api/status", runtime_path=str(good))
            with self.assertRaises(ValueError):
                pmc.call("GET", "/api/status\r\nX: 1", runtime_path=str(good))
            with self.assertRaises(ValueError):
                pmc.call("POST", "/api/status", body={"v": float("nan")}, runtime_path=str(good))


class BoundedHttpTests(unittest.TestCase):
    def test_call_and_backend_peak_bounded_responses(self):
        exact_body = b'{"ok": "' + (b"a" * 240) + b'"}'
        over_body = b'{"ok": "' + (b"a" * 241) + b'"}'
        deep_body = ("[" * (pmc.MAX_JSON_DEPTH + 1) + "]" * (pmc.MAX_JSON_DEPTH + 1)).encode()
        routes = {
            "/api/ok": (200, b'{"status": "ok"}', {}, False),
            "/api/exact": (200, exact_body, {}, False),
            "/api/over-cl": (200, over_body, {}, False),
            "/api/over-stream": (200, over_body, {}, True),
            "/api/nan": (200, b'{"v": NaN}', {}, False),
            "/api/deep": (200, deep_body, {}, False),
            "/api/not-json": (200, b"<html>oops</html>", {}, False),
            "/api/redir": (302, b"", {"Location": "http://example.invalid/steal"}, False),
            "/api/err": (500, b'{"error": "boom"}', {}, False),
            "/v1/internal/memory": (200, b'{"peak": 123456}', {}, False),
        }
        with _LocalServer(routes) as srv, tempfile.TemporaryDirectory() as td:
            rt = Path(td) / "application.json"
            _write_runtime(
                rt, {"port": srv.port, "cookie": "sess=abc; k=1", "csrf": "csrf-tok"}
            )

            # Happy path GET & POST
            self.assertEqual(
                pmc.call("POST", "/api/ok", {"save": False}, runtime_path=str(rt)),
                {"status": "ok"},
            )
            req = srv.handler.recorded[-1]
            self.assertEqual(req["method"], "POST")
            self.assertEqual(req["headers"]["Cookie"], "sess=abc; k=1")
            self.assertEqual(req["headers"]["X-Assistant-CSRF"], "csrf-tok")
            self.assertEqual(req["headers"]["Origin"], f"http://127.0.0.1:{srv.port}")
            self.assertEqual(json.loads(req["body"].decode()), {"save": False})

            # Exact vs +1 byte response cap (both Content-Length and streaming)
            with mock.patch.object(pmc, "MAX_RESPONSE_BYTES", len(exact_body)):
                self.assertEqual(
                    pmc.call("GET", "/api/exact", runtime_path=str(rt)),
                    json.loads(exact_body.decode()),
                )
                with self.assertRaises(ValueError):
                    pmc.call("GET", "/api/over-cl", runtime_path=str(rt))
                with self.assertRaises(ValueError):
                    pmc.call("GET", "/api/over-stream", runtime_path=str(rt))

            # Non-finite, excessive depth, non-JSON, redirect, 500
            for path in ("/api/nan", "/api/deep", "/api/not-json"):
                with self.subTest(path=path):
                    with self.assertRaises(ValueError):
                        pmc.call("GET", path, runtime_path=str(rt))

            for path, code in (("/api/redir", 302), ("/api/err", 500)):
                with self.subTest(path=path):
                    with self.assertRaises(http.client.HTTPException) as ctx:
                        pmc.call("GET", path, runtime_path=str(rt))
                    self.assertIn(f"HTTP {code}", str(ctx.exception))
            gc.collect()

            # backend_peak happy path with int and numeric string port
            self.assertEqual(pmc.backend_peak(srv.port), {"peak": 123456})
            self.assertEqual(pmc.backend_peak(str(srv.port)), {"peak": 123456})

    def test_backend_peak_rejects_bad_ports_oversize_nan_depth_and_status(self):
        for bad_port in (True, False, 0, -1, 65536, "abc", "127.0.0.1:8080", None):
            with self.subTest(port=bad_port):
                res = pmc.backend_peak(bad_port)
                self.assertIn("error", res)

        cases = [
            ("oversize", (200, b'{"p": "' + b"x" * 300 + b'"}', {}, True), 128),
            ("nan", (200, b'{"peak": Infinity}', {}, False), 4096),
            ("overflow_pos", (200, b'{"peak": 1e400}', {}, False), 4096),
            ("overflow_neg", (200, b'{"peak": -1e400}', {}, False), 4096),
            ("deep", (200, ("[" * 33 + "]" * 33).encode(), {}, False), 4096),
            ("non_json", (200, b"not json", {}, False), 4096),
            ("status_500", (500, b'{"peak": 1}', {}, False), 4096),
        ]
        for label, route_spec, limit in cases:
            with self.subTest(case=label):
                with _LocalServer({"/v1/internal/memory": route_spec}) as srv:
                    with mock.patch.object(pmc, "MAX_RESPONSE_BYTES", limit):
                        res = pmc.backend_peak(srv.port)
                    self.assertIn("error", res)

    def test_find_chat_port_to_backend_peak_real_log_format(self):
        with _LocalServer({"/v1/internal/memory": (200, b'{"peak": 4242}', {}, False)}) as srv:
            with tempfile.TemporaryDirectory() as td:
                logdir = Path(td) / "assistant" / "logs"
                logdir.mkdir(parents=True)
                (logdir / "pair1-chat.log").write_text(
                    f"Starting httpd at 127.0.0.1 on port {srv.port}...\n",
                    encoding="utf-8",
                )
                port = pmc.find_chat_port(td, "pair1", timeout_s=2)
                self.assertEqual(port, str(srv.port))
                self.assertEqual(pmc.backend_peak(port), {"peak": 4242})

    def test_http_rejects_premature_eof_on_content_length_mismatch(self):
        raw_reply = (
            b"HTTP/1.1 200 OK\r\n"
            b"Content-Length: 20\r\n"
            b"Connection: close\r\n"
            b"\r\n"
            b'{"peak":1}'
        )
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(4)
        port = srv_sock.getsockname()[1]

        def serve_twice():
            for _ in range(2):
                conn, _ = srv_sock.accept()
                try:
                    conn.recv(4096)
                    conn.sendall(raw_reply)
                finally:
                    conn.close()

        t = threading.Thread(target=serve_twice, daemon=True)
        t.start()
        try:
            res = pmc.backend_peak(port)
            self.assertIn("error", res)

            with tempfile.TemporaryDirectory() as td:
                rt = Path(td) / "application.json"
                _write_runtime(rt, {"port": port, "cookie": "c=1", "csrf": "tok"})
                with self.assertRaises(http.client.IncompleteRead):
                    pmc.call("GET", "/v1/internal/memory", runtime_path=str(rt))
        finally:
            t.join(timeout=5)
            srv_sock.close()

    def test_http_response_fds_closed_on_connection_close_errors_while_holding_exceptions(self):
        routes = {
            "/api/503": (503, b'{"error": "busy"}', {"Connection": "close"}, True),
            "/api/over": (200, b'{"x": "' + b"a" * 300 + b'"}', {"Connection": "close"}, True),
            "/v1/internal/memory": (503, b'{"error": "busy"}', {"Connection": "close"}, True),
        }
        retained = []
        gc.collect()
        before = _open_fd_count()
        with _LocalServer(routes) as srv, tempfile.TemporaryDirectory() as td:
            rt = Path(td) / "application.json"
            _write_runtime(rt, {"port": srv.port, "cookie": "c=1", "csrf": "tok"})
            with mock.patch.object(pmc, "MAX_RESPONSE_BYTES", 128):
                for _ in range(6):
                    try:
                        pmc.call("GET", "/api/503", runtime_path=str(rt))
                    except http.client.HTTPException as exc:
                        retained.append(exc)
                    try:
                        pmc.call("GET", "/api/over", runtime_path=str(rt))
                    except ValueError as exc:
                        retained.append(exc)
                    res = pmc.backend_peak(srv.port)
                    self.assertIn("error", res)
        # Server threads and listener are closed; any leaked response FD
        # pinned by exc.__traceback__ in `retained` would still be open here.
        after = _open_fd_count()
        self.assertEqual(len(retained), 12)
        self.assertEqual(before, after)

    def test_http_chunked_strict_framing_and_bounds(self):
        srv_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv_sock.bind(("127.0.0.1", 0))
        srv_sock.listen(16)
        srv_sock.settimeout(5)
        port = srv_sock.getsockname()[1]

        def _chunk(data, ext=b""):
            return f"{len(data):x}".encode("ascii") + ext + b"\r\n" + data + b"\r\n"

        hdr = (
            b"HTTP/1.1 200 OK\r\n"
            b"Transfer-Encoding: chunked\r\n"
            b"Connection: close\r\n\r\n"
        )
        valid_body = (
            _chunk(b'{"peak_bytes": ', b";ext=1")
            + _chunk(b"42}")
            + b"0\r\nX-Trailer: ok\r\n\r\n"
        )
        # Oversize chunk declared in header (0x81 == 129 > 128) with no body sent;
        # strict decoder must reject before reading chunk bytes.
        oversize_pre_read = hdr + b"81\r\n"
        # Signed negative chunk size (CPython http.client's int(b"-1", 16) == -1
        # would trigger an unbounded fp.read(-1)).
        signed_neg = hdr + b"-1\r\n" + b'{"peak_bytes": 1}' + b"a" * 512
        signed_pos = hdr + b"+5\r\nhello\r\n0\r\n\r\n"
        # EOF right after 0\r\n without the blank line terminating trailers.
        eof_no_trailer_blank = hdr + _chunk(b'{"peak_bytes": 7}') + b"0\r\n"
        # EOF after a trailer header without the blank line terminator.
        eof_after_trailer = hdr + _chunk(b'{"peak_bytes": 7}') + b"0\r\nX-T: 1\r\n"
        # Bad chunk data terminator (not CRLF).
        bad_chunk_term = hdr + b"2\r\n{}XX0\r\n\r\n"
        # Excessively large trailers (> MAX_JSON_BYTES when patched small).
        oversize_trailers = hdr + _chunk(b'{"peak_bytes": 9}') + b"0\r\n" + (b"X: " + b"a" * 80 + b"\r\n") * 3 + b"\r\n"

        payloads = [
            hdr + valid_body,        # 0: backend_peak valid
            hdr + valid_body,        # 1: call valid
            oversize_pre_read,       # 2: backend_peak oversize pre-read
            oversize_pre_read,       # 3: call oversize pre-read
            signed_neg,              # 4: backend_peak signed negative chunk size
            signed_neg,              # 5: call signed negative chunk size
            signed_pos,              # 6: call signed positive chunk size
            eof_no_trailer_blank,    # 7: backend_peak EOF before trailer blank line
            eof_no_trailer_blank,    # 8: call EOF before trailer blank line
            eof_after_trailer,       # 9: call EOF after trailer header without blank line
            bad_chunk_term,          # 10: call bad chunk terminator
            oversize_trailers,       # 11: call oversize trailers
        ]

        def serve():
            for raw in payloads:
                conn, _ = srv_sock.accept()
                try:
                    conn.settimeout(5)
                    conn.recv(4096)
                    conn.sendall(raw)
                finally:
                    conn.close()

        t = threading.Thread(target=serve, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                rt = Path(td) / "application.json"
                _write_runtime(rt, {"port": port, "cookie": "c=1", "csrf": "tok"})
                with mock.patch.object(pmc, "MAX_RESPONSE_BYTES", 128):
                    self.assertEqual(pmc.backend_peak(port), {"peak_bytes": 42})
                    self.assertEqual(
                        pmc.call("GET", "/v1/internal/memory", runtime_path=str(rt)),
                        {"peak_bytes": 42},
                    )

                    res = pmc.backend_peak(port)
                    self.assertIn("error", res)
                    self.assertIn("exceeds", res["error"])
                    with self.assertRaises(ValueError):
                        pmc.call("GET", "/v1/internal/memory", runtime_path=str(rt))

                    res = pmc.backend_peak(port)
                    self.assertIn("error", res)
                    with self.assertRaises(http.client.HTTPException):
                        pmc.call("GET", "/v1/internal/memory", runtime_path=str(rt))
                    with self.assertRaises(http.client.HTTPException):
                        pmc.call("GET", "/v1/internal/memory", runtime_path=str(rt))

                    res = pmc.backend_peak(port)
                    self.assertIn("error", res)
                    with self.assertRaises(http.client.IncompleteRead):
                        pmc.call("GET", "/v1/internal/memory", runtime_path=str(rt))
                    with self.assertRaises(http.client.IncompleteRead):
                        pmc.call("GET", "/v1/internal/memory", runtime_path=str(rt))

                    with self.assertRaises(http.client.HTTPException):
                        pmc.call("GET", "/v1/internal/memory", runtime_path=str(rt))

                    with mock.patch.object(pmc, "MAX_JSON_BYTES", 128):
                        with self.assertRaises(ValueError):
                            pmc.call("GET", "/v1/internal/memory", runtime_path=str(rt))
        finally:
            t.join(timeout=5)
            srv_sock.close()


class AtomicWriteJsonTests(unittest.TestCase):
    def test_atomic_write_creates_replaces_and_leaves_no_temp_files(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "sub" / "baseline.json"
            pmc._atomic_write_json(target, [{"pid": 1, "rss_bytes": 100}])
            self.assertEqual(
                json.loads(target.read_text(encoding="utf-8")),
                [{"pid": 1, "rss_bytes": 100}],
            )
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o600)

            pmc._atomic_write_json(target, [{"pid": 2, "rss_bytes": 200}])
            self.assertEqual(
                json.loads(target.read_text(encoding="utf-8")),
                [{"pid": 2, "rss_bytes": 200}],
            )
            self.assertEqual(os.listdir(target.parent), ["baseline.json"])

            # Long multi-byte UTF-8 basename (~225 bytes) does not hit ENAMETOOLONG.
            utf8_name = ("\u6d4b" * 73) + ".json"
            utf8_target = Path(td) / "utf8" / utf8_name
            pmc._atomic_write_json(utf8_target, [{"ok": True}])
            self.assertEqual(
                json.loads(utf8_target.read_text(encoding="utf-8")), [{"ok": True}]
            )
            self.assertEqual(os.listdir(utf8_target.parent), [utf8_name])

    def test_atomic_write_refuses_symlink_directory_fifo_and_nan(self):
        with tempfile.TemporaryDirectory() as td:
            real = Path(td) / "real.json"
            real.write_text('{"orig": 1}', encoding="utf-8")

            sym = Path(td) / "sym.json"
            os.symlink(real, sym)
            with self.assertRaises(ValueError) as ctx:
                pmc._atomic_write_json(sym, [{"a": 1}])
            self.assertIn("symlink", str(ctx.exception))
            self.assertEqual(real.read_text(encoding="utf-8"), '{"orig": 1}')

            dangling = Path(td) / "dangling.json"
            os.symlink(Path(td) / "nonexistent.json", dangling)
            with self.assertRaises(ValueError) as ctx:
                pmc._atomic_write_json(dangling, [{"a": 1}])
            self.assertIn("symlink", str(ctx.exception))

            subdir = Path(td) / "adir"
            subdir.mkdir()
            with self.assertRaises(IsADirectoryError):
                pmc._atomic_write_json(subdir, [{"a": 1}])
            with self.assertRaises(ValueError):
                pmc._atomic_write_json(str(subdir) + "/", [{"a": 1}])

            fifo = Path(td) / "afifo"
            os.mkfifo(fifo)
            with self.assertRaises(ValueError):
                pmc._atomic_write_json(fifo, [{"a": 1}])

            nan_target = Path(td) / "never_created" / "nan.json"
            with self.assertRaises(ValueError):
                pmc._atomic_write_json(nan_target, [{"v": float("nan")}])
            self.assertFalse(nan_target.parent.exists())

            for bad_path in ("", ".", "..", "/", str(Path(td) / "bad\x00.json")):
                with self.subTest(bad_path=bad_path):
                    with self.assertRaises(ValueError):
                        pmc._atomic_write_json(bad_path, [])

            # No stray temp files left behind
            self.assertEqual(
                sorted(os.listdir(td)),
                ["adir", "afifo", "dangling.json", "real.json", "sym.json"],
            )

    def test_atomic_write_fsync_close_before_replace_and_unlinks_only_temp_on_error(self):
        with tempfile.TemporaryDirectory() as td:
            target = Path(td) / "out.json"
            target.write_text('{"keep": true}', encoding="utf-8")

            events = []
            real_fsync = os.fsync
            real_close = os.close
            real_replace = os.replace
            staged_fd = None
            real_open = os.open

            def spy_open(path, flags, *args, **kwargs):
                nonlocal staged_fd
                fd = real_open(path, flags, *args, **kwargs)
                if flags & os.O_CREAT:
                    staged_fd = fd
                    events.append("open_tmp")
                return fd

            def spy_fsync(fd):
                if fd == staged_fd:
                    events.append("fsync_tmp")
                return real_fsync(fd)

            def spy_close(fd):
                if fd == staged_fd:
                    events.append("close_tmp")
                return real_close(fd)

            def spy_replace(src, dst, **kwargs):
                events.append("replace")
                return real_replace(src, dst, **kwargs)

            with (
                mock.patch("os.open", side_effect=spy_open),
                mock.patch("os.fsync", side_effect=spy_fsync),
                mock.patch("os.close", side_effect=spy_close),
                mock.patch("os.replace", side_effect=spy_replace),
            ):
                pmc._atomic_write_json(target, [{"ok": 1}])

            self.assertEqual(events, ["open_tmp", "fsync_tmp", "close_tmp", "replace"])

            # Error during replace unlinks ONLY our temp file and preserves target
            target.write_text('{"keep": "intact"}', encoding="utf-8")
            with mock.patch("os.replace", side_effect=OSError("simulated replace fail")):
                with self.assertRaises(OSError):
                    pmc._atomic_write_json(target, [{"ok": 2}])
            self.assertEqual(target.read_text(encoding="utf-8"), '{"keep": "intact"}')
            self.assertEqual(os.listdir(td), ["out.json"])

    def test_capture_baseline_top_rss_atomic_and_refuses_symlink(self):
        with tempfile.TemporaryDirectory() as td:
            dump = Path(td) / "baseline-top-rss.json"
            baseline = pmc.capture_baseline_top_rss(str(dump))
            self.assertEqual(baseline["phase"], "baseline_before_assistant")
            data = json.loads(dump.read_text(encoding="utf-8"))
            self.assertIsInstance(data, list)
            self.assertLessEqual(len(data), 15)
            self.assertEqual(os.listdir(td), ["baseline-top-rss.json"])

            sym = Path(td) / "sym-rss.json"
            os.symlink(dump, sym)
            with self.assertRaises(ValueError):
                pmc.capture_baseline_top_rss(str(sym))


if __name__ == "__main__":
    unittest.main()
