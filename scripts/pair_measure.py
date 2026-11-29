#!/usr/bin/env python3
"""PairGates measurement harness, revised (audit-pass).

Collects:
  - System-level memory: parsed /proc/meminfo (MemTotal - MemAvailable)
    — the HONEST whole-system peak on unified memory.
  - Per-process RSS/PSS of the assistant PID and its descendants
    (/proc/<pid>/task/<pid>/children BFS).
  - Backend allocator peak: HTTP GET /v1/internal/memory on the chat
    worker (added by _mlxlm_server_with_memory.py monkey-patch).
  - Laya peak via the Laya HTTP /v1/decisions worker if reachable.
  - Driver-level DRM memory: /proc/<pid>/fdinfo for renderD128 fds
    (best-effort; driver does not expose bytes on this kernel).

Designed to be run from inside gpu-turn via a launcher that:
  1. starts the chat worker on port $CHAT_PORT with the memory route;
  2. starts the Laya worker;
  3. starts the assistant with that pair;
  4. waits for the chat port to answer a real completion (fence);
  5. runs this harness;
  6. kills the whole process group on exit.
"""

from __future__ import annotations

import argparse
import contextlib
import errno
import http.client
import json
import math
import os
import secrets
import socket
import stat
import sys
import threading
import time
import urllib.parse

DISPATCH_MARKER = b"[rtmod] DISPATCH"
DISPATCH_READ_CHUNK_BYTES = 256 * 1024  # 256 KiB streaming chunk for worker logs
MAX_RUNTIME_JSON_BYTES = 64 * 1024      # 64 KiB cap for --assistant-app-json
MAX_JSON_DEPTH = 32                     # max container nesting depth for parsed JSON
MAX_HTTP_RESPONSE_BYTES = 4 << 20       # 4 MiB cap for control HTTP responses
MAX_ERROR_SNIPPET_BYTES = 512           # bounded diagnostic snippet for HTTP error bodies
MAX_SSE_LINE_BYTES = 1 << 20            # 1 MiB cap per SSE line
MAX_SSE_TEXT_CHARS = 4 << 20            # 4M chars cap for accumulated SSE text
MAX_SSE_STREAM_BYTES = 16 << 20         # 16 MiB cap for total SSE bytes per turn
MAX_SSE_MALFORMED_FRAMES = 64           # abort SSE loop after too many bad frames
_SSE_READ_CHUNK_BYTES = 8192            # bounded incremental read1 chunk for SSE lines
_SSE_SOCKET_MAX_TIMEOUT_S = 300.0
_SSE_RETRY_SLEEP_S = 0.5
_TMP_ATTEMPTS = 16
_MAX_PEAK_BYTES = (1 << 63) - 1

_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)


def parse_meminfo():
    out = {}
    with open("/proc/meminfo") as f:
        for line in f:
            if ":" in line:
                k, _, v = line.partition(":")
                out[k.strip()] = v.strip()
    return out


def meminfo_bytes(mi, key):
    s = mi.get(key)
    if not s:
        return 0
    parts = s.split()
    n = int(parts[0])
    if len(parts) > 1 and parts[1].lower() == "kb":
        n *= 1024
    return n


def rss_kb(pid):
    try:
        with open(f"/proc/{pid}/status", "r") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError):
        return None


def pss_kb(pid):
    try:
        with open(f"/proc/{pid}/smaps_rollup", "r") as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError):
        return None


def children_of_pids(pid):
    seen = {pid}
    frontier = [pid]
    while frontier:
        new = []
        for p in frontier:
            try:
                with open(f"/proc/{p}/task/{p}/children") as f:
                    data = f.read().strip()
            except (FileNotFoundError, ProcessLookupError):
                data = ""
            for c in data.split():
                if c.isdigit():
                    ci = int(c)
                    if ci not in seen:
                        seen.add(ci)
                        new.append(ci)
        frontier = new
    return seen


def sample_tree(root_pid):
    pids = children_of_pids(root_pid)
    rss_total = 0
    pss_total = 0
    per_pid = {}
    for pid in pids:
        r = rss_kb(pid)
        p = pss_kb(pid)
        if r is not None:
            rss_total += r
            per_pid[pid] = {"rss": r, "pss": p}
        if p is not None:
            pss_total += p
    return {"pids": sorted(pids), "rss_total": rss_total,
            "pss_total": pss_total, "per_pid": per_pid}


def drm_bytes(pid):
    """Sum reported allocation bytes from /proc/<pid>/fdinfo for render
    node fds. Most Mesa builds do not write any allocation entries on
    Linux; we still record what is visible."""
    total = 0
    found = []
    try:
        for f in os.listdir(f"/proc/{pid}/fd"):
            try:
                tgt = os.readlink(f"/proc/{pid}/fd/{f}")
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            if "renderD" not in tgt:
                continue
            try:
                with open(f"/proc/{pid}/fdinfo/{f}") as fh:
                    content = fh.read()
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            # Mesa doesn't always emit drm-* keys; if present, sum bytes
            for line in content.splitlines():
                if line.startswith("drm-memory:"):
                    parts = line.split()
                    if len(parts) >= 3:
                        try:
                            total += int(parts[1])
                        except ValueError:
                            pass
            found.append(f)
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return {"drm_renderD_fds": len(found), "drm_allocated_bytes": total}


def _validate_max_bytes(value: object, *, name: str = "max_bytes") -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}")
    return value


def _validate_positive_int(value: object, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _validate_timeout(value: object, name: str = "timeout") -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value <= 0
    ):
        raise ValueError(f"{name} must be a finite positive number, got {value!r}")
    return float(value)


def validate_port(value: object, *, name: str = "port", allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    if allow_zero and value == 0:
        return 0
    if not (1 <= value <= 65535):
        bound = "0 or 1..65535" if allow_zero else "1..65535"
        raise ValueError(f"{name} must be in {bound}, got {value}")
    return value


def _validate_header_token(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    if any(
        (ord(ch) < 0x20 and ch != "\t") or ord(ch) == 0x7F or ord(ch) > 0xFF
        for ch in value
    ):
        raise ValueError(f"{name} contains invalid HTTP header characters")
    return value


def _validate_fs_path(path: object, *, label: str = "path") -> str:
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"invalid {label}: {path!r}")
    try:
        raw = os.fspath(path)
    except TypeError as exc:
        raise ValueError(f"invalid {label}: {path!r}") from exc
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise ValueError(f"invalid {label}: {path!r}")
    try:
        os.fsencode(raw)
    except UnicodeEncodeError as exc:
        raise ValueError(f"invalid {label}: {path!r}") from exc
    return raw


def _validate_out_path(path: object) -> tuple[str, str, str]:
    try:
        raw = _validate_fs_path(path, label="output path")
    except ValueError as exc:
        raise OSError(errno.EINVAL, str(exc), str(path)) from exc
    parent, name = os.path.split(raw)
    if not name or name in (".", ".."):
        raise OSError(
            errno.EINVAL, "output path must name a file, not a directory", raw
        )
    return raw, parent or ".", name


def _io_error(exc: OSError, path: str) -> OSError:
    if exc.filename == path and exc.filename2 is None:
        return exc
    if exc.errno is not None:
        return OSError(exc.errno, exc.strerror or str(exc), path)
    return OSError(f"{path}: {exc}")


def _reject_json_constant(token: str):
    raise ValueError(f"invalid JSON constant: {token}")


def _parse_finite_float(token: str) -> float:
    val = float(token)
    if not math.isfinite(val):
        raise ValueError("non-finite JSON number")
    return val


def _check_json_depth(text: str, max_depth: int = MAX_JSON_DEPTH) -> None:
    depth = 0
    in_string = False
    escape = False
    for ch in text:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nests deeper than {max_depth} levels")
        elif ch in "}]":
            depth -= 1
            if depth < 0:
                raise ValueError("invalid JSON: unexpected closing container")


def _loads_json_bytes(raw: bytes, *, max_depth: int = MAX_JSON_DEPTH):
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8: {exc}") from exc
    _check_json_depth(text, max_depth=max_depth)
    try:
        return json.loads(
            text,
            parse_constant=_reject_json_constant,
            parse_float=_parse_finite_float,
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError(f"invalid JSON: {exc}") from exc


def _open_regular_readonly(raw_path: str, max_bytes: int | None = None) -> int:
    fd = os.open(raw_path, os.O_RDONLY | _O_NONBLOCK | _O_CLOEXEC)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing non-regular file: {raw_path}")
        if max_bytes is not None and st.st_size > max_bytes:
            raise ValueError(f"file exceeds {max_bytes} bytes: {raw_path}")
    except BaseException:
        os.close(fd)
        raise
    return fd


def load_runtime_json(path: str | os.PathLike[str], *, max_bytes: int = MAX_RUNTIME_JSON_BYTES) -> dict:
    """Read and validate --assistant-app-json from a bounded non-blocking regular file."""
    limit = _validate_max_bytes(max_bytes, name="max_bytes")
    raw_path = _validate_fs_path(path, label="--assistant-app-json")
    fd = _open_regular_readonly(raw_path, limit)
    try:
        parts: list[bytes] = []
        total = 0
        read_cap = limit + 1
        while total < read_cap:
            want = min(65536, read_cap - total)
            chunk = os.read(fd, want)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ValueError(f"file exceeds {limit} bytes: {raw_path}")
            parts.append(chunk)
    finally:
        os.close(fd)

    data = _loads_json_bytes(b"".join(parts))
    if not isinstance(data, dict):
        raise ValueError(f"runtime JSON must be an object, got {type(data).__name__}")
    if "port" not in data:
        raise ValueError("runtime JSON missing required field 'port'")
    validate_port(data["port"], name="runtime port", allow_zero=False)
    if "cookie" not in data:
        raise ValueError("runtime JSON missing required field 'cookie'")
    _validate_header_token(data["cookie"], "runtime cookie")
    if "csrf" not in data:
        raise ValueError("runtime JSON missing required field 'csrf'")
    _validate_header_token(data["csrf"], "runtime csrf")
    return data


def _parse_http_url(url: str) -> tuple[str, int, str]:
    if not isinstance(url, str) or not url:
        raise ValueError(f"invalid URL: {url!r}")
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme != "http" or not parsed.hostname:
        raise ValueError(f"unsupported or invalid HTTP URL: {url!r}")
    port = validate_port(
        parsed.port if parsed.port is not None else 80,
        name="URL port",
        allow_zero=False,
    )
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    return parsed.hostname, port, target


def _format_bounded_snippet(
    text: str,
    max_bytes: int = MAX_ERROR_SNIPPET_BYTES,
    *,
    force_ellipsis: bool = False,
) -> str:
    """Escape text to ASCII (safe for lone surrogates/ANSI/CTLs) and cap exact byte length."""
    escaped = ascii(text)
    if not force_ellipsis and len(escaped) <= max_bytes:
        return escaped
    if max_bytes <= 3:
        return escaped[:max_bytes]
    return f"{escaped[:max_bytes - 3]}..."


def _format_error_body(raw: bytes, *, oversized: bool, limit: int) -> str:
    if oversized:
        snippet = raw[:min(limit, MAX_ERROR_SNIPPET_BYTES)].decode("utf-8", errors="replace").strip()
        if not snippet:
            return f"(truncated, >{limit} bytes)"
        return f"{_format_bounded_snippet(snippet)} (truncated, >{limit} bytes)"
    if not raw:
        return "(empty body)"
    try:
        parsed = _loads_json_bytes(raw)
    except ValueError:
        snippet = raw[:MAX_ERROR_SNIPPET_BYTES].decode("utf-8", errors="replace").strip()
        if not snippet:
            return "(empty body)"
        return _format_bounded_snippet(
            snippet, force_ellipsis=len(raw) > MAX_ERROR_SNIPPET_BYTES
        )
    return _format_bounded_snippet(str(parsed))


class _HarnessSseError(dict):
    """Internal dict subclass marking harness-detected SSE failures."""


class _DeadlineSocketGuard:
    """Enforces an absolute monotonic deadline on a live socket via a daemon Timer.

    Unlike per-recv socket timeouts (which reset on every trickled byte during
    HTTP header or chunk-framing reads), this timer fires once at ``deadline``
    and calls ``sock.shutdown(SHUT_RDWR)`` to wake any blocked read immediately.
    """

    def __init__(self, deadline: float):
        self.deadline = deadline
        self.fired = threading.Event()
        self._lock = threading.Lock()
        self._sock = None
        self._closed = False
        self._timer: threading.Timer | None = None

    def arm(self, sock) -> None:
        if sock is None:
            return
        remaining = self.deadline - time.monotonic()
        with self._lock:
            if self._closed:
                return
            self._sock = sock
            if remaining <= 0:
                self.fired.set()
                with contextlib.suppress(OSError):
                    sock.shutdown(socket.SHUT_RDWR)
                return
            timer = threading.Timer(remaining, self._trigger)
            timer.daemon = True
            self._timer = timer
            timer.start()

    def _trigger(self) -> None:
        with self._lock:
            if self._closed:
                return
            self.fired.set()
            sock = self._sock
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.shutdown(socket.SHUT_RDWR)

    def cancel(self) -> None:
        with self._lock:
            self._closed = True
            timer = self._timer
            self._timer = None
            self._sock = None
        if timer is not None:
            timer.cancel()


def _response_socket(conn, resp):
    sock = getattr(conn, "sock", None)
    if sock is not None:
        return sock
    fp = getattr(resp, "fp", None)
    raw = getattr(fp, "raw", None)
    return getattr(raw, "_sock", None)


def http_get(url, cookies=None, timeout=10, max_bytes=MAX_HTTP_RESPONSE_BYTES):
    """Fetch bounded JSON over HTTP GET with an absolute wall-clock timeout.

    Returns None on HTTP >= 400 or unparseable JSON (preserving best-effort
    probe semantics). Raises RuntimeError if the response exceeds max_bytes so
    a runaway server fails closed instead of silently degrading peak metrics.
    """
    limit = _validate_max_bytes(max_bytes, name="max_bytes")
    timeout_s = _validate_timeout(timeout)
    host, port, target = _parse_http_url(url)
    headers = {}
    if cookies is not None:
        headers["Cookie"] = _validate_header_token(cookies, "cookies")
    deadline = time.monotonic() + timeout_s
    c = http.client.HTTPConnection(host, port, timeout=timeout_s)
    guard = _DeadlineSocketGuard(deadline)
    r = None
    try:
        c.connect()
        guard.arm(c.sock)
        c.request("GET", target, headers=headers)
        r = c.getresponse()
        if guard.fired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError(f"GET {target}: timed out after {timeout_s}s")
        if r.status >= 400:
            return None
        raw = r.read(limit + 1)
        if guard.fired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError(f"GET {target}: timed out after {timeout_s}s")
    except (TimeoutError, OSError, http.client.HTTPException) as exc:
        if guard.fired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError(f"GET {target}: timed out after {timeout_s}s") from exc
        raise
    finally:
        guard.cancel()
        if r is not None:
            r.close()
        c.close()
    if len(raw) > limit:
        raise RuntimeError(f"GET {target}: response exceeded {limit} bytes")
    try:
        return _loads_json_bytes(raw)
    except ValueError:
        return None


def count_dispatch(path, *, chunk_size: int = DISPATCH_READ_CHUNK_BYTES) -> int:
    """Count '[rtmod] DISPATCH' occurrences in a regular log file with bounded memory."""
    chunk_bytes = _validate_positive_int(chunk_size, "chunk_size")
    if path is None or path == "":
        return 0
    try:
        raw_path = _validate_fs_path(path, label="dispatch log path")
        fd = _open_regular_readonly(raw_path)
    except (OSError, ValueError):
        return 0
    try:
        overlap = len(DISPATCH_MARKER) - 1
        count = 0
        carry = b""
        while True:
            chunk = os.read(fd, chunk_bytes)
            if not chunk:
                break
            buf = carry + chunk
            pos = 0
            while True:
                idx = buf.find(DISPATCH_MARKER, pos)
                if idx == -1:
                    break
                count += 1
                pos = idx + len(DISPATCH_MARKER)
            tail_start = max(pos, len(buf) - overlap)
            carry = buf[tail_start:]
        return count
    except OSError:
        return 0
    finally:
        os.close(fd)


def http_post(url, body, cookies=None, csrf=None, timeout=600, max_bytes=MAX_HTTP_RESPONSE_BYTES):
    limit = _validate_max_bytes(max_bytes, name="max_bytes")
    timeout_s = _validate_timeout(timeout)
    host, port, target = _parse_http_url(url)
    origin_host = f"[{host}]" if ":" in host else host
    headers = {
        "Content-Type": "application/json",
        "Origin": f"http://{origin_host}:{port}",
    }
    if cookies is not None:
        headers["Cookie"] = _validate_header_token(cookies, "cookies")
    if csrf is not None:
        headers["X-Assistant-CSRF"] = _validate_header_token(csrf, "csrf")
    encoded_body = json.dumps(body, allow_nan=False)
    deadline = time.monotonic() + timeout_s
    c = http.client.HTTPConnection(host, port, timeout=timeout_s)
    guard = _DeadlineSocketGuard(deadline)
    r = None
    try:
        c.connect()
        guard.arm(c.sock)
        c.request("POST", target, encoded_body, headers)
        r = c.getresponse()
        if guard.fired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError(f"POST {target}: timed out after {timeout_s}s")
        status = r.status
        raw = r.read(limit + 1)
        if guard.fired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError(f"POST {target}: timed out after {timeout_s}s")
    except (TimeoutError, OSError, http.client.HTTPException) as exc:
        if guard.fired.is_set() or time.monotonic() >= deadline:
            raise TimeoutError(f"POST {target}: timed out after {timeout_s}s") from exc
        raise
    finally:
        guard.cancel()
        if r is not None:
            r.close()
        c.close()

    oversized = len(raw) > limit
    if status >= 400:
        detail = _format_error_body(raw, oversized=oversized, limit=limit)
        raise RuntimeError(f"POST {target}: {status} {detail}")
    if oversized:
        raise RuntimeError(f"POST {target}: response exceeded {limit} bytes")
    try:
        return _loads_json_bytes(raw)
    except ValueError as exc:
        snippet = raw[:MAX_ERROR_SNIPPET_BYTES].decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"POST {target}: {status} invalid JSON response ({exc}): {_format_bounded_snippet(snippet)}"
        ) from exc


def _parse_sse_data_frame(raw_payload: bytes) -> tuple[int, dict]:
    event = _loads_json_bytes(raw_payload)
    if not isinstance(event, dict):
        raise ValueError("SSE event must be a JSON object")
    seq = event.get("sequence")
    if isinstance(seq, bool) or not isinstance(seq, int) or seq < 0:
        raise ValueError("SSE event missing valid non-negative integer sequence")
    return seq, event


def _read_sse_line(
    conn,
    resp,
    buf: bytearray,
    *,
    deadline: float,
    guard: _DeadlineSocketGuard,
    line_limit: int,
    stream_remaining: int,
) -> tuple[bytes, str | None]:
    """Read one SSE line incrementally with strict absolute deadline and byte caps."""
    while True:
        nl = buf.find(b"\n")
        if nl != -1:
            line_len = nl + 1
            if line_len > line_limit:
                return b"", f"sse_line_too_long: >{line_limit} bytes"
            if line_len > stream_remaining:
                return b"", "sse_stream_limit_exceeded"
            if guard.fired.is_set() or time.monotonic() >= deadline:
                return b"", "timeout"
            line = bytes(buf[:line_len])
            del buf[:line_len]
            return line, None

        if len(buf) > line_limit:
            return b"", f"sse_line_too_long: >{line_limit} bytes"
        if len(buf) > stream_remaining:
            return b"", "sse_stream_limit_exceeded"

        remaining = deadline - time.monotonic()
        if guard.fired.is_set() or remaining <= 0:
            return b"", "timeout"

        sock = _response_socket(conn, resp)
        if sock is not None:
            sock.settimeout(min(_SSE_SOCKET_MAX_TIMEOUT_S, max(0.01, remaining)))

        want = min(
            _SSE_READ_CHUNK_BYTES,
            (line_limit + 1) - len(buf),
            (stream_remaining + 1) - len(buf),
        )
        chunk = resp.read1(want)
        if not chunk:
            if guard.fired.is_set() or time.monotonic() >= deadline:
                return b"", "timeout"
            if not buf:
                return b"", None
            if len(buf) > line_limit:
                return b"", f"sse_line_too_long: >{line_limit} bytes"
            if len(buf) > stream_remaining:
                return b"", "sse_stream_limit_exceeded"
            line = bytes(buf)
            buf.clear()
            return line, None

        buf.extend(chunk)


def wait_for_sse_text(
    runtime,
    cid,
    turn_id,
    after_seq=0,
    deadline_s=600,
    *,
    max_line_bytes=MAX_SSE_LINE_BYTES,
    max_text_chars=MAX_SSE_TEXT_CHARS,
    max_stream_bytes=MAX_SSE_STREAM_BYTES,
    max_malformed_frames=MAX_SSE_MALFORMED_FRAMES,
):
    """SSE event loop; returns (text, first_visible_text_monotonic_ts, error_or_done).

    Harness-detected failures (deadline timeout, line/stream/text limits, or
    excessive malformed frames) return a ``_HarnessSseError`` dict containing
    ``"harness_error": True`` so callers can distinguish them from server-emitted
    ``error`` or ``done`` payloads.
    """
    if not isinstance(runtime, dict):
        raise ValueError(f"runtime must be a dict, got {type(runtime).__name__}")
    port = validate_port(runtime.get("port"), name="runtime port", allow_zero=False)
    cookie = _validate_header_token(runtime.get("cookie"), "runtime cookie")
    cursor = _validate_max_bytes(after_seq, name="after_seq")
    if isinstance(deadline_s, bool) or not isinstance(deadline_s, (int, float)) or not math.isfinite(deadline_s):
        raise ValueError(f"deadline_s must be a finite number, got {deadline_s!r}")
    line_limit = _validate_max_bytes(max_line_bytes, name="max_line_bytes")
    text_limit = _validate_max_bytes(max_text_chars, name="max_text_chars")
    stream_limit = _validate_max_bytes(max_stream_bytes, name="max_stream_bytes")
    malformed_limit = _validate_max_bytes(max_malformed_frames, name="max_malformed_frames")

    host = "127.0.0.1"
    cid_q = urllib.parse.quote(str(cid), safe="-_.~")
    first_text_ts = None
    text_parts: list[str] = []
    total_text_chars = 0
    total_stream_bytes = 0
    malformed_frames = 0
    deadline = time.monotonic() + float(deadline_s)

    def _harness_fail(msg: str):
        return "".join(text_parts), first_text_ts, _HarnessSseError(error=msg, harness_error=True)

    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        sock_timeout = min(_SSE_SOCKET_MAX_TIMEOUT_S, max(0.05, remaining))
        c = http.client.HTTPConnection(host, port, timeout=sock_timeout)
        guard = _DeadlineSocketGuard(deadline)
        r = None
        try:
            c.connect()
            guard.arm(c.sock)
            c.request(
                "GET",
                f"/api/conversations/{cid_q}/events?after={cursor}",
                headers={"Cookie": cookie},
            )
            r = c.getresponse()
            if guard.fired.is_set() or time.monotonic() >= deadline:
                return _harness_fail("timeout")
            if r.status == 200:
                buf = bytearray()
                while True:
                    line, read_err = _read_sse_line(
                        c,
                        r,
                        buf,
                        deadline=deadline,
                        guard=guard,
                        line_limit=line_limit,
                        stream_remaining=stream_limit - total_stream_bytes,
                    )
                    if read_err is not None:
                        if read_err == "sse_stream_limit_exceeded":
                            return _harness_fail(f"sse_stream_limit_exceeded: >{stream_limit} bytes")
                        return _harness_fail(read_err)
                    if not line:
                        break
                    total_stream_bytes += len(line)
                    if not line.startswith(b"data:"):
                        continue
                    try:
                        seq, event = _parse_sse_data_frame(line[5:].strip())
                    except ValueError:
                        malformed_frames += 1
                        if malformed_frames > malformed_limit:
                            return _harness_fail(f"too_many_malformed_sse_frames: >{malformed_limit}")
                        continue
                    if seq <= cursor:
                        continue
                    cursor = seq
                    if event.get("turn_id") != turn_id:
                        continue
                    etype = event.get("type")
                    if etype == "text":
                        data = event.get("data")
                        if not isinstance(data, dict) or not isinstance(data.get("text"), str):
                            malformed_frames += 1
                            if malformed_frames > malformed_limit:
                                return _harness_fail(f"too_many_malformed_sse_frames: >{malformed_limit}")
                            continue
                        chunk = data["text"]
                        if total_text_chars + len(chunk) > text_limit:
                            return _harness_fail(f"sse_text_limit_exceeded: >{text_limit} chars")
                        if first_text_ts is None:
                            first_text_ts = time.monotonic()
                        text_parts.append(chunk)
                        total_text_chars += len(chunk)
                    elif etype == "done":
                        if guard.fired.is_set() or time.monotonic() >= deadline:
                            return _harness_fail("timeout")
                        return "".join(text_parts), first_text_ts, event.get("data", {})
                    elif etype == "error":
                        if guard.fired.is_set() or time.monotonic() >= deadline:
                            return _harness_fail("timeout")
                        return "".join(text_parts), first_text_ts, {"error": event.get("data")}
        except (TimeoutError, OSError, http.client.HTTPException) as exc:
            if guard.fired.is_set() or time.monotonic() >= deadline:
                return _harness_fail("timeout")
            if not isinstance(exc, TimeoutError):
                raise
        finally:
            guard.cancel()
            if r is not None:
                r.close()
            c.close()

        sleep_s = min(_SSE_RETRY_SLEEP_S, max(0.0, deadline - time.monotonic()))
        if sleep_s > 0:
            time.sleep(sleep_s)

    return _harness_fail("timeout")


def _check_out_destination_mode(mode: int, raw: str) -> None:
    if stat.S_ISDIR(mode):
        raise IsADirectoryError(errno.EISDIR, os.strerror(errno.EISDIR), raw)
    if stat.S_ISLNK(mode):
        raise OSError(errno.ELOOP, "refusing to overwrite symlink", raw)
    if not stat.S_ISREG(mode):
        raise OSError(
            errno.EINVAL, "refusing to overwrite non-regular file", raw
        )


def _preflight_out_target(path: str | os.PathLike[str]) -> None:
    """Fail fast before running slow turns if --out already points to a refused target."""
    raw, _, _ = _validate_out_path(path)
    try:
        dst_st = os.lstat(raw)
    except FileNotFoundError:
        return
    except OSError as exc:
        raise _io_error(exc, raw) from exc
    _check_out_destination_mode(dst_st.st_mode, raw)


def write_json_atomic(path: str | os.PathLike[str], payload: object, *, create_parent: bool = True) -> None:
    """Write JSON to `path` via a unique sibling temp file inside a pinned dir_fd.

    Behavioral differences from open(path, 'w'):
    - Serializes with allow_nan=False before touching disk.
    - Refuses existing symlinks (ELOOP), directories (EISDIR), and non-regular
      files such as FIFOs, sockets, or devices (EINVAL) via lstat(dir_fd=...).
    - Stages into a unique O_CREAT|O_EXCL|O_NOFOLLOW sibling temp file (mode
      0o600 when replacing an existing regular file, then fchmod to preserve its
      permission bits; mode 0o666 masked by umask for new files), fsyncs, closes
      before atomic os.replace, best-effort fsyncs the parent directory, and
      unlinks only its own temp file on error.
    - Non-goal: defending against a hostile co-writer who already has write
      permission on the output directory.
    """
    raw, parent, name = _validate_out_path(path)
    text = json.dumps(payload, indent=2, allow_nan=False)
    data = text.encode("utf-8")

    if create_parent and parent != ".":
        try:
            os.makedirs(parent, exist_ok=True)
        except OSError as exc:
            raise _io_error(exc, raw) from exc

    try:
        dir_fd = os.open(
            parent, os.O_RDONLY | _O_DIRECTORY | _O_NONBLOCK | _O_CLOEXEC
        )
    except OSError as exc:
        raise _io_error(exc, raw) from exc

    try:
        try:
            dst_st = os.lstat(name, dir_fd=dir_fd)
        except FileNotFoundError:
            dst_st = None
        except OSError as exc:
            raise _io_error(exc, raw) from exc

        if dst_st is not None:
            _check_out_destination_mode(dst_st.st_mode, raw)

        create_mode = 0o600 if dst_st is not None else 0o666
        open_flags = (
            os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC
        )
        fd: int | None = None
        tmp_name = ""
        for _ in range(_TMP_ATTEMPTS):
            candidate = f".pair_measure.{secrets.token_hex(8)}.tmp"
            try:
                fd = os.open(candidate, open_flags, create_mode, dir_fd=dir_fd)
            except FileExistsError:
                continue
            except OSError as exc:
                raise _io_error(exc, raw) from exc
            tmp_name = candidate
            break
        if fd is None:
            raise OSError(
                errno.EEXIST, "could not create unique temporary output file", raw
            )

        try:
            try:
                if not stat.S_ISREG(os.fstat(fd).st_mode):
                    raise OSError(
                        errno.EINVAL, "staged output is not a regular file", raw
                    )
                view = memoryview(data)
                written = 0
                while written < len(view):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError(
                            errno.EIO, "short write while staging output", raw
                        )
                    written += n
                if dst_st is not None:
                    os.fchmod(fd, dst_st.st_mode & 0o777)
                os.fsync(fd)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.close(fd)
                raise
            os.close(fd)
            os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except BaseException as exc:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name, dir_fd=dir_fd)
            if isinstance(exc, OSError):
                raise _io_error(exc, raw) from exc
            raise
        with contextlib.suppress(OSError):
            os.fsync(dir_fd)
    finally:
        os.close(dir_fd)


def _port_arg(name: str, *, allow_zero: bool = False):
    def _parse(raw: str) -> int:
        try:
            val = int(raw, 10)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"{name} must be an integer, got {raw!r}"
            ) from exc
        try:
            return validate_port(val, name=name, allow_zero=allow_zero)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
    return _parse


def _positive_int_arg(name: str):
    def _parse(raw: str) -> int:
        try:
            val = int(raw, 10)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"{name} must be an integer, got {raw!r}"
            ) from exc
        try:
            return _validate_positive_int(val, name)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(str(exc)) from exc
    return _parse


def _out_path_arg(raw: str) -> str:
    try:
        validated, _, _ = _validate_out_path(raw)
    except OSError as exc:
        raise argparse.ArgumentTypeError(exc.strerror or str(exc)) from exc
    return validated


def _require_response_field(payload: object, key: str, context: str):
    if not isinstance(payload, dict) or key not in payload:
        raise RuntimeError(f"{context}: response missing required field {key!r}")
    val = payload[key]
    if isinstance(val, str) and val.strip():
        return val
    if isinstance(val, int) and not isinstance(val, bool):
        return val
    raise RuntimeError(
        f"{context}: response field {key!r} must be a non-empty string or integer"
    )


def _check_sse_harness_error(done: object, phase: str) -> None:
    if isinstance(done, _HarnessSseError):
        raise RuntimeError(f"SSE failure in {phase}: {done.get('error')}")


def _safe_peak_value(sample: dict) -> int | float:
    bp = sample.get("backend_peak")
    if not isinstance(bp, dict):
        return 0
    val = bp.get("peak")
    if isinstance(val, bool):
        return 0
    if isinstance(val, int):
        return val if 0 <= val <= _MAX_PEAK_BYTES else 0
    if isinstance(val, float):
        return val if math.isfinite(val) and 0.0 <= val <= float(_MAX_PEAK_BYTES) else 0
    return 0


def take_sample(runtime, label, chat_port, decision_port):
    """One memory snapshot across system + per-process + backend."""
    mi = parse_meminfo()
    tree = sample_tree(args.assistant_pid)
    drm = {pid: drm_bytes(pid) for pid in tree["pids"]}
    # Backend peak: query the chat worker's /v1/internal/memory
    backend = http_get(f"http://127.0.0.1:{chat_port}/v1/internal/memory")
    # Laya decision worker has no mx peak probe in this version, but we
    # can at least confirm it answers.
    decision_probe = None
    if decision_port:
        decision_probe = http_get(f"http://127.0.0.1:{decision_port}/v1/models",
                                  timeout=2)
    # Per-worker dispatch counts from the worker log files.
    chat_lines = count_dispatch(args.chat_log) if hasattr(args, "chat_log") else 0
    decision_lines = count_dispatch(args.decision_log) if hasattr(args, "decision_log") else 0
    return {
        "phase": label,
        "t": time.time(),
        "meminfo": mi,
        "system_used_bytes": meminfo_bytes(mi, "MemTotal") - meminfo_bytes(mi, "MemAvailable"),
        "pids": tree["pids"],
        "rss_total": tree["rss_total"],
        "pss_total": tree["pss_total"],
        "per_pid": tree["per_pid"],
        "drm_per_pid": drm,
        "backend_peak": backend,
        "decision_probe": decision_probe,
        "dispatch_lines_chat_total": chat_lines,
        "dispatch_lines_decision_total": decision_lines,
    }


def main(argv=None):
    global args
    ap = argparse.ArgumentParser()
    ap.add_argument("--assistant-app-json", required=True)
    ap.add_argument("--assistant-pid", type=_positive_int_arg("--assistant-pid"), required=True)
    ap.add_argument("--chat-port", type=_port_arg("--chat-port", allow_zero=False), required=True)
    ap.add_argument("--decision-port", type=_port_arg("--decision-port", allow_zero=True), default=0)
    ap.add_argument("--chat-log", default="")
    ap.add_argument("--decision-log", default="")
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=_out_path_arg, required=True)
    args = ap.parse_args(argv)

    decision_port = args.decision_port if args.decision_port > 0 else None

    try:
        _preflight_out_target(args.out)
        runtime = load_runtime_json(args.assistant_app_json)
        url = f"http://127.0.0.1:{runtime['port']}"
        conv = http_post(f"{url}/api/conversations", {"save": False},
                         cookies=runtime["cookie"], csrf=runtime["csrf"])
        cid = _require_response_field(conv, "id", "POST /api/conversations")
        cid_q = urllib.parse.quote(str(cid), safe="-_.~")

        samples = []
        samples.append(take_sample(runtime, "idle_before", args.chat_port, decision_port))

        # 1) Plain chat
        t0 = time.monotonic()
        turn = http_post(f"{url}/api/conversations/{cid_q}/turns",
                         {"text": "Hello. Reply briefly.", "mode": "chat", "max_tokens": 128},
                         cookies=runtime["cookie"], csrf=runtime["csrf"])
        turn_id = _require_response_field(turn, "turn_id", "POST /turns (plain_chat)")
        text, fvt, done = wait_for_sse_text(runtime, cid, turn_id)
        _check_sse_harness_error(done, "after_plain_chat")
        samples.append({"phase": "after_plain_chat",
                        "wall_s": time.monotonic() - t0,
                        "first_visible_text_s": (fvt - t0) if fvt is not None else None,
                        "text_len": len(text),
                        **take_sample(runtime, "after_plain_chat", args.chat_port, decision_port)})

        # 2) Long-context turn (~2k tokens). The chat budget gate may refuse
        # it; we record the refusal and continue with a fitting prompt so the
        # phase is exercised either way.
        filler = ("The quick brown fox jumps over the lazy dog. " * 30).strip()
        long_prompt = "Summarize the following in one sentence:\n\n" + (filler + "\n") * 16
        t0 = time.monotonic()
        turn = http_post(f"{url}/api/conversations/{cid_q}/turns",
                         {"text": long_prompt, "mode": "chat", "max_tokens": 256},
                         cookies=runtime["cookie"], csrf=runtime["csrf"])
        turn_id = _require_response_field(turn, "turn_id", "POST /turns (long_context)")
        text, fvt, done = wait_for_sse_text(runtime, cid, turn_id)
        _check_sse_harness_error(done, "after_long_context")
        long_rejected = isinstance(done, dict) and "error" in done
        samples.append({"phase": "after_long_context",
                        "prompt_chars": len(long_prompt),
                        "prompt_rejected": long_rejected,
                        "wall_s": time.monotonic() - t0,
                        "first_visible_text_s": (fvt - t0) if fvt is not None else None,
                        "text_len": len(text),
                        **take_sample(runtime, "after_long_context", args.chat_port, decision_port)})

        # 3) Compare options decision
        compare = {
            "mode": "compare",
            "text": "Pick a winner between the alternatives.",
            "options": [
                {"id": "espresso", "label": "Espresso"},
                {"id": "pourover", "label": "Pour-over"},
                {"id": "cold_brew", "label": "Cold brew"},
            ],
            "criteria": "bitterness and clarity",
        }
        t0 = time.monotonic()
        turn = http_post(f"{url}/api/conversations/{cid_q}/turns", compare,
                         cookies=runtime["cookie"], csrf=runtime["csrf"])
        turn_id = _require_response_field(turn, "turn_id", "POST /turns (compare)")
        text, fvt, done = wait_for_sse_text(runtime, cid, turn_id)
        _check_sse_harness_error(done, "after_compare")
        samples.append({"phase": "after_compare",
                        "wall_s": time.monotonic() - t0,
                        "first_visible_text_s": (fvt - t0) if fvt is not None else None,
                        "text_len": len(text),
                        **take_sample(runtime, "after_compare", args.chat_port, decision_port)})

        # 4) Card turn
        t0 = time.monotonic()
        turn = http_post(f"{url}/api/conversations/{cid_q}/turns",
                         {"text": "Show a chart of population for: Paris 2.1M, Tokyo 13.9M, Lagos 21.0M.",
                          "mode": "chat", "max_tokens": 256},
                         cookies=runtime["cookie"], csrf=runtime["csrf"])
        turn_id = _require_response_field(turn, "turn_id", "POST /turns (card)")
        text, fvt, done = wait_for_sse_text(runtime, cid, turn_id)
        _check_sse_harness_error(done, "after_card")
        samples.append({"phase": "after_card",
                        "wall_s": time.monotonic() - t0,
                        "first_visible_text_s": (fvt - t0) if fvt is not None else None,
                        "text_len": len(text),
                        **take_sample(runtime, "after_card", args.chat_port, decision_port)})

        # idle_after
        time.sleep(2)
        samples.append(take_sample(runtime, "idle_after", args.chat_port, decision_port))

        out = {
            "label": args.label,
            "assistant_pid": args.assistant_pid,
            "chat_port": args.chat_port,
            "decision_port": decision_port,
            "samples": samples,
            "system_peak_used_bytes": max(s["system_used_bytes"] for s in samples),
            "tree_peak_rss_total_bytes": max(s["rss_total"] for s in samples),
            "tree_peak_pss_total_bytes": max(s["pss_total"] for s in samples),
            "backend_peak_bytes": max(_safe_peak_value(s) for s in samples),
        }
        write_json_atomic(args.out, out)
    except (OSError, ValueError, RuntimeError, http.client.HTTPException) as exc:
        print(f"pair_measure: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc

    print(f"wrote {args.out}")
    print(f"system_peak_used_MiB={out['system_peak_used_bytes']/2**20:.1f}")
    print(f"tree_peak_rss_total_MiB={out['tree_peak_rss_total_bytes']/2**20:.1f}")
    print(f"tree_peak_pss_total_MiB={out['tree_peak_pss_total_bytes']/2**20:.1f}")
    print(f"backend_peak_MiB={out['backend_peak_bytes']/2**20:.1f}")


if __name__ == "__main__":
    main()
