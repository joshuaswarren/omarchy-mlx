#!/usr/bin/env python3
"""Shared plumbing for the PairGates memory harnesses.

pair_memory_turns.py (assistant-API scenario driver) and pair_memory_v2.py
(per-phase asserted harness) copy-evolved from the same original; the
/proc + HTTP measurement plumbing lives here so it exists once.

Behavior flags keep each harness's exact sample shape:
- drm_allocated: turns parses fdinfo drm-memory totals; v2 reports FD
  counts only.
- include_stub_pid: turns keeps the pid-0 placeholder in per_pid /
  drm_per_pid for pre-assistant baselines; v2 drops it.
"""
import errno
import http.client
import json
import math
import os
import re
import secrets
import stat
import subprocess
import time

MAX_JSON_BYTES = 64 * 1024
MAX_LOG_BYTES = 16 * 1024 * 1024
MAX_RESPONSE_BYTES = 4 * 1024 * 1024
MAX_JSON_DEPTH = 32
_READ_CHUNK_BYTES = 64 * 1024

_JSON_TOKEN_RE = re.compile(r'\\.|"|[{\[\]}]', re.DOTALL)
_HTTP_METHOD_RE = re.compile(r"^[A-Za-z0-9!#$%&'*+\-.^_`|~]+$")
_HEX_CHUNK_RE = re.compile(rb"^[0-9A-Fa-f]+$")
_MAX_HTTP_LINE = 65536


def _validate_pair_id(pair_id):
    if (
        not isinstance(pair_id, str)
        or not pair_id
        or pair_id in (".", "..")
        or "/" in pair_id
        or "\\" in pair_id
        or "\x00" in pair_id
    ):
        raise ValueError(f"invalid pair_id: {pair_id!r}")
    return pair_id


def _open_regular_readonly(path):
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NOCTTY", 0)
    )
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"not a regular file: {path}")
        return fd, st
    except BaseException:
        os.close(fd)
        raise


def _read_regular_bytes(path, max_bytes):
    fd, st = _open_regular_readonly(path)
    try:
        if st.st_size > max_bytes:
            raise ValueError(f"file exceeds {max_bytes} bytes: {path}")
        chunks = []
        total = 0
        while True:
            to_read = min(_READ_CHUNK_BYTES, max_bytes - total + 1)
            chunk = os.read(fd, to_read)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"file exceeds {max_bytes} bytes: {path}")
            chunks.append(chunk)
        return b"".join(chunks)
    finally:
        os.close(fd)


def _reject_json_constant(token):
    raise ValueError(f"non-finite JSON constant not allowed: {token}")


def _parse_finite_float(token):
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON float not allowed: {token}")
    return value


def _check_json_depth(text, max_depth=MAX_JSON_DEPTH):
    depth = 0
    in_string = False
    for match in _JSON_TOKEN_RE.finditer(text):
        tok = match.group(0)
        if in_string:
            if tok == '"':
                in_string = False
        elif tok == '"':
            in_string = True
        elif tok in "{[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"JSON nesting depth exceeds {max_depth}")
        elif tok in "}]":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced JSON nesting")
        else:
            raise ValueError("unexpected backslash outside JSON string")


def _loads_json_strict(raw, *, max_depth=MAX_JSON_DEPTH):
    if isinstance(raw, (bytes, bytearray)):
        text = raw.decode("utf-8")
    elif isinstance(raw, str):
        text = raw
    else:
        raise TypeError("JSON input must be bytes or str")
    _check_json_depth(text, max_depth=max_depth)
    return json.loads(
        text,
        parse_constant=_reject_json_constant,
        parse_float=_parse_finite_float,
    )


def _validate_port(port, *, allow_str=False):
    if isinstance(port, bool):
        raise ValueError(f"invalid port: {port!r}")
    if isinstance(port, int):
        value = port
    elif allow_str and isinstance(port, str) and port.isascii() and port.isdigit():
        value = int(port)
    else:
        raise ValueError(f"invalid port: {port!r}")
    if not (1 <= value <= 65535):
        raise ValueError(f"port out of range: {value}")
    return value


def _validate_header_value(name, value):
    if (
        not isinstance(value, str)
        or not value
        or value != value.strip()
        or any(ord(ch) < 0x20 or ord(ch) >= 0x7F for ch in value)
    ):
        raise ValueError(f"invalid runtime {name}")
    return value


def _load_runtime_config(runtime_path):
    raw = _read_regular_bytes(runtime_path, MAX_JSON_BYTES)
    rt = _loads_json_strict(raw)
    if not isinstance(rt, dict):
        raise ValueError("runtime JSON must be an object")
    port = _validate_port(rt.get("port"), allow_str=False)
    cookie = _validate_header_value("cookie", rt.get("cookie"))
    csrf = _validate_header_value("csrf", rt.get("csrf"))
    return port, cookie, csrf


def _read_exact_fp(fp, count):
    parts = []
    remaining = count
    while remaining > 0:
        piece = fp.read(min(_READ_CHUNK_BYTES, remaining))
        if not piece:
            break
        parts.append(piece)
        remaining -= len(piece)
    return b"".join(parts)


def _read_chunked_bounded(response, max_bytes):
    fp = getattr(response, "fp", None)
    if fp is None:
        raise http.client.HTTPException("missing stream for chunked HTTP response")
    chunks = []
    total = 0
    while True:
        line = fp.readline(_MAX_HTTP_LINE + 1)
        if not line:
            raise http.client.IncompleteRead(b"".join(chunks))
        if len(line) > _MAX_HTTP_LINE:
            raise http.client.LineTooLong("chunk size")
        if not line.endswith(b"\r\n"):
            raise http.client.HTTPException("malformed chunk size line")
        size_part = line[:-2].split(b";", 1)[0].rstrip(b" \t")
        if not _HEX_CHUNK_RE.fullmatch(size_part):
            raise http.client.HTTPException(f"invalid chunk size: {size_part!r}")
        trimmed = size_part.lstrip(b"0") or b"0"
        if len(trimmed) > 16:
            raise ValueError(f"HTTP response exceeds {max_bytes} bytes")
        chunk_size = int(trimmed, 16)
        if chunk_size == 0:
            break
        if chunk_size > max_bytes - total:
            raise ValueError(f"HTTP response exceeds {max_bytes} bytes")
        remaining = chunk_size
        while remaining > 0:
            piece = fp.read(min(_READ_CHUNK_BYTES, remaining))
            if not piece:
                raise http.client.IncompleteRead(b"".join(chunks), remaining)
            chunks.append(piece)
            total += len(piece)
            remaining -= len(piece)
        crlf = _read_exact_fp(fp, 2)
        if len(crlf) < 2:
            raise http.client.IncompleteRead(b"".join(chunks), 2 - len(crlf))
        if crlf != b"\r\n":
            raise http.client.HTTPException("malformed chunk terminator")
    trailer_bytes = 0
    while True:
        line = fp.readline(_MAX_HTTP_LINE + 1)
        if not line:
            raise http.client.IncompleteRead(b"".join(chunks))
        if len(line) > _MAX_HTTP_LINE:
            raise http.client.LineTooLong("chunk trailer")
        if not line.endswith(b"\r\n"):
            raise http.client.IncompleteRead(b"".join(chunks))
        if line == b"\r\n":
            break
        trailer_bytes += len(line)
        if trailer_bytes > MAX_JSON_BYTES:
            raise ValueError(f"HTTP chunked trailers exceed {MAX_JSON_BYTES} bytes")
    return b"".join(chunks)


def _read_http_response_bounded(response, max_bytes=MAX_RESPONSE_BYTES):
    if getattr(response, "chunked", False):
        return _read_chunked_bounded(response, max_bytes)
    declared = None
    getheader = getattr(response, "getheader", None)
    if callable(getheader):
        content_length = getheader("Content-Length")
        if content_length is not None:
            try:
                parsed_cl = int(content_length.strip())
            except ValueError:
                parsed_cl = None
            if parsed_cl is not None and parsed_cl >= 0:
                declared = parsed_cl
                if declared > max_bytes:
                    raise ValueError(f"HTTP response exceeds {max_bytes} bytes")
    chunks = []
    total = 0
    while True:
        to_read = min(_READ_CHUNK_BYTES, max_bytes - total + 1)
        chunk = response.read(to_read)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"HTTP response exceeds {max_bytes} bytes")
        chunks.append(chunk)
    body = b"".join(chunks)
    remaining = getattr(response, "length", None)
    if isinstance(remaining, int):
        if remaining > 0:
            raise http.client.IncompleteRead(body, remaining)
    elif declared is not None and total < declared:
        raise http.client.IncompleteRead(body, declared - total)
    return body


def _check_atomic_target(dir_fd, name, target):
    try:
        st = os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"refusing to overwrite symlink: {target}")
    if stat.S_ISDIR(st.st_mode):
        raise IsADirectoryError(errno.EISDIR, "refusing to overwrite directory", target)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"refusing to overwrite non-regular file: {target}")


def _atomic_write_json(path, payload):
    target = os.fspath(path)
    if not isinstance(target, str):
        raise TypeError("target path must be a str or os.PathLike[str]")
    parent, name = os.path.split(target)
    if not name or name in (".", "..") or "\x00" in target:
        raise ValueError(f"invalid target path: {path!r}")
    encoded = json.dumps(payload, indent=2, allow_nan=False).encode("utf-8")
    parent_dir = parent or "."
    os.makedirs(parent_dir, exist_ok=True)
    dir_flags = (
        os.O_RDONLY
        | getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    dir_fd = os.open(parent_dir, dir_flags)
    try:
        _check_atomic_target(dir_fd, name, target)
        tmp_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        tmp_name = None
        tmp_fd = None
        try:
            for _ in range(32):
                candidate = f".pmc-tmp.{os.getpid()}.{secrets.token_hex(8)}.tmp"
                try:
                    tmp_fd = os.open(candidate, tmp_flags, 0o600, dir_fd=dir_fd)
                    tmp_name = candidate
                    break
                except FileExistsError:
                    continue
            else:
                raise FileExistsError(f"could not create unique temp file for {target}")

            view = memoryview(encoded)
            written = 0
            while written < len(view):
                n = os.write(tmp_fd, view[written:])
                if n <= 0:
                    raise OSError("short write while staging JSON file")
                written += n
            os.fsync(tmp_fd)
            fd_to_close = tmp_fd
            tmp_fd = None
            os.close(fd_to_close)

            _check_atomic_target(dir_fd, name, target)
            os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            tmp_name = None
        except BaseException:
            if tmp_fd is not None:
                try:
                    os.close(tmp_fd)
                except OSError:
                    pass
            if tmp_name is not None:
                try:
                    os.unlink(tmp_name, dir_fd=dir_fd)
                except OSError:
                    pass
            raise
        try:
            os.fsync(dir_fd)
        except OSError:
            pass
    finally:
        os.close(dir_fd)


def _find_last_httpd_line(path, max_bytes=MAX_LOG_BYTES):
    fd, st = _open_regular_readonly(path)
    try:
        start = max(0, st.st_size - max_bytes)
        discard_first = False
        if start > 0:
            os.lseek(fd, start - 1, os.SEEK_SET)
            prev = os.read(fd, 1)
            discard_first = prev not in (b"\n", b"\r")
        last = None
        total = 0
        pending_parts = []
        while total < max_bytes:
            to_read = min(_READ_CHUNK_BYTES, max_bytes - total)
            chunk = os.read(fd, to_read)
            if not chunk:
                break
            total += len(chunk)
            chunk = chunk.replace(b"\r", b"\n")
            if discard_first:
                nl = chunk.find(b"\n")
                if nl == -1:
                    continue
                chunk = chunk[nl + 1:]
                discard_first = False
            if b"\n" not in chunk:
                if chunk:
                    pending_parts.append(chunk)
                continue
            first_part, rest = chunk.split(b"\n", 1)
            if pending_parts:
                pending_parts.append(first_part)
                first_line = b"".join(pending_parts)
                pending_parts.clear()
            else:
                first_line = first_part
            lines = [first_line, *rest.split(b"\n")]
            tail = lines.pop()
            if tail:
                pending_parts.append(tail)
            for raw_line in lines:
                if raw_line:
                    line = raw_line.decode("utf-8", errors="replace")
                    if "Starting httpd at" in line:
                        last = line
        if not discard_first and pending_parts:
            line = b"".join(pending_parts).decode("utf-8", errors="replace")
            if "Starting httpd at" in line:
                last = line
        return last
    finally:
        os.close(fd)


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


def children_of(pid):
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


def rss_kb(pid):
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return None


def pss_kb(pid):
    try:
        with open(f"/proc/{pid}/smaps_rollup") as f:
            for line in f:
                if line.startswith("Pss:"):
                    return int(line.split()[1]) * 1024
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return None


def drm_bytes(pid, allocated=False):
    total = 0
    found = []
    try:
        for fd in os.listdir(f"/proc/{pid}/fd"):
            try:
                tgt = os.readlink(f"/proc/{pid}/fd/{fd}")
            except (FileNotFoundError, ProcessLookupError, PermissionError):
                continue
            if "renderD" not in tgt:
                continue
            found.append(fd)
            if allocated:
                try:
                    with open(f"/proc/{pid}/fdinfo/{fd}") as fh:
                        for line in fh:
                            if line.startswith("drm-memory:"):
                                parts = line.split()
                                if len(parts) >= 3:
                                    try:
                                        total += int(parts[1])
                                    except ValueError:
                                        pass
                except (FileNotFoundError, ProcessLookupError, PermissionError):
                    pass
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        pass
    return {"drm_renderD_fds": len(found), "drm_allocated_bytes": total}


def backend_peak(chat_port):
    conn = None
    r = None
    try:
        port = _validate_port(chat_port, allow_str=True)
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        conn.request("GET", "/v1/internal/memory")
        r = conn.getresponse()
        if not (200 <= r.status < 300):
            raise ValueError(f"HTTP {r.status} {r.reason}")
        body = _read_http_response_bounded(r, MAX_RESPONSE_BYTES)
        return _loads_json_strict(body)
    except (OSError, http.client.HTTPException, ValueError) as e:
        return {"error": str(e)}
    finally:
        try:
            if r is not None:
                r.close()
        finally:
            if conn is not None:
                conn.close()


def sample(label, assistant_pid, chat_port, *, drm_allocated=False,
           include_stub_pid=False):
    mi = parse_meminfo()
    pids = children_of(assistant_pid) if assistant_pid else {0}
    per_pid = {}
    rss_total = 0
    pss_total = 0
    for p in pids:
        if p == 0 and not include_stub_pid:
            continue
        r = rss_kb(p)
        s = pss_kb(p)
        if r is not None:
            rss_total += r
        if s is not None:
            pss_total += s
        per_pid[p] = {"rss": r, "pss": s}
    return {"phase": label, "t": time.time(),
            "uname": subprocess.check_output(["uname", "-r"]).decode().strip(),
            "meminfo": {k: mi.get(k) for k in ("MemTotal", "MemAvailable", "MemFree")},
            "system_used_bytes": meminfo_bytes(mi, "MemTotal") - meminfo_bytes(mi, "MemAvailable"),
            "pids": sorted(pids), "rss_total": rss_total, "pss_total": pss_total,
            "per_pid": per_pid,
            "drm_per_pid": {p: drm_bytes(p, allocated=drm_allocated)
                            for p in pids if include_stub_pid or p > 0},
            "backend_peak": backend_peak(chat_port) if chat_port else None}


def call(method, path, body=None, runtime_path=None):
    if not isinstance(method, str) or not _HTTP_METHOD_RE.fullmatch(method):
        raise ValueError(f"invalid HTTP method: {method!r}")
    if (
        not isinstance(path, str)
        or not path.startswith("/")
        or any(ord(ch) <= 0x20 or ord(ch) >= 0x7F for ch in path)
    ):
        raise ValueError(f"invalid HTTP path: {path!r}")
    port, cookie, csrf = _load_runtime_config(runtime_path)
    base = f"http://127.0.0.1:{port}"
    headers = {
        "Cookie": cookie,
        "X-Assistant-CSRF": csrf,
        "Origin": base,
        "Content-Type": "application/json",
    }
    payload = None if body is None else json.dumps(body, allow_nan=False).encode("utf-8")
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    response = None
    try:
        conn.request(method, path, body=payload, headers=headers)
        response = conn.getresponse()
        if not (200 <= response.status < 300):
            raise http.client.HTTPException(
                f"HTTP {response.status} {response.reason} for {method} {path}"
            )
        raw = _read_http_response_bounded(response, MAX_RESPONSE_BYTES)
        return _loads_json_strict(raw)
    finally:
        try:
            if response is not None:
                response.close()
        finally:
            conn.close()


def capture_baseline_top_rss(rss_dump_path):
    """Sample the pre-assistant baseline and dump the top-15 >50 MiB
    processes for contamination visibility. Returns the baseline sample."""
    baseline = sample("baseline_before_assistant", 0, None)
    proc_rss = []
    for d in os.listdir("/proc"):
        if not d.isdigit():
            continue
        r = rss_kb(int(d))
        if r is not None and r > 50 * 1024 * 1024:
            try:
                with open(f"/proc/{d}/cmdline") as f:
                    cmd = f.read().replace("\0", " ").strip()[:160]
            except Exception:
                cmd = "?"
            proc_rss.append({"pid": int(d), "rss_bytes": r, "cmd": cmd})
    proc_rss.sort(key=lambda x: -x["rss_bytes"])
    _atomic_write_json(rss_dump_path, proc_rss[:15])
    return baseline


def wait_for_setup(pair, runtime_path, do_setup, *, fail_on_timeout=True):
    """Poll /api/setup to completion (absent state restarts into setup with
    a fresh deadline). Returns the last setup state. fail_on_timeout picks
    the harness behavior: turns raises, v2 falls through."""
    deadline = time.monotonic() + (1500 if do_setup else 180)
    state = {}
    while time.monotonic() < deadline:
        state = call("GET", "/api/status", runtime_path=runtime_path).get("setup") or {}
        if state.get("state") == "complete":
            return state
        if state.get("state") == "error":
            pair.kill()
            raise RuntimeError(f"setup error: {state}")
        if state.get("state") == "absent":
            pair.kill()
            pair.start(do_setup=True)
            deadline = time.monotonic() + 1500
        time.sleep(1)
    if fail_on_timeout:
        raise RuntimeError("setup did not complete in time")
    return state


def find_chat_port(home, pair_id, timeout_s=120):
    """Read the LAST "Starting httpd at" line from the pair's chat worker
    log (each restart appends; only the last one is the live process).
    Returns the port string, or None on timeout."""
    _validate_pair_id(pair_id)
    chat_log = os.path.join(home, "assistant", "logs", f"{pair_id}-chat.log")
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            last = _find_last_httpd_line(chat_log, MAX_LOG_BYTES)
        except FileNotFoundError:
            last = None
        if last:
            return last.rsplit(" ", 1)[-1].strip().rstrip(".")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        time.sleep(min(1.0, remaining))
    return None


def read_context_tokens(home, pair_id):
    """The admitted ceiling the pair actually runs, from its pair lock."""
    _validate_pair_id(pair_id)
    lock_path = os.path.join(home, "assistant", "pair-locks", f"{pair_id}.json")
    try:
        lock = _loads_json_strict(_read_regular_bytes(lock_path, MAX_JSON_BYTES))
        if not isinstance(lock, dict):
            return None
        return lock.get("context_tokens")
    except (OSError, ValueError):
        return None
