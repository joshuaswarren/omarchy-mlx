#!/usr/bin/env python3
"""Per-token dispatch counts for the SDPA rework acceptance.

Reads one MLX_OMARCHY_GPU_PROFILE stream plus the profile_generate
markers and prints the median decode token's counts for the kernel
classes the SDPA census tracks: CopyGeneralF16 per token and per layer
(24 layers in the pinned model), the three cast classes, and the
attention matmul/softmax classes. Same ordering rule as
scripts/chain_census.py (submission host timestamp, then file order).

Usage:
  python3 scripts/sdpa_counts.py PROFILE.jsonl --compute-h compute.h \
      --markers markers.jsonl [--layers 24]
"""

import argparse
import contextlib
import json
import os
import re
import stat
import sys
from collections import Counter, defaultdict

MAX_HEADER_BYTES = 16 << 20    # 16 MiB (compute.h)
MAX_MARKERS_BYTES = 16 << 20   # 16 MiB (markers.jsonl)
MAX_PROFILE_BYTES = 2 << 30    # 2 GiB (streaming profile; real captures exceed 128 MiB)
MAX_JSON_LINE_BYTES = 4 << 20  # 4 MiB per JSONL record
MAX_JSON_DEPTH = 32
_READ_CHUNK = 1 << 20
_JSON_SCAN_RE = re.compile(r'[\\"{}\[\]]')
_ENUM_ENTRY_RE = re.compile(r"^\s*([A-Za-z0-9_]+),?\s*$")
_ENUM_BLOCK_RE = re.compile(r"/\*.*?\*/")
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOCTTY = getattr(os, "O_NOCTTY", 0)


def _fail(msg):
    """Emit a single-line error on stderr and exit with status 1."""
    clean = " ".join(str(msg).splitlines()).strip()
    print(f"sdpa_counts: {clean}", file=sys.stderr)
    raise SystemExit(1)


def _decode_line(raw_line, path, line_no):
    try:
        return raw_line.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path}:{line_no} is not valid UTF-8: {exc}") from exc


def _iter_fd_lines(fd, path, max_bytes, max_line_bytes, closed_ref):
    if closed_ref[0]:
        raise ValueError(f"reader closed: {path}")
    pending = bytearray()
    pending_cr = False
    total = 0
    line_no = 0
    limit = max_bytes + 1
    while total < limit:
        if closed_ref[0]:
            raise ValueError(f"reader closed: {path}")
        want = min(_READ_CHUNK, limit - total)
        try:
            chunk = os.read(fd, want)
        except OSError as exc:
            raise OSError(
                f"cannot read {path}: {exc.strerror or exc}"
            ) from exc
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"file exceeds {max_bytes} bytes: {path}")
        pos = 0
        chunk_len = len(chunk)
        if pending_cr:
            pending_cr = False
            if chunk[0] == 0x0A:
                pos = 1
        nl = chunk.find(b"\n", pos)
        cr = chunk.find(b"\r", pos)
        while pos < chunk_len:
            if nl != -1 and nl < pos:
                nl = chunk.find(b"\n", pos)
            if cr != -1 and cr < pos:
                cr = chunk.find(b"\r", pos)
            if nl == -1 and cr == -1:
                rem = chunk[pos:]
                if max_line_bytes is not None and (
                    len(pending) + len(rem) > max_line_bytes
                ):
                    raise ValueError(
                        f"{path}:{line_no + 1} line exceeds "
                        f"{max_line_bytes} bytes"
                    )
                pending.extend(rem)
                break
            if nl == -1:
                sep = cr
            elif cr == -1:
                sep = nl
            else:
                sep = cr if cr < nl else nl
            line_no += 1
            if max_line_bytes is not None and (
                len(pending) + (sep - pos) > max_line_bytes
            ):
                raise ValueError(
                    f"{path}:{line_no} line exceeds {max_line_bytes} bytes"
                )
            if pending:
                pending.extend(chunk[pos:sep])
                raw_line = bytes(pending)
                pending.clear()
            else:
                raw_line = chunk[pos:sep]
            yield line_no, _decode_line(raw_line, path, line_no)
            if closed_ref[0]:
                raise ValueError(f"reader closed: {path}")
            if sep == cr:
                if sep + 1 < chunk_len:
                    pos = sep + 2 if chunk[sep + 1] == 0x0A else sep + 1
                else:
                    pending_cr = True
                    pos = sep + 1
            else:
                pos = sep + 1
    if pending:
        line_no += 1
        raw_line = bytes(pending)
        pending.clear()
        yield line_no, _decode_line(raw_line, path, line_no)


@contextlib.contextmanager
def _open_regular_lines(path, max_bytes, max_line_bytes=None):
    """Stream UTF-8 lines from a bounded regular file without blocking on FIFOs.

    Follows symlinks on readable CLI inputs so symlinked inputs load; symlinks
    to FIFOs, devices, or directories are refused after fstat. Guarantees
    os.close(fd) on normal EOF, early break, and every error path.
    """
    if max_bytes < 0:
        raise ValueError(f"max_bytes must be non-negative: {max_bytes}")
    if max_line_bytes is not None and max_line_bytes < 0:
        raise ValueError(
            f"max_line_bytes must be non-negative: {max_line_bytes}"
        )
    try:
        raw_path = os.fsdecode(path)
    except TypeError as exc:
        raise ValueError(f"invalid input path: {path!r}") from exc
    if not raw_path or "\x00" in raw_path:
        raise ValueError(f"invalid input path: {path!r}")
    try:
        fd = os.open(
            raw_path, os.O_RDONLY | _O_NONBLOCK | _O_CLOEXEC | _O_NOCTTY
        )
    except (OSError, ValueError) as exc:
        detail = (
            exc.strerror
            if isinstance(exc, OSError) and exc.strerror
            else exc
        )
        raise OSError(f"cannot read {raw_path}: {detail}") from exc
    closed_ref = [False]
    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise OSError(
                f"cannot read {raw_path}: {exc.strerror or exc}"
            ) from exc
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing non-regular file: {raw_path}")
        if st.st_size > max_bytes:
            raise ValueError(f"file exceeds {max_bytes} bytes: {raw_path}")
        yield _iter_fd_lines(
            fd, raw_path, max_bytes, max_line_bytes, closed_ref
        )
    finally:
        closed_ref[0] = True
        os.close(fd)


def _reject_json_constant(token):
    raise ValueError(f"invalid JSON constant {token!r}")


def _check_json_depth(text, max_depth=MAX_JSON_DEPTH):
    """Reject JSON containers nested deeper than max_depth in O(1) extra space.

    Scans raw JSON text before json.loads so over-depth values under repeated
    object keys cannot be masked by later keys and deeply nested inputs fail
    before CPython's recursive decoder can hit its stack limit.
    """
    if max_depth < 0:
        raise ValueError(f"max_depth must be non-negative: {max_depth}")
    if text.count("{") + text.count("[") <= max_depth:
        return
    depth = 0
    in_string = False
    skip = -1
    for match in _JSON_SCAN_RE.finditer(text):
        idx = match.start()
        if idx == skip:
            continue
        ch = text[idx]
        if in_string:
            if ch == "\\":
                skip = idx + 1
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch == "{" or ch == "[":
            depth += 1
            if depth > max_depth:
                raise ValueError(f"nests deeper than {max_depth} levels")
        elif ch == "}" or ch == "]":
            if depth > 0:
                depth -= 1


def _parse_json_object(line, label, path, line_no, max_depth=MAX_JSON_DEPTH):
    if max_depth < 0:
        raise ValueError(f"max_depth must be non-negative: {max_depth}")
    try:
        _check_json_depth(line, max_depth=max_depth)
    except ValueError as exc:
        raise ValueError(f"{label} {path}:{line_no} {exc}") from exc
    try:
        ev = json.loads(line, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError) as exc:
        raise ValueError(
            f"{label} {path}:{line_no} is not valid JSON: {exc}"
        ) from exc
    if not isinstance(ev, dict):
        raise ValueError(
            f"{label} {path}:{line_no} must be a JSON object, "
            f"got {type(ev).__name__}"
        )
    return ev


def _require_int(ev, key, label, path, line_no, *, non_negative=False):
    if key not in ev:
        raise ValueError(
            f"{label} {path}:{line_no} missing required field {key!r}"
        )
    val = ev[key]
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(
            f"{label} {path}:{line_no} field {key!r} must be an integer, "
            f"got {type(val).__name__}"
        )
    if non_negative and val < 0:
        raise ValueError(
            f"{label} {path}:{line_no} field {key!r} must be non-negative, "
            f"got {val}"
        )
    return val


def kernel_names(header_path, max_bytes=MAX_HEADER_BYTES):
    names = []
    inside = False
    with _open_regular_lines(header_path, max_bytes=max_bytes) as lines:
        for _line_no, line in lines:
            if "enum class ComputeKernel" in line:
                inside = True
                continue
            if inside:
                line = _ENUM_BLOCK_RE.sub("", line).split("//", 1)[0]
                if "}" in line:
                    break
                m = _ENUM_ENTRY_RE.match(line)
                if m and m.group(1) != "Count":
                    names.append(m.group(1))
    return names


def load_profile(
    profile_path,
    max_bytes=MAX_PROFILE_BYTES,
    max_line_bytes=MAX_JSON_LINE_BYTES,
    max_depth=MAX_JSON_DEPTH,
):
    """Read profile JSONL in a single pass and return (sub_t, dispatches)."""
    sub_t = {}
    dispatches = []
    with _open_regular_lines(
        profile_path, max_bytes=max_bytes, max_line_bytes=max_line_bytes
    ) as lines:
        for line_no, line in lines:
            ev = _parse_json_object(
                line, "profile", profile_path, line_no, max_depth=max_depth
            )
            if "k" in ev:
                kind = ev["k"]
                if not isinstance(kind, str):
                    raise ValueError(
                        f"profile {profile_path}:{line_no} field 'k' must be "
                        f"a string, got {type(kind).__name__}"
                    )
            else:
                kind = None
            if kind == "s":
                sub = _require_int(ev, "s", "profile", profile_path, line_no)
                ts = _require_int(ev, "t", "profile", profile_path, line_no)
                sub_t[sub] = ts
            elif kind == "d":
                sub = _require_int(ev, "s", "profile", profile_path, line_no)
                enum_id = _require_int(
                    ev, "e", "profile", profile_path, line_no, non_negative=True
                )
                dispatches.append((sub, enum_id))
    dispatches.sort(key=lambda item: sub_t.get(item[0], 0))
    return sub_t, dispatches


def load_markers(
    markers_path,
    max_bytes=MAX_MARKERS_BYTES,
    max_line_bytes=MAX_JSON_LINE_BYTES,
    max_depth=MAX_JSON_DEPTH,
):
    """Read markers JSONL and return ordered decode-token timestamp bounds."""
    starts, toks = [], []
    with _open_regular_lines(
        markers_path, max_bytes=max_bytes, max_line_bytes=max_line_bytes
    ) as lines:
        for line_no, line in lines:
            ev = _parse_json_object(
                line, "markers", markers_path, line_no, max_depth=max_depth
            )
            if "p" not in ev:
                raise ValueError(
                    f"markers {markers_path}:{line_no} missing required "
                    f"field 'p'"
                )
            phase = ev["p"]
            if not isinstance(phase, str):
                raise ValueError(
                    f"markers {markers_path}:{line_no} field 'p' must be a "
                    f"string, got {type(phase).__name__}"
                )
            if phase == "decode_start":
                starts.append(
                    _require_int(ev, "t", "markers", markers_path, line_no)
                )
            elif phase == "tok":
                toks.append(
                    _require_int(ev, "t", "markers", markers_path, line_no)
                )
    bounds = []
    if starts:
        bounds.append((starts[0], toks[0] if toks else None))
    for i, t in enumerate(toks):
        hi = toks[i + 1] if i + 1 < len(toks) else None
        bounds.append((t, hi))
    return bounds


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--compute-h", required=True)
    ap.add_argument("--markers", required=True)
    ap.add_argument("--layers", type=int, default=24)
    args = ap.parse_args(argv)

    if args.layers <= 0:
        _fail(f"--layers must be a positive integer, got {args.layers}")

    try:
        names = kernel_names(args.compute_h)
        sub_t, dispatches = load_profile(args.profile)
        bounds = load_markers(args.markers)
    except (OSError, ValueError) as exc:
        _fail(exc)

    def token_of(sub_id):
        t = sub_t.get(sub_id, 0)
        for idx, (lo, hi) in enumerate(bounds):
            if t >= lo and (hi is None or t < hi):
                return idx
        return None

    per_token = defaultdict(Counter)
    for sub_id, enum_id in dispatches:
        t = token_of(sub_id)
        if t is None:
            continue
        k = names[enum_id] if enum_id < len(names) else f"K{enum_id}"
        per_token[t][k] += 1

    if not per_token:
        _fail("no decode-token dispatches found")
    counts = sorted(per_token, key=lambda t: sum(per_token[t].values()))
    med = counts[len(counts) // 2]
    c = per_token[med]
    total = sum(c.values())
    print(f"decode tokens: {len(per_token)}; median token dispatches: {total}")
    tracked = [
        "CopyGeneralF16",
        "CastF32F16",
        "CastF16F32",
        "CastI32F32",
        "MatmulF32",
        "MatmulF16",
        "SoftmaxF32",
        "SoftmaxF16",
        "ElementwiseF32",
        "ElementwiseF16",
    ]
    for k in tracked:
        n = c.get(k, 0)
        extra = ""
        if k == "CopyGeneralF16":
            extra = f"  (= {n / args.layers:g} per layer at {args.layers} layers)"
        print(f"  {k:20s} {n:6d}{extra}")
    casts = sum(c.get(k, 0) for k in
                ("CastF32F16", "CastF16F32", "CastI32F32"))
    print(f"  {'casts total':20s} {casts:6d}")


if __name__ == "__main__":
    main()
