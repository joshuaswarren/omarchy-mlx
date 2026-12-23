#!/usr/bin/env python3
"""Elementwise-chain census over an MLX_OMARCHY_GPU_PROFILE NDJSON stream.

Answers three questions for one decode run:
1. How many GPU dispatches does a decode token issue, split by the tape
   path (dispatches recorded inside eval_compiled_tape, event field
   "tp":1) and the eager path ("tp":0)?
2. What is the per-kernel composition of each path?
3. What elementwise chains actually occur: maximal runs of consecutive
   elementwise-class dispatches where each dispatch writes the buffer
   the next one reads, at the same element count. Reports the chain
   length histogram, per-length dispatch totals, and the distinct op
   sequences.

Ordering: per-dispatch events ("k":"d") are flushed at submission
completion and carry no host timestamp, so each is ordered by the host
timestamp of its submission ("k":"s" events), then by file order within
the submission. Token windows come from the markers file written by
scripts/profile_generate.py.

Usage:
  python3 chain_census.py PROFILE.jsonl --compute-h compute.h \
      [--markers markers.jsonl]
"""

import argparse
import contextlib
import errno
import json
import os
import re
import stat
import sys
from collections import Counter, defaultdict, namedtuple

MAX_HEADER_BYTES = 4 << 20     # 4 MiB (compute.h)
MAX_MARKERS_BYTES = 64 << 20   # 64 MiB (markers.jsonl)
MAX_PROFILE_BYTES = 512 << 20  # 512 MiB (streaming profile NDJSON)
MAX_LINE_BYTES = 1 << 20       # 1 MiB per line
MAX_JSON_DEPTH = 32
_READ_CHUNK = 1 << 20
_JSON_SCAN_RE = re.compile(r'[\\"{}\[\]]')
_ENUM_ENTRY_RE = re.compile(r"([A-Za-z0-9_]+)(?:\s*,)?")
_ENUM_BLOCK_RE = re.compile(r"/\*.*?\*/")
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NOCTTY = getattr(os, "O_NOCTTY", 0)

DispatchEvent = namedtuple("DispatchEvent", ("s", "e", "tp", "op", "n", "b"))


def _fail(msg):
    """Emit a single-line error on stderr and exit with status 1."""
    clean = " ".join(str(msg).splitlines()).strip()
    print(f"chain_census: {clean}", file=sys.stderr)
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
        if closed_ref[0]:
            raise ValueError(f"reader closed: {path}")


@contextlib.contextmanager
def _open_regular_lines(path, max_bytes, max_line_bytes=MAX_LINE_BYTES):
    """Stream UTF-8 lines from a bounded regular file without blocking.

    Refuses symlinks via O_NOFOLLOW and refuses FIFOs, devices, and directories
    after fstat. Guarantees os.close(fd) on EOF, early break, and errors.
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
            raw_path,
            os.O_RDONLY | _O_NONBLOCK | _O_CLOEXEC | _O_NOFOLLOW | _O_NOCTTY,
        )
    except (OSError, ValueError) as exc:
        if isinstance(exc, OSError) and exc.errno == errno.ELOOP:
            raise ValueError(f"refusing symlink: {raw_path}") from exc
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
    """Reject JSON containers nested deeper than max_depth in O(1) extra space."""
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


def _require_str(ev, key, label, path, line_no):
    if key not in ev:
        raise ValueError(
            f"{label} {path}:{line_no} missing required field {key!r}"
        )
    val = ev[key]
    if not isinstance(val, str):
        raise ValueError(
            f"{label} {path}:{line_no} field {key!r} must be a string, "
            f"got {type(val).__name__}"
        )
    return val


def _non_negative_int(value):
    if isinstance(value, bool):
        raise argparse.ArgumentTypeError(
            f"must be a non-negative integer, got {value!r}"
        )
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = int(value, 10)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"must be a non-negative integer, got {value!r}"
            ) from exc
    else:
        raise argparse.ArgumentTypeError(
            f"must be a non-negative integer, got {value!r}"
        )
    if parsed < 0:
        raise argparse.ArgumentTypeError(
            f"must be a non-negative integer, got {parsed}"
        )
    return parsed


def _kernel_name(names, enum_id):
    return names[enum_id] if 0 <= enum_id < len(names) else f"K{enum_id}"


def _validate_bindings(bindings, path, line_no):
    if not isinstance(bindings, list):
        raise ValueError(
            f"profile {path}:{line_no} field 'b' must be a list, "
            f"got {type(bindings).__name__}"
        )
    validated = []
    for entry in bindings:
        if not isinstance(entry, list) or len(entry) != 3:
            raise ValueError(
                f"profile {path}:{line_no} field 'b' entries must be "
                f"3-element lists of non-negative integers"
            )
        for item in entry:
            if isinstance(item, bool) or not isinstance(item, int) or item < 0:
                raise ValueError(
                    f"profile {path}:{line_no} field 'b' entries must be "
                    f"3-element lists of non-negative integers"
                )
        if len(validated) < 3:
            validated.append((entry[0], entry[1], entry[2]))
    return tuple(validated)


def kernel_names(
    header_path,
    max_bytes=MAX_HEADER_BYTES,
    max_line_bytes=MAX_LINE_BYTES,
):
    names = []
    inside = False
    done = False
    with _open_regular_lines(
        header_path, max_bytes=max_bytes, max_line_bytes=max_line_bytes
    ) as lines:
        for _line_no, line in lines:
            if done:
                continue
            if not inside:
                if "enum class ComputeKernel" in line:
                    inside = True
                continue
            stripped = _ENUM_BLOCK_RE.sub("", line).split("//", 1)[0].strip()
            if "}" in stripped:
                done = True
                continue
            m = _ENUM_ENTRY_RE.fullmatch(stripped)
            if m and m.group(1) != "Count":
                names.append(m.group(1))
    return names


def load_profile(
    profile_path,
    max_bytes=MAX_PROFILE_BYTES,
    max_line_bytes=MAX_LINE_BYTES,
    max_depth=MAX_JSON_DEPTH,
):
    """Read profile JSONL in a single pass and return (sub_t, events)."""
    sub_t = {}
    events = []
    with _open_regular_lines(
        profile_path, max_bytes=max_bytes, max_line_bytes=max_line_bytes
    ) as lines:
        for line_no, line in lines:
            if not line.strip():
                continue
            ev = _parse_json_object(
                line, "profile", profile_path, line_no, max_depth=max_depth
            )
            kind = _require_str(ev, "k", "profile", profile_path, line_no)
            if kind == "s":
                sub = _require_int(ev, "s", "profile", profile_path, line_no)
                ts = _require_int(ev, "t", "profile", profile_path, line_no)
                sub_t[sub] = ts
            elif kind == "d":
                sub = _require_int(ev, "s", "profile", profile_path, line_no)
                enum_id = _require_int(
                    ev, "e", "profile", profile_path, line_no, non_negative=True
                )
                op = _require_int(
                    ev, "op", "profile", profile_path, line_no, non_negative=True
                )
                count = _require_int(
                    ev, "n", "profile", profile_path, line_no, non_negative=True
                )
                if "tp" in ev:
                    tp = _require_int(
                        ev, "tp", "profile", profile_path, line_no, non_negative=True
                    )
                    if tp not in (0, 1):
                        raise ValueError(
                            f"profile {profile_path}:{line_no} field 'tp' must "
                            f"be 0 or 1, got {tp}"
                        )
                else:
                    tp = 0
                if "b" in ev:
                    bindings = _validate_bindings(ev["b"], profile_path, line_no)
                else:
                    bindings = ()
                events.append(DispatchEvent(sub, enum_id, tp, op, count, bindings))
    events.sort(key=lambda e: sub_t.get(e.s, 0))
    return sub_t, events


def load_markers(
    markers_path,
    max_bytes=MAX_MARKERS_BYTES,
    max_line_bytes=MAX_LINE_BYTES,
    max_depth=MAX_JSON_DEPTH,
):
    """Read markers JSONL and return ordered (token_idx, lo, hi) bounds."""
    starts = []
    tok_ts = []
    with _open_regular_lines(
        markers_path, max_bytes=max_bytes, max_line_bytes=max_line_bytes
    ) as lines:
        for line_no, line in lines:
            if not line.strip():
                continue
            ev = _parse_json_object(
                line, "markers", markers_path, line_no, max_depth=max_depth
            )
            phase = _require_str(ev, "p", "markers", markers_path, line_no)
            if phase == "decode_start":
                starts.append(
                    _require_int(ev, "t", "markers", markers_path, line_no)
                )
            elif phase == "tok":
                tok_ts.append(
                    _require_int(ev, "t", "markers", markers_path, line_no)
                )
            elif phase == "decode_done":
                _require_int(ev, "t", "markers", markers_path, line_no)
    token_bounds = []
    if starts:
        token_bounds.append((0, starts[0], tok_ts[0] if tok_ts else None))
    for i, t in enumerate(tok_ts):
        hi = tok_ts[i + 1] if i + 1 < len(tok_ts) else None
        token_bounds.append((i + 1, t, hi))
    return token_bounds


ELEMENTWISE_CLASSES = (
    "Elementwise",
    "Cast",
    "CopyGeneral",
    "Select",
    "Compare",
    "LogicalOr",
    "Fill",
)


def is_elementwise(name):
    return name.startswith(ELEMENTWISE_CLASSES)


def chains_for(seq, names):
    """Return maximal chains of elementwise dispatches linked by buffer flow."""
    chains = []
    run = []
    for ev in seq:
        k = _kernel_name(names, ev.e)
        if not is_elementwise(k):
            if len(run) >= 2:
                chains.append(run)
            run = []
            continue
        if run:
            prev = run[-1]
            pbs = prev.b
            cbs = ev.b
            linked = (
                prev.n == ev.n
                and len(pbs) >= 3
                and bool(cbs)
                and any(c == pbs[2] for c in cbs[:2])
            )
            if not linked:
                if len(run) >= 2:
                    chains.append(run)
                run = []
        run.append(ev)
    if len(run) >= 2:
        chains.append(run)
    return chains


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("profile")
    ap.add_argument("--compute-h", required=True)
    ap.add_argument("--markers")
    ap.add_argument("--detail-tokens", type=_non_negative_int, default=2,
                    help="tokens to dump full dispatch sequences for")
    args = ap.parse_args(argv)

    try:
        names = kernel_names(args.compute_h)
        if not names:
            _fail(f"no kernel names parsed from {args.compute_h}")
        sub_t, events = load_profile(args.profile)
        token_bounds = (
            load_markers(args.markers) if args.markers is not None else []
        )
    except (OSError, ValueError) as exc:
        _fail(exc)

    def token_of(sub_id):
        t = sub_t.get(sub_id, 0)
        if not token_bounds:
            return None
        for idx, lo, hi in token_bounds:
            if t >= lo and (hi is None or t < hi):
                return idx
        return None

    tok_total = Counter()
    tok_tape = Counter()
    tok_kernel = defaultdict(Counter)
    tok_kernel_tape = defaultdict(Counter)
    tok_events = defaultdict(list)
    total = Counter()
    tape_total = Counter()
    for ev in events:
        k = _kernel_name(names, ev.e)
        total[k] += 1
        if ev.tp:
            tape_total[k] += 1
        t = token_of(ev.s)
        if t is not None:
            tok_total[t] += 1
            tok_kernel[t][k] += 1
            tok_events[t].append(ev)
            if ev.tp:
                tok_tape[t] += 1
                tok_kernel_tape[t][k] += 1

    def counter_block(title, counter, grand):
        print(f"\n{title}")
        for k, n in counter.most_common():
            print(f"  {k:28s} {n:7d}  {100.0 * n / max(grand, 1):5.1f}%")

    print(f"dispatch events parsed: {len(events)}")
    print(f"decode tokens: {len(tok_total)}")
    if tok_total:
        counts = sorted(tok_total.values())
        print(f"dispatches/token: min={counts[0]} median="
              f"{counts[len(counts) // 2]} max={counts[-1]}")
        tap = sorted(tok_tape.values())
        if tap:
            print(f"tape-path dispatches/token: min={tap[0]} median="
                  f"{tap[len(tap) // 2]} max={tap[-1]}")

    counter_block("== whole-run by kernel ==", total, sum(total.values()))
    counter_block("== whole-run TAPE-path by kernel ==", tape_total,
                  sum(total.values()))
    print("\n== median decode token: kernel composition ==")
    if tok_kernel:
        med = sorted(tok_total, key=lambda t: tok_total[t])[
            len(tok_total) // 2]
        print(f"(token {med}: {tok_total[med]} dispatches,"
              f" {tok_tape[med]} tape-path)")
        counter_block("-- all paths --", tok_kernel[med], tok_total[med])
        counter_block("-- tape path --", tok_kernel_tape[med],
                      tok_total[med])

    # Chain census within tokens: runs of consecutive elementwise
    # dispatches linked by buffer flow (writer -> reader, same count).
    tok_chains = defaultdict(list)
    for t in sorted(tok_total):
        tok_chains[t] = chains_for(tok_events[t], names)

    hist = Counter()
    disp_in_chains = Counter()
    op_seqs = Counter()
    for chains in tok_chains.values():
        for run in chains:
            hist[len(run)] += 1
            disp_in_chains[len(run)] += len(run)
            sig = "+".join(
                f"{_kernel_name(names, e.e)}/op{e.op}" for e in run)
            op_seqs[sig] += 1
    print("\n== chain census, decode tokens, all paths ==")
    print(f"chains>=2: {sum(hist.values())}, dispatches inside chains:"
          f" {sum(disp_in_chains.values())}")
    for length in sorted(hist):
        print(f"  len={length:2d}: count={hist[length]:5d} dispatches="
              f"{disp_in_chains[length]:5d}")
    for sig, n in op_seqs.most_common(15):
        print(f"  x{n:4d} {sig[:150]}")

    for t in sorted(tok_total)[: args.detail_tokens]:
        print(f"\n== token {t} dispatch sequence ==")
        for ev in tok_events[t]:
            k = _kernel_name(names, ev.e)
            print(f"  {'T' if ev.tp else 'e'} {k:24s} op="
                  f"{ev.op:3d} n={ev.n:6d}")


if __name__ == "__main__":
    main()
