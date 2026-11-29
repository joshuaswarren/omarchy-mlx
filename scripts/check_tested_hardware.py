"""Check every chip in a community dataset snapshot appears in docs/TESTED-HARDWARE.md.

Regression guard for issue #147: apple,t6031 (16-inch M3 Max) landed in the
dataset while the hardware matrix had no row for it.

Usage:
    python3 scripts/check_tested_hardware.py latest.jsonl [--docs docs/TESTED-HARDWARE.md]

Exits 1 and names each chip that is in the dataset but missing from the matrix.
Exits 1 with an error line when either file cannot be read or parsed.
"""

import argparse
import contextlib
import errno
import json
import os
import re
import stat
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DOCS = REPO_ROOT / "docs" / "TESTED-HARDWARE.md"

MAX_DATASET_BYTES = 64 << 20   # 64 MiB
MAX_LINE_BYTES = 1 << 20       # 1 MiB
MAX_DOCS_BYTES = 4 << 20       # 4 MiB
MAX_JSON_DEPTH = 32
_READ_CHUNK = 64 << 10         # 64 KiB
_JSON_SCAN_RE = re.compile(r'[\\"{}\[\]]')
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NOCTTY = getattr(os, "O_NOCTTY", 0)


class DatasetError(ValueError):
    """A dataset or matrix file this check cannot read."""


def _open_regular_readonly(path, max_bytes):
    """Open an existing regular file non-blockingly without following symlinks."""
    if max_bytes < 0:
        raise ValueError(f"max_bytes must be non-negative: {max_bytes}")
    try:
        raw_path = os.fspath(path)
        display_path = os.fsdecode(raw_path)
    except TypeError as exc:
        raise DatasetError(f"invalid path: {path!r}") from exc
    if not display_path or "\x00" in display_path:
        raise DatasetError(f"invalid path: {path!r}")
    flags = os.O_RDONLY | _O_NONBLOCK | _O_CLOEXEC | _O_NOFOLLOW | _O_NOCTTY
    try:
        fd = os.open(raw_path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise DatasetError(f"{display_path}: refusing symlink") from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise DatasetError(f"{display_path}: refusing non-regular file")
        if st.st_size > max_bytes:
            raise DatasetError(
                f"{display_path}: file exceeds {max_bytes} bytes"
            )
    except BaseException:
        os.close(fd)
        raise
    return fd, display_path


def _read_bounded_bytes(path, max_bytes):
    """Read a regular file up to max_bytes without blocking on FIFOs."""
    fd, display_path = _open_regular_readonly(path, max_bytes)
    try:
        chunks = []
        total = 0
        limit = max_bytes + 1
        while total < limit:
            want = min(_READ_CHUNK, limit - total)
            chunk = os.read(fd, want)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise DatasetError(
                    f"{display_path}: file exceeds {max_bytes} bytes"
                )
            chunks.append(chunk)
        return b"".join(chunks), display_path
    finally:
        os.close(fd)


def _iter_fd_lines(fd, display_path, max_bytes, max_line_bytes, closed_ref):
    """Yield (1-based line_no, raw_bytes) with universal-newline splitting."""
    pending = bytearray()
    pending_cr = False
    total = 0
    line_no = 0
    limit = max_bytes + 1
    while total < limit:
        if closed_ref[0]:
            raise DatasetError(f"{display_path}: reader closed")
        want = min(_READ_CHUNK, limit - total)
        chunk = os.read(fd, want)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise DatasetError(
                f"{display_path}: file exceeds {max_bytes} bytes"
            )
        pos = 0
        chunk_len = len(chunk)
        if pending_cr:
            pending_cr = False
            if chunk[0] == 0x0A:
                pos = 1
                if pos >= chunk_len:
                    continue
        nl = chunk.find(b"\n", pos)
        cr = chunk.find(b"\r", pos)
        while pos < chunk_len:
            if nl != -1 and nl < pos:
                nl = chunk.find(b"\n", pos)
            if cr != -1 and cr < pos:
                cr = chunk.find(b"\r", pos)
            if nl == -1 and cr == -1:
                if len(pending) + (chunk_len - pos) > max_line_bytes:
                    raise DatasetError(
                        f"{display_path}:{line_no + 1}: "
                        f"line exceeds {max_line_bytes} bytes"
                    )
                pending.extend(chunk[pos:])
                break
            if nl == -1:
                sep = cr
            elif cr == -1:
                sep = nl
            else:
                sep = cr if cr < nl else nl
            line_no += 1
            if len(pending) + (sep - pos) > max_line_bytes:
                raise DatasetError(
                    f"{display_path}:{line_no}: "
                    f"line exceeds {max_line_bytes} bytes"
                )
            if pending:
                pending.extend(chunk[pos:sep])
                raw_line = bytes(pending)
                pending.clear()
            else:
                raw_line = chunk[pos:sep]
            yield line_no, raw_line
            if closed_ref[0]:
                raise DatasetError(f"{display_path}: reader closed")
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
        yield line_no, raw_line
        if closed_ref[0]:
            raise DatasetError(f"{display_path}: reader closed")


@contextlib.contextmanager
def _open_regular_lines(path, max_bytes, max_line_bytes):
    """Stream raw lines from a bounded regular file without blocking on FIFOs."""
    if max_line_bytes < 0:
        raise ValueError(
            f"max_line_bytes must be non-negative: {max_line_bytes}"
        )
    fd, display_path = _open_regular_readonly(path, max_bytes)
    closed_ref = [False]
    try:
        yield display_path, _iter_fd_lines(
            fd, display_path, max_bytes, max_line_bytes, closed_ref
        )
    finally:
        closed_ref[0] = True
        os.close(fd)


def _reject_json_constant(token):
    raise ValueError(f"non-standard JSON constant {token!r}")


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
                raise ValueError(f"JSON nesting exceeds {max_depth} levels")
        elif ch == "}" or ch == "]":
            if depth > 0:
                depth -= 1


def dataset_chips(path, *, max_bytes=None, max_line_bytes=None,
                  max_json_depth=None):
    """Distinct non-empty chip values in a latest.jsonl, sorted.

    A file that is not a regular file, exceeds byte or line limits, or has a
    line that is not UTF-8, not a bounded standard JSON object, or has a chip
    that is not a string raises DatasetError: a corrupt snapshot fails the
    check rather than passing it.
    """
    if max_bytes is None:
        max_bytes = MAX_DATASET_BYTES
    if max_line_bytes is None:
        max_line_bytes = MAX_LINE_BYTES
    if max_json_depth is None:
        max_json_depth = MAX_JSON_DEPTH
    if max_json_depth < 0:
        raise ValueError(
            f"max_json_depth must be non-negative: {max_json_depth}"
        )
    chips = set()
    with _open_regular_lines(path, max_bytes, max_line_bytes) as (
        display_path, lines
    ):
        for number, raw_line in lines:
            where = f"{display_path}:{number}"
            try:
                line = raw_line.decode("utf-8")
            except UnicodeDecodeError:
                raise DatasetError(f"{where}: not UTF-8 text") from None
            line = line.strip()
            if not line:
                continue
            try:
                _check_json_depth(line, max_depth=max_json_depth)
                record = json.loads(line, parse_constant=_reject_json_constant)
            except (ValueError, RecursionError) as exc:
                raise DatasetError(f"{where}: not a JSON line: {exc}") from exc
            if not isinstance(record, dict):
                raise DatasetError(
                    f"{where}: record is {type(record).__name__}, not an object")
            chip = record.get("chip")
            if chip is None:
                continue
            if not isinstance(chip, str):
                raise DatasetError(
                    f"{where}: chip is {type(chip).__name__}, not a string")
            chip = chip.strip()
            if chip:
                chips.add(chip)
    return sorted(chips)


def matrix_chips(docs_path, *, max_bytes=None):
    """Chip names listed in the Apple-silicon collector matrix."""
    if max_bytes is None:
        max_bytes = MAX_DOCS_BYTES
    chips = set()
    in_apple_section = False
    past_header = False
    raw, display_path = _read_bounded_bytes(docs_path, max_bytes)
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise DatasetError(f"{display_path}: not UTF-8 text: {exc}") from exc
    for line in text.splitlines():
        if line.startswith("## "):
            in_apple_section = line.startswith("## Apple silicon")
            past_header = False
            continue
        if not in_apple_section or not line.startswith("|"):
            continue
        cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
        if all(set(cell) <= set("-: ") for cell in cells):
            past_header = True
            continue
        if not past_header:
            continue
        name = cells[0]
        if name and name != "chip not captured":
            chips.add(name)
    return chips


def missing(dataset, matrix):
    """Sorted chips present in the dataset but absent from the matrix."""
    return sorted(set(dataset) - set(matrix))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", help="path to latest.jsonl")
    parser.add_argument("--docs", type=Path, default=DEFAULT_DOCS,
                        help="hardware matrix markdown (default: %(default)s)")
    args = parser.parse_args(argv)
    try:
        gone = missing(dataset_chips(args.dataset), matrix_chips(args.docs))
    except (OSError, DatasetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    for chip in gone:
        print(f"chip in dataset but missing from {args.docs.name}: {chip}",
              file=sys.stderr)
    if gone:
        return 1
    print(f"ok: every dataset chip appears in {args.docs.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
