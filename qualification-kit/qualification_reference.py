"""Only the same test ID and failure class can match a known baseline."""

import errno
import hashlib
import json
import math
import os
from pathlib import Path
import re
import secrets
import stat
import sys

MAX_RECEIPT_BYTES = 16 * 1024 * 1024
MAX_JSON_DEPTH = 32
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32
_JSON_DEPTH_TOKEN_RE = re.compile(
    r'"[^"\\]*(?:\\(?:.|$)[^"\\]*)*(?:"|$)|[{}\[\]]',
    re.DOTALL,
)
_DIR_FSYNC_UNSUPPORTED_ERRNOS = frozenset(
    code
    for name in ('EINVAL', 'EBADF', 'EOPNOTSUPP', 'ENOTSUP', 'ENOSYS')
    if (code := getattr(errno, name, None)) is not None
)


def comparison(baseline, failures, skips):
    old_failures = baseline['failures']
    old_skips = set(baseline['skips'])
    matched = {k: v for k, v in failures.items() if old_failures.get(k) == v}
    return {
        'matched_failures': matched,
        'new_failures': {k: v for k, v in failures.items() if k not in matched},
        'matched_skips': sorted(old_skips.intersection(skips)),
        'new_skips': sorted(set(skips) - old_skips),
    }


def reference_from_receipt(receipt, release, wheel_sha256, capture_sha256):
    """Build the M1 Max reference from a Linux receipt of the pinned wheel."""
    suite = receipt.get('suite') or {}
    files = suite.get('files') or {}
    if receipt.get('wheel', {}).get('sha256') != wheel_sha256:
        raise ValueError('receipt is not a run of the pinned wheel')
    if len(files) != suite.get('expected_files') or not all(
            f.get('ids_complete') for f in files.values()):
        raise ValueError('receipt suite is incomplete')
    classes = {}
    for cls in suite['failures'].values():
        classes[cls] = classes.get(cls, 0) + 1
    return {
        'schema': 'omarchy-mlx-m1-max-reference-v1',
        'capture_sha256': capture_sha256,
        'counts': {k: suite[k] for k in ('failed', 'passed', 'skipped')},
        'device': receipt['benchmark']['device'],
        'failure_classes': classes,
        'failures': suite['failures'],
        'icd_manifest_sha256': receipt.get('icd_manifest_sha256'),
        'release': release,
        'seconds_per_file': {name: f['seconds'] for name, f in files.items()},
        'skips': sorted(set(suite['skips'])),
        'suite_source': receipt['suite_source'],
        'utc': receipt['utc'],
        'versions': receipt['versions'],
        'wheel_sha256': wheel_sha256,
    }


def _reject_json_constant(token):
    raise ValueError(f'non-finite JSON constant not allowed: {token}')


def _parse_finite_float(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError(f'non-finite JSON number not allowed: {raw}')
    return value


def _check_json_depth(text, max_depth=MAX_JSON_DEPTH):
    if max_depth < 1:
        raise ValueError('max_depth must be positive')
    depth = 0
    for match in _JSON_DEPTH_TOKEN_RE.finditer(text):
        tok = match.group(0)
        if tok == '{' or tok == '[':
            depth += 1
            if depth > max_depth:
                raise ValueError(f'receipt JSON nesting depth exceeds {max_depth}')
        elif tok == '}' or tok == ']':
            if depth > 0:
                depth -= 1


def _read_regular_bytes(path, max_bytes=MAX_RECEIPT_BYTES):
    """Read a regular file once without following symlinks or blocking on FIFOs."""
    if max_bytes < 0:
        raise ValueError('max_bytes must be non-negative')
    raw_path = os.fspath(path)
    if not isinstance(raw_path, str):
        raise TypeError('receipt path must be a str or str PathLike')
    if not raw_path or '\x00' in raw_path:
        raise ValueError(f'invalid receipt path: {path!r}')
    flags = (
        os.O_RDONLY
        | getattr(os, 'O_NONBLOCK', 0)
        | getattr(os, 'O_CLOEXEC', 0)
        | getattr(os, 'O_NOFOLLOW', 0)
        | getattr(os, 'O_NOCTTY', 0)
    )
    try:
        fd = os.open(raw_path, flags)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise ValueError(
                f'receipt path must not be a symlink or contain a symlink loop: {path}'
            ) from exc
        raise
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f'receipt is not a regular file: {path}')
        if st.st_size > max_bytes:
            raise ValueError(f'receipt exceeds {max_bytes} bytes: {path}')
        chunks = []
        total = 0
        while True:
            remaining = max_bytes - total + 1
            chunk = os.read(fd, min(_READ_CHUNK_BYTES, remaining))
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f'receipt exceeds {max_bytes} bytes: {path}')
            chunks.append(chunk)
        return b''.join(chunks)
    finally:
        os.close(fd)


def read_receipt(path, *, max_bytes=MAX_RECEIPT_BYTES, max_depth=MAX_JSON_DEPTH):
    """Read and parse a receipt JSON object once, returning (data, sha256_hex)."""
    raw = _read_regular_bytes(path, max_bytes=max_bytes)
    capture_sha256 = hashlib.sha256(raw).hexdigest()
    text = raw.decode('utf-8')
    _check_json_depth(text, max_depth=max_depth)
    data = json.loads(
        text,
        parse_constant=_reject_json_constant,
        parse_float=_parse_finite_float,
    )
    if not isinstance(data, dict):
        raise ValueError('receipt JSON root must be an object')
    return data, capture_sha256


def write_json_atomic(out_path, data):
    """Serialize JSON strictly and atomically replace a regular file pinned via dir_fd."""
    payload = (json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + '\n').encode('utf-8')
    raw_path = os.fspath(out_path)
    if not isinstance(raw_path, str):
        raise TypeError('output path must be a str or str PathLike')
    if not raw_path or '\x00' in raw_path:
        raise ValueError(f'output path must name a regular file: {out_path!r}')
    parent_str, name = os.path.split(raw_path)
    if name in ('', '.', '..'):
        raise ValueError(f'output path must name a regular file: {out_path!r}')
    parent = Path(parent_str) if parent_str else Path('.')

    dir_flags = (
        os.O_RDONLY
        | getattr(os, 'O_DIRECTORY', 0)
        | getattr(os, 'O_CLOEXEC', 0)
    )
    dir_fd = os.open(parent, dir_flags)
    tmp_name = None
    fd = None
    exc_active = False
    try:
        existing_mode = None
        try:
            st = os.lstat(name, dir_fd=dir_fd)
        except FileNotFoundError:
            st = None
        if st is not None:
            if not stat.S_ISREG(st.st_mode):
                raise ValueError(f'output target is not a regular file: {out_path}')
            existing_mode = stat.S_IMODE(st.st_mode) & 0o777

        tmp_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, 'O_NOFOLLOW', 0)
            | getattr(os, 'O_CLOEXEC', 0)
        )
        prefix = name.encode('utf-8')[:64].decode('utf-8', 'ignore')
        for _ in range(_TMP_ATTEMPTS):
            candidate = f'.{prefix}.{os.getpid()}.{secrets.token_hex(8)}.tmp'
            try:
                fd = os.open(candidate, tmp_flags, 0o600, dir_fd=dir_fd)
                tmp_name = candidate
                break
            except FileExistsError:
                continue
        else:
            raise FileExistsError(f'could not allocate unique temp file in {parent}')

        view = memoryview(payload)
        written = 0
        while written < len(view):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError('short write returned 0 bytes')
            written += n
        if existing_mode is not None:
            os.fchmod(fd, existing_mode)
        os.fsync(fd)
        fd_to_close = fd
        fd = None
        os.close(fd_to_close)

        os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        tmp_name = None

        try:
            os.fsync(dir_fd)
        except OSError as exc:
            if exc.errno not in _DIR_FSYNC_UNSUPPORTED_ERRNOS:
                raise
    except BaseException:
        exc_active = True
        if fd is not None:
            fd_to_close = fd
            fd = None
            try:
                os.close(fd_to_close)
            except OSError:
                pass
        if tmp_name is not None:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        raise
    finally:
        if exc_active:
            try:
                os.close(dir_fd)
            except OSError:
                pass
        else:
            os.close(dir_fd)


def main(argv=None, out_path=None):
    args = sys.argv[1:] if argv is None else list(argv)
    usage = 'usage: qualification_reference.py <receipt.json>'
    if args in (['-h'], ['--help']):
        print(usage)
        return 0
    if len(args) != 1 or not args[0]:
        raise SystemExit(usage)

    out_target = (
        Path(__file__).resolve().parent / 'm1-max-reference.json'
        if out_path is None
        else out_path
    )
    try:
        receipt, capture_sha256 = read_receipt(args[0])
        import qualify
        ref = reference_from_receipt(
            receipt,
            qualify.WHEEL_TAG,
            qualify.ASSETS[qualify.WHEEL],
            capture_sha256,
        )
        write_json_atomic(out_target, ref)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        raise SystemExit(f'error: {exc}') from None
    print(f"{Path(out_target)}: {ref['counts']}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
