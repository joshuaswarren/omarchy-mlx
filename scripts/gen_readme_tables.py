#!/usr/bin/env python3
"""Rewrite the benchmark tables in README.md and docs/BENCHMARKS.md from
docs/bench-rows.tsv. Idempotent. --check exits non-zero on drift.

The script only edits the text between marker comments:

  README.md (inside "## How close to macOS"):
    <!-- BEGIN GENERATED: bench-main -->
    ... generated body ...
    <!-- END GENERATED: bench-main -->

  docs/BENCHMARKS.md (blocks under "## Generated scoreboard tables
  (per chip)" at the end of the file; the section and its markers are
  appended on first run):
    <!-- BEGIN GENERATED: bench-chip: g13c -->
    ... generated body ...
    <!-- END GENERATED: bench-chip: g13c -->
    ... (g13g, g14c likewise)

Every other line of either file is left alone. The script never edits
prose; it only fills the marked region.

README.md has no bench-main marker pair while its parity card stays
hand-written. When filler-off rows exist but the pair is missing, the README
region is skipped with a stderr note and the benchmarks tables still
regenerate. To let the script own the README region again, add the BEGIN and
END bench-main pair inside "## How close to macOS" around the table to
generate, then rerun.

Row policy (review fixes):
  - No ANE / Parakeet encoder rows in these GPU tables.
  - No 13-inch Qwen3.5-9B row: those cells stay in the hand-written
    BENCHMARKS history only.
  - Shares print one decimal (a sub-1% share shows as 0.3%, never 0%).
  - 13-inch Llama-3.1-8B / Mellum2-12B are Linux-only (no macOS share)
    and carry the unexplained-drop flag (the 13-inch M1 governor note in BENCHMARKS.md).
  - Every table carries Driver and Wheel columns; Runs is the real run
    count from the logs.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import contextlib
import errno
import io
import math
import os
import sys
from pathlib import Path
import secrets
import stat

CHIPS = [
    ("g13c", "16-inch M1 Max (G13C)"),
    ("g13g", "13-inch M1 (G13G)"),
    ("g14c", "14-inch M2 Max (G14C)"),
]
README_KEY = "bench-main"
CHIP_KEY_PREFIX = "bench-chip:"
BENCH_SECTION = "## Generated scoreboard tables (per chip)"
BEGIN = "<!-- BEGIN GENERATED: {key} -->"
END = "<!-- END GENERATED: {key} -->"

# Public display names for the Mesa Honeykrisp driver and the ANE driver.
DRIVER_DISPLAY = {
    "package": "Honeykrisp (lab package)",
    "omarchy-ane": "omarchy-ane",
}

ANE_METRICS = {"ane-encoder"}
G13G_EXCLUDED_MODELS = {"Qwen3.5-9B"}
G13G_DROP_FLAG_MODELS = {"Llama-3.1-8B", "Mellum2-12B-A2.5B"}
DROP_FLAG = "decode inside the unexplained 13-inch drop (governor note in BENCHMARKS.md)"
# The PR 124 merge wheel: its interleaved control is the staged gather_qmm route on the same
# wheel and the same installed driver, not the v3 ICD.
STAGED_WHEEL = "18059c80"

def legend_for(body_rows: list[dict], has_pv: bool) -> str:
    parts = [
        "_A cell shows Linux tokens per second, or Linux / macOS = share where "
        "both sides produce identical tokens. "
    ]
    if has_pv:
        parts.append(
            "P is the default direct route. V is the staged route on the same "
            "wheel and driver. P/V = P over V (decode / prefill). Control "
            "spread = spread of the V arm. "
        )
    parts.append("Governor: the CPU governor, with the ANE filler off or on.")
    if not any(r.get("macos", "") for r in body_rows):
        parts.append(" No macOS denominator: Linux-only rows.")
    return "".join(parts) + "_"

NUMERIC_COLUMNS = ("linux", "macos", "start_load_max", "control_spread_pct", "p_spread_pct",
                   "pv_decode", "pv_prefill")
REQUIRED_COLUMNS = ("chip", "model", "metric")

MAX_TSV_BYTES = 16 * 1024 * 1024
MAX_DOC_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32
_DIR_FSYNC_UNSUPPORTED_ERRNOS = frozenset(
    code
    for name in ("EINVAL", "EBADF", "EOPNOTSUPP", "ENOTSUP", "ENOSYS")
    if (code := getattr(errno, name, None)) is not None
)
_POSIX_ACL_XATTR = "system.posix_acl_access"
_XATTR_ABSENT_OR_UNSUPPORTED_ERRNOS = frozenset(
    code
    for name in ("ENODATA", "ENOATTR", "EOPNOTSUPP", "ENOTSUP", "ENOSYS")
    if (code := getattr(errno, name, None)) is not None
)
_ACCESS_SUPPORTS_EFFECTIVE_IDS = os.access in os.supports_effective_ids
_ACCESS_SUPPORTS_FOLLOW_SYMLINKS = os.access in os.supports_follow_symlinks


def _target_writable(name: str, dir_fd: int) -> bool:
    kwargs: dict[str, object] = {"dir_fd": dir_fd}
    if _ACCESS_SUPPORTS_EFFECTIVE_IDS:
        kwargs["effective_ids"] = True
    if _ACCESS_SUPPORTS_FOLLOW_SYMLINKS:
        kwargs["follow_symlinks"] = False
    return os.access(name, os.W_OK, **kwargs)


def _dir_writable(dir_fd: int) -> bool:
    kwargs: dict[str, object] = {"dir_fd": dir_fd}
    if _ACCESS_SUPPORTS_EFFECTIVE_IDS:
        kwargs["effective_ids"] = True
    return os.access(".", os.W_OK | os.X_OK, **kwargs)


def _split_output_path(path: Path | str | os.PathLike[str]) -> tuple[str, str, str]:
    raw = _validate_path(path, label="output path")
    parent, name = os.path.split(raw)
    if not name or name in (".", ".."):
        raise SystemExit(f"{raw}: output path must name a file, not a directory")
    return raw, parent or ".", name


def _open_parent_dir(raw: str, parent: str) -> tuple[int, os.stat_result]:
    common_flags = (
        getattr(os, "O_DIRECTORY", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    dir_flags = os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | common_flags
    search_flag = getattr(os, "O_SEARCH", 0) or getattr(os, "O_PATH", 0)
    try:
        try:
            dir_fd = os.open(parent, dir_flags)
        except PermissionError:
            if not search_flag:
                raise
            dir_fd = os.open(parent, search_flag | common_flags)
    except OSError as exc:
        raise SystemExit(
            f"{raw}: cannot open parent directory: {exc.strerror or exc}"
        ) from None
    try:
        try:
            parent_st = os.fstat(dir_fd)
            if not stat.S_ISDIR(parent_st.st_mode):
                raise SystemExit(f"{raw}: parent is not a directory")
        except OSError as exc:
            raise SystemExit(
                f"{raw}: cannot stat parent directory: {exc.strerror or exc}"
            ) from None
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(dir_fd)
        raise
    return dir_fd, parent_st


def _open_target_for_acl(raw: str, name: str, dir_fd: int) -> int:
    base_flags = (
        getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NOCTTY", 0)
    )
    try:
        try:
            return os.open(name, os.O_RDONLY | base_flags, dir_fd=dir_fd)
        except PermissionError:
            return os.open(name, os.O_WRONLY | base_flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SystemExit(
                f"{raw}: refusing to overwrite non-regular file (symlink)"
            ) from None
        raise SystemExit(
            f"{raw}: cannot inspect target ACL: {exc.strerror or exc}"
        ) from None


def _inspect_existing_target(
    raw: str, name: str, dir_fd: int
) -> tuple[os.stat_result | None, bytes | None]:
    try:
        dst_st = os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        raise SystemExit(
            f"{raw}: cannot stat target: {exc.strerror or exc}"
        ) from None

    if not stat.S_ISREG(dst_st.st_mode):
        raise SystemExit(
            f"{raw}: refusing to overwrite non-regular file "
            f"({_mode_kind(dst_st.st_mode)})"
        )
    if not _target_writable(name, dir_fd):
        raise SystemExit(f"{raw}: target file is not writable")

    dst_acl: bytes | None = None
    if hasattr(os, "getxattr") and hasattr(os, "setxattr"):
        dst_fd = _open_target_for_acl(raw, name, dir_fd)
        try:
            try:
                fd_st = os.fstat(dst_fd)
            except OSError as exc:
                raise SystemExit(
                    f"{raw}: cannot stat target: {exc.strerror or exc}"
                ) from None
            if not stat.S_ISREG(fd_st.st_mode):
                raise SystemExit(
                    f"{raw}: refusing to overwrite non-regular file "
                    f"({_mode_kind(fd_st.st_mode)})"
                )
            dst_st = fd_st
            try:
                dst_acl = os.getxattr(dst_fd, _POSIX_ACL_XATTR)
            except OSError as exc:
                if exc.errno in _XATTR_ABSENT_OR_UNSUPPORTED_ERRNOS:
                    dst_acl = None
                else:
                    raise SystemExit(
                        f"{raw}: cannot read target ACL: {exc.strerror or exc}"
                    ) from None
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(dst_fd)
            raise
        try:
            os.close(dst_fd)
        except OSError as exc:
            raise SystemExit(
                f"{raw}: cannot close target: {exc.strerror or exc}"
            ) from None

    return dst_st, dst_acl


def _preflight_output_target(path: Path | str | os.PathLike[str]) -> None:
    raw, parent, name = _split_output_path(path)
    dir_fd, parent_st = _open_parent_dir(raw, parent)
    try:
        if not _dir_writable(dir_fd):
            raise SystemExit(f"{raw}: parent directory is not writable")
        dst_st, _dst_acl = _inspect_existing_target(raw, name, dir_fd)
        if dst_st is not None:
            euid = os.geteuid()
            # euid == 0 stands in for CAP_FOWNER / CAP_CHOWN in preflight;
            # write_text_atomic still enforces actual kernel fchown/replace outcomes.
            if (parent_st.st_mode & stat.S_ISVTX) and euid != 0:
                if euid not in (parent_st.st_uid, dst_st.st_uid):
                    raise SystemExit(
                        f"{raw}: cannot replace file owned by another user in sticky directory"
                    )
            if euid != 0:
                if dst_st.st_uid != euid:
                    raise SystemExit(
                        f"{raw}: cannot preserve target owner/group"
                    )
                allowed_gids = {os.getegid(), *os.getgroups()}
                if parent_st.st_mode & stat.S_ISGID:
                    allowed_gids.add(parent_st.st_gid)
                if dst_st.st_gid not in allowed_gids:
                    raise SystemExit(
                        f"{raw}: cannot preserve target owner/group"
                    )
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(dir_fd)
        raise
    try:
        os.close(dir_fd)
    except OSError as exc:
        raise SystemExit(
            f"{raw}: cannot close parent directory: {exc.strerror or exc}"
        ) from None


def _mode_kind(mode: int) -> str:
    if stat.S_ISDIR(mode):
        return "directory"
    if stat.S_ISLNK(mode):
        return "symlink"
    if stat.S_ISFIFO(mode):
        return "FIFO"
    if stat.S_ISSOCK(mode):
        return "socket"
    if stat.S_ISCHR(mode):
        return "character device"
    if stat.S_ISBLK(mode):
        return "block device"
    return f"mode 0o{stat.S_IFMT(mode):o}"


def _validate_path(path: Path | str | os.PathLike[str], *, label: str = "path") -> str:
    if not isinstance(path, (str, os.PathLike)):
        raise SystemExit(f"invalid {label}: {path!r}")
    try:
        raw = os.fspath(path)
    except TypeError:
        raise SystemExit(f"invalid {label}: {path!r}") from None
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise SystemExit(f"invalid {label}: {path!r}")
    try:
        os.fsencode(raw)
    except UnicodeEncodeError:
        raise SystemExit(f"invalid {label}: {path!r}") from None
    return raw


def _read_regular_text(path: Path | str | os.PathLike[str], *, max_bytes: int) -> str:
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise ValueError("max_bytes must be a non-negative integer")
    raw = _validate_path(path, label="input path")
    if raw.endswith("/") or (os.sep != "/" and raw.endswith(os.sep)):
        raise SystemExit(f"{raw}: refusing non-regular file (directory path)")
    open_flags = (
        os.O_RDONLY
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NOCTTY", 0)
    )
    try:
        fd = os.open(raw, open_flags)
    except FileNotFoundError:
        raise SystemExit(f"{raw} does not exist") from None
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SystemExit(f"{raw}: refusing symlink") from None
        raise SystemExit(f"{raw}: cannot open: {exc.strerror or exc}") from None
    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise SystemExit(f"{raw}: cannot stat: {exc.strerror or exc}") from None
        if not stat.S_ISREG(st.st_mode):
            raise SystemExit(
                f"{raw}: refusing non-regular file ({_mode_kind(st.st_mode)})"
            )
        if st.st_size > max_bytes:
            raise SystemExit(
                f"{raw}: file exceeds {max_bytes} bytes ({st.st_size} bytes)"
            )
        chunks: list[bytes] = []
        total = 0
        limit = max_bytes + 1
        while total < limit:
            want = min(_READ_CHUNK_BYTES, limit - total)
            try:
                chunk = os.read(fd, want)
            except InterruptedError:
                continue
            except BlockingIOError:
                raise SystemExit(f"{raw}: non-blocking read would block") from None
            except OSError as exc:
                raise SystemExit(f"{raw}: read error: {exc.strerror or exc}") from None
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            if total > max_bytes:
                raise SystemExit(f"{raw}: file exceeds {max_bytes} bytes")
        data = b"".join(chunks)
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise
    try:
        os.close(fd)
    except OSError as exc:
        raise SystemExit(f"{raw}: cannot close file: {exc.strerror or exc}") from None
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SystemExit(
            f"{raw}: invalid UTF-8 ({exc.reason} at byte {exc.start})"
        ) from None
    return text.replace("\r\n", "\n").replace("\r", "\n")


def write_text_atomic(path: Path | str | os.PathLike[str], text: str) -> None:
    """Atomically replace a regular file via a sibling temp file pinned to dir_fd.

    New files are created with mode 0o600 (subject to umask and inherited
    default ACLs). Existing regular targets preserve owner, group, permission
    bits (0o777, dropping special bits), and Linux POSIX access ACLs, refusing
    replacement when those cannot be preserved. Replacement swaps in a new
    inode, breaking hard links and dropping other xattrs.
    """
    raw, parent, name = _split_output_path(path)
    try:
        data = text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SystemExit(
            f"{raw}: cannot encode output as UTF-8 ({exc.reason} at char {exc.start})"
        ) from None

    dir_fd, _parent_st = _open_parent_dir(raw, parent)
    try:
        dst_st, dst_acl = _inspect_existing_target(raw, name, dir_fd)

        tmp_flags = (
            os.O_WRONLY
            | os.O_CREAT
            | os.O_EXCL
            | getattr(os, "O_NOFOLLOW", 0)
            | getattr(os, "O_CLOEXEC", 0)
        )
        fd: int | None = None
        tmp_name = ""
        for _ in range(_TMP_ATTEMPTS):
            candidate = f".gen_readme_tables.{secrets.token_hex(8)}.tmp"
            try:
                fd = os.open(candidate, tmp_flags, 0o600, dir_fd=dir_fd)
            except FileExistsError:
                continue
            except OSError as exc:
                raise SystemExit(
                    f"{raw}: cannot create temporary file: {exc.strerror or exc}"
                ) from None
            tmp_name = candidate
            break
        if fd is None:
            raise SystemExit(f"{raw}: could not create unique temporary file")

        try:
            try:
                view = memoryview(data)
                written = 0
                while written < len(view):
                    try:
                        n = os.write(fd, view[written:])
                    except InterruptedError:
                        continue
                    if n <= 0:
                        raise SystemExit(f"{raw}: short write while staging output")
                    written += n
                if dst_st is not None:
                    tmp_st = os.fstat(fd)
                    if (dst_st.st_uid, dst_st.st_gid) != (tmp_st.st_uid, tmp_st.st_gid):
                        if not hasattr(os, "fchown"):
                            raise SystemExit(
                                f"{raw}: cannot preserve target owner/group"
                            )
                        try:
                            os.fchown(fd, dst_st.st_uid, dst_st.st_gid)
                        except OSError as exc:
                            raise SystemExit(
                                f"{raw}: cannot preserve target owner/group: "
                                f"{exc.strerror or exc}"
                            ) from None
                    if dst_acl is not None:
                        try:
                            os.setxattr(fd, _POSIX_ACL_XATTR, dst_acl)
                        except OSError as exc:
                            raise SystemExit(
                                f"{raw}: cannot preserve target ACL: "
                                f"{exc.strerror or exc}"
                            ) from None
                    else:
                        if hasattr(os, "removexattr"):
                            try:
                                os.removexattr(fd, _POSIX_ACL_XATTR)
                            except OSError as exc:
                                if exc.errno not in _XATTR_ABSENT_OR_UNSUPPORTED_ERRNOS:
                                    raise SystemExit(
                                        f"{raw}: cannot clear inherited ACL: "
                                        f"{exc.strerror or exc}"
                                    ) from None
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
                raise SystemExit(
                    f"{raw}: cannot write file: {exc.strerror or exc}"
                ) from None
            raise

        try:
            os.fsync(dir_fd)
        except OSError as exc:
            if exc.errno not in _DIR_FSYNC_UNSUPPORTED_ERRNOS:
                raise SystemExit(
                    f"{raw}: file was replaced, but parent directory sync failed: "
                    f"{exc.strerror or exc}"
                ) from None
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(dir_fd)
        raise
    try:
        os.close(dir_fd)
    except OSError as exc:
        raise SystemExit(
            f"{raw}: cannot close parent directory: {exc.strerror or exc}"
        ) from None


def load_rows(path: Path | str) -> list[dict]:
    text = _read_regular_text(path, max_bytes=MAX_TSV_BYTES)
    f = io.StringIO(text)
    header_line = f.readline()
    if not header_line or not header_line.strip():
        raise SystemExit(f"{path}: empty TSV (missing header)")
    header = header_line.rstrip("\n").split("\t")
    if any(not col.strip() for col in header):
        raise SystemExit(f"{path}:1: empty header column name")
    seen_cols: set[str] = set()
    dups: dict[str, None] = {}
    for col in header:
        if col in seen_cols:
            dups[col] = None
        else:
            seen_cols.add(col)
    if dups:
        raise SystemExit(f"{path}:1: duplicate header columns: {', '.join(dups)}")
    missing = [col for col in REQUIRED_COLUMNS if col not in seen_cols]
    if missing:
        raise SystemExit(
            f"{path}:1: missing required header columns: {', '.join(missing)}"
        )
    rows = []
    for n, line in enumerate(f, start=2):
        if not line.strip():
            continue
        cells = line.rstrip("\n").split("\t")
        if len(cells) != len(header):
            raise SystemExit(f"{path}:{n}: {len(cells)} columns, expected {len(header)}")
        row = dict(zip(header, cells))
        for col in NUMERIC_COLUMNS:
            raw_val = row.get(col)
            if raw_val:
                try:
                    val = float(raw_val)
                except ValueError:
                    raise SystemExit(
                        f"{path}:{n}: column {col} is not a number: {raw_val}"
                    ) from None
                if not math.isfinite(val):
                    raise SystemExit(
                        f"{path}:{n}: column {col} is not finite: {raw_val}"
                    )
        rows.append(row)
    return rows


def chip_key_of(row: dict) -> str:
    for key, _label in CHIPS:
        if row["chip"].endswith(f"({key.upper()})"):
            return key
    return ""


def keep_row(row: dict) -> bool:
    if row["metric"] in ANE_METRICS or row.get("noisy") == "1":
        return False
    if chip_key_of(row) == "g13g" and row["model"] in G13G_EXCLUDED_MODELS:
        return False
    return True


def governor_of(row: dict) -> str:
    """Series key: rows of different governor/filler series never share a table cell."""
    g = row.get("governor", "")
    return g if g.startswith("performance") else "schedutil"


def governor_label(rows: list[dict]) -> str:
    for r in rows:
        if r.get("governor", "").startswith("performance"):
            return r["governor"]
    return rows[0].get("governor", "") or "schedutil (not recorded)"


def group_by_chip_model(rows: list[dict]) -> dict:
    g: dict = defaultdict(list)
    for r in rows:
        g[(r["chip"], r["model"], governor_of(r))].append(r)
    return g


def sorted_metrics(rows: list[dict]) -> tuple[dict | None, dict | None]:
    decode = next((r for r in rows if r["metric"] == "decode"), None)
    prefill = next((r for r in rows if r["metric"] == "prefill"), None)
    return decode, prefill


def metric_cell(row: dict | None) -> str:
    if row is None:
        return "-"
    linux = row.get("linux", "")
    macos = row.get("macos", "")
    if linux and macos:
        try:
            share = float(linux) / float(macos) * 100.0
            return f"{linux} / {macos} = {share:.1f}%"
        except ZeroDivisionError:
            return f"{linux} / {macos}"
    return linux or "-"


def flags_for(rows: list[dict], chip_key: str, model: str) -> str:
    parts = []
    loads = [float(r["start_load_max"]) for r in rows if r.get("start_load_max")]
    if loads and max(loads) > 0.5:
        parts.append(f"start load {max(loads):.2f}")
    decode, _prefill = sorted_metrics(rows)
    p_spread = (decode or {}).get("p_spread_pct", "")
    if p_spread:
        parts.append(f"P spread {p_spread}%")
    if chip_key == "g13g" and model in G13G_DROP_FLAG_MODELS:
        parts.append(DROP_FLAG)
    return "; ".join(parts)


def driver_label(rows: list[dict]) -> str:
    r = rows[0]
    name = r.get("driver_name", "")
    commit = r.get("driver_commit", "")
    disp = DRIVER_DISPLAY.get(name, name)
    return f"{disp} {commit}".strip()


def wheel_label(rows: list[dict]) -> str:
    return rows[0].get("wheel_commit", "") or "-"


def runs_label(decode: dict | None, prefill: dict | None) -> str:
    nd = (decode or {}).get("runs", "")
    np_ = (prefill or {}).get("runs", "")
    if not nd or not np_ or nd == np_:
        return f"n={nd or np_}" if (nd or np_) else "-"
    return f"n={nd} / n={np_}"


def control_cell(rows: list[dict]) -> str:
    decode, _prefill = sorted_metrics(rows)
    spread = ""
    for r in sorted(rows, key=lambda r: r.get("metric") != "decode"):
        if r.get("control_spread_pct", ""):
            spread = r["control_spread_pct"]
            break
    head = decode or rows[0]
    wheel = head.get("wheel_commit", "")
    has_pv = any(r.get("pv_decode", "") or r.get("pv_prefill", "") for r in rows)
    if wheel == STAGED_WHEEL:
        return (f"staged gather_qmm route, same wheel; control spread {spread}%"
                if spread else "staged gather_qmm route, same wheel")
    if has_pv:
        if spread:
            return f"v3 ICD, same wheel; control spread {spread}%"
        return "v3 ICD, same wheel"
    return "-"


def pv_cell(rows: list[dict]) -> str:
    decode, prefill = sorted_metrics(rows)
    d = (decode or {}).get("pv_decode", "")
    p = (prefill or {}).get("pv_prefill", "")
    if not d and not p:
        return ""
    fmt = lambda v: f"{float(v):.3f}" if v else "-"
    return f"{fmt(d)} / {fmt(p)}"


def model_row(rows: list[dict], chip_key: str, bench: bool, has_pv: bool = False) -> list[str]:
    decode, prefill = sorted_metrics(rows)
    model = rows[0]["model"]
    row = [
        model,
        metric_cell(decode),
        metric_cell(prefill),
        driver_label(rows),
        wheel_label(rows),
        runs_label(decode, prefill),
        governor_label(rows),
    ]
    if bench:
        if has_pv:
            row.append(pv_cell(rows) or "-")
        row.append(control_cell(rows))
    row.append(flags_for(rows, chip_key, model))
    return row


def render_table(chip_key: str, rows: list[dict], bench: bool,
                 has_pv: bool = False) -> str:
    header = ["Model", "Decode (Linux / macOS = share)" if not bench else "Decode",
              "Prefill", "Driver", "Wheel", "Runs", "Governor"]
    if bench:
        header.append("Control")
    header.append("Flags")
    if bench and has_pv:
        header.insert(-2, "P/V")
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    g = group_by_chip_model(rows)
    order, seen = [], set()
    for r in rows:
        k = (r["chip"], r["model"], governor_of(r))
        if k not in seen:
            seen.add(k)
            order.append(k)

    def series_rank(key: tuple) -> int:
        return 1 if key[2] == "performance (filler on)" else 0

    order.sort(key=lambda k: (k[1], series_rank(k)))
    for chip, model, _gov in order:
        lines.append("| " + " | ".join(
            model_row(g[(chip, model, _gov)], chip_key, bench, has_pv)) + " |")
    return "\n".join(lines) + "\n"


def readme_rows(rows: list[dict]) -> list[dict]:
    # The README table is the 16-inch M1 Max table in the normal user state: filler-on rows go to
    # docs/BENCHMARKS.md only.
    return [r for r in rows if chip_key_of(r) == "g13c" and "filler on" not in r.get("governor", "")]


def render_readme_main(rows: list[dict]) -> str:
    table = render_table("g13c", readme_rows(rows), bench=False)
    footers, seen = [], set()
    for r in readme_rows(rows):
        key = (r.get("driver_name", ""), r.get("driver_commit", ""))
        if key in seen:
            continue
        seen.add(key)
        name, commit = key
        disp = DRIVER_DISPLAY.get(name, name)
        footers.append(f"Driver build: {disp} at Mesa git {commit}")
    body = table
    for f in footers:
        body += "\n" + f + "\n"
    return body


def chip_rows(rows: list[dict], chip_key: str) -> list[dict]:
    return [r for r in rows if chip_key_of(r) == chip_key]


def render_chip(chip_key: str, rows: list[dict]) -> str:
    label = next(label for k, label in CHIPS if k == chip_key)
    body_rows = chip_rows(rows, chip_key)
    has_pv = any(r.get("pv_decode", "") or r.get("pv_prefill", "") for r in body_rows)
    lines = [f"### {label}", ""]
    if chip_key == "g14c":
        lines += ["_preemption kernel option on_", ""]
    if body_rows:
        lines.append(render_table(chip_key, body_rows, bench=True, has_pv=has_pv).rstrip("\n"))
        lines.append("")
        lines.append(legend_for(body_rows, has_pv))
    else:
        lines.append("_no sourced rows for this chip._")
    return "\n".join(lines) + "\n"


def replace_region(text: str, key: str, new_body: str) -> str:
    b = BEGIN.format(key=key)
    e = END.format(key=key)
    if b not in text or e not in text:
        raise SystemExit(
            f"missing markers for {key!r}: add {b} and {e} around the table to generate "
            "(for bench-main, inside '## How close to macOS' in README.md), then rerun. "
            "No file was changed.")
    i = text.index(b) + len(b)
    j = text.index(e, i)
    return text[:i] + "\n" + new_body + text[j:]


def append_missing_chip_blocks(text: str, bodies: dict) -> str:
    """First-run path for docs/BENCHMARKS.md: append the generated
    section (with the title if absent) and any missing chip blocks."""
    missing = [k for k in bodies if BEGIN.format(key=f"{CHIP_KEY_PREFIX}{k}") not in text]
    if not missing:
        return text
    out = text.rstrip("\n") + "\n\n"
    if BENCH_SECTION not in text:
        out += BENCH_SECTION + "\n\n"
    for k in missing:
        out += BEGIN.format(key=f"{CHIP_KEY_PREFIX}{k}") + "\n"
        out += bodies[k]
        out += END.format(key=f"{CHIP_KEY_PREFIX}{k}") + "\n\n"
    return out.rstrip("\n") + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("bench_tsv", nargs="?", default="docs/bench-rows.tsv")
    ap.add_argument("--readme", default="README.md")
    ap.add_argument("--benchmarks", default="docs/BENCHMARKS.md")
    ap.add_argument("--check", action="store_true",
                    help="exit non-zero if either file would change")
    args = ap.parse_args()

    rows = [r for r in load_rows(args.bench_tsv) if keep_row(r)]
    btext = _read_regular_text(args.benchmarks, max_bytes=MAX_DOC_BYTES)
    # A chip with rows, or one that already has a generated block, is rendered: a block whose rows
    # were all removed is rewritten to the placeholder instead of keeping stale data.
    chip_bodies = {
        k: render_chip(k, rows) for k, _label in CHIPS
        if chip_rows(rows, k) or BEGIN.format(key=f"{CHIP_KEY_PREFIX}{k}") in btext
    }

    pending = []
    if readme_rows(rows):
        rtext = _read_regular_text(args.readme, max_bytes=MAX_DOC_BYTES)
        if BEGIN.format(key=README_KEY) in rtext and END.format(key=README_KEY) in rtext:
            rnew = replace_region(rtext, README_KEY, render_readme_main(rows))
            if rnew != rtext:
                pending.append((args.readme, rnew))
        else:
            print(f"note: {args.readme} has no {README_KEY} marker pair; the hand-written "
                  "table stands and the region is skipped.", file=sys.stderr)

    bnew = btext
    for chip_key in chip_bodies:
        region = f"{CHIP_KEY_PREFIX}{chip_key}"
        if BEGIN.format(key=region) in bnew:
            bnew = replace_region(bnew, region, chip_bodies[chip_key])
    bnew = append_missing_chip_blocks(bnew, chip_bodies)
    if bnew != btext:
        pending.append((args.benchmarks, bnew))

    for path, text in pending:
        encoded_len = len(text.encode("utf-8"))
        if encoded_len > MAX_DOC_BYTES:
            raise SystemExit(
                f"{path}: generated output exceeds {MAX_DOC_BYTES} bytes ({encoded_len} bytes)"
            )

    if not args.check:
        for path, _text in pending:
            _preflight_output_target(path)

    for path, text in pending:
        if args.check:
            print(f"DRIFT: {path}")
        else:
            write_text_atomic(path, text)
            print(f"updated {path}")
    return 1 if args.check and pending else 0


if __name__ == "__main__":
    raise SystemExit(main())
