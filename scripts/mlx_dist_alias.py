#!/usr/bin/env python3
"""Provide ``mlx`` distribution metadata for mlx-omarchy installs.

Issue omarchy-mlx#566: the wheel's module is ``mlx`` but its dist-info is
``mlx-omarchy``, so ``importlib.metadata.version("mlx")`` raises
PackageNotFoundError on a healthy install. PEP 427 forbids a second
dist-info inside the wheel (pip and uv both refuse to install it), so
the alias lives outside it:

  mlx_dist_alias.py --emit-wheel mlx_omarchy-<ver>-*.whl --out DIR
      Build a companion ``mlx-<ver>-py3-none-any.whl`` holding only
      ``mlx-<ver>.dist-info``. Standalone ``pip install`` users install
      both wheels; pip and uv accept it as its own distribution.

  mlx_dist_alias.py --site-packages DIR
  mlx_dist_alias.py --self
      Stamp ``mlx-<ver>.dist-info`` into an installed tree (install.sh
      paths; ``--self`` resolves the running interpreter's purelib).
      Idempotent; removes stale omarchy-mlx alias dirs from upgrades.
"""
import argparse
import base64
import contextlib
import errno
import hashlib
import os
import re
import secrets
import stat
import struct
import sys
import sysconfig
import zipfile
import zlib

METADATA_RE = re.compile(r"mlx_omarchy-(.*)\.dist-info/METADATA\Z")
DIST_DIR_RE = re.compile(r"mlx_omarchy-(.*)\.dist-info\Z")
ALIAS_DIR_RE = re.compile(r"mlx-(.+)\.dist-info\Z")
SAFE_VERSION_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._+!]*\Z")
INSTALLER_TAG = b"omarchy-mlx"

MAX_METADATA_BYTES = 1024 * 1024  # 1 MiB
MAX_INSTALLER_BYTES = 1024  # 1 KiB
MAX_VERSION_LEN = 128
ZIP_FIXED_DATE_TIME = (1980, 1, 1, 0, 0, 0)
_READ_CHUNK_BYTES = 65536
_TEMP_MAX_ATTEMPTS = 64
_ALLOWED_WHEEL_COMPRESS = (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)

_WHEEL_READ_ERRORS: tuple[type[BaseException], ...] = (
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    zlib.error,
    EOFError,
    RuntimeError,
    OSError,
    struct.error,
    ValueError,
    OverflowError,
)


class _SizeLimitError(ValueError):
    """Raised when a bounded read exceeds its byte cap."""


@contextlib.contextmanager
def _closing_propagate(close_fn):
    """Close normally on success; close quietly on error without double-close."""
    close_attempted = False
    try:
        yield
        close_attempted = True
        close_fn()
    finally:
        if not close_attempted:
            try:
                close_fn()
            except OSError:
                pass


def _fsync_dir_fd_best_effort(dir_fd: int) -> None:
    try:
        os.fsync(dir_fd)
    except OSError:
        pass


def _validate_version(version: str) -> str:
    if (
        not isinstance(version, str)
        or not version
        or len(version) > MAX_VERSION_LEN
        or ".." in version
        or not SAFE_VERSION_RE.match(version)
    ):
        sys.exit(f"invalid mlx-omarchy version: {version!r}")
    return version


def _validate_path_arg(path: str, label: str) -> str:
    if not isinstance(path, str) or not path or "\x00" in path:
        sys.exit(f"invalid {label}: {path!r}")
    return path


def _open_dir_fd_at(
    parent_fd: int | None,
    name: str,
    *,
    nofollow: bool,
) -> int:
    flags = os.O_RDONLY | _O_DIRECTORY | _O_NONBLOCK | _O_CLOEXEC
    if nofollow:
        flags |= _O_NOFOLLOW
    fd = os.open(name, flags, dir_fd=parent_fd)
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.ENOTDIR, f"{name} is not a directory")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _open_dir_fd(path: str, label: str) -> int:
    _validate_path_arg(path, label)
    try:
        return _open_dir_fd_at(None, path, nofollow=False)
    except OSError as exc:
        sys.exit(f"{label} unavailable ({path}): {exc}")


def _read_bounded_chunks(read_fn, max_bytes: int, label: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        to_read = min(_READ_CHUNK_BYTES, max_bytes - total + 1)
        chunk = read_fn(to_read)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise _SizeLimitError(f"{label} exceeds {max_bytes} byte limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _read_regular_file_bounded(
    dir_fd: int,
    name: str,
    max_bytes: int,
    label: str,
) -> bytes:
    flags = os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC
    fd = os.open(name, flags, dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"{label} is not a regular file")
        if st.st_size > max_bytes:
            raise _SizeLimitError(
                f"{label} exceeds {max_bytes} byte limit ({st.st_size} bytes)"
            )
        return _read_bounded_chunks(lambda n: os.read(fd, n), max_bytes, label)
    finally:
        os.close(fd)


def _read_zip_member_bounded(
    zf: zipfile.ZipFile,
    info: zipfile.ZipInfo,
    max_bytes: int,
    label: str,
) -> bytes:
    if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
        sys.exit(f"{label} is not a regular zip member")
    if info.compress_type not in _ALLOWED_WHEEL_COMPRESS:
        sys.exit(
            f"unsupported wheel compression method ({info.compress_type}) in {label}"
        )
    if info.file_size > max_bytes:
        sys.exit(
            f"{label} exceeds {max_bytes} byte limit ({info.file_size} bytes)"
        )
    with zf.open(info, "r") as member:
        try:
            return _read_bounded_chunks(member.read, max_bytes, label)
        except _SizeLimitError as exc:
            sys.exit(str(exc))


def _record_entry(path: str, data: bytes) -> str:
    digest = hashlib.sha256(data).digest()
    b64 = base64.urlsafe_b64encode(digest).rstrip(b"=").decode()
    return f"{path},sha256={b64},{len(data)}"


def _alias_metadata(main_meta: bytes, version: str) -> bytes:
    _validate_version(version)
    if len(main_meta) > MAX_METADATA_BYTES:
        sys.exit(f"mlx-omarchy METADATA exceeds {MAX_METADATA_BYTES} byte limit")
    try:
        text = main_meta.decode("utf-8")
    except UnicodeDecodeError as exc:
        sys.exit(f"invalid UTF-8 in mlx-omarchy METADATA: {exc}")
    text = re.sub(r"^Name: .+$", "Name: mlx", text, count=1, flags=re.M)
    if not re.search(r"^Version: ", text, flags=re.M):
        text = text.rstrip("\n") + f"\nVersion: {version}\n"
    return text.encode("utf-8")


def _read_site_metadata_fd(site_fd: int, site_dir: str) -> tuple[bytes, str]:
    try:
        entries = os.listdir(site_fd)
    except OSError as exc:
        sys.exit(f"failed to list {site_dir}: {exc}")
    infos = [n for n in entries if DIST_DIR_RE.match(n)]
    if not infos:
        sys.exit(f"no mlx_omarchy-*.dist-info in {site_dir}")
    info = sorted(infos)[-1]
    match = DIST_DIR_RE.match(info)
    assert match is not None
    version = _validate_version(match.group(1))
    info_path = os.path.join(site_dir, info)
    try:
        info_fd = _open_dir_fd_at(site_fd, info, nofollow=True)
    except OSError as exc:
        sys.exit(f"invalid mlx-omarchy dist-info directory {info_path}: {exc}")
    try:
        meta_path = os.path.join(info_path, "METADATA")
        try:
            data = _read_regular_file_bounded(
                info_fd, "METADATA", MAX_METADATA_BYTES, meta_path
            )
        except (OSError, ValueError) as exc:
            sys.exit(f"failed to read {meta_path}: {exc}")
    finally:
        os.close(info_fd)
    return data, version


def _read_wheel_metadata_fd(fd: int, source: str) -> tuple[bytes, str]:
    try:
        fp = os.fdopen(fd, "rb")
        fd = -1
        with fp:
            with zipfile.ZipFile(fp, "r") as zf:
                for info in zf.infolist():
                    match = METADATA_RE.match(info.filename)
                    if match:
                        version = _validate_version(match.group(1))
                        label = f"{source}:{info.filename}"
                        data = _read_zip_member_bounded(
                            zf, info, MAX_METADATA_BYTES, label
                        )
                        return data, version
        sys.exit(f"no mlx_omarchy-*.dist-info/METADATA in {source}")
    except _WHEEL_READ_ERRORS as exc:
        sys.exit(f"corrupt or unreadable wheel {source}: {exc}")
    finally:
        if fd >= 0:
            os.close(fd)


def _main_metadata(source: str) -> tuple[bytes, str]:
    """(METADATA bytes, version) from a wheel path or a site-packages dir."""
    _validate_path_arg(source, "source")
    flags = os.O_RDONLY | _O_NONBLOCK | _O_CLOEXEC
    try:
        fd = os.open(source, flags)
    except OSError as exc:
        sys.exit(f"cannot open {source}: {exc}")
    try:
        st = os.fstat(fd)
    except OSError as exc:
        os.close(fd)
        sys.exit(f"cannot stat {source}: {exc}")
    if stat.S_ISDIR(st.st_mode):
        try:
            return _read_site_metadata_fd(fd, source)
        finally:
            os.close(fd)
    if stat.S_ISREG(st.st_mode):
        return _read_wheel_metadata_fd(fd, source)
    os.close(fd)
    sys.exit(f"unsupported source (not a wheel file or directory): {source}")


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.write(fd, view[written:])
        if n <= 0:
            raise OSError(errno.EIO, "short write returned 0 bytes")
        written += n


def _write_and_sync_fd(fd: int, data: bytes) -> None:
    with _closing_propagate(lambda: os.close(fd)):
        _write_all(fd, data)
        os.fsync(fd)


def _open_new_reg_fd(dir_fd: int, name: str, mode: int = 0o666) -> int:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC
    return os.open(name, flags, mode, dir_fd=dir_fd)


def _open_unique_temp(dir_fd: int, prefix: str, mode: int = 0o666) -> tuple[int, str]:
    pid = os.getpid()
    for _ in range(_TEMP_MAX_ATTEMPTS):
        tmp_name = f".{prefix}.{pid}.{secrets.token_hex(8)}.tmp"
        try:
            return _open_new_reg_fd(dir_fd, tmp_name, mode), tmp_name
        except FileExistsError:
            continue
    raise OSError(errno.EEXIST, f"failed to create unique temp file for {prefix}")


def _clear_dir_fd(dir_fd: int, *, defer_name: str | None = None) -> None:
    children = os.listdir(dir_fd)
    if defer_name is not None and defer_name in children:
        children.remove(defer_name)
        children.append(defer_name)
    for child in children:
        st = os.lstat(child, dir_fd=dir_fd)
        if stat.S_ISDIR(st.st_mode):
            child_fd = _open_dir_fd_at(dir_fd, child, nofollow=True)
            try:
                _clear_dir_fd(child_fd)
            finally:
                os.close(child_fd)
            os.rmdir(child, dir_fd=dir_fd)
        else:
            os.unlink(child, dir_fd=dir_fd)


def _rmtree_dir_fd(parent_fd: int, name: str) -> None:
    dir_fd = _open_dir_fd_at(parent_fd, name, nofollow=True)
    try:
        _clear_dir_fd(dir_fd)
    finally:
        os.close(dir_fd)
    os.rmdir(name, dir_fd=parent_fd)


def _make_unique_temp_dir(dir_fd: int, prefix: str) -> tuple[int, str]:
    pid = os.getpid()
    for _ in range(_TEMP_MAX_ATTEMPTS):
        # Crash-only (SIGKILL) leftovers use this hidden .tmp prefix and are
        # never matched as active distributions.
        tmp_name = f".{prefix}.{pid}.{secrets.token_hex(8)}.tmp"
        try:
            os.mkdir(tmp_name, 0o777, dir_fd=dir_fd)
        except FileExistsError:
            continue
        try:
            tmp_fd = _open_dir_fd_at(dir_fd, tmp_name, nofollow=True)
        except BaseException:
            try:
                os.rmdir(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
            raise
        return tmp_fd, tmp_name
    raise OSError(errno.EEXIST, f"failed to create unique temp dir for {prefix}")


def emit_alias_wheel(source: str, out_dir: str) -> str:
    _validate_path_arg(out_dir, "output directory")
    main_meta, version = _main_metadata(source)
    dist = f"mlx-{version}.dist-info"
    meta = _alias_metadata(main_meta, version)
    wheel = (f"Wheel-Version: 1.0\nGenerator: mlx_dist_alias\n"
             f"Root-Is-Purelib: true\nTag: py3-none-any\n").encode()
    installer = INSTALLER_TAG + b"\n"
    entries = {
        f"{dist}/METADATA": meta,
        f"{dist}/WHEEL": wheel,
        f"{dist}/INSTALLER": installer,
    }
    record = "\n".join(_record_entry(p, d) for p, d in entries.items())
    record += f"\n{dist}/RECORD,,\n"
    entries[f"{dist}/RECORD"] = record.encode()

    name = f"mlx-{version}-py3-none-any.whl"
    out = os.path.join(out_dir, name)
    dir_fd = _open_dir_fd(out_dir, "output directory")
    try:
        try:
            target_st = os.lstat(name, dir_fd=dir_fd)
        except FileNotFoundError:
            target_st = None
        if target_st is not None:
            if stat.S_ISLNK(target_st.st_mode):
                raise OSError(errno.ELOOP, f"refusing to overwrite symlink: {out}")
            if stat.S_ISDIR(target_st.st_mode):
                raise OSError(errno.EISDIR, f"refusing to overwrite directory: {out}")
            if not stat.S_ISREG(target_st.st_mode):
                raise OSError(
                    errno.EINVAL, f"refusing to overwrite non-regular file: {out}"
                )

        tmp_fd, tmp_name = _open_unique_temp(dir_fd, name)
        try:
            fp = os.fdopen(tmp_fd, "wb")
            tmp_fd = -1
            with _closing_propagate(fp.close):
                with zipfile.ZipFile(fp, "w", zipfile.ZIP_DEFLATED) as zf:
                    for path, data in entries.items():
                        zi = zipfile.ZipInfo(
                            filename=path, date_time=ZIP_FIXED_DATE_TIME
                        )
                        zi.compress_type = zipfile.ZIP_DEFLATED
                        zi.external_attr = 0o644 << 16
                        zf.writestr(zi, data, compress_type=zipfile.ZIP_DEFLATED)
                fp.flush()
                os.fsync(fp.fileno())
            os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except BaseException:
            if tmp_fd >= 0:
                try:
                    os.close(tmp_fd)
                except OSError:
                    pass
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
            raise
        _fsync_dir_fd_best_effort(dir_fd)
    except OSError as exc:
        sys.exit(f"failed to emit alias wheel {out}: {exc}")
    finally:
        os.close(dir_fd)
    return out


def _drop_stale_aliases(site_fd: int, site_dir: str, keep_name: str) -> None:
    try:
        entries = os.listdir(site_fd)
    except OSError as exc:
        sys.exit(f"failed to list {site_dir}: {exc}")
    for entry in entries:
        if not ALIAS_DIR_RE.match(entry) or entry == keep_name:
            continue
        try:
            entry_fd = _open_dir_fd_at(site_fd, entry, nofollow=True)
        except OSError:
            continue
        try:
            try:
                installer = _read_regular_file_bounded(
                    entry_fd, "INSTALLER", MAX_INSTALLER_BYTES, "INSTALLER"
                )
            except (OSError, ValueError):
                continue
            if installer.strip() != INSTALLER_TAG:
                continue
            # Remove INSTALLER last so a partial failure leaves the stale marker
            # intact for retry on the next run.
            _clear_dir_fd(entry_fd, defer_name="INSTALLER")
        except OSError as exc:
            sys.exit(
                f"failed to remove stale alias {os.path.join(site_dir, entry)}: {exc}"
            )
        finally:
            os.close(entry_fd)
        try:
            os.rmdir(entry, dir_fd=site_fd)
        except OSError as exc:
            sys.exit(
                f"failed to remove stale alias {os.path.join(site_dir, entry)}: {exc}"
            )


def _stamp_new_dir_fd(
    site_fd: int,
    alias_name: str,
    files: tuple[tuple[str, bytes], ...],
) -> None:
    tmp_fd, tmp_name = _make_unique_temp_dir(site_fd, alias_name)
    try:
        with _closing_propagate(lambda: os.close(tmp_fd)):
            for fname, payload in files:
                fd = _open_new_reg_fd(tmp_fd, fname)
                _write_and_sync_fd(fd, payload)
            _fsync_dir_fd_best_effort(tmp_fd)
        os.rename(tmp_name, alias_name, src_dir_fd=site_fd, dst_dir_fd=site_fd)
    except BaseException:
        try:
            _rmtree_dir_fd(site_fd, tmp_name)
        except OSError:
            pass
        raise
    _fsync_dir_fd_best_effort(site_fd)


def _snapshot_existing_file_fd(
    alias_fd: int,
    fname: str,
    alias: str,
) -> str | None:
    try:
        st = os.lstat(fname, dir_fd=alias_fd)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode):
        raise OSError(
            errno.ELOOP, f"refusing symlink at {os.path.join(alias, fname)}"
        )
    if not stat.S_ISREG(st.st_mode):
        raise OSError(
            errno.EINVAL,
            f"refusing non-regular file at {os.path.join(alias, fname)}",
        )
    pid = os.getpid()
    for _ in range(_TEMP_MAX_ATTEMPTS):
        snap_name = f".{fname}.{pid}.{secrets.token_hex(8)}.orig"
        try:
            # Hard link preserves the original inode and permissions with zero
            # extra space; abort before publication if linking is unavailable.
            os.link(fname, snap_name, src_dir_fd=alias_fd, dst_dir_fd=alias_fd)
            return snap_name
        except FileExistsError:
            continue
    raise OSError(errno.EEXIST, f"failed to snapshot existing {fname}")


def _stamp_existing_dir_fd(
    alias_fd: int,
    alias: str,
    files: tuple[tuple[str, bytes], ...],
) -> None:
    snapshots: dict[str, str] = {}
    staged: list[tuple[str, str]] = []
    published: list[str] = []
    try:
        for fname, _ in files:
            snap_name = _snapshot_existing_file_fd(alias_fd, fname, alias)
            if snap_name is not None:
                snapshots[fname] = snap_name
        for fname, payload in files:
            tmp_fd, tmp_name = _open_unique_temp(alias_fd, fname)
            staged.append((tmp_name, fname))
            _write_and_sync_fd(tmp_fd, payload)
        while staged:
            tmp_name, fname = staged[0]
            os.replace(tmp_name, fname, src_dir_fd=alias_fd, dst_dir_fd=alias_fd)
            staged.pop(0)
            published.append(fname)
        _fsync_dir_fd_best_effort(alias_fd)
    except BaseException as orig_exc:
        preserved: list[str] = []
        for fname in reversed(published):
            snap_name = snapshots.get(fname)
            try:
                if snap_name is not None:
                    os.replace(
                        snap_name, fname, src_dir_fd=alias_fd, dst_dir_fd=alias_fd
                    )
                    snapshots.pop(fname, None)
                else:
                    os.unlink(fname, dir_fd=alias_fd)
            except OSError:
                if snap_name is not None:
                    snapshots.pop(fname, None)
                    preserved.append(os.path.join(alias, snap_name))
        for tmp_name, _ in staged:
            try:
                os.unlink(tmp_name, dir_fd=alias_fd)
            except OSError:
                pass
        if preserved:
            raise OSError(
                getattr(orig_exc, "errno", errno.EIO),
                f"{orig_exc} (rollback failed; original snapshot preserved at "
                f"{', '.join(preserved)})",
            ) from orig_exc
        raise
    finally:
        for snap_name in snapshots.values():
            try:
                os.unlink(snap_name, dir_fd=alias_fd)
            except OSError:
                pass


def stamp_site_packages(site_dir: str) -> str:
    site_fd = _open_dir_fd(site_dir, "site-packages directory")
    try:
        meta, version = _read_site_metadata_fd(site_fd, site_dir)
        alias_name = f"mlx-{version}.dist-info"
        alias = os.path.join(site_dir, alias_name)
        alias_meta = _alias_metadata(meta, version)
        files = (
            ("INSTALLER", INSTALLER_TAG + b"\n"),
            (
                "RECORD",
                (
                    f"{alias_name}/METADATA,,\n"
                    f"{alias_name}/INSTALLER,,\n"
                    f"{alias_name}/RECORD,,\n"
                ).encode("utf-8"),
            ),
            ("METADATA", alias_meta),
        )

        # Inspect target and publish the replacement BEFORE dropping stale
        # aliases so a refused target or failed stamp never removes the last
        # working alias.
        try:
            target_st = os.lstat(alias_name, dir_fd=site_fd)
        except FileNotFoundError:
            target_st = None
        except OSError as exc:
            sys.exit(f"failed to inspect alias target {alias}: {exc}")

        if target_st is not None:
            if stat.S_ISLNK(target_st.st_mode):
                sys.exit(f"refusing symlink at alias target: {alias}")
            if not stat.S_ISDIR(target_st.st_mode):
                sys.exit(f"refusing non-directory at alias target: {alias}")
            try:
                alias_fd = _open_dir_fd_at(site_fd, alias_name, nofollow=True)
            except OSError as exc:
                sys.exit(f"failed to open alias directory {alias}: {exc}")
            already = False
            try:
                try:
                    meta_st = os.lstat("METADATA", dir_fd=alias_fd)
                except FileNotFoundError:
                    meta_st = None
                if meta_st is not None:
                    if stat.S_ISLNK(meta_st.st_mode):
                        sys.exit(
                            f"refusing symlink at {os.path.join(alias, 'METADATA')}"
                        )
                    if not stat.S_ISREG(meta_st.st_mode):
                        sys.exit(
                            f"refusing non-regular file at {os.path.join(alias, 'METADATA')}"
                        )
                    already = True
                else:
                    _stamp_existing_dir_fd(alias_fd, alias, files)
            except OSError as exc:
                sys.exit(f"failed to stamp alias {alias}: {exc}")
            finally:
                os.close(alias_fd)
            _drop_stale_aliases(site_fd, site_dir, alias_name)
            return f"already aliased: {alias}" if already else f"stamped {alias}"

        try:
            _stamp_new_dir_fd(site_fd, alias_name, files)
        except OSError as exc:
            sys.exit(f"failed to stamp alias {alias}: {exc}")
        # Drop stale alias dirs from earlier versions — but only ones WE
        # stamped (INSTALLER: omarchy-mlx). A real `mlx` distribution is
        # untouched.
        _drop_stale_aliases(site_fd, site_dir, alias_name)
        return f"stamped {alias}"
    finally:
        os.close(site_fd)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--emit-wheel", metavar="WHEEL_OR_SITE_DIR")
    ap.add_argument("--out", metavar="DIR", default=".")
    ap.add_argument("--site-packages", metavar="DIR")
    ap.add_argument("--self", action="store_true",
                    help="stamp the running interpreter's site-packages")
    args = ap.parse_args()
    if args.emit_wheel is not None:
        print(emit_alias_wheel(args.emit_wheel, args.out))
    elif args.self:
        print(stamp_site_packages(sysconfig.get_path("purelib") or ""))
    elif args.site_packages is not None:
        print(stamp_site_packages(args.site_packages))
    else:
        ap.error("give --emit-wheel, --self, or --site-packages")


if __name__ == "__main__":
    main()
