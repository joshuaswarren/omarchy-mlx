#!/usr/bin/env python3
"""Skip the all-valid BatchRotatingKVCache decode mask (sliding-window SDPA fix).

Root cause (13-inch M1 serve-loop census, 2026-10-18): mlx_lm.server's
BatchGenerator serves sliding-window models through BatchRotatingKVCache,
whose make_mask always returns an array. While the window is not binding the
mask is all-True by construction (one unpadded query at the newest position,
every cached key causal and inside the window), but an array mask fails the
backend's native SDPA decode gate (inputs.size() == 3), so every
sliding-window layer composed its decode attention: for gemma-4-E4B that is
35 layers x ~16 dispatches = +568 dispatches and +5.18 ms per token (19%
slower than the bench_decode route on the same chip; token ids unchanged).

make_mask(1) now returns None when a host mirror of left_padding proves the
mask all-True: no padding, no rotation, no right-padding lengths,
_idx == _offset, and _offset < window_size. Prefill (N > 1), padded batches,
rotated caches, window-bound calls and return_array calls keep the array.

The mirror rides left_padding_list, rebuilt at every in-class mutation site
(init, update paths, prepare, finalize, filter, extend). left_padding becomes
a property whose setter clears the mirror, so ANY assignment from outside
this class (state restores, cache copies) disables the guard. Only
list/tuple paddings are mirrored (an mx array argument would need a host
sync).

Kill switch at runtime: MLX_OMARCHY_ROTKV_MASKLESS=0 (read once at import).
Anchors on the mlx-lm 0.32 BatchRotatingKVCache; the 0.31.3 series is
skipped by apply-mlx-lm-patches.sh.
Usage: python3 patch-mlx-lm-rotkv-maskless.py /path/to/venv
"""
from __future__ import annotations

import ast
import errno
import os
import secrets
import stat
import sys

MARKER = "MLX_OMARCHY_ROTKV_MASKLESS"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32
_CLASS_HEADER = "class BatchRotatingKVCache(_BaseCache):\n"

CLASS_OLD = "class BatchRotatingKVCache(_BaseCache):\n    step = 256\n"
CLASS_NEW = '''# A BatchRotatingKVCache whose rows carry no left padding needs no decode
# mask while the sliding window is not binding: at N == 1 the query is the
# newest position, so every cached key is causal, and while
# _offset < window_size every cached key is inside the window too. make_mask
# returns None there, which keeps the native SDPA decode kernel reachable on
# the batched serve path. MLX_OMARCHY_ROTKV_MASKLESS=0 restores the array
# mask.
_ROTKV_MASKLESS_UNPADDED = os.environ.get("MLX_OMARCHY_ROTKV_MASKLESS", "1") != "0"


def _rotkv_host_list(x):
    return list(x) if isinstance(x, (list, tuple)) else None


class BatchRotatingKVCache(_BaseCache):
    step = 256

    # Assigning left_padding clears the host mirror; in-class sites rebuild
    # it after they assign, so a write from anywhere else (state restores,
    # cache copies) disables the maskless guard (the safe default).
    @property
    def left_padding(self):
        return self._left_padding

    @left_padding.setter
    def left_padding(self, value):
        self._left_padding = value
        self.left_padding_list = None
'''

INIT_OLD = """        self.left_padding = mx.array(left_padding)
        self.offset = mx.array([-l for l in left_padding])
"""
INIT_NEW = """        self.left_padding = mx.array(left_padding)
        self.left_padding_list = _rotkv_host_list(left_padding)
        self.offset = mx.array([-l for l in left_padding])
"""

CONCAT_ROLL_OLD = """                self.left_padding += roll
                self.offset = self.offset - roll
"""
CONCAT_ROLL_NEW = """                self.left_padding += roll
                self.left_padding_list = None
                self.offset = self.offset - roll
"""

CONCAT_TRIM_OLD = """            trim_size = self._idx - self.max_size + 1
            if trim_size > 0:
                self.left_padding -= trim_size
"""
CONCAT_TRIM_NEW = """            trim_size = self._idx - self.max_size + 1
            if trim_size > 0:
                mirror = self.left_padding_list
                self.left_padding -= trim_size
                if mirror is not None:
                    self.left_padding_list = [p - trim_size for p in mirror]
"""

INPLACE_TRIM_OLD = """            self.values = self._trim(trim_size, self.values)
            self._idx = self.max_size
            self.left_padding -= trim_size
"""
INPLACE_TRIM_NEW = """            self.values = self._trim(trim_size, self.values)
            self._idx = self.max_size
            mirror = self.left_padding_list
            self.left_padding -= trim_size
            if mirror is not None:
                self.left_padding_list = [p - trim_size for p in mirror]
"""

INPLACE_ROTATE_OLD = """        if self.rotated:
            self.left_padding -= S
"""
INPLACE_ROTATE_NEW = """        if self.rotated:
            mirror = self.left_padding_list
            self.left_padding -= S
            if mirror is not None:
                self.left_padding_list = [p - S for p in mirror]
"""

PREPARE_OLD = """            left_padding = mx.array(left_padding)
            self.left_padding += left_padding
            self.offset = self.offset - left_padding
"""
PREPARE_NEW = """            mirror, added = self.left_padding_list, _rotkv_host_list(left_padding)
            left_padding = mx.array(left_padding)
            self.left_padding += left_padding
            if mirror is not None and added is not None:
                self.left_padding_list = [a + b for a, b in zip(mirror, added)]
            self.offset = self.offset - left_padding
"""

FINALIZE_OLD = """            self.left_padding += roll
            self.offset = self.offset - roll
            self._lengths = None
"""
FINALIZE_NEW = """            self.left_padding += roll
            self.left_padding_list = None
            self.offset = self.offset - roll
            self._lengths = None
"""

FILTER_OLD = """        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]
"""
FILTER_NEW = """        mirror = self.left_padding_list
        if mirror is not None:
            if isinstance(batch_indices, (list, tuple)):
                mirror = [mirror[i] for i in batch_indices]
            else:
                mirror = None
        self.offset = self.offset[batch_indices]
        self.left_padding = self.left_padding[batch_indices]
        self.left_padding_list = mirror
"""

EXTEND_EMPTY_OLD = """            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
"""
EXTEND_EMPTY_NEW = """            mirrors = (self.left_padding_list, other.left_padding_list)
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            if None not in mirrors:
                self.left_padding_list = mirrors[0] + mirrors[1]
            self.offset = mx.concatenate([self.offset, other.offset])
"""

EXTEND_OLD = """        self.keys, self.values, self.offset, self.left_padding = map(
            mx.concatenate, zip(*(pad(self), pad(other)))
        )
        self._idx = max_idx
"""
EXTEND_NEW = """        mirror = None
        if self.left_padding_list is not None and other.left_padding_list is not None:
            mirror = [p + max_idx - self._idx for p in self.left_padding_list] + [
                p + max_idx - other._idx for p in other.left_padding_list
            ]
        self.keys, self.values, self.offset, self.left_padding = map(
            mx.concatenate, zip(*(pad(self), pad(other)))
        )
        self.left_padding_list = mirror
        self._idx = max_idx
"""

MASK_OLD = """    def make_mask(
        self, N: int, window_size: Optional[int] = None, return_array: bool = False
    ):
        left_padding = self.left_padding
"""
MASK_NEW = """    def make_mask(
        self, N: int, window_size: Optional[int] = None, return_array: bool = False
    ):
        if (
            _ROTKV_MASKLESS_UNPADDED
            and N == 1
            and not return_array
            and not self.rotated
            and self._lengths is None
            and self._idx == self._offset
            and self._idx < self.max_size
            and self._offset < (window_size or self.max_size)
            and self.left_padding_list is not None
            and not any(self.left_padding_list)
        ):
            # Unpadded single-token decode with every key causal and inside
            # the window: the stock mask below is all-True, so attention can
            # run without it (native SDPA decode kernel).
            return None
        left_padding = self.left_padding
"""

_HUNKS = (
    (CLASS_OLD, CLASS_NEW),
    (INIT_OLD, INIT_NEW),
    (CONCAT_ROLL_OLD, CONCAT_ROLL_NEW),
    (CONCAT_TRIM_OLD, CONCAT_TRIM_NEW),
    (INPLACE_TRIM_OLD, INPLACE_TRIM_NEW),
    (INPLACE_ROTATE_OLD, INPLACE_ROTATE_NEW),
    (PREPARE_OLD, PREPARE_NEW),
    (FINALIZE_OLD, FINALIZE_NEW),
    (FILTER_OLD, FILTER_NEW),
    (EXTEND_EMPTY_OLD, EXTEND_EMPTY_NEW),
    (EXTEND_OLD, EXTEND_NEW),
    (MASK_OLD, MASK_NEW),
)

_DIR_BASE_FLAGS = (
    getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_DIR_OPEN_FLAGS = os.O_RDONLY | _DIR_BASE_FLAGS


def _close_fd(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _normalize_venv_display(venv: str) -> str:
    stripped = venv.rstrip("/")
    return "/" if not stripped else stripped


def _py_dir_sort_key(name: str) -> tuple[int, tuple[int, ...], str]:
    suffix = name[len("python") :]
    parts: list[int] = []
    for part in suffix.split("."):
        if not (part.isascii() and part.isdigit()):
            return (1, (), name)
        parts.append(int(part))
    return (0, tuple(parts), name)


def _open_dir_fd_at(
    parent_fd: int | None,
    name: str,
    *,
    follow_symlinks: bool,
    allow_search_only: bool,
) -> int:
    nofollow = 0 if follow_symlinks else getattr(os, "O_NOFOLLOW", 0)
    flags = _DIR_OPEN_FLAGS | nofollow
    try:
        if parent_fd is None:
            fd = os.open(name, flags)
        else:
            fd = os.open(name, flags, dir_fd=parent_fd)
    except OSError as exc:
        if allow_search_only and exc.errno == errno.EACCES:
            for alt_name in ("O_SEARCH", "O_PATH"):
                alt_flag = getattr(os, alt_name, 0)
                if alt_flag:
                    alt_flags = alt_flag | _DIR_BASE_FLAGS | nofollow
                    alt_fd: int | None = None
                    try:
                        if parent_fd is None:
                            alt_fd = os.open(name, alt_flags)
                        else:
                            alt_fd = os.open(name, alt_flags, dir_fd=parent_fd)
                        # Linux O_PATH opens even 0o000 directories; probe "." via
                        # dir_fd so only searchable directories pass.
                        os.lstat(".", dir_fd=alt_fd)
                        return alt_fd
                    except OSError:
                        if alt_fd is not None:
                            _close_fd(alt_fd)
                    except BaseException:
                        if alt_fd is not None:
                            _close_fd(alt_fd)
                        raise
        raise
    try:
        # Verify search (+x) permission so 0o400 (read-only, non-searchable)
        # directories fail immediately rather than deferring to a child open.
        os.lstat(".", dir_fd=fd)
        return fd
    except BaseException:
        _close_fd(fd)
        raise


def _is_symlink_at(parent_fd: int, name: str) -> bool:
    try:
        return stat.S_ISLNK(os.lstat(name, dir_fd=parent_fd).st_mode)
    except OSError:
        return False


def _walk_dir_nofollow(start_fd: int | None, path: str) -> int:
    if not path or "\x00" in path:
        raise OSError(errno.EINVAL, "invalid directory path")
    is_abs = os.path.isabs(path)
    parts = [part for part in path.split("/") if part]
    if is_abs:
        cur_fd = _open_dir_fd_at(
            None, "/", follow_symlinks=False, allow_search_only=True
        )
    else:
        if start_fd is None or not parts:
            raise OSError(errno.EINVAL, "invalid relative directory path")
        cur_fd = _open_dir_fd_at(
            start_fd, parts[0], follow_symlinks=False, allow_search_only=True
        )
        parts = parts[1:]
    try:
        for part in parts:
            next_fd = _open_dir_fd_at(
                cur_fd, part, follow_symlinks=False, allow_search_only=True
            )
            _close_fd(cur_fd)
            cur_fd = next_fd
        return cur_fd
    except BaseException:
        _close_fd(cur_fd)
        raise


def _open_mlx_lm_dir_fd(
    venv_fd: int, venv_display: str, site_fd: int, site_display: str
) -> tuple[int | None, str | None, str | None]:
    mlx_lm_display = os.path.join(site_display, "mlx_lm")
    try:
        fd = _open_dir_fd_at(
            site_fd, "mlx_lm", follow_symlinks=False, allow_search_only=True
        )
        return fd, None, None
    except FileNotFoundError:
        return None, None, None
    except OSError as exc:
        if exc.errno not in (errno.ELOOP, errno.ENOTDIR):
            return None, None, f"cannot open {mlx_lm_display}: {exc}"
        if not _is_symlink_at(site_fd, "mlx_lm"):
            return None, None, None

    # Allow a direct same-site-packages sibling symlink (used by repo behavior
    # fixtures that alias mlx_lm -> <copy> inside site-packages), while refusing
    # symlinks that escape site-packages or traverse any intermediate symlink.
    refusal = f"{mlx_lm_display}: refusing to traverse symlink"
    try:
        link_target = os.readlink("mlx_lm", dir_fd=site_fd)
    except OSError:
        return None, refusal, None
    if not link_target or "\x00" in link_target:
        return None, refusal, None
    stripped = link_target.rstrip("/")
    target_parent, target_name = os.path.split(stripped)
    if target_name in ("", ".", "..") or "/" in target_name:
        return None, refusal, None
    if target_parent:
        parent_fd: int | None = None
        try:
            site_st = os.fstat(site_fd)
            venv_prefix = "/" if venv_display == "/" else venv_display + "/"
            if os.path.isabs(target_parent) and target_parent.startswith(
                venv_prefix
            ):
                rel_under_venv = target_parent[len(venv_prefix) :].lstrip("/")
                parent_fd = _walk_dir_nofollow(
                    venv_fd, rel_under_venv or "."
                )
            elif os.path.isabs(target_parent):
                parent_fd = _walk_dir_nofollow(None, target_parent)
            else:
                parent_fd = _walk_dir_nofollow(site_fd, target_parent)
            parent_st = os.fstat(parent_fd)
        except OSError:
            return None, refusal, None
        finally:
            if parent_fd is not None:
                _close_fd(parent_fd)
        if (parent_st.st_dev, parent_st.st_ino) != (
            site_st.st_dev,
            site_st.st_ino,
        ):
            return None, refusal, None
    try:
        fd = _open_dir_fd_at(
            site_fd, target_name, follow_symlinks=False, allow_search_only=True
        )
        return fd, None, None
    except OSError:
        return None, refusal, None


def _open_models_dir(venv: str) -> tuple[int, str]:
    if not isinstance(venv, str) or not venv or "\x00" in venv:
        raise SystemExit(f"invalid venv path: {venv!r}")
    venv_display = _normalize_venv_display(venv)
    # Match sibling patchers (#1349 kv-maskless, #1345 kv-host-offset) and
    # apply-mlx-lm-patches.sh: follow caller-supplied venv root symlinks (and
    # macOS /tmp -> /private/tmp, /var -> /private/var), while enforcing
    # O_NOFOLLOW at every hop beneath the venv root.
    try:
        venv_fd = _open_dir_fd_at(
            None, venv_display, follow_symlinks=True, allow_search_only=True
        )
    except (FileNotFoundError, NotADirectoryError) as exc:
        raise SystemExit("mlx_lm/models not found under " + venv) from exc
    except OSError as exc:
        raise SystemExit(f"cannot open {venv_display}: {exc}") from exc

    lib_display = os.path.join(venv_display, "lib")
    lib_fd: int | None = None
    try:
        # lib must be opened with O_RDONLY for os.listdir(lib_fd); O_PATH/O_SEARCH
        # descriptors do not support directory enumeration (EBADF).
        try:
            lib_fd = _open_dir_fd_at(
                venv_fd, "lib", follow_symlinks=False, allow_search_only=False
            )
        except FileNotFoundError as exc:
            raise SystemExit("mlx_lm/models not found under " + venv) from exc
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                if _is_symlink_at(venv_fd, "lib"):
                    raise SystemExit(
                        f"{lib_display}: refusing to traverse symlink"
                    ) from exc
                raise SystemExit("mlx_lm/models not found under " + venv) from exc
            raise SystemExit(f"cannot open {lib_display}: {exc}") from exc

        try:
            entries = os.listdir(lib_fd)
        except OSError as exc:
            raise SystemExit(f"cannot read {lib_display}: {exc}") from exc

        py_names = sorted(
            (name for name in entries if name.startswith("python3")),
            key=_py_dir_sort_key,
        )
        first_symlink_refusal: str | None = None
        first_open_error: str | None = None

        for py_name in py_names:
            py_display = os.path.join(lib_display, py_name)
            py_fd: int | None = None
            site_fd: int | None = None
            mlx_lm_fd: int | None = None
            try:
                try:
                    py_fd = _open_dir_fd_at(
                        lib_fd,
                        py_name,
                        follow_symlinks=False,
                        allow_search_only=True,
                    )
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        if _is_symlink_at(lib_fd, py_name):
                            if first_symlink_refusal is None:
                                first_symlink_refusal = (
                                    f"{py_display}: refusing to traverse symlink"
                                )
                        continue
                    if first_open_error is None:
                        first_open_error = f"cannot open {py_display}: {exc}"
                    continue

                site_display = os.path.join(py_display, "site-packages")
                try:
                    site_fd = _open_dir_fd_at(
                        py_fd,
                        "site-packages",
                        follow_symlinks=False,
                        allow_search_only=True,
                    )
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        if _is_symlink_at(py_fd, "site-packages"):
                            if first_symlink_refusal is None:
                                first_symlink_refusal = (
                                    f"{site_display}: refusing to traverse symlink"
                                )
                        continue
                    if first_open_error is None:
                        first_open_error = f"cannot open {site_display}: {exc}"
                    continue

                mlx_lm_fd, mlx_refusal, mlx_open_err = _open_mlx_lm_dir_fd(
                    venv_fd, venv_display, site_fd, site_display
                )
                if mlx_lm_fd is None:
                    if mlx_refusal is not None and first_symlink_refusal is None:
                        first_symlink_refusal = mlx_refusal
                    if mlx_open_err is not None and first_open_error is None:
                        first_open_error = mlx_open_err
                    continue

                models_display = os.path.join(site_display, "mlx_lm", "models")
                try:
                    models_fd = _open_dir_fd_at(
                        mlx_lm_fd,
                        "models",
                        follow_symlinks=False,
                        allow_search_only=True,
                    )
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    if exc.errno in (errno.ELOOP, errno.ENOTDIR):
                        if _is_symlink_at(mlx_lm_fd, "models"):
                            if first_symlink_refusal is None:
                                first_symlink_refusal = (
                                    f"{models_display}: refusing to traverse symlink"
                                )
                        continue
                    if first_open_error is None:
                        first_open_error = f"cannot open {models_display}: {exc}"
                    continue

                return models_fd, models_display
            finally:
                if mlx_lm_fd is not None:
                    _close_fd(mlx_lm_fd)
                if site_fd is not None:
                    _close_fd(site_fd)
                if py_fd is not None:
                    _close_fd(py_fd)

        if first_symlink_refusal is not None:
            raise SystemExit(first_symlink_refusal)
        if first_open_error is not None:
            raise SystemExit(first_open_error)
        raise SystemExit("mlx_lm/models not found under " + venv)
    finally:
        if lib_fd is not None:
            _close_fd(lib_fd)
        _close_fd(venv_fd)


def _read_regular_text(
    path: str,
    *,
    dir_fd: int | None = None,
    display_path: str | None = None,
    max_bytes: int = MAX_SOURCE_BYTES,
) -> str:
    if not path or "\x00" in path:
        raise SystemExit(f"invalid path: {path!r}")
    label = display_path if display_path is not None else path
    if path.endswith("/"):
        raise SystemExit(f"{label}: not a regular file")
    if max_bytes < 0:
        raise SystemExit(f"{label}: invalid max_bytes: {max_bytes}")
    flags = os.O_RDONLY
    for flag_name in ("O_NONBLOCK", "O_CLOEXEC", "O_NOFOLLOW", "O_NOCTTY"):
        flags |= getattr(os, flag_name, 0)
    try:
        if dir_fd is None:
            fd = os.open(path, flags)
        else:
            fd = os.open(path, flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SystemExit(f"{label}: refusing to read symlink") from exc
        if exc.errno in (errno.EISDIR, errno.ENXIO):
            raise SystemExit(f"{label}: not a regular file") from exc
        raise SystemExit(f"{label}: cannot open file: {exc}") from exc

    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise SystemExit(f"{label}: cannot stat file: {exc}") from exc
        if not stat.S_ISREG(st.st_mode):
            raise SystemExit(f"{label}: not a regular file")
        if st.st_size > max_bytes:
            raise SystemExit(
                f"{label}: exceeds maximum size of {max_bytes} bytes"
            )
        chunks: list[bytes] = []
        total = 0
        remaining = max_bytes + 1
        while remaining > 0:
            try:
                chunk = os.read(fd, min(_READ_CHUNK_BYTES, remaining))
            except BlockingIOError as exc:
                raise SystemExit(
                    f"{label}: non-blocking read would block"
                ) from exc
            except OSError as exc:
                raise SystemExit(f"{label}: cannot read file: {exc}") from exc
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            remaining -= len(chunk)
            if total > max_bytes:
                raise SystemExit(
                    f"{label}: exceeds maximum size of {max_bytes} bytes"
                )
    finally:
        _close_fd(fd)

    raw = b"".join(chunks)
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise SystemExit(f"{label}: invalid UTF-8: {exc}") from exc
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def _write_text_atomic_at(
    dir_fd: int, name: str, text: str, *, display_path: str
) -> None:
    if not name or name in (".", "..") or "/" in name or "\x00" in name:
        raise SystemExit(f"{display_path}: target path must name a file")
    try:
        data = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        raise SystemExit(f"{display_path}: cannot encode UTF-8: {exc}") from exc

    try:
        target_st = os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError as exc:
        raise SystemExit(f"{display_path}: target file does not exist") from exc
    except OSError as exc:
        raise SystemExit(f"{display_path}: cannot stat target: {exc}") from exc
    if not stat.S_ISREG(target_st.st_mode):
        raise SystemExit(f"{display_path}: refusing to overwrite non-regular file")
    mode = stat.S_IMODE(target_st.st_mode)

    tmp_flags = (
        os.O_WRONLY
        | os.O_CREAT
        | os.O_EXCL
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    tmp_name: str | None = None
    fd: int | None = None
    for _ in range(_TMP_ATTEMPTS):
        candidate = f".rotkv-maskless.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        try:
            fd = os.open(candidate, tmp_flags, 0o600, dir_fd=dir_fd)
            tmp_name = candidate
            break
        except FileExistsError:
            continue
        except OSError as exc:
            raise SystemExit(
                f"{display_path}: cannot create staging file: {exc}"
            ) from exc
    if fd is None or tmp_name is None:
        raise SystemExit(f"{display_path}: could not allocate unique staging file")

    replaced = False
    try:
        view = memoryview(data)
        written = 0
        while written < len(data):
            n = os.write(fd, view[written:])
            if n <= 0:
                raise OSError(errno.EIO, "short write returned zero bytes")
            written += n
        if hasattr(os, "fchown"):
            try:
                os.fchown(fd, target_st.st_uid, target_st.st_gid)
            except OSError:
                pass
        os.fchmod(fd, mode)
        os.fsync(fd)
        close_fd = fd
        fd = None
        os.close(close_fd)
        os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        replaced = True
    except OSError as exc:
        raise SystemExit(f"{display_path}: atomic write failed: {exc}") from exc
    finally:
        if fd is not None:
            _close_fd(fd)
        if not replaced:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass

    try:
        os.fsync(dir_fd)
    except OSError:
        pass


def _has_top_level_os_import(
    tree: ast.Module, *, before_lineno: int | None = None
) -> bool:
    return any(
        isinstance(node, ast.Import)
        and (before_lineno is None or node.lineno < before_lineno)
        and any(alias.name == "os" and alias.asname is None for alias in node.names)
        for node in tree.body
    )


def _top_level_classes(tree: ast.Module, name: str) -> list[ast.ClassDef]:
    return [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == name
    ]


def _line_end_offset(text: str, lineno: int) -> int:
    pos = 0
    for _ in range(lineno):
        nl = text.find("\n", pos)
        if nl == -1:
            return len(text)
        pos = nl + 1
    return pos


def patch_cache_source(text: str, q_path: str) -> tuple[str, str | None]:
    if MARKER in text:
        return "already_patched", None
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(f"{q_path}: invalid Python syntax: {exc}") from exc
    if not _has_top_level_os_import(tree):
        raise SystemExit(
            "cache.py has no `import os` (apply patch-mlx-lm-ssm-maskless.py first)"
        )

    top_classes = _top_level_classes(tree, "BatchRotatingKVCache")
    class_count = text.count(_CLASS_HEADER)
    if len(top_classes) > 1 or class_count > 1:
        raise SystemExit(
            "ambiguous BatchRotatingKVCache in " + q_path + "; refusing to patch"
        )
    if not top_classes:
        if class_count == 0:
            raise SystemExit("BatchRotatingKVCache not found in " + q_path)
        raise SystemExit(
            "unrecognized BatchRotatingKVCache in " + q_path + "; refusing to patch"
        )
    if class_count == 0:
        raise SystemExit(
            "unrecognized BatchRotatingKVCache in " + q_path + "; refusing to patch"
        )
    cls_node = top_classes[0]
    start = text.find(_CLASS_HEADER)
    class_lineno = text.count("\n", 0, start) + 1
    if cls_node.lineno != class_lineno:
        raise SystemExit(
            "unrecognized BatchRotatingKVCache in " + q_path + "; refusing to patch"
        )
    if not _has_top_level_os_import(tree, before_lineno=class_lineno):
        raise SystemExit(
            "cache.py has no `import os` (apply patch-mlx-lm-ssm-maskless.py first)"
        )
    assert cls_node.end_lineno is not None
    end = _line_end_offset(text, cls_node.end_lineno)
    body = text[start:end]
    for old, new in _HUNKS:
        if body.count(old) != 1:
            raise SystemExit(
                "unrecognized BatchRotatingKVCache content in "
                + q_path
                + "; refusing to patch (mlx-lm version mismatch?)"
            )
        body = body.replace(old, new, 1)
    patched = text[:start] + body + text[end:]
    try:
        ast.parse(patched)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(
            f"{q_path}: patched output failed syntax check: {exc}"
        ) from exc
    return "patched", patched


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) == 1 and args[0] in ("-h", "--help"):
        print("usage: patch-mlx-lm-rotkv-maskless.py [venv]")
        return 0
    if len(args) > 1:
        raise SystemExit("usage: patch-mlx-lm-rotkv-maskless.py [venv]")
    venv = args[0] if args else "."
    models_fd, models_display = _open_models_dir(venv)
    try:
        q = os.path.join(models_display, "cache.py")
        text = _read_regular_text("cache.py", dir_fd=models_fd, display_path=q)
        status, updated = patch_cache_source(text, q)
        if status == "already_patched":
            print("already patched:", q)
            return 0
        assert updated is not None
        _write_text_atomic_at(models_fd, "cache.py", updated, display_path=q)
        print("patched:", q)
        return 0
    finally:
        _close_fd(models_fd)


if __name__ == "__main__":
    raise SystemExit(main())
