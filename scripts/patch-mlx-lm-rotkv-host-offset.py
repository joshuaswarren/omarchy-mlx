#!/usr/bin/env python3
"""Give BatchRotatingKVCache the host offset mirror BatchKVCache already has (sliding-window RoPE host joins).

Root cause (13-inch M1 serve-loop census, 2026-10-19/20, gemma-4-E4B): the omarchy RoPE trig gate reads a one-element
offset directly only when it is a host constant (array::Status::available, no primitive); anything else takes
settle + synchronize("rope_offset_scalar"), a host round trip per call. patch-mlx-lm-kv-host-offset.py gave BatchKVCache a
host mirror so its offset is `mx.array(host list)`. BatchRotatingKVCache kept `self.offset = self.offset + S` on the device,
so each sliding-window layer paid a device add (20 ElementwiseI32 dispatches per decoded token in E4B) and a join.

The cache now keeps `offset_list`, a host mirror of `offset`:
  * set in __init__, shifted in-class by `_shift_offset` in _update_in_place and _update_concat, where the stored offset is
    `mx.array(offset_list)` (same int32 values, unconditional);
  * an assignment from outside the mirror (filter, extend, merge, prepare, finalize, a state restore) clears it through the
    `offset` property setter, and the first decode step after that rebuilds it once from the device value (one host read per
    batch composition change; PromptProcessingBatch.split calls filter on every request);
  * once the window rotates, `left_padding` is stored as `mx.array(mirror)` instead of a device subtract.
Needs patch-mlx-lm-kv-host-offset.py (the BatchKVCache host offset mirror) and patch-mlx-lm-rotkv-maskless.py (defines _rotkv_host_list)
applied first. Anchors on the mlx-lm 0.32 BatchRotatingKVCache; the 0.31.3 series is skipped by apply-mlx-lm-patches.sh.
Usage: python3 patch-mlx-lm-rotkv-host-offset.py [venv]
"""
from __future__ import annotations

import ast
import errno
import os
import secrets
import stat
import sys

MARKER = "BatchRotatingKVCache host offset mirror"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32
_CLASS_HEADER = "class BatchRotatingKVCache(_BaseCache):\n"

INIT_OLD = """    def __init__(self, max_size, left_padding: List[int]):
        self.keys = None
        self.values = None

        self.left_padding = mx.array(left_padding)
        self.left_padding_list = _rotkv_host_list(left_padding)
        self.offset = mx.array([-l for l in left_padding])
"""
INIT_NEW = """    # BatchRotatingKVCache host offset mirror: offset_list mirrors offset on the
    # host, in-class updates store mx.array(offset_list) instead of a device add,
    # so the RoPE gate reads it without a host join. An outside assignment
    # clears the mirror.
    @property
    def offset(self):
        return self._offset_array

    @offset.setter
    def offset(self, value):
        self._offset_array = value
        self.offset_list = None

    def _set_offset(self, device, host):
        self._offset_array = mx.array(host) if host is not None else device
        self.offset_list = host

    def _shift_offset(self, device, delta):
        m = self.offset_list
        if m is not None:
            m = [o + delta for o in m]
        self._set_offset(device, m)

    def __init__(self, max_size, left_padding: List[int]):
        self.keys = None
        self.values = None

        self.left_padding = mx.array(left_padding)
        self.left_padding_list = _rotkv_host_list(left_padding)
        lp = self.left_padding_list
        self._set_offset(mx.array([-l for l in left_padding]), None if lp is None else [-l for l in lp])
"""

CONCAT_OLD = """        self.offset = self.offset + keys.shape[2]
        self._offset += keys.shape[2]
"""
CONCAT_NEW = """        self._shift_offset(self.offset + keys.shape[2], keys.shape[2])
        self._offset += keys.shape[2]
"""

START_OLD = """        B, n_kv_heads, S, k_head_dim = keys.shape
        prev = self._offset
"""
START_NEW = """        B, n_kv_heads, S, k_head_dim = keys.shape
        prev = self._offset
        if self.offset_list is None:
            self.offset_list = self.offset.tolist()
"""

ROTATED_OLD = """        if self.rotated:
            mirror = self.left_padding_list
            self.left_padding -= S
            if mirror is not None:
                self.left_padding_list = [p - S for p in mirror]
"""
# Trees patched by earlier releases guard the mirror with the flag line; the
# upgrade deletes the guards and stores unconditionally.
_ROTATED_PREVIOUS = """        if self.rotated:
            mirror = self.left_padding_list
            if mirror is None and _KV_HOST_OFFSET:
                mirror = self.left_padding.tolist()
            if mirror is not None and _KV_HOST_OFFSET:
                mirror = [p - S for p in mirror]
                self.left_padding = mx.array(mirror)
                self.left_padding_list = mirror
            else:
                self.left_padding -= S
                if mirror is not None:
                    self.left_padding_list = [p - S for p in mirror]
"""
ROTATED_NEW = """        if self.rotated:
            mirror = self.left_padding_list
            if mirror is None:
                mirror = self.left_padding.tolist()
            mirror = [p - S for p in mirror]
            self.left_padding = mx.array(mirror)
            self.left_padding_list = mirror
"""

UPGRADE_REPLACEMENTS = (
    (
        """    # BatchRotatingKVCache host offset mirror: offset_list mirrors offset on the
    # host, in-class updates store mx.array(offset_list) instead of a device add
    # (MLX_OMARCHY_KV_HOST_OFFSET=0 keeps the lazy device array), so the RoPE
    # gate reads it without a host join. An outside assignment clears the mirror.
""",
        INIT_NEW[: INIT_NEW.index("    @property")],
    ),
    (
        "        self._offset_array = mx.array(host) if host is not None and _KV_HOST_OFFSET else device\n",
        "        self._offset_array = mx.array(host) if host is not None else device\n",
    ),
    (
        "        if _KV_HOST_OFFSET and self.offset_list is None:\n",
        "        if self.offset_list is None:\n",
    ),
    (_ROTATED_PREVIOUS, ROTATED_NEW),
)

INPLACE_OLD = """        self._offset += S
        self.offset = self.offset + S
"""
INPLACE_NEW = """        self._offset += S
        self._shift_offset(self.offset + S, S)
"""

REPLACEMENTS = (
    (INIT_OLD, INIT_NEW),
    (CONCAT_OLD, CONCAT_NEW),
    (START_OLD, START_NEW),
    (ROTATED_OLD, ROTATED_NEW),
    (INPLACE_OLD, INPLACE_NEW),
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
            return os.open(name, flags)
        return os.open(name, flags, dir_fd=parent_fd)
    except OSError as exc:
        if allow_search_only and exc.errno == errno.EACCES:
            for alt_name in ("O_SEARCH", "O_PATH"):
                alt_flag = getattr(os, alt_name, 0)
                if alt_flag:
                    alt_flags = alt_flag | _DIR_BASE_FLAGS | nofollow
                    try:
                        if parent_fd is None:
                            return os.open(name, alt_flags)
                        return os.open(name, alt_flags, dir_fd=parent_fd)
                    except OSError:
                        pass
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
) -> tuple[int | None, str | None]:
    mlx_lm_display = os.path.join(site_display, "mlx_lm")
    try:
        fd = _open_dir_fd_at(
            site_fd, "mlx_lm", follow_symlinks=False, allow_search_only=True
        )
        return fd, None
    except FileNotFoundError:
        return None, None
    except OSError as exc:
        if exc.errno not in (errno.ELOOP, errno.ENOTDIR):
            raise SystemExit(f"cannot open {mlx_lm_display}: {exc}") from exc
        if not _is_symlink_at(site_fd, "mlx_lm"):
            return None, None

    # Allow a direct same-site-packages sibling symlink (used by repo behavior
    # fixtures that alias mlx_lm -> <copy> inside site-packages), while refusing
    # symlinks that escape site-packages or traverse any intermediate symlink.
    refusal = f"{mlx_lm_display}: refusing to traverse symlink"
    try:
        link_target = os.readlink("mlx_lm", dir_fd=site_fd)
    except OSError:
        return None, refusal
    if not link_target or "\x00" in link_target:
        return None, refusal
    stripped = link_target.rstrip("/")
    target_parent, target_name = os.path.split(stripped)
    if target_name in ("", ".", "..") or "/" in target_name:
        return None, refusal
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
            return None, refusal
        finally:
            if parent_fd is not None:
                _close_fd(parent_fd)
        if (parent_st.st_dev, parent_st.st_ino) != (
            site_st.st_dev,
            site_st.st_ino,
        ):
            return None, refusal
    try:
        fd = _open_dir_fd_at(
            site_fd, target_name, follow_symlinks=False, allow_search_only=True
        )
        return fd, None
    except OSError:
        return None, refusal


def _open_models_dir(venv: str) -> tuple[int, str]:
    if not isinstance(venv, str) or not venv or "\x00" in venv:
        raise SystemExit(f"invalid venv path: {venv!r}")
    venv_display = _normalize_venv_display(venv)
    # Follow symlinks on the explicit user-supplied venv root (matching sibling
    # patchers in apply-mlx-lm-patches.sh and macOS /tmp & /var symlinks); every
    # hop below the venv root enforces O_NOFOLLOW via dir_fd.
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
        # lib must be readable for os.listdir(lib_fd); O_SEARCH/O_PATH descriptors
        # cannot list directory entries.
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
                    raise SystemExit(f"cannot open {py_display}: {exc}") from exc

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
                    raise SystemExit(f"cannot open {site_display}: {exc}") from exc

                mlx_lm_fd, mlx_refusal = _open_mlx_lm_dir_fd(
                    venv_fd, venv_display, site_fd, site_display
                )
                if mlx_lm_fd is None:
                    if mlx_refusal is not None and first_symlink_refusal is None:
                        first_symlink_refusal = mlx_refusal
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
                    raise SystemExit(
                        f"cannot open {models_display}: {exc}"
                    ) from exc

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
    label = display_path if display_path is not None else path
    if not path or "\x00" in path:
        raise SystemExit(f"invalid path: {path!r}")
    if path.endswith("/"):
        raise SystemExit(f"{label}: not a regular file")
    if max_bytes < 0:
        raise SystemExit(f"invalid max_bytes: {max_bytes}")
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
    if stat.S_ISLNK(target_st.st_mode):
        raise SystemExit(f"{display_path}: refusing to overwrite symlink")
    if stat.S_ISDIR(target_st.st_mode):
        raise SystemExit(f"{display_path}: refusing to overwrite directory")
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
        candidate = f".rotkv-host-offset.{os.getpid()}.{secrets.token_hex(8)}.tmp"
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


def patch_cache_source(text: str, q_path: str) -> tuple[str, str | None]:
    if MARKER in text:
        if "_KV_HOST_OFFSET" not in text:
            return "already_patched", None
        upgraded = text
        for old, new in UPGRADE_REPLACEMENTS:
            if upgraded.count(old) != 1:
                raise SystemExit(
                    "unrecognized patched BatchRotatingKVCache content in "
                    + q_path
                    + " near: "
                    + old.strip().splitlines()[0]
                    + "; refusing to upgrade"
                )
            upgraded = upgraded.replace(old, new, 1)
        try:
            ast.parse(upgraded)
        except (SyntaxError, ValueError) as exc:
            raise SystemExit(
                f"{q_path}: upgraded output failed syntax check: {exc}"
            ) from exc
        return "upgraded", upgraded
    if "_set_offset" not in text:
        raise SystemExit(
            "cache.py has no BatchKVCache host offset mirror (apply patch-mlx-lm-kv-host-offset.py first)"
        )
    if "_rotkv_host_list" not in text:
        raise SystemExit(
            "cache.py has no _rotkv_host_list (apply patch-mlx-lm-rotkv-maskless.py first)"
        )
    try:
        ast.parse(text)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(f"{q_path}: invalid Python syntax: {exc}") from exc

    class_count = text.count(_CLASS_HEADER)
    if class_count == 0:
        raise SystemExit("BatchRotatingKVCache not found in " + q_path)
    if class_count != 1:
        raise SystemExit(
            "ambiguous BatchRotatingKVCache in " + q_path + "; refusing to patch"
        )
    start = text.find(_CLASS_HEADER)
    if start > 0 and text[start - 1] != "\n":
        raise SystemExit(
            "unrecognized BatchRotatingKVCache in " + q_path + "; refusing to patch"
        )
    next_class = text.find("\nclass ", start + 1)
    end = len(text) if next_class == -1 else next_class + 1
    body = text[start:end]
    for old, new in REPLACEMENTS:
        if body.count(old) != 1:
            raise SystemExit(
                "unrecognized BatchRotatingKVCache content in "
                + q_path
                + " near: "
                + old.strip().splitlines()[0]
                + "; refusing to patch (mlx-lm 0.32 series only)"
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
        print("usage: patch-mlx-lm-rotkv-host-offset.py [venv]")
        return 0
    if len(args) > 1:
        raise SystemExit("usage: patch-mlx-lm-rotkv-host-offset.py [venv]")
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
        if status == "upgraded":
            print("upgraded (unconditional):", q)
        else:
            print("patched:", q)
        return 0
    finally:
        _close_fd(models_fd)


if __name__ == "__main__":
    raise SystemExit(main())
