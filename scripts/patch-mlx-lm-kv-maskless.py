#!/usr/bin/env python3
"""Skip the all-valid BatchKVCache decode mask (batched serve-path SDPA fix).

Root cause (receipts/2026-10-07-batch-decode-2): the mlx-lm BatchGenerator
serves concurrent requests through BatchKVCache, whose make_mask always
returns an array (create_causal_mask with left_padding), even when no row is
padded. An array mask fails the backend's native SDPA decode gate
(inputs.size() == 3), so every full-attention layer of a batched decode step
ran the composed attention chain.

At N == 1 with no left padding the mask is all-True by construction: the one
query sits at the newest position, so every cached key is causal and valid.
make_mask then returns None (no window, no return_array). Prefill (N > 1) and
padded batches keep the real mask.

The host knowledge rides left_padding_list, a Python mirror of the mx array.
left_padding becomes a property whose setter clears the mirror, so ANY
assignment from outside this class (oMLX rollback/rotation paths, state
restores, cache copies) disables the guard; the in-class mutation sites
rebuild the mirror right after they assign. Only list/tuple paddings are
mirrored (an mx array argument would need a host sync).

Kill switch at runtime: MLX_OMARCHY_KV_MASKLESS=0 (read once at import).
Usage: python3 patch-mlx-lm-kv-maskless.py /path/to/venv
"""
from __future__ import annotations

import ast
import errno
import os
import secrets
import stat
import sys

MARKER = "MLX_OMARCHY_KV_MASKLESS"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32
_CLASS_HEADER = "class BatchKVCache(_BaseCache):\n"

CLASS_OLD = "class BatchKVCache(_BaseCache):\n    step = 256\n"
CLASS_NEW = '''# A BatchKVCache whose rows carry no left padding needs no decode mask: at
# N == 1 the query is the newest position, so every cached key is valid.
# make_mask returns None there, which keeps the native SDPA decode kernel
# reachable on the batched serve path. MLX_OMARCHY_KV_MASKLESS=0 restores
# the array mask.
_KV_MASKLESS_UNPADDED = os.environ.get("MLX_OMARCHY_KV_MASKLESS", "1") != "0"


def _host_list(x):
    return list(x) if isinstance(x, (list, tuple)) else None


class BatchKVCache(_BaseCache):
    step = 256

    # Assigning left_padding clears the host mirror; in-class sites rebuild
    # it after they assign, so a write from anywhere else disables the
    # maskless guard (the safe default).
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
        self._idx = 0

        self._right_padding = None
"""
INIT_NEW = """        self.left_padding = mx.array(left_padding)
        self.left_padding_list = _host_list(left_padding)
        self.offset = mx.array([-l for l in left_padding])
        self._idx = 0

        self._right_padding = None
        self._right_padding_list = None
"""

PREPARE_OLD = """            left_padding = mx.array(left_padding)
            self.left_padding += left_padding
            self.offset = self.offset - left_padding

        if right_padding is not None and max(right_padding) > 0:
            self._right_padding = mx.array(right_padding)
"""
PREPARE_NEW = """            mirror, added = self.left_padding_list, _host_list(left_padding)
            left_padding = mx.array(left_padding)
            self.left_padding += left_padding
            if mirror is not None and added is not None:
                self.left_padding_list = [a + b for a, b in zip(mirror, added)]
            self.offset = self.offset - left_padding

        if right_padding is not None and max(right_padding) > 0:
            self._right_padding = mx.array(right_padding)
            self._right_padding_list = _host_list(right_padding)
"""

FINALIZE_OLD = """            self.offset = self.offset - padding
            self.left_padding += padding
            self._right_padding = None
"""
FINALIZE_NEW = """            self.offset = self.offset - padding
            mirror, added = self.left_padding_list, self._right_padding_list
            self.left_padding += padding
            if mirror is not None and added is not None:
                self.left_padding_list = [a + b for a, b in zip(mirror, added)]
            self._right_padding = None
            self._right_padding_list = None
"""

MASK_OLD = """    def make_mask(self, N: int, return_array: bool = False, **kwargs):
        return create_causal_mask(
            N, offset=self._idx, left_padding=self.left_padding, **kwargs
        )
"""
MASK_NEW = """    def make_mask(self, N: int, return_array: bool = False, **kwargs):
        if (
            _KV_MASKLESS_UNPADDED
            and N == 1
            and not return_array
            and kwargs.get("window_size") is None
            and self.left_padding_list is not None
            and not any(self.left_padding_list)
        ):
            return None
        return create_causal_mask(
            N, offset=self._idx, left_padding=self.left_padding, **kwargs
        )
"""

FILTER_OLD = """        min_left_pad = min(self.left_padding.tolist())
        if min_left_pad > 0:
            if self.keys is not None:
                self.keys = self.keys[..., min_left_pad:, :]
                self.values = self.values[..., min_left_pad:, :]
            self._idx -= min_left_pad
            self.left_padding -= min_left_pad
"""
FILTER_NEW = """        mirror = self.left_padding.tolist()
        self.left_padding_list = mirror
        min_left_pad = min(mirror)
        if min_left_pad > 0:
            if self.keys is not None:
                self.keys = self.keys[..., min_left_pad:, :]
                self.values = self.values[..., min_left_pad:, :]
            self._idx -= min_left_pad
            self.left_padding -= min_left_pad
            self.left_padding_list = [p - min_left_pad for p in mirror]
"""

EXTEND_EMPTY_OLD = """            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            self.offset = mx.concatenate([self.offset, other.offset])
            return
"""
EXTEND_EMPTY_NEW = """            mirrors = (self.left_padding_list, other.left_padding_list)
            self.left_padding = mx.concatenate([self.left_padding, other.left_padding])
            if None not in mirrors:
                self.left_padding_list = mirrors[0] + mirrors[1]
            self.offset = mx.concatenate([self.offset, other.offset])
            return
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

_HUNKS = (
    (CLASS_OLD, CLASS_NEW),
    (INIT_OLD, INIT_NEW),
    (PREPARE_OLD, PREPARE_NEW),
    (FINALIZE_OLD, FINALIZE_NEW),
    (MASK_OLD, MASK_NEW),
    (FILTER_OLD, FILTER_NEW),
    (EXTEND_EMPTY_OLD, EXTEND_EMPTY_NEW),
    (EXTEND_OLD, EXTEND_NEW),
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
    # Match sibling patchers (#1345 kv-host-offset, #1337 gdn-raw-repeat) and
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
        candidate = f".kv-maskless.{os.getpid()}.{secrets.token_hex(8)}.tmp"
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


def patch_cache_source(text: str, q_path: str) -> tuple[str, str | None]:
    if MARKER in text:
        return "already_patched", None
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise SystemExit(f"{q_path}: invalid Python syntax: {exc}") from exc
    if not _has_top_level_os_import(tree):
        raise SystemExit(
            "cache.py has no `import os` (apply patch-mlx-lm-ssm-maskless.py first)"
        )

    class_count = text.count(_CLASS_HEADER)
    if class_count == 0:
        raise SystemExit("BatchKVCache not found in " + q_path)
    if class_count != 1:
        raise SystemExit(
            "ambiguous BatchKVCache in " + q_path + "; refusing to patch"
        )
    start = text.find(_CLASS_HEADER)
    if start > 0 and text[start - 1] != "\n":
        raise SystemExit(
            "unrecognized BatchKVCache in " + q_path + "; refusing to patch"
        )
    class_lineno = text.count("\n", 0, start) + 1
    if not _has_top_level_os_import(tree, before_lineno=class_lineno):
        raise SystemExit(
            "cache.py has no `import os` (apply patch-mlx-lm-ssm-maskless.py first)"
        )
    next_class = text.find("\nclass ", start + 1)
    end = len(text) if next_class == -1 else next_class + 1
    body = text[start:end]
    for old, new in _HUNKS:
        if body.count(old) != 1:
            raise SystemExit(
                "unrecognized BatchKVCache content in "
                + q_path
                + "; refusing to patch (mlx-lm version mismatch?)"
            )
        body = body.replace(old, new, 1)
    patched = text[:start] + body + text[end:]
    try:
        ast.parse(patched)
    except SyntaxError as exc:
        raise SystemExit(
            f"{q_path}: patched output failed syntax check: {exc}"
        ) from exc
    return "patched", patched


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) > 1 or (len(args) == 1 and args[0] in ("-h", "--help")):
        raise SystemExit("usage: patch-mlx-lm-kv-maskless.py [venv]")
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
