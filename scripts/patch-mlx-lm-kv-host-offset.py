#!/usr/bin/env python3
"""Store BatchKVCache.offset as a host-built array (batched decode host-join fix).

Root cause (receipts/2026-10-07-batch-decode-2, term (a)): BatchKVCache keeps
offset as a lazy device array (`self.offset + keys.shape[2]` every step). The
omarchy RoPE trig gate must bound |offset| on the host before it dispatches,
and an offset with a primitive behind it can only be read after a
stream-ordered synchronize: one host join per RoPE call inside the decode
graph. mlx-lm's generate_step passes an int offset and pays none; BatchGenerator
(mlx_lm.server, and oMLX once a second request joins) uses BatchKVCache.

The values are known on the host: offset_list mirrors offset after every
in-class update (init, update_and_fetch, prepare, finalize, trim, filter,
extend, merge), and those sites store
mx.array(offset_list) - the same int32 values with no primitive, which the
gate reads directly. offset becomes a property whose setter clears the mirror,
so any assignment from outside the class (oMLX copies, state restores) keeps
the assigned array and the old behavior.

Always on: offset is stored as the host-built array (the same int32 values as
the mirror list). 16-inch M1 Max 2026-10-07: BatchGenerator B=1 13.56 -> 11.84 ms/token; with
fused RoPE vector offsets oMLX c4 70.0 -> 84.9 tok/s, c1 unchanged (A/A cell).
Apply after patch-mlx-lm-kv-maskless.py.
Usage: python3 patch-mlx-lm-kv-host-offset.py /path/to/venv
"""
from __future__ import annotations

import ast
import errno
import os
import secrets
import stat
import sys

MARKER = "_shift_offset"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32

FLAG_OLD = '_KV_MASKLESS_UNPADDED = os.environ.get("MLX_OMARCHY_KV_MASKLESS", "1") != "0"\n'
_CLASS_HEADER = "class BatchKVCache(_BaseCache):\n"

# Venvs patched by earlier releases carry the mirror behind a flag line in one
# of two shapes; the upgrade deletes the line and stores unconditionally.
_FLAG_DEFAULT_ON = '_KV_HOST_OFFSET = os.environ.get("MLX_OMARCHY_KV_HOST_OFFSET", "1") != "0"\n'
_FLAG_OPT_IN = '_KV_HOST_OFFSET = os.environ.get("MLX_OMARCHY_KV_HOST_OFFSET", "0") == "1"\n'
_STORE_OLD = "        self._offset = mx.array(host) if host is not None and _KV_HOST_OFFSET else device\n"
_STORE_NEW = "        self._offset = mx.array(host) if host is not None else device\n"
_COMMENT_OPT_IN = """    # offset_list mirrors offset on the host. With MLX_OMARCHY_KV_HOST_OFFSET=1
    # in-class updates store mx.array(offset_list), which the RoPE gate reads
    # without a host join. An outside assignment clears the mirror.
"""
_COMMENT_OLD = """    # offset_list mirrors offset on the host; in-class updates store
    # mx.array(offset_list) (MLX_OMARCHY_KV_HOST_OFFSET=0: the lazy device
    # array), which the RoPE gate reads without a host join. An outside
    # assignment clears the mirror.
"""
_COMMENT_NEW = """    # offset_list mirrors offset on the host; in-class updates store
    # mx.array(offset_list), which the RoPE gate reads without a host join.
    # An outside assignment clears the mirror.
"""

PROP_OLD = """    @left_padding.setter
    def left_padding(self, value):
        self._left_padding = value
        self.left_padding_list = None
"""
PROP_NEW = PROP_OLD + """
    # offset_list mirrors offset on the host; in-class updates store
    # mx.array(offset_list), which the RoPE gate reads without a host join.
    # An outside assignment clears the mirror.
    @property
    def offset(self):
        return self._offset

    @offset.setter
    def offset(self, value):
        self._offset = value
        self.offset_list = None

    def _set_offset(self, device, host):
        self._offset = mx.array(host) if host is not None else device
        self.offset_list = host

    def _shift_offset(self, device, delta):
        # delta: an int for every row, a per-row list, or None (unknown on the host).
        m = self.offset_list
        if m is not None and delta is not None:
            m = [o + d for o, d in zip(m, [delta] * len(m) if isinstance(delta, int) else delta)]
        self._set_offset(device, None if delta is None else m)
"""

SITES = [
    ("""        self.offset = mx.array([-l for l in left_padding])
""", """        lp = self.left_padding_list
        self._set_offset(mx.array([-l for l in left_padding]), None if lp is None else [-l for l in lp])
"""),
    ("""        self.offset = self.offset + keys.shape[2]
        self._idx += keys.shape[2]
""", """        self._shift_offset(self.offset + keys.shape[2], keys.shape[2])
        self._idx += keys.shape[2]
"""),
    ("""            self.offset = self.offset - left_padding
""", """            self._shift_offset(self.offset - left_padding, None if added is None else [-a for a in added])
"""),
    ("""            self.offset = self.offset - padding
""", """            right = self._right_padding_list
            self._shift_offset(self.offset - padding, None if right is None else [-r for r in right])
"""),
    ("""        self.offset = self.offset - n
""", """        self._shift_offset(self.offset - n, -n)
"""),
    ("""        self.offset = self.offset[batch_indices]
""", """        rows, mirror = _host_list(batch_indices), self.offset_list
        self._set_offset(
            self.offset[batch_indices], None if rows is None or mirror is None else [mirror[i] for i in rows]
        )
"""),
    ("""            self.offset = mx.concatenate([self.offset, other.offset])
""", """            offs = (self.offset_list, other.offset_list)
            self._set_offset(
                mx.concatenate([self.offset, other.offset]), None if None in offs else offs[0] + offs[1]
            )
"""),
    ("""        mirror = None
        if self.left_padding_list is not None and other.left_padding_list is not None:
""", """        offs = (self.offset_list, other.offset_list)
        mirror = None
        if self.left_padding_list is not None and other.left_padding_list is not None:
"""),
    ("""        self.left_padding_list = mirror
        self._idx = max_idx
""", """        self.left_padding_list = mirror
        self._set_offset(self._offset, None if None in offs else offs[0] + offs[1])
        self._idx = max_idx
"""),
    ("""        cache.offset += keys.shape[2]
""", """        cache._shift_offset(cache.offset + keys.shape[2], keys.shape[2])
"""),
]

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
                rel_under_venv = target_parent[len(venv_prefix) :]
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
    if not venv or "\x00" in venv:
        raise SystemExit(f"invalid venv path: {venv!r}")
    venv_display = _normalize_venv_display(venv)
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
    data = text.encode("utf-8")

    try:
        target_st = os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError as exc:
        raise SystemExit(f"{display_path}: target file does not exist") from exc
    except OSError as exc:
        raise SystemExit(f"{display_path}: cannot stat target: {exc}") from exc
    if not stat.S_ISREG(target_st.st_mode):
        raise SystemExit(f"{display_path}: refusing to overwrite non-regular file")
    mode = stat.S_IMODE(target_st.st_mode) & 0o777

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
        candidate = f".kv-host-offset.{os.getpid()}.{secrets.token_hex(8)}.tmp"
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


def patch_cache_source(text: str, path: str) -> tuple[str, str | None]:
    flag = None
    for candidate in (_FLAG_DEFAULT_ON, _FLAG_OPT_IN):
        if candidate in text:
            flag = candidate
            break
    if flag is not None:
        # Trees patched by earlier releases carry the mirror behind the flag
        # line; delete it and make the store unconditional.
        flag_pos = text.find(flag)
        if text.count(flag) != 1 or (flag_pos > 0 and text[flag_pos - 1] != "\n"):
            raise SystemExit(f"unrecognized kv-host-offset flag line in {path}")
        if text.count(_STORE_OLD) != 1:
            raise SystemExit(f"unrecognized patched BatchKVCache store in {path}")
        upgraded = text.replace(flag, "", 1)
        upgraded = upgraded.replace(_STORE_OLD, _STORE_NEW, 1)
        # Either historical comment shape must go: both name the deleted
        # variable (the opt-in-era one, and the one the in-place default-on
        # upgrade of 1a80bc79e introduced alongside it).
        for shape in (_COMMENT_OPT_IN, _COMMENT_OLD):
            if upgraded.count(shape) == 1:
                upgraded = upgraded.replace(shape, _COMMENT_NEW, 1)
                break
        try:
            ast.parse(upgraded)
        except SyntaxError as exc:
            raise SystemExit(
                f"{path}: upgraded output failed syntax check: {exc}"
            ) from exc
        return "upgraded", upgraded
    if MARKER in text:
        return "already_patched", None

    if "MLX_OMARCHY_KV_MASKLESS" not in text:
        raise SystemExit(
            "cache.py is not kv-maskless patched (apply patch-mlx-lm-kv-maskless.py first)"
        )
    flag_pos = text.find(FLAG_OLD)
    if text.count(FLAG_OLD) != 1 or (flag_pos > 0 and text[flag_pos - 1] != "\n"):
        raise SystemExit("unrecognized kv-maskless flag line in " + path)
    try:
        ast.parse(text)
    except SyntaxError as exc:
        raise SystemExit(f"{path}: invalid Python syntax: {exc}") from exc

    patched = text
    class_count = patched.count(_CLASS_HEADER)
    if class_count == 0:
        raise SystemExit("BatchKVCache not found in " + path)
    if class_count != 1:
        raise SystemExit(
            "ambiguous BatchKVCache in " + path + "; refusing to patch"
        )
    start = patched.find(_CLASS_HEADER)
    if start > 0 and patched[start - 1] != "\n":
        raise SystemExit(
            "unrecognized BatchKVCache in " + path + "; refusing to patch"
        )
    next_class = patched.find("\nclass ", start + 1)
    end = len(patched) if next_class == -1 else next_class + 1
    body = patched[start:end]
    for old, new in ((PROP_OLD, PROP_NEW), *SITES):
        if body.count(old) != 1:
            raise SystemExit(
                "unrecognized BatchKVCache content in "
                + path
                + "; refusing to patch (mlx-lm version mismatch?)"
            )
        body = body.replace(old, new, 1)
    patched = patched[:start] + body + patched[end:]
    try:
        ast.parse(patched)
    except SyntaxError as exc:
        raise SystemExit(
            f"{path}: patched output failed syntax check: {exc}"
        ) from exc
    return "patched", patched


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) > 1:
        raise SystemExit("usage: patch-mlx-lm-kv-host-offset.py [venv]")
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
