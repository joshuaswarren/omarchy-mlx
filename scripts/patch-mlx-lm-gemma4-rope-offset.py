#!/usr/bin/env python3
"""gemma-4: hand an array cache offset to RoPE as is, not through mx.array(cache.offset).

Root cause (13-inch M1 serve-loop trace census, 2026-10-20, gemma-4-E4B, MLX_OMARCHY_TRACE_DISPATCH=1): BatchGenerator ran 24 extra
`JOIN reason=rope_offset_scalar` host joins, 20 extra submissions and 24 extra buffer copies per decoded token against
bench_decode, +3.8 ms (6 percent) per token. rope_trig_gate (overlay/mlx/backend/omarchy/primitives.cpp) reads a one-element
offset directly only when it is a host constant (array::Status::available, no primitive). gemma4_text.py built the offset as
`mx.array(cache.offset)`: for the single-stream cache's Python int that is a host constant, but for a batch cache's offset array
it is a Copy node with a primitive, so every own-cache layer (24 in E4B) joined the stream even with the host-mirrored offset.

An array offset is now passed through; an int still goes through mx.array. The batch caches replace their offset array on every
update and never mutate it, so the layer's reference stays valid. Same values and shape as the copy it replaces.
Needs patch-mlx-lm-kv-host-offset.py and patch-mlx-lm-rotkv-host-offset.py for the offset to be a host constant. A venv without
gemma4_text.py (older mlx-lm) is skipped.
Usage: python3 patch-mlx-lm-gemma4-rope-offset.py [/path/to/venv]
"""
from __future__ import annotations

import ast
import errno
import os
import secrets
import stat
import sys

MARKER = "isinstance(cache.offset, mx.array)"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32

OLD = "            offset = mx.array(cache.offset) if cache is not None else 0\n"
NEW = (
    "            offset = 0\n"
    "            if cache is not None:\n"
    "                offset = cache.offset if isinstance(cache.offset, mx.array) else mx.array(cache.offset)\n"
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
    fd: int | None = None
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
                    # _DIR_BASE_FLAGS retains O_DIRECTORY | O_NONBLOCK | O_CLOEXEC.
                    alt_flags = alt_flag | _DIR_BASE_FLAGS | nofollow
                    try:
                        if parent_fd is None:
                            fd = os.open(name, alt_flags)
                        else:
                            fd = os.open(name, alt_flags, dir_fd=parent_fd)
                        break
                    except OSError:
                        pass
        if fd is None:
            raise
    # Verify directory search (+x) permission so unreadable/unsearchable
    # 0o400/0o000 directories fail closed at this hop even when O_RDONLY or
    # O_PATH succeeded without checking +x on the directory inode itself.
    try:
        os.lstat(".", dir_fd=fd)
    except OSError:
        _close_fd(fd)
        raise
    return fd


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
    except OSError as exc:
        if exc.errno in (errno.ELOOP, errno.ENOTDIR, errno.ENOENT):
            return None, refusal, None
        return None, None, f"cannot open {mlx_lm_display}: {exc}"


def _open_regular_fd(
    path: str,
    *,
    dir_fd: int | None = None,
    display_path: str | None = None,
    missing_ok: bool = False,
) -> int | None:
    if not isinstance(path, str) or not path or "\x00" in path:
        raise SystemExit(f"invalid path: {path!r}")
    label = display_path if display_path is not None else path
    if path.endswith("/"):
        raise SystemExit(f"{label}: not a regular file")
    flags = os.O_RDONLY
    for flag_name in ("O_NONBLOCK", "O_NOFOLLOW", "O_CLOEXEC", "O_NOCTTY"):
        flags |= getattr(os, flag_name, 0)
    try:
        if dir_fd is None:
            fd = os.open(path, flags)
        else:
            fd = os.open(path, flags, dir_fd=dir_fd)
    except FileNotFoundError as exc:
        if missing_ok:
            return None
        raise SystemExit(f"{label}: cannot open file: {exc}") from exc
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            raise SystemExit(f"{label}: refusing to read symlink") from exc
        if exc.errno in (errno.EISDIR, errno.ENXIO):
            raise SystemExit(f"{label}: not a regular file") from exc
        raise SystemExit(f"{label}: cannot open file: {exc}") from exc
    try:
        st = os.fstat(fd)
    except OSError as exc:
        _close_fd(fd)
        raise SystemExit(f"{label}: cannot stat file: {exc}") from exc
    if not stat.S_ISREG(st.st_mode):
        _close_fd(fd)
        raise SystemExit(f"{label}: not a regular file")
    return fd


def _read_regular_fd(
    fd: int,
    *,
    display_path: str,
    max_bytes: int = MAX_SOURCE_BYTES,
) -> str:
    try:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
            raise SystemExit(f"{display_path}: invalid max_bytes: {max_bytes}")
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise SystemExit(f"{display_path}: cannot stat file: {exc}") from exc
        if not stat.S_ISREG(st.st_mode):
            raise SystemExit(f"{display_path}: not a regular file")
        if st.st_size > max_bytes:
            raise SystemExit(
                f"{display_path}: exceeds maximum size of {max_bytes} bytes"
            )
        chunks: list[bytes] = []
        total = 0
        remaining = max_bytes + 1
        while remaining > 0:
            try:
                chunk = os.read(fd, min(_READ_CHUNK_BYTES, remaining))
            except BlockingIOError as exc:
                raise SystemExit(
                    f"{display_path}: non-blocking read would block"
                ) from exc
            except OSError as exc:
                raise SystemExit(f"{display_path}: cannot read file: {exc}") from exc
            if not chunk:
                break
            chunks.append(chunk)
            total += len(chunk)
            remaining -= len(chunk)
            if total > max_bytes:
                raise SystemExit(
                    f"{display_path}: exceeds maximum size of {max_bytes} bytes"
                )
    finally:
        _close_fd(fd)

    raw = b"".join(chunks)
    try:
        text = raw.decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise SystemExit(f"{display_path}: invalid UTF-8: {exc}") from exc
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def _read_regular_text(
    path: str,
    *,
    dir_fd: int | None = None,
    display_path: str | None = None,
    max_bytes: int = MAX_SOURCE_BYTES,
) -> str:
    if not isinstance(path, str) or not path or "\x00" in path:
        raise SystemExit(f"invalid path: {path!r}")
    label = display_path if display_path is not None else path
    if path.endswith("/"):
        raise SystemExit(f"{label}: not a regular file")
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise SystemExit(f"{label}: invalid max_bytes: {max_bytes}")
    fd = _open_regular_fd(path, dir_fd=dir_fd, display_path=label, missing_ok=False)
    assert fd is not None
    return _read_regular_fd(fd, display_path=label, max_bytes=max_bytes)


def _open_gemma4_target(venv: str) -> tuple[int, str, int] | None:
    if not isinstance(venv, str) or not venv or "\x00" in venv:
        raise SystemExit(f"invalid venv path: {venv!r}")
    venv_display = _normalize_venv_display(venv)
    # Match sibling patchers (#1337, #1345, #1349, #1351) and
    # apply-mlx-lm-patches.sh: follow caller-supplied venv root symlinks (and
    # macOS /tmp -> /private/tmp, /var -> /private/var), while enforcing
    # O_NOFOLLOW at every hop beneath the venv root.
    try:
        venv_fd = _open_dir_fd_at(
            None, venv_display, follow_symlinks=True, allow_search_only=True
        )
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
        except FileNotFoundError:
            return None
        except OSError as exc:
            if exc.errno in (errno.ELOOP, errno.ENOTDIR) and _is_symlink_at(
                venv_fd, "lib"
            ):
                raise SystemExit(
                    f"{lib_display}: refusing to traverse symlink"
                ) from exc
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
        first_hop_refusal: str | None = None
        resolved_models = False

        for py_name in py_names:
            py_display = os.path.join(lib_display, py_name)
            py_fd: int | None = None
            site_fd: int | None = None
            mlx_lm_fd: int | None = None
            models_fd: int | None = None
            file_fd: int | None = None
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
                    if first_hop_refusal is None:
                        first_hop_refusal = f"cannot open {py_display}: {exc}"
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
                    if first_hop_refusal is None:
                        first_hop_refusal = f"cannot open {site_display}: {exc}"
                    continue

                mlx_lm_fd, mlx_symlink_refusal, mlx_hop_refusal = (
                    _open_mlx_lm_dir_fd(
                        venv_fd, venv_display, site_fd, site_display
                    )
                )
                if mlx_lm_fd is None:
                    if (
                        mlx_symlink_refusal is not None
                        and first_symlink_refusal is None
                    ):
                        first_symlink_refusal = mlx_symlink_refusal
                    if (
                        mlx_hop_refusal is not None
                        and first_hop_refusal is None
                    ):
                        first_hop_refusal = mlx_hop_refusal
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
                    if first_hop_refusal is None:
                        first_hop_refusal = (
                            f"cannot open {models_display}: {exc}"
                        )
                    continue

                resolved_models = True
                q_display = os.path.join(models_display, "gemma4_text.py")
                file_fd = _open_regular_fd(
                    "gemma4_text.py",
                    dir_fd=models_fd,
                    display_path=q_display,
                    missing_ok=True,
                )
                if file_fd is None:
                    continue

                ret_models_fd = models_fd
                ret_file_fd = file_fd
                models_fd = None
                file_fd = None
                return ret_models_fd, models_display, ret_file_fd
            finally:
                if file_fd is not None:
                    _close_fd(file_fd)
                if models_fd is not None:
                    _close_fd(models_fd)
                if mlx_lm_fd is not None:
                    _close_fd(mlx_lm_fd)
                if site_fd is not None:
                    _close_fd(site_fd)
                if py_fd is not None:
                    _close_fd(py_fd)

        if resolved_models:
            return None
        if first_symlink_refusal is not None:
            raise SystemExit(first_symlink_refusal)
        if first_hop_refusal is not None:
            raise SystemExit(first_hop_refusal)
        return None
    finally:
        if lib_fd is not None:
            _close_fd(lib_fd)
        _close_fd(venv_fd)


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
        raise SystemExit(
            f"{display_path}: refusing to overwrite non-regular file"
        )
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
        candidate = f".gemma4-rope-offset.{os.getpid()}.{secrets.token_hex(8)}.tmp"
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
        raise SystemExit(
            f"{display_path}: could not allocate unique staging file"
        )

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


def _has_unique_line_match(text: str, needle: str) -> bool:
    if not needle or text.count(needle) != 1:
        return False
    pos = text.find(needle)
    if pos > 0 and text[pos - 1] != "\n":
        return False
    end = pos + len(needle)
    if not needle.endswith("\n") and end < len(text) and text[end] != "\n":
        return False
    return True


def patch_gemma4_source(text: str, q_path: str) -> tuple[str, str | None]:
    try:
        ast.parse(text)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(f"{q_path}: invalid Python syntax: {exc}") from exc

    if MARKER in text:
        return "already_patched", None

    if not _has_unique_line_match(text, OLD):
        raise SystemExit(
            "unrecognized gemma4_text.py content in "
            + q_path
            + "; refusing to patch"
        )
    patched = text.replace(OLD, NEW, 1)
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
        print("usage: patch-mlx-lm-gemma4-rope-offset.py [venv]")
        return 0
    if len(args) > 1:
        raise SystemExit("usage: patch-mlx-lm-gemma4-rope-offset.py [venv]")
    venv = args[0] if args else "."
    target = _open_gemma4_target(venv)
    if target is None:
        print("no gemma4_text.py under " + venv + "; nothing to patch")
        return 0
    models_fd, models_display, file_fd = target
    read_fd: int | None = file_fd
    try:
        q = os.path.join(models_display, "gemma4_text.py")
        read_fd = None
        text = _read_regular_fd(file_fd, display_path=q)
        status, updated = patch_gemma4_source(text, q)
        if status == "already_patched":
            print("already patched:", q)
            return 0
        if updated is None:
            raise SystemExit(f"{q}: internal error: no patched text")
        _write_text_atomic_at(
            models_fd, "gemma4_text.py", updated, display_path=q
        )
        print("patched:", q)
        return 0
    finally:
        if read_fd is not None:
            _close_fd(read_fd)
        _close_fd(models_fd)


if __name__ == "__main__":
    raise SystemExit(main())
