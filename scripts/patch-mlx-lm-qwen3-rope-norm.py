#!/usr/bin/env python3
"""Fold the qwen3 (dense) attention q/k RMSNorm into mx.fast.rope_rms_norm,
mirroring scripts/patch-mlx-lm-rope-norm.py (F3) which targets qwen3_next.py.

The fused branch is gated on MLX_OMARCHY_ROPE_NORM_FUSE (default 1 = on, landed 2026-10-04 at +4.18..+4.86% bit-exact; set =0 to run
exact eager chain runs; kill switch =0 at any time). Bit-identical by the
same contract as F3: the fused kernel reproduces the fast RMSNorm reduction
tree and rounds normalized values to bf16 before rotation consumes them,
the same rounding the composed norm -> rope chain does across the kernel
boundary. The backend wrapper refuses non-fuseable legs loudly; this site
only issues bf16, non-traditional, D=128 legs (qwen3-4B head_dim 128, plain
rope, no scaling). Usage: python3 patch-mlx-lm-qwen3-rope-norm.py [/path/to/venv]
"""
from __future__ import annotations

import ast
import errno
import os
import secrets
import stat
import sys

MARKER = "MLX_OMARCHY_ROPE_NORM_FUSE"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32

IMPORT_OLD = "from typing import Any, Dict, Optional, Union\n"
IMPORT_NEW = "from typing import Any, Dict, Optional, Union\nimport os\n"

NORM_OLD = """        queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        queries = self.q_norm(queries.reshape(B, L, self.n_heads, -1)).transpose(
            0, 2, 1, 3
        )
        keys = self.k_norm(keys.reshape(B, L, self.n_kv_heads, -1)).transpose(
            0, 2, 1, 3
        )
        values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)

        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)
"""

NORM_NEW = """        queries, keys, values = self.q_proj(x), self.k_proj(x), self.v_proj(x)

        # mlx-omarchy rope-norm patch (qwen3 dense): fold the per-head q/k
        # RMSNorm into the rope dispatch (mx.fast.rope_rms_norm). Kill
        # switch: MLX_OMARCHY_ROPE_NORM_FUSE=0 runs the exact eager chain
        # below (bit-identical by construction); the backend fence refuses
        # non-fuseable legs loudly.
        # SpecPrefill installs RoPE wrappers (_PositionMappedRoPE has no
        # attribute delegation; _OffsetAdjustedRoPE remaps offsets) whose
        # __call__ semantics the fused kernel cannot reproduce: it rotates
        # at the contiguous cache offset, not at the mapped or adjusted
        # positions the wrapper exists to provide. Any wrapped rope must
        # take the composed chain below. Reading self.rope.dims directly on
        # the wrapper raised AttributeError and crashed sparse prefill
        # (A8, 2026-10-05). Genuine stock ropes carry .dims and never
        # carry _original.
        if (
            # qwen3 dense rope-norm fold. Kill switches (any of these
            # disables the fold and falls through to the bit-identical
            # composed chain in the else branch):
            #   * MLX_OMARCHY_QWEN3_ROPE_NORM_FUSE=0  -- this patch only
            #   * MLX_OMARCHY_ROPE_NORM_FUSE=0         -- qwen3 + qwen3_next
            # Array (per-request) cache offsets need no gate here: the op
            # fuses scalar offsets and routes vector offsets through its
            # internal composed fallback (fixed 2026-10-05; the v0.7.27
            # B==1/int-only fence is gone).
            (
                os.environ.get("MLX_OMARCHY_QWEN3_ROPE_NORM_FUSE",
                                os.environ.get("MLX_OMARCHY_ROPE_NORM_FUSE", "1"))
                == "1"
            )
            and queries.dtype == mx.bfloat16
            and hasattr(mx.fast, "rope_rms_norm")
            and getattr(self.rope, "dims", None) is not None
            and not hasattr(self.rope, "_original")
        ):
            offset_pos = cache.offset if cache is not None else 0
            queries = mx.fast.rope_rms_norm(
                queries.reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3),
                self.rope.dims,
                self.q_norm.weight,
                self.q_norm.eps,
                traditional=self.rope.traditional,
                base=self.rope.base,
                scale=self.rope.scale,
                offset=offset_pos,
            )
            keys = mx.fast.rope_rms_norm(
                keys.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3),
                self.rope.dims,
                self.k_norm.weight,
                self.k_norm.eps,
                traditional=self.rope.traditional,
                base=self.rope.base,
                scale=self.rope.scale,
                offset=offset_pos,
            )
            values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.q_norm(queries.reshape(B, L, self.n_heads, -1)).transpose(
                0, 2, 1, 3
            )
            keys = self.k_norm(keys.reshape(B, L, self.n_kv_heads, -1)).transpose(
                0, 2, 1, 3
            )
            values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
            if cache is not None:
                queries = self.rope(queries, offset=cache.offset)
                keys = self.rope(keys, offset=cache.offset)
                keys, values = cache.update_and_fetch(keys, values)
            else:
                queries = self.rope(queries)
                keys = self.rope(keys)
"""


# Migration for already-patched installs: the wrap-fallback gate added
# 2026-10-05 (A8). Files patched before it carry the gate without the two
# wrapper conditions; upgrade them in place (idempotent).
GATE_OLD = (
    '            and queries.dtype == mx.bfloat16\n'
    '            and hasattr(mx.fast, "rope_rms_norm")\n'
    '        ):'
)
GATE_NEW = (
    '            and queries.dtype == mx.bfloat16\n'
    '            and hasattr(mx.fast, "rope_rms_norm")\n'
    '            and getattr(self.rope, "dims", None) is not None\n'
    '            and not hasattr(self.rope, "_original")\n'
    '        ):'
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
                    # _DIR_BASE_FLAGS retains O_DIRECTORY | O_NONBLOCK | O_CLOEXEC.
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
    # Match sibling patchers (#1337, #1345, #1349) and apply-mlx-lm-patches.sh:
    # follow caller-supplied venv root symlinks (and macOS /tmp -> /private/tmp,
    # /var -> /private/var), while enforcing O_NOFOLLOW at every hop beneath the
    # venv root.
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
        first_hop_refusal: str | None = None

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
        if first_hop_refusal is not None:
            raise SystemExit(first_hop_refusal)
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
    if not isinstance(path, str) or not path or "\x00" in path:
        raise SystemExit(f"invalid path: {path!r}")
    label = display_path if display_path is not None else path
    if path.endswith("/"):
        raise SystemExit(f"{label}: not a regular file")
    if max_bytes < 0:
        raise SystemExit(f"{label}: invalid max_bytes: {max_bytes}")
    flags = os.O_RDONLY
    for flag_name in ("O_NONBLOCK", "O_NOFOLLOW", "O_CLOEXEC", "O_NOCTTY"):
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
        candidate = f".qwen3-rope-norm.{os.getpid()}.{secrets.token_hex(8)}.tmp"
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


def _has_top_level_os_import(tree: ast.Module) -> bool:
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                if (
                    alias.name == "os"
                    and (alias.asname is None or alias.asname == "os")
                ) or (
                    alias.name.startswith("os.")
                    and alias.asname is None
                ):
                    return True
    return False


def _has_unique_line_match(text: str, needle: str) -> bool:
    if text.count(needle) != 1:
        return False
    pos = text.find(needle)
    if pos > 0 and text[pos - 1] != "\n":
        return False
    end = pos + len(needle)
    if not needle.endswith("\n") and end < len(text) and text[end] != "\n":
        return False
    return True


def patch_qwen3_source(text: str, q_path: str) -> tuple[str, str | None]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(f"{q_path}: invalid Python syntax: {exc}") from exc

    if MARKER in text:
        if _has_unique_line_match(text, GATE_NEW) and GATE_OLD not in text:
            if not _has_top_level_os_import(tree):
                raise SystemExit(
                    f"{q_path}: patched file missing top-level import os"
                )
            return "already_patched", None
        if _has_unique_line_match(text, GATE_OLD) and GATE_NEW not in text:
            upgraded = text.replace(GATE_OLD, GATE_NEW, 1)
            try:
                upgraded_tree = ast.parse(upgraded)
            except (SyntaxError, ValueError) as exc:
                raise SystemExit(
                    f"{q_path}: upgraded output failed syntax check: {exc}"
                ) from exc
            if not _has_top_level_os_import(upgraded_tree):
                raise SystemExit(
                    f"{q_path}: upgraded output missing top-level import os"
                )
            return "upgraded", upgraded
        raise SystemExit(
            "patched qwen3.py without the expected fused gate; refusing to "
            "upgrade " + q_path
        )

    updated = text
    if not _has_top_level_os_import(tree):
        if not _has_unique_line_match(updated, IMPORT_OLD):
            raise SystemExit(
                "unrecognized import block in " + q_path + "; refusing to patch"
            )
        updated = updated.replace(IMPORT_OLD, IMPORT_NEW, 1)

    if not _has_unique_line_match(updated, NORM_OLD):
        raise SystemExit(
            "unrecognized attention block in " + q_path + "; refusing to patch"
        )
    patched = updated.replace(NORM_OLD, NORM_NEW, 1)
    try:
        patched_tree = ast.parse(patched)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(
            f"{q_path}: patched output failed syntax check: {exc}"
        ) from exc
    if not _has_top_level_os_import(patched_tree):
        raise SystemExit(
            f"{q_path}: patched output missing top-level import os"
        )
    return "patched", patched


def patch_file(
    path: str | os.PathLike[str], old: str, new: str, marker: str
) -> None:
    try:
        raw_path = os.fspath(path)
    except TypeError as exc:
        raise SystemExit(f"invalid file path: {path!r}") from exc
    if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
        raise SystemExit(f"invalid file path: {raw_path!r}")
    if raw_path.endswith("/"):
        raise SystemExit(f"{raw_path}: not a regular file")
    parent, base = os.path.split(raw_path)
    if not base or base in (".", ".."):
        raise SystemExit(f"{raw_path}: not a regular file")
    parent_dir = parent or "."
    try:
        dir_fd = _open_dir_fd_at(
            None, parent_dir, follow_symlinks=True, allow_search_only=True
        )
    except OSError as exc:
        raise SystemExit(
            f"{raw_path}: cannot open parent directory: {exc}"
        ) from exc
    try:
        text = _read_regular_text(base, dir_fd=dir_fd, display_path=raw_path)
        if marker and marker in text:
            print("already patched:", raw_path)
            return
        if not old or text.count(old) != 1:
            raise SystemExit(
                "unrecognized content in " + raw_path + "; refusing to patch"
            )
        _write_text_atomic_at(
            dir_fd, base, text.replace(old, new, 1), display_path=raw_path
        )
        print("patched:", raw_path)
    finally:
        _close_fd(dir_fd)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) == 1 and args[0] in ("-h", "--help"):
        print("usage: patch-mlx-lm-qwen3-rope-norm.py [venv]")
        return 0
    if len(args) > 1:
        raise SystemExit("usage: patch-mlx-lm-qwen3-rope-norm.py [venv]")
    venv = args[0] if args else "."
    models_fd, models_display = _open_models_dir(venv)
    try:
        q = os.path.join(models_display, "qwen3.py")
        text = _read_regular_text("qwen3.py", dir_fd=models_fd, display_path=q)
        status, updated = patch_qwen3_source(text, q)
        if status == "already_patched":
            print("already patched:", q)
            return 0
        if updated is None:
            raise SystemExit(f"{q}: internal error: no patched text")
        _write_text_atomic_at(models_fd, "qwen3.py", updated, display_path=q)
        if status == "upgraded":
            print("upgraded wrap-fallback gate:", q)
        else:
            print("patched:", q)
        return 0
    finally:
        _close_fd(models_fd)


if __name__ == "__main__":
    raise SystemExit(main())
