#!/usr/bin/env python3
"""Skip trivially all-valid batch SSM masks (serve-path GDN prefill fallback fix).

Root cause (QualityPrefill/QualityPrefill2, receipts/2026-10-02-quality-prefill):
the assistant shim's speech-yield gate pins generation to the mlx-lm
BatchGenerator route. Its PromptProcessingBatch merges fresh per-sequence
caches through ArraysCache.merge, which sets left_padding = mx.array([0]*B) on
the batch ArraysCache even when nothing is padded. ArraysCache.make_mask then
returns a REAL all-True (B, S) validity mask for every SSM layer, and that mask
rides into mx.fast.gated_delta_update, failing the backend's maskless gate for
the fused coopmat GDN prefill kernel (primitives.cpp: gdn_coopmat requires
!has_mask) and forcing the two-pass scan fallback (~11x slower per layer, 42%
of serve-path GPU time on the 27B).

The all-True mask is arithmetically a no-op: the model applies it to qkv as an
identity where-select, and the gated-delta update treats every token as valid.
So make_mask returns None when every host-known left_padding is <= 0 AND
lengths is unset (no right padding happened): the mask is pos >= left_padding,
all True for pos >= 0. advance(N) lowers left_padding by N every step, so an
unpadded batch reads 0 only before its first token and negative after; a
zeros-only test missed every decode step (2026-10-07, B=4 BatchGenerator: 18
GDN fallbacks and host joins per step). Genuinely padded batches keep the real
mask and the masked fallback path. The host knowledge rides a Python
left_padding_list that mirrors the mx array at every mutation site; foreign
state restores leave the mirror unset, which disables the guard (old behavior,
safe default).

Idempotent for mlx-lm 0.31.3 venvs and the 0.32 line. Kill switch at runtime:
MLX_OMARCHY_SSM_MASKLESS=0 (read once at import). Usage:
python3 patch-mlx-lm-ssm-maskless.py /path/to/venv
"""
from __future__ import annotations

import ast
import errno
import os
import re
import secrets
import stat
import sys

MARKER = "MLX_OMARCHY_SSM_MASKLESS"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32
_LINE_RE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+")

IMPORT_OLD = "import copy\nfrom collections import deque"
IMPORT_NEW = "import copy\nimport os\nfrom collections import deque"

FLAG_BLOCK = """# A batch ArraysCache with no padded row carries left_padding <= 0 (0 at
# merge, lowered by advance) and no lengths; its make_mask is then an all-True
# validity mask. Consumers apply it
# as identity (qkv zeroing skips nothing; the gated-delta update treats every
# token as valid), so returning None is arithmetic-preserving and lets the
# maskless fast kernels (fused GDN decode and coopmat prefill) run on the
# batched serve path. Genuinely padded batches keep the real mask.
# MLX_OMARCHY_SSM_MASKLESS=0 restores the masked behavior.
_SSM_MASKLESS_UNPADDED = os.environ.get("MLX_OMARCHY_SSM_MASKLESS", "1") != "0"


class ArraysCache(_BaseCache):
    # Assigning left_padding clears the host mirror, so a write from outside the
    # class (or a foreign state restore) leaves the guard off instead of reading
    # a stale mirror. In-class sites read the mirror before they assign and
    # rebuild it right after.
    @property
    def left_padding(self):
        return self._left_padding

    @left_padding.setter
    def left_padding(self, value):
        self._left_padding = value
        self.left_padding_list = None
"""

PROPERTY_ANCHOR = "class ArraysCache(_BaseCache):\n"
PROPERTY_BLOCK = FLAG_BLOCK[FLAG_BLOCK.index(PROPERTY_ANCHOR):]

GUARD_0313 = """    def make_mask(self, N: int):
        if (
            _SSM_MASKLESS_UNPADDED
            and self.left_padding is not None
            and self.lengths is None
            and self.left_padding_list is not None
            and all(p <= 0 for p in self.left_padding_list)
        ):
            return None
        if self.left_padding is not None:
            pos = mx.arange(N)
            return pos >= self.left_padding[:, None]
"""

GUARD_032 = """    def make_mask(self, N: int):
        if (
            _SSM_MASKLESS_UNPADDED
            and self.left_padding is not None
            and self.lengths is None
            and self.left_padding_list is not None
            and all(p <= 0 for p in self.left_padding_list)
        ):
            return None
        pos = mx.arange(N)
        mask = None
"""

INIT_0313_OLD = """    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance.left_padding = None
        instance.lengths = None
        return instance

    def __init__(self, size, left_padding: Optional[List[int]] = None):
        self.cache = [None] * size
        if left_padding:
            self.left_padding = mx.array(left_padding)
"""
INIT_0313_NEW = """    def __new__(cls, *args, **kwargs):
        instance = super().__new__(cls)
        instance.left_padding = None
        instance.lengths = None
        instance.left_padding_list = None
        return instance

    def __init__(self, size, left_padding: Optional[List[int]] = None):
        self.cache = [None] * size
        if left_padding:
            self.left_padding = mx.array(left_padding)
            self.left_padding_list = list(left_padding)
"""

INIT_032_OLD = """    def __init__(self, size, left_padding: Optional[List[int]] = None):
        self.cache = [None] * size
        self.left_padding = mx.array(left_padding) if left_padding else None
        self.lengths = None
"""
INIT_032_NEW = """    def __init__(self, size, left_padding: Optional[List[int]] = None):
        self.cache = [None] * size
        self.left_padding = mx.array(left_padding) if left_padding else None
        self.lengths = None
        self.left_padding_list = list(left_padding) if left_padding else None
"""

# 0.32's state setter round-trips left_padding as an mx array; reset the
# mirror so a foreign state restore disables the guard (safe default).
STATE_032_OLD = """    @state.setter
    def state(self, v):
        self.cache, self.left_padding, self.lengths = v
"""
STATE_032_NEW = """    @state.setter
    def state(self, v):
        self.cache, self.left_padding, self.lengths = v
        self.left_padding_list = None
"""

FILTER_OLD = """        if self.left_padding is not None:
            self.left_padding = self.left_padding[batch_indices]
        if self.lengths is not None:
            self.lengths = self.lengths[batch_indices]
"""
FILTER_NEW_PREV = """        if self.left_padding is not None:
            self.left_padding = self.left_padding[batch_indices]
            if self.left_padding_list is not None:
                self.left_padding_list = [
                    self.left_padding_list[i] for i in batch_indices
                ]
        if self.lengths is not None:
            self.lengths = self.lengths[batch_indices]
"""
FILTER_NEW = """        if self.left_padding is not None:
            mirror = self.left_padding_list
            self.left_padding = self.left_padding[batch_indices]
            if mirror is not None:
                self.left_padding_list = [mirror[i] for i in batch_indices]
        if self.lengths is not None:
            self.lengths = self.lengths[batch_indices]
"""

EXTEND_OLD = """        self.cache = [cat(c, o) for c, o in zip(self.cache, other.cache)]
        self.left_padding = cat(self.left_padding, other.left_padding)
        self.lengths = cat(self.lengths, other.lengths)
"""
# Batch sizes and mirrors are read before the cats: after them batch_size is
# already a + b. A side without left_padding contributes the zeros cat
# creates; a side with an array but no mirror (a state restore) is unknown, so
# the result is unknown and the guard stays off.
EXTEND_NEW = """        a_n, b_n = self.batch_size, other.batch_size
        a_lp, b_lp = self.left_padding, other.left_padding
        a_list, b_list = self.left_padding_list, other.left_padding_list
        self.cache = [cat(c, o) for c, o in zip(self.cache, other.cache)]
        self.left_padding = cat(a_lp, b_lp)
        a_side = [0] * a_n if a_lp is None else a_list
        b_side = [0] * b_n if b_lp is None else b_list
        self.left_padding_list = (
            None
            if self.left_padding is None or a_side is None or b_side is None
            else a_side + b_side
        )
        self.lengths = cat(self.lengths, other.lengths)
"""
# EXTEND_NEW as shipped before 2026-10-07 (mirror built after the cats).
EXTEND_NEW_OLD = """        self.cache = [cat(c, o) for c, o in zip(self.cache, other.cache)]
        self.left_padding = cat(self.left_padding, other.left_padding)
        if self.left_padding is not None or other.left_padding is not None:
            a_list = (
                self.left_padding_list
                if self.left_padding_list is not None
                else [0] * self.batch_size
            )
            b_list = (
                other.left_padding_list
                if other.left_padding_list is not None
                else [0] * other.batch_size
            )
            self.left_padding_list = a_list + b_list
        else:
            self.left_padding_list = None
        self.lengths = cat(self.lengths, other.lengths)
"""

FINALIZE_ADVANCE_OLD = """    def finalize(self):
        self.lengths = None
        self.left_padding = None

    def advance(self, N):
        if self.lengths is not None:
            self.lengths -= N
        if self.left_padding is not None:
            self.left_padding -= N
"""
FINALIZE_ADVANCE_NEW_PREV = """    def finalize(self):
        self.lengths = None
        self.left_padding = None
        self.left_padding_list = None

    def advance(self, N):
        if self.lengths is not None:
            self.lengths -= N
        if self.left_padding is not None:
            self.left_padding -= N
            if self.left_padding_list is not None:
                self.left_padding_list = [p - N for p in self.left_padding_list]
"""
FINALIZE_ADVANCE_NEW = """    def finalize(self):
        self.lengths = None
        self.left_padding = None
        self.left_padding_list = None

    def advance(self, N):
        if self.lengths is not None:
            self.lengths -= N
        if self.left_padding is not None:
            mirror = self.left_padding_list
            self.left_padding -= N
            if mirror is not None:
                self.left_padding_list = [p - N for p in mirror]
"""

MERGE_OLD = """        if all(c.empty() for c in caches):
            cache.left_padding = mx.array([0] * B)
            return cache
"""
MERGE_NEW = """        if all(c.empty() for c in caches):
            cache.left_padding = mx.array([0] * B)
            cache.left_padding_list = [0] * B
            return cache
"""

MAKE_MASK_0313_OLD = """    def make_mask(self, N: int):
        if self.left_padding is not None:
            pos = mx.arange(N)
            return pos >= self.left_padding[:, None]
"""
MAKE_MASK_032_OLD = """    def make_mask(self, N: int):
        pos = mx.arange(N)
        mask = None
"""

# Trees patched before 2026-10-07 carry an older guard (zeros only, or max(),
# which raises on an empty mirror) and the extend mirror built after the cats;
# upgrade them in place.
GUARD_NEW = "            and all(p <= 0 for p in self.left_padding_list)\n"
UPGRADES = [
    ("            and not any(self.left_padding_list)\n", GUARD_NEW),
    ("            and max(self.left_padding_list) <= 0\n", GUARD_NEW),
    (EXTEND_NEW_OLD, EXTEND_NEW),
    (FILTER_NEW_PREV, FILTER_NEW),
    (FINALIZE_ADVANCE_NEW_PREV, FINALIZE_ADVANCE_NEW),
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
    # Verify directory search (+x) permission so read-only (0o400) and
    # inaccessible O_PATH (0o000) hops fail at the hop boundary instead of
    # succeeding here and misreporting a later child lookup.
    try:
        os.stat(".", dir_fd=fd)
    except BaseException:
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
    except OSError:
        return None, refusal, None


def _open_models_dir(venv: str) -> tuple[int, str]:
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
        candidate = f".ssm-maskless.{os.getpid()}.{secrets.token_hex(8)}.tmp"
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


def _split_python_lines(text: str) -> list[str]:
    """Split text using Python's AST line endings (\\r\\n, \\r, \\n only)."""
    return _LINE_RE.findall(text)


def _find_arrays_cache_class(
    tree: ast.Module, q_path: str, action: str
) -> ast.ClassDef:
    matches = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ArraysCache"
    ]
    if not matches:
        raise SystemExit(
            f"ArraysCache not found in {q_path}; refusing to {action}"
        )
    if len(matches) != 1:
        raise SystemExit(
            f"ambiguous ArraysCache in {q_path}; refusing to {action}"
        )
    cls_node = matches[0]
    if cls_node.end_lineno is None:
        raise SystemExit(
            f"cannot determine ArraysCache bounds in {q_path}; refusing to {action}"
        )
    return cls_node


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


def patch_cache_source(text: str, q_path: str) -> tuple[str, str | None]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(f"{q_path}: invalid Python syntax: {exc}") from exc

    if MARKER in text:
        # ArraysCache only: BatchKVCache (kv-maskless) carries a guard line of
        # the same text.
        cls_node = _find_arrays_cache_class(tree, q_path, "upgrade")
        lines = _split_python_lines(text)
        start_idx = cls_node.lineno - 1
        end_idx = cls_node.end_lineno
        assert end_idx is not None
        prefix = "".join(lines[:start_idx])
        body = "".join(lines[start_idx:end_idx])
        suffix = "".join(lines[end_idx:])
        for old, new in UPGRADES:
            body = body.replace(old, new)
        has_left_padding_method = any(
            isinstance(stmt, ast.FunctionDef) and stmt.name == "left_padding"
            for stmt in cls_node.body
        )
        if not has_left_padding_method:
            if not _has_unique_line_match(body, PROPERTY_ANCHOR):
                raise SystemExit(
                    f"unrecognized ArraysCache header in {q_path}; refusing to upgrade"
                )
            body = body.replace(PROPERTY_ANCHOR, PROPERTY_BLOCK, 1)
        upgraded = prefix + body + suffix
        if upgraded != text:
            try:
                ast.parse(upgraded)
            except (SyntaxError, ValueError) as exc:
                raise SystemExit(
                    f"{q_path}: upgraded output failed syntax check: {exc}"
                ) from exc
            return "upgraded", upgraded
        return "already_patched", None

    mismatch = (
        "unrecognized content in "
        + q_path
        + "; refusing to patch (mlx-lm version mismatch?)"
    )
    has_032 = MAKE_MASK_032_OLD in text
    has_0313 = MAKE_MASK_0313_OLD in text
    if has_032 and has_0313:
        raise SystemExit(mismatch)
    is_032 = has_032

    arrays_classes = [
        node
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "ArraysCache"
    ]
    if len(arrays_classes) != 1 or arrays_classes[0].end_lineno is None:
        raise SystemExit(mismatch)
    cls_node = arrays_classes[0]
    lines = _split_python_lines(text)
    start_idx = cls_node.lineno - 1
    end_idx = cls_node.end_lineno
    assert end_idx is not None
    prefix = "".join(lines[:start_idx])
    body = "".join(lines[start_idx:end_idx])
    suffix = "".join(lines[end_idx:])

    if not _has_unique_line_match(prefix, IMPORT_OLD) or text.count(IMPORT_OLD) != 1:
        raise SystemExit(mismatch)
    prefix = prefix.replace(IMPORT_OLD, IMPORT_NEW, 1)

    class_pairs = [
        ("class ArraysCache(_BaseCache):", FLAG_BLOCK),
        (
            INIT_032_OLD if is_032 else INIT_0313_OLD,
            INIT_032_NEW if is_032 else INIT_0313_NEW,
        ),
        (FILTER_OLD, FILTER_NEW),
        (EXTEND_OLD, EXTEND_NEW),
        (FINALIZE_ADVANCE_OLD, FINALIZE_ADVANCE_NEW),
        (MERGE_OLD, MERGE_NEW),
        (
            MAKE_MASK_032_OLD if is_032 else MAKE_MASK_0313_OLD,
            GUARD_032 if is_032 else GUARD_0313,
        ),
    ]
    if is_032:
        class_pairs.append((STATE_032_OLD, STATE_032_NEW))

    for old, new in class_pairs:
        if not _has_unique_line_match(body, old) or text.count(old) != 1:
            raise SystemExit(mismatch)
        body = body.replace(old, new, 1)

    patched = prefix + body + suffix
    try:
        ast.parse(patched)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(
            f"{q_path}: patched output failed syntax check: {exc}"
        ) from exc
    return ("patched_032" if is_032 else "patched_0313"), patched


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) == 1 and args[0] in ("-h", "--help"):
        print("usage: patch-mlx-lm-ssm-maskless.py [venv]")
        return 0
    if len(args) > 1:
        raise SystemExit("usage: patch-mlx-lm-ssm-maskless.py [venv]")
    venv = args[0] if args else "."
    models_fd, models_display = _open_models_dir(venv)
    try:
        q = os.path.join(models_display, "cache.py")
        text = _read_regular_text("cache.py", dir_fd=models_fd, display_path=q)
        status, updated = patch_cache_source(text, q)
        if status == "already_patched":
            print("already patched:", q)
            return 0
        if updated is None:
            raise SystemExit(f"{q}: internal error: no patched text")
        _write_text_atomic_at(models_fd, "cache.py", updated, display_path=q)
        if status == "upgraded":
            print("upgraded:", q)
        elif status == "patched_032":
            print("patched:", q, "(mlx-lm 0.32 line)")
        else:
            print("patched:", q, "(mlx-lm 0.31.3)")
        return 0
    finally:
        _close_fd(models_fd)


if __name__ == "__main__":
    raise SystemExit(main())
