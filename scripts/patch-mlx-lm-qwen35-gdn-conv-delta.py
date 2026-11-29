#!/usr/bin/env python3
"""Route the Qwen3.5 / Qwen3.8 GDN decode step to mx.fast.gdn_conv_delta_update
(conv, SiLU, q/k norm and the gated-delta step as one dispatch).

Idempotent patch for mlx-lm 0.31.3 venvs, mirroring
patch-mlx-lm-qwen35-gdn-conv.py. The new branch runs when
MLX_OMARCHY_GDN_CONV_DELTA is 1 (conv + delta) or 2 (the gated norm folded in too), or when the
variable is unset and the backend's per-chip default says so (omarchy::gdn_conv_delta_norm_default_part, read
through the C ABI mlx_omarchy_gdn_conv_delta_default: 0 = the stock route, 1 = conv + delta, 2 = conv + delta and the
gated norm). A wheel without that symbol keeps the stock route. The branch also needs the attribute to exist on
mx.fast, and the step to be a plain bf16 decode (T == 1, no mask, no cache lengths, an existing recurrent state, no
tensor sharding, GPU default device). Every other case takes the composed path unchanged, and so does the op itself
wherever it cannot fuse. Apply it after the conv, norm and raw-gates patches: its anchor exists with or without them.
Usage: python3 patch-mlx-lm-qwen35-gdn-conv-delta.py [/path/to/venv]
"""
from __future__ import annotations

import ast
from collections.abc import Iterable
import errno
import os
import secrets
import stat
import sys

MARKER = "_GDN_CONV_DELTA_DEFAULT"
TARGET_FILENAME = "qwen3_5.py"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32

# The per-chip default lives in the backend (omarchy::gdn_conv_delta_norm_default_part): the C ABI answers with the mode for this device,
# 0 = the stock route, 1 = conv + delta fused, 2 = conv + delta + gated norm fused. A wheel without the symbol keeps the stock route.
RESOLVER = '''

def _gdn_conv_delta_default_mode():
    """The mode the fused GatedDelta op runs in when MLX_OMARCHY_GDN_CONV_DELTA is unset: "0", "1" or "2"."""
    try:
        import ctypes

        import mlx.core as mx

        base = os.path.dirname(mx.__file__)
        for candidate in (os.path.join(base, "lib", "libmlx.so"), mx.__file__):
            try:
                lib = ctypes.CDLL(candidate)
                lib.mlx_omarchy_gdn_conv_delta_default.restype = ctypes.c_int
                mode = int(lib.mlx_omarchy_gdn_conv_delta_default())
                return {0: "0", 1: "1", 2: "2"}.get(mode, "0")
            except (OSError, AttributeError):
                continue
    except Exception:
        pass
    return "0"


_GDN_CONV_DELTA_DEFAULT = _gdn_conv_delta_default_mode()
'''

IMPORT_OLD = "from dataclasses import dataclass, field\n"
IMPORT_NEW = "import os\nfrom dataclasses import dataclass, field\n" + RESOLVER
# The import block an earlier version of this patch wrote: an upgrade has to add the resolver there.
IMPORT_PATCHED_OLD = "import os\nfrom dataclasses import dataclass, field\n"

BRANCH_ANCHOR = """        if mask is not None:
            qkv = mx.where(mask[..., None], qkv, 0)
"""

BRANCH_BODY = """        gdn_fuse = os.environ.get("MLX_OMARCHY_GDN_CONV_DELTA") or _GDN_CONV_DELTA_DEFAULT
        if (
            gdn_fuse in ("1", "2")
            and mask is None
            and S == 1
            and cache is not None
            and cache.lengths is None
            and cache[1] is not None
            and qkv.dtype == mx.bfloat16
            and self.sharding_group is None
            and mx.default_device() == mx.gpu
            and hasattr(mx.fast, "gdn_conv_delta_update")
        ):
            inv_scale = self.head_k_dim**-0.5
            out, state, new_conv_state = mx.fast.gdn_conv_delta_update(
                conv_state,
                qkv,
                self.conv1d.weight,
                a,
                b,
                self.A_log,
                self.dt_bias,
                cache[1],
                self.key_dim,
                inv_scale**2,
                inv_scale,
                1e-6,
                *((z, self.norm.weight, self.norm.eps) if gdn_fuse == "2" else ()),
            )
            cache[0] = new_conv_state
            cache[1] = state
            cache.advance(S)
            if gdn_fuse != "2":
                out = self.norm(out, z)
            return self.out_proj(out.reshape(B, S, -1))
"""

# The branch an earlier version of this patch wrote: an upgrade replaces it with the one above.
BRANCH_PATCHED_OLD = """        gdn_fuse = os.environ.get("MLX_OMARCHY_GDN_CONV_DELTA")
        if (
            gdn_fuse in ("1", "2")
            and mask is None
            and S == 1
            and cache is not None
            and cache.lengths is None
            and cache[1] is not None
            and qkv.dtype == mx.bfloat16
            and self.sharding_group is None
            and mx.default_device() == mx.gpu
            and hasattr(mx.fast, "gdn_conv_delta_update")
        ):
            inv_scale = self.head_k_dim**-0.5
            out, state, new_conv_state = mx.fast.gdn_conv_delta_update(
                conv_state,
                qkv,
                self.conv1d.weight,
                a,
                b,
                self.A_log,
                self.dt_bias,
                cache[1],
                self.key_dim,
                inv_scale**2,
                inv_scale,
                1e-6,
                *((z, self.norm.weight, self.norm.eps) if gdn_fuse == "2" else ()),
            )
            cache[0] = new_conv_state
            cache[1] = state
            cache.advance(S)
            if gdn_fuse != "2":
                out = self.norm(out, z)
            return self.out_proj(out.reshape(B, S, -1))
"""

BRANCH_NEW = BRANCH_BODY + BRANCH_ANCHOR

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
    if name == "python3":
        return (0, (3,), name)
    if name.startswith("python3."):
        suffix = name[len("python3.") :]
        parts: list[int] = [3]
        for part in suffix.split("."):
            if not (part.isascii() and part.isdigit()):
                return (1, (), name)
            parts.append(int(part))
        return (0, tuple(parts), name)
    return (1, (), name)


def _is_symlink_at(parent_fd: int, name: str) -> bool:
    try:
        return stat.S_ISLNK(os.lstat(name, dir_fd=parent_fd).st_mode)
    except OSError:
        return False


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
                    except OSError as alt_exc:
                        if alt_exc.errno in (
                            errno.ENOENT,
                            errno.ELOOP,
                            errno.ENOTDIR,
                        ):
                            raise alt_exc from exc
        if fd is None:
            raise

    # Verify searchability on the opened directory descriptor (O_PATH succeeds
    # on mode-000 directories and O_RDONLY succeeds on mode-400 directories).
    try:
        os.lstat(".", dir_fd=fd)
    except BaseException:
        _close_fd(fd)
        raise
    return fd


def _classify_dir_open_error(
    parent_fd: int, name: str, display_path: str, exc: OSError
) -> tuple[str | None, bool]:
    if exc.errno == errno.ENOENT:
        return None, False
    if exc.errno == errno.ELOOP:
        return f"{display_path}: refusing to traverse symlink", True
    if exc.errno == errno.ENOTDIR:
        if _is_symlink_at(parent_fd, name):
            return f"{display_path}: refusing to traverse symlink", True
        return f"{display_path}: not a directory", False
    return f"cannot open {display_path}: {exc}", False


def _walk_candidate_hops(
    lib_fd: int, lib_display: str, py_name: str
) -> tuple[int | None, str | None, str | None, bool]:
    cur_fd = lib_fd
    owned = False
    cur_display = lib_display
    try:
        for hop in (py_name, "site-packages", "mlx_lm", "models"):
            cur_display = os.path.join(cur_display, hop)
            try:
                next_fd = _open_dir_fd_at(
                    cur_fd,
                    hop,
                    follow_symlinks=False,
                    allow_search_only=True,
                )
            except OSError as exc:
                refusal, is_symlink = _classify_dir_open_error(
                    cur_fd, hop, cur_display, exc
                )
                return None, None, refusal, is_symlink
            if owned:
                _close_fd(cur_fd)
                owned = False
            cur_fd = next_fd
            owned = True
        result_fd = cur_fd
        owned = False
        return result_fd, cur_display, None, False
    finally:
        if owned:
            _close_fd(cur_fd)


def _open_models_dir(venv: str) -> tuple[int, str]:
    if not isinstance(venv, str) or not venv or "\x00" in venv:
        raise SystemExit(f"invalid venv path: {venv!r}")
    venv_display = _normalize_venv_display(venv)
    # Follow symlinks on the caller-supplied venv root (staying compatible with
    # apply-mlx-lm-patches.sh and macOS /tmp -> /private/tmp, /var -> /private/var),
    # while enforcing O_NOFOLLOW at every hop beneath the venv root.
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
        # descriptors do not support directory enumeration.
        try:
            lib_fd = _open_dir_fd_at(
                venv_fd, "lib", follow_symlinks=False, allow_search_only=False
            )
        except OSError as exc:
            refusal, _is_symlink = _classify_dir_open_error(
                venv_fd, "lib", lib_display, exc
            )
            if refusal is None:
                raise SystemExit("mlx_lm/models not found under " + venv) from exc
            raise SystemExit(refusal) from exc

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
            models_fd, models_display, refusal, is_symlink = _walk_candidate_hops(
                lib_fd, lib_display, py_name
            )
            if models_fd is not None and models_display is not None:
                return models_fd, models_display
            if refusal is not None:
                if is_symlink:
                    if first_symlink_refusal is None:
                        first_symlink_refusal = refusal
                elif first_hop_refusal is None:
                    first_hop_refusal = refusal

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
        candidate = f".gdn-conv-delta.{os.getpid()}.{secrets.token_hex(8)}.tmp"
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


def patch_qwen35_source(text: str, path: str) -> str | None:
    if MARKER in text:
        return None
    try:
        ast.parse(text)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(f"{path}: invalid Python syntax: {exc}") from exc

    if "gdn_conv_delta_update" in text:
        # A file an earlier version of this patch wrote: replace its import block and its branch.
        pairs = (
            (IMPORT_PATCHED_OLD, IMPORT_NEW),
            (BRANCH_PATCHED_OLD, BRANCH_NEW),
        )
    else:
        pairs = ((IMPORT_OLD, IMPORT_NEW), (BRANCH_ANCHOR, BRANCH_NEW))

    updated = text
    for old, new in pairs:
        if not _has_unique_line_match(updated, old):
            raise SystemExit(
                "unrecognized content in " + path + "; refusing to patch"
            )
        updated = updated.replace(old, new, 1)

    try:
        ast.parse(updated)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(
            f"{path}: patched output failed syntax check: {exc}"
        ) from exc
    return updated


def patch_file(
    path: str | os.PathLike[str],
    pairs: Iterable[tuple[str, str]],
    marker: str,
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
        pair_list = list(pairs)
        if not pair_list:
            raise SystemExit(
                "unrecognized content in " + raw_path + "; refusing to patch"
            )
        updated = text
        for old, new in pair_list:
            if not old or updated.count(old) != 1:
                raise SystemExit(
                    "unrecognized content in " + raw_path + "; refusing to patch"
                )
            updated = updated.replace(old, new, 1)
        if updated == text:
            print("already patched:", raw_path)
            return
        _write_text_atomic_at(
            dir_fd, base, updated, display_path=raw_path
        )
        print("patched:", raw_path)
    finally:
        _close_fd(dir_fd)


def main(argv: list[str] | None = None) -> int:
    raw_argv = sys.argv if argv is None else list(argv)
    args = raw_argv[1:]
    if len(args) == 1 and args[0] in ("-h", "--help"):
        print("usage: patch-mlx-lm-qwen35-gdn-conv-delta.py [/path/to/venv]")
        return 0
    if len(args) > 1:
        raise SystemExit(
            "usage: patch-mlx-lm-qwen35-gdn-conv-delta.py [/path/to/venv]"
        )
    venv = args[0] if args else "."
    models_fd, models_display = _open_models_dir(venv)
    try:
        q_path = os.path.join(models_display, TARGET_FILENAME)
        text = _read_regular_text(
            TARGET_FILENAME, dir_fd=models_fd, display_path=q_path
        )
        updated = patch_qwen35_source(text, q_path)
        if updated is None:
            print("already patched:", q_path)
            return 0
        _write_text_atomic_at(
            models_fd, TARGET_FILENAME, updated, display_path=q_path
        )
        print("patched:", q_path)
        return 0
    finally:
        _close_fd(models_fd)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
