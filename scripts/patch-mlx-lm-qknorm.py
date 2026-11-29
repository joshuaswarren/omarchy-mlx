#!/usr/bin/env python3
"""Fold the GDN q/k rms_norm_scaled pair into mx.fast.gdn_conv_update
(F4, the gdn_conv_decode.comp epilogue). Idempotent patch for mlx-lm
0.31.3 venvs and for the 0.32 line (patches/mlx-lm-0.32), mirroring
patch-mlx-lm-rope-norm.py. Site: GatedDeltaNet.
__call__ in qwen3_5.py (the only model file with the gdn_conv_update
fast branch).

The fused branch is gated on MLX_OMARCHY_GDN_QKNORM_FUSE (default ON
since the DecodeFuse4 combined land; kill switch =0 at any time) and on the
geometry the fused kernel requires (head_k_dim == 128, key_dim % 256 ==
0, B*C % 256 == 0); the backend refuses any remaining violation loudly.
Bit-exact: the epilogue reproduces the FastNormGatedBF16 mode-1
reduction tree and rounding sequence per 128-channel head-row of the
conv output. Usage: python3 patch-mlx-lm-qknorm.py [/path/to/venv]
"""
from __future__ import annotations

import ast
import contextlib
import errno
import os
import secrets
import stat
import sys
from collections.abc import Iterator

MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32
TARGET_FILENAME = "qwen3_5.py"
IMPORT_ANCHOR = "from dataclasses import dataclass, field\n"

_DIR_BASE_FLAGS = (
    getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_DIR_NOFOLLOW_BASE_FLAGS = _DIR_BASE_FLAGS | getattr(os, "O_NOFOLLOW", 0)
_DIR_NOFOLLOW_FLAGS = os.O_RDONLY | _DIR_NOFOLLOW_BASE_FLAGS

CONV_OLD = """        and hasattr(mx.fast, "gdn_conv_update")
        ):
            conv_out, new_state = mx.fast.gdn_conv_update(
                conv_state, qkv, self.conv1d.weight, activate=True
            )
            cache[0] = new_state
        else:
"""
CONV_NEW = """        and hasattr(mx.fast, "gdn_conv_update")
        ):
            # mlx-omarchy qk-norm patch (F4): fold the GDN q/k
            # rms_norm_scaled pair into the conv dispatch epilogue.
            # Kill switch: MLX_OMARCHY_GDN_QKNORM_FUSE=0 (or any gate
            # mismatch) runs the exact composed chain below.
            qknorm_fused = False
            if (
                os.environ.get("MLX_OMARCHY_GDN_QKNORM_FUSE", "1") == "1"
                and self.head_k_dim == 128
                and self.key_dim % 256 == 0
                and (qkv.shape[0] * qkv.shape[2]) % 256 == 0
            ):
                inv_scale_qk = self.head_k_dim**-0.5
                conv_out, new_state = mx.fast.gdn_conv_update(
                    conv_state,
                    qkv,
                    self.conv1d.weight,
                    activate=True,
                    qk_key_dim=self.key_dim,
                    qk_scale_q=inv_scale_qk * inv_scale_qk,
                    qk_scale_k=inv_scale_qk,
                    qk_eps={qk_eps},
                )
                qknorm_fused = True
            else:
                conv_out, new_state = mx.fast.gdn_conv_update(
                    conv_state, qkv, self.conv1d.weight, activate=True
                )
            cache[0] = new_state
        else:
            qknorm_fused = False
"""

NORM_OLD = """        state = cache[1] if cache else None
        inv_scale = k.shape[-1] ** -0.5
        if (
            q.dtype == mx.bfloat16
            and hasattr(mx.fast, "rms_norm_scaled")
        ):
"""
NORM_NEW = """        state = cache[1] if cache else None
        inv_scale = k.shape[-1] ** -0.5
        if qknorm_fused:
            pass  # q/k norms folded into the gdn_conv_update epilogue
        elif (
            q.dtype == mx.bfloat16
            and hasattr(mx.fast, "rms_norm_scaled")
        ):
"""

# mlx-lm 0.32 moved the pair into gated_delta.normalize_qk and scales its eps by
# inv_scale**2 (rms_norm adds eps to mean(x^2), the reference l2norm to sum(x^2)),
# so the fused epilogue must get that same eps.
NORM_OLD_032 = """        q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
"""
NORM_NEW_032 = """        if not qknorm_fused:  # else q/k norms are folded into the gdn_conv_update epilogue
            q, k = normalize_qk(q, k, inv_scale=self.head_k_dim**-0.5, eps=1e-6)
"""

MARKER = "MLX_OMARCHY_GDN_QKNORM_FUSE"


def _close_fd(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _normalize_venv_prefix(venv: str) -> str:
    stripped = venv.rstrip("/")
    return stripped if stripped else "/"


def _py_dir_sort_key(name: str) -> tuple[int, tuple[int, ...], str]:
    suffix = name[len("python") :]
    parts: list[int] = []
    for part in suffix.split("."):
        if not (part.isascii() and part.isdigit()):
            return (1, (), name)
        parts.append(int(part))
    return (0, tuple(parts), name)


def _open_root_dir(venv: str, venv_prefix: str) -> int:
    try:
        return os.open(venv_prefix, _DIR_NOFOLLOW_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            raise SystemExit("mlx_lm/models not found under " + venv) from exc
        if exc.errno == errno.ELOOP:
            raise SystemExit(f"{venv}: refusing to follow symlink") from exc
        if exc.errno == errno.ENOTDIR:
            try:
                st = os.lstat(venv_prefix)
            except OSError:
                st = None
            if st is not None and stat.S_ISLNK(st.st_mode):
                raise SystemExit(
                    f"{venv}: refusing to follow symlink"
                ) from exc
            raise SystemExit(f"{venv}: not a directory") from exc
        if exc.errno == errno.EACCES:
            for alt_name in ("O_SEARCH", "O_PATH"):
                alt_flag = getattr(os, alt_name, 0)
                if alt_flag:
                    try:
                        return os.open(
                            venv_prefix, alt_flag | _DIR_NOFOLLOW_BASE_FLAGS
                        )
                    except OSError:
                        pass
        raise SystemExit(f"{venv}: cannot open directory: {exc}") from exc


def _open_subdir(
    parent_fd: int,
    name: str,
    display_path: str,
    *,
    missing_ok: bool,
    allow_search_only: bool,
) -> int | None:
    try:
        return os.open(name, _DIR_NOFOLLOW_FLAGS, dir_fd=parent_fd)
    except OSError as exc:
        if exc.errno == errno.ENOENT and missing_ok:
            return None
        if exc.errno == errno.ELOOP:
            raise SystemExit(
                f"{display_path}: refusing to follow symlink"
            ) from exc
        if exc.errno == errno.ENOTDIR:
            try:
                st = os.lstat(name, dir_fd=parent_fd)
            except OSError:
                st = None
            if st is not None and stat.S_ISLNK(st.st_mode):
                raise SystemExit(
                    f"{display_path}: refusing to follow symlink"
                ) from exc
            raise SystemExit(f"{display_path}: not a directory") from exc
        if allow_search_only and exc.errno == errno.EACCES:
            for alt_name in ("O_SEARCH", "O_PATH"):
                alt_flag = getattr(os, alt_name, 0)
                if alt_flag:
                    try:
                        return os.open(
                            name,
                            alt_flag | _DIR_NOFOLLOW_BASE_FLAGS,
                            dir_fd=parent_fd,
                        )
                    except OSError:
                        pass
        raise SystemExit(
            f"{display_path}: cannot open directory: {exc}"
        ) from exc


def _walk_subdirs(
    start_fd: int, names: tuple[str, ...], base_display: str
) -> int | None:
    cur_fd = start_fd
    owned = False
    cur_display = base_display
    try:
        for name in names:
            cur_display = os.path.join(cur_display, name)
            next_fd = _open_subdir(
                cur_fd,
                name,
                cur_display,
                missing_ok=True,
                allow_search_only=True,
            )
            if owned:
                _close_fd(cur_fd)
                owned = False
            if next_fd is None:
                return None
            cur_fd = next_fd
            owned = True
        result = cur_fd
        owned = False
        return result
    finally:
        if owned:
            _close_fd(cur_fd)


def _read_regular_text(
    path: str,
    *,
    dir_fd: int | None = None,
    display_path: str | None = None,
    max_bytes: int = MAX_SOURCE_BYTES,
    missing_ok: bool = False,
) -> str | None:
    label = display_path if display_path is not None else path
    if not path or "\x00" in path:
        raise SystemExit(f"invalid path: {label!r}")
    flags = os.O_RDONLY
    for flag_name in ("O_NONBLOCK", "O_NOFOLLOW", "O_CLOEXEC", "O_NOCTTY"):
        flags |= getattr(os, flag_name, 0)
    try:
        fd = os.open(path, flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ENOENT and missing_ok:
            return None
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
        raise SystemExit(
            f"{display_path}: target file does not exist"
        ) from exc
    except OSError as exc:
        raise SystemExit(f"{display_path}: cannot stat target: {exc}") from exc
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
        candidate = f".qknorm.{os.getpid()}.{secrets.token_hex(8)}.tmp"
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


@contextlib.contextmanager
def _open_qwen3_5_target(venv: str) -> Iterator[tuple[int, str, str]]:
    if not isinstance(venv, str) or not venv or "\x00" in venv:
        raise SystemExit(f"invalid venv path: {venv!r}")
    venv_prefix = _normalize_venv_prefix(venv)
    models_fd: int | None = None
    found: tuple[str, str] | None = None
    first_missing_q: str | None = None
    try:
        venv_fd = _open_root_dir(venv, venv_prefix)
        try:
            lib_display = os.path.join(venv_prefix, "lib")
            lib_fd = _open_subdir(
                venv_fd,
                "lib",
                lib_display,
                missing_ok=True,
                allow_search_only=False,
            )
            if lib_fd is None:
                raise SystemExit("mlx_lm/models not found under " + venv)
            try:
                try:
                    entries = os.listdir(lib_fd)
                except OSError as exc:
                    raise SystemExit(
                        f"{lib_display}: cannot list directory: {exc}"
                    ) from exc
                py_names = sorted(
                    (name for name in entries if name.startswith("python3")),
                    key=_py_dir_sort_key,
                )
                for py_name in py_names:
                    q_path = os.path.join(
                        lib_display,
                        py_name,
                        "site-packages",
                        "mlx_lm",
                        "models",
                        TARGET_FILENAME,
                    )
                    cand_fd = _walk_subdirs(
                        lib_fd,
                        (py_name, "site-packages", "mlx_lm", "models"),
                        lib_display,
                    )
                    if cand_fd is None:
                        continue
                    try:
                        src = _read_regular_text(
                            TARGET_FILENAME,
                            dir_fd=cand_fd,
                            display_path=q_path,
                            missing_ok=True,
                        )
                    except BaseException:
                        _close_fd(cand_fd)
                        raise
                    if src is None:
                        if first_missing_q is None:
                            first_missing_q = q_path
                        _close_fd(cand_fd)
                        continue
                    models_fd = cand_fd
                    found = (q_path, src)
                    break
            finally:
                _close_fd(lib_fd)
        finally:
            _close_fd(venv_fd)

        if models_fd is None or found is None:
            if first_missing_q is not None:
                raise SystemExit(
                    f"{first_missing_q}: target file does not exist"
                )
            raise SystemExit("mlx_lm/models not found under " + venv)
        q_path, src = found
        yield models_fd, q_path, src
    finally:
        if models_fd is not None:
            _close_fd(models_fd)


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


def patch_qwen3_5_source(
    text: str, q_path: str
) -> tuple[str, str | None, bool]:
    if MARKER in text:
        return "already_patched", None, False
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise SystemExit(f"{q_path}: invalid Python syntax: {exc}") from exc

    added_os_import = False
    if not _has_top_level_os_import(tree):
        anchor_count = text.count(IMPORT_ANCHOR)
        if anchor_count == 0:
            raise SystemExit("import anchor missing in " + q_path)
        if anchor_count > 1:
            raise SystemExit(
                f"ambiguous import anchor ({anchor_count} matches) in "
                f"{q_path}; refusing to patch"
            )
        anchor_pos = text.find(IMPORT_ANCHOR)
        if anchor_pos > 0 and text[anchor_pos - 1] != "\n":
            raise SystemExit("import anchor missing in " + q_path)
        text = text.replace(IMPORT_ANCHOR, IMPORT_ANCHOR + "\nimport os\n", 1)
        added_os_import = True

    has_norm_032 = NORM_OLD_032 in text
    has_norm_031 = NORM_OLD in text
    if has_norm_032 and has_norm_031:
        raise SystemExit(
            f"ambiguous norm content in {q_path}; refusing to patch"
        )
    if has_norm_032:
        pairs = (
            (
                CONV_OLD,
                CONV_NEW.format(qk_eps="1e-6 * inv_scale_qk * inv_scale_qk"),
            ),
            (NORM_OLD_032, NORM_NEW_032),
        )
    else:
        pairs = (
            (CONV_OLD, CONV_NEW.format(qk_eps="1e-6")),
            (NORM_OLD, NORM_NEW),
        )

    for old, new in pairs:
        count = text.count(old)
        if count == 0:
            raise SystemExit(
                "unrecognized content in " + q_path + "; refusing to patch"
            )
        if count > 1:
            raise SystemExit(
                f"ambiguous content ({count} matches) in {q_path}; "
                "refusing to patch"
            )
        pos = text.find(old)
        line_start = text.rfind("\n", 0, pos) + 1
        if text[line_start:pos].strip():
            raise SystemExit(
                "unrecognized content in " + q_path + "; refusing to patch"
            )
        text = text.replace(old, new, 1)

    try:
        patched_tree = ast.parse(text)
    except SyntaxError as exc:
        raise SystemExit(
            f"{q_path}: patched output failed syntax check: {exc}"
        ) from exc
    if not _has_top_level_os_import(patched_tree):
        raise SystemExit(
            f"{q_path}: patched output missing top-level import os"
        )
    return "patched", text, added_os_import


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) == 1 and args[0] in ("-h", "--help"):
        print("usage: patch-mlx-lm-qknorm.py [/path/to/venv]")
        return 0
    if len(args) > 1:
        raise SystemExit("usage: patch-mlx-lm-qknorm.py [/path/to/venv]")
    venv = args[0] if args else "."
    with _open_qwen3_5_target(venv) as (models_fd, q_path, text):
        status, patched, added_os_import = patch_qwen3_5_source(text, q_path)
        if status == "already_patched":
            print("already patched:", q_path)
            return 0
        assert patched is not None
        _write_text_atomic_at(
            models_fd, TARGET_FILENAME, patched, display_path=q_path
        )
        if added_os_import:
            print("added os import:", q_path)
        print("patched:", q_path)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
