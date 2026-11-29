#!/usr/bin/env python3
"""Fold the attention q/k RMSNorm into mx.fast.rope_rms_norm (F3, the
FastRopeNormBF16 kernel). Idempotent patch for mlx-lm 0.31.3 venvs,
mirroring patch-mlx-lm-qwen35-gdn-conv.py. The Attention class lives in
qwen3_next.py (qwen3_5.py imports it as Attention).

The fused branch is gated on MLX_OMARCHY_ROPE_NORM_FUSE (default ON
since the DecodeFuse4 combined land; kill switch =0 at any time). Bit-identical:
the fused kernel reproduces the fast RMSNorm reduction tree and rounds
the normalized values to bf16 before the rotation consumes them, the
same rounding the composed norm -> rope chain does across the kernel
boundary. The backend wrapper refuses non-fuseable legs loudly, and
this site only issues bf16, non-traditional, D<=256 legs. Usage:
python3 patch-mlx-lm-rope-norm.py /path/to/venv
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

MARKER = "MLX_OMARCHY_ROPE_NORM_FUSE"
TARGET_FILENAME = "qwen3_next.py"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32

_DIR_BASE_FLAGS = (
    getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_DIR_NOFOLLOW_BASE_FLAGS = _DIR_BASE_FLAGS | getattr(os, "O_NOFOLLOW", 0)
_DIR_NOFOLLOW_FLAGS = os.O_RDONLY | _DIR_NOFOLLOW_BASE_FLAGS

NORM_OLD = """        queries = self.q_norm(queries).transpose(0, 2, 1, 3)
        keys = self.k_norm(keys.reshape(B, L, self.num_key_value_heads, -1)).transpose(
            0, 2, 1, 3
        )
        values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )

        if cache is not None:
            queries = self.rope(queries, offset=cache.offset)
            keys = self.rope(keys, offset=cache.offset)
            keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.rope(queries)
            keys = self.rope(keys)
"""
NORM_NEW = """        # mlx-omarchy rope-norm patch: fold the q/k RMSNorm into the rope
        # dispatch (mx.fast.rope_rms_norm). Kill switch:
        # MLX_OMARCHY_ROPE_NORM_FUSE=0 runs the exact eager chain below
        # (bit-identical by construction); the backend fence refuses
        # non-fuseable legs loudly.
        if (
            # qwen3_next rope-norm fold. Kill switches (either disables
            # the fold and falls through to the bit-identical composed
            # chain in the else branch):
            #   * MLX_OMARCHY_QWEN3_NEXT_ROPE_NORM_FUSE=0  -- this patch
            #   * MLX_OMARCHY_ROPE_NORM_FUSE=0              -- qwen3 + qwen3_next
            # Batched caches (mx.array offsets) and B > 1 are SAFE again
            # as of the v0.7.28 wheel: RopeNormBatch's op-layer fix
            # (rope_rms_norm per-request array offsets, the
            # v0.7.25-27 B>1 crash) routes inside the C++ op, so the
            # interim isinstance(cache.offset, int) + B == 1 fence this
            # patcher carried is removed. Fixed 2026-10-05.
            (
                os.environ.get("MLX_OMARCHY_QWEN3_NEXT_ROPE_NORM_FUSE",
                                os.environ.get("MLX_OMARCHY_ROPE_NORM_FUSE", "1"))
                == "1"
            )
            and queries.dtype == mx.bfloat16
            and hasattr(mx.fast, "rope_rms_norm")
        ):
            offset_pos = cache.offset if cache is not None else 0
            queries = mx.fast.rope_rms_norm(
                queries.transpose(0, 2, 1, 3),
                self.rope.dims,
                self.q_norm.weight,
                self.q_norm.eps,
                traditional=self.rope.traditional,
                base=self.rope.base,
                scale=self.rope.scale,
                offset=offset_pos,
            )
            keys = mx.fast.rope_rms_norm(
                keys.reshape(B, L, self.num_key_value_heads, -1).transpose(
                    0, 2, 1, 3
                ),
                self.rope.dims,
                self.k_norm.weight,
                self.k_norm.eps,
                traditional=self.rope.traditional,
                base=self.rope.base,
                scale=self.rope.scale,
                offset=offset_pos,
            )
            values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(
                0, 2, 1, 3
            )
            if cache is not None:
                keys, values = cache.update_and_fetch(keys, values)
        else:
            queries = self.q_norm(queries).transpose(0, 2, 1, 3)
            keys = self.k_norm(
                keys.reshape(B, L, self.num_key_value_heads, -1)
            ).transpose(0, 2, 1, 3)
            values = values.reshape(B, L, self.num_key_value_heads, -1).transpose(
                0, 2, 1, 3
            )
            if cache is not None:
                queries = self.rope(queries, offset=cache.offset)
                keys = self.rope(keys, offset=cache.offset)
                keys, values = cache.update_and_fetch(keys, values)
            else:
                queries = self.rope(queries)
                keys = self.rope(keys)
"""
IMPORT_OLD = "from __future__ import annotations\n"
IMPORT_NEW = "from __future__ import annotations\nimport os\n"


def _close_fd(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _normalize_venv_prefix(venv: str) -> str:
    stripped = venv.rstrip("/")
    return stripped if stripped else "/"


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


def _open_dir_nofollow(
    path: str,
    display_path: str,
    *,
    missing_msg: str | None = None,
    allow_search_only: bool = True,
) -> int:
    try:
        return os.open(path, _DIR_NOFOLLOW_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            if missing_msg is not None:
                raise SystemExit(missing_msg) from exc
            raise SystemExit(f"{display_path}: directory not found") from exc
        if exc.errno == errno.ELOOP:
            raise SystemExit(
                f"{display_path}: refusing to follow symlink"
            ) from exc
        if exc.errno == errno.ENOTDIR:
            try:
                st = os.lstat(path)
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
                            path, alt_flag | _DIR_NOFOLLOW_BASE_FLAGS
                        )
                    except OSError:
                        pass
        raise SystemExit(
            f"{display_path}: cannot open directory: {exc}"
        ) from exc


def _try_open_subdir(
    parent_fd: int,
    name: str,
    display_path: str,
    *,
    allow_search_only: bool,
) -> tuple[int | None, str | None, bool]:
    try:
        return os.open(name, _DIR_NOFOLLOW_FLAGS, dir_fd=parent_fd), None, False
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            return None, None, False
        if exc.errno == errno.ELOOP:
            return None, f"{display_path}: refusing to follow symlink", True
        if exc.errno == errno.ENOTDIR:
            try:
                st = os.lstat(name, dir_fd=parent_fd)
            except OSError:
                st = None
            if st is not None and stat.S_ISLNK(st.st_mode):
                return (
                    None,
                    f"{display_path}: refusing to follow symlink",
                    True,
                )
            return None, f"{display_path}: not a directory", False
        if allow_search_only and exc.errno == errno.EACCES:
            for alt_name in ("O_SEARCH", "O_PATH"):
                alt_flag = getattr(os, alt_name, 0)
                if alt_flag:
                    try:
                        return (
                            os.open(
                                name,
                                alt_flag | _DIR_NOFOLLOW_BASE_FLAGS,
                                dir_fd=parent_fd,
                            ),
                            None,
                            False,
                        )
                    except OSError as alt_exc:
                        if alt_exc.errno == errno.ENOENT:
                            return None, None, False
                        if alt_exc.errno == errno.ELOOP:
                            return (
                                None,
                                f"{display_path}: refusing to follow symlink",
                                True,
                            )
                        if alt_exc.errno == errno.ENOTDIR:
                            try:
                                st = os.lstat(name, dir_fd=parent_fd)
                            except OSError:
                                st = None
                            if st is not None and stat.S_ISLNK(st.st_mode):
                                return (
                                    None,
                                    f"{display_path}: refusing to follow symlink",
                                    True,
                                )
                            return (
                                None,
                                f"{display_path}: not a directory",
                                False,
                            )
        return None, f"{display_path}: cannot open directory: {exc}", False


def _open_subdir(
    parent_fd: int,
    name: str,
    display_path: str,
    *,
    missing_ok: bool,
    allow_search_only: bool,
) -> int | None:
    fd, refusal, _is_symlink = _try_open_subdir(
        parent_fd,
        name,
        display_path,
        allow_search_only=allow_search_only,
    )
    if fd is not None:
        return fd
    if refusal is not None:
        raise SystemExit(refusal)
    if missing_ok:
        return None
    raise SystemExit(f"{display_path}: directory not found")


def _walk_subdirs(
    start_fd: int, names: tuple[str, ...], base_display: str
) -> tuple[int | None, str | None, bool]:
    cur_fd = start_fd
    owned = False
    cur_display = base_display
    try:
        for name in names:
            cur_display = os.path.join(cur_display, name)
            next_fd, refusal, is_symlink = _try_open_subdir(
                cur_fd,
                name,
                cur_display,
                allow_search_only=True,
            )
            if owned:
                _close_fd(cur_fd)
                owned = False
            if next_fd is None:
                return None, refusal, is_symlink
            cur_fd = next_fd
            owned = True
        result = cur_fd
        owned = False
        return result, None, False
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
    if not isinstance(path, str) or not path or "\x00" in path:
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
        candidate = f".rope-norm.{os.getpid()}.{secrets.token_hex(8)}.tmp"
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
def _open_qwen3_next_target(venv: str) -> Iterator[tuple[int, str, str]]:
    if not isinstance(venv, str) or not venv or "\x00" in venv:
        raise SystemExit(f"invalid venv path: {venv!r}")
    venv_prefix = _normalize_venv_prefix(venv)
    models_fd: int | None = None
    found: tuple[str, str] | None = None
    saw_models_dir = False
    try:
        venv_fd = _open_dir_nofollow(
            venv_prefix,
            venv,
            missing_msg="mlx_lm/models not found under " + venv,
            allow_search_only=True,
        )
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
                first_symlink_refusal: str | None = None
                first_hop_refusal: str | None = None
                for py_name in py_names:
                    q_path = os.path.join(
                        lib_display,
                        py_name,
                        "site-packages",
                        "mlx_lm",
                        "models",
                        TARGET_FILENAME,
                    )
                    cand_fd, refusal, is_symlink = _walk_subdirs(
                        lib_fd,
                        (py_name, "site-packages", "mlx_lm", "models"),
                        lib_display,
                    )
                    if cand_fd is None:
                        if refusal is not None:
                            if is_symlink and first_symlink_refusal is None:
                                first_symlink_refusal = refusal
                            if first_hop_refusal is None:
                                first_hop_refusal = refusal
                        continue
                    saw_models_dir = True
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
            if first_symlink_refusal is not None:
                raise SystemExit(first_symlink_refusal)
            if saw_models_dir:
                raise SystemExit(
                    f"{TARGET_FILENAME} not found under " + venv
                )
            if first_hop_refusal is not None:
                raise SystemExit(first_hop_refusal)
            raise SystemExit("mlx_lm/models not found under " + venv)
        q_path, src = found
        yield models_fd, q_path, src
    finally:
        if models_fd is not None:
            _close_fd(models_fd)


def patch_file(path: str, old: str, new: str, marker: str) -> None:
    if not isinstance(path, str) or not path or "\x00" in path:
        raise SystemExit(f"invalid path: {path!r}")
    parent, name = os.path.split(path)
    if not name or name in (".", "..") or "/" in name:
        raise SystemExit(f"{path}: target path must name a file")
    parent_dir = _normalize_venv_prefix(parent) if parent else "."
    parent_fd = _open_dir_nofollow(
        parent_dir,
        parent_dir,
        allow_search_only=True,
    )
    try:
        text = _read_regular_text(name, dir_fd=parent_fd, display_path=path)
        assert text is not None
        if marker in text:
            print("already patched:", path)
            return
        if not old or text.count(old) != 1:
            raise SystemExit(
                "unrecognized content in " + path + "; refusing to patch"
            )
        _write_text_atomic_at(
            parent_fd, name, text.replace(old, new, 1), display_path=path
        )
        print("patched:", path)
    finally:
        _close_fd(parent_fd)


def _has_top_level_os_import(tree: ast.Module) -> bool:
    return any(
        isinstance(node, ast.Import)
        and any(
            alias.name == "os" and alias.asname is None for alias in node.names
        )
        for node in tree.body
    )


def patch_qwen3_next_source(text: str, q_path: str) -> tuple[str, str | None]:
    if MARKER in text:
        return "already_patched", None
    updated = text
    if IMPORT_NEW not in updated:
        if updated.count(IMPORT_OLD) != 1:
            raise SystemExit(
                "unrecognized import block in " + q_path + "; refusing to patch"
            )
        import_pos = updated.find(IMPORT_OLD)
        if import_pos > 0 and updated[import_pos - 1] != "\n":
            raise SystemExit(
                "unrecognized import block in " + q_path + "; refusing to patch"
            )
        updated = updated.replace(IMPORT_OLD, IMPORT_NEW, 1)
    if updated.count(NORM_OLD) != 1:
        raise SystemExit(
            "unrecognized attention block in " + q_path + "; refusing to patch"
        )
    norm_pos = updated.find(NORM_OLD)
    if norm_pos > 0 and updated[norm_pos - 1] != "\n":
        raise SystemExit(
            "unrecognized attention block in " + q_path + "; refusing to patch"
        )
    updated = updated.replace(NORM_OLD, NORM_NEW, 1)
    try:
        tree = ast.parse(updated)
    except SyntaxError as exc:
        raise SystemExit(
            f"{q_path}: patched output failed syntax check: {exc}"
        ) from exc
    if not _has_top_level_os_import(tree):
        raise SystemExit(
            f"{q_path}: patched output missing top-level import os"
        )
    return "patched", updated


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) == 1 and args[0] in ("-h", "--help"):
        print("usage: patch-mlx-lm-rope-norm.py [venv]")
        return 0
    if len(args) > 1:
        raise SystemExit("usage: patch-mlx-lm-rope-norm.py [venv]")
    venv = args[0] if args else "."
    with _open_qwen3_next_target(venv) as (models_fd, q_path, text):
        status, updated = patch_qwen3_next_source(text, q_path)
        if status == "already_patched":
            print("already patched:", q_path)
            return 0
        assert updated is not None
        _write_text_atomic_at(
            models_fd, TARGET_FILENAME, updated, display_path=q_path
        )
        print("patched:", q_path)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
