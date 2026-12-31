#!/usr/bin/env python3
"""Let the GEMV store-epilogue fold fire on the dense Qwen3 decode MLP.

mlx_lm's Qwen3 MLP (qwen3.py, Qwen3-0.6B to Qwen3-32B dense) calls the compiled swiglu(gate, up) of
mlx_lm/models/activations.py, defined there as swiglu(gate, x) = nn.silu(gate) * x. The compiled function reaches the omarchy
backend as ONE node, so the backend's SwiGLU store-epilogue fold (fused_chain.cpp: the gate and up GEMVs compute silu(gate) * up in
one dispatch) never matches it: a standalone Swiglu dispatch runs per layer per token (36 per Qwen3-4B decode token). The fold's
planner matches eager Sigmoid and Multiply nodes, so for single-token rows this patch writes the same product as raw ops:
gate * sigmoid(gate) * up. silu is gate * sigmoid(gate) and the product order is (gate * sigmoid) * up, so the operands and the bf16
rounding sequence equal the compiled swiglu. Rows > 1 keep the compiled function unchanged.
Multi-token decode rows widen the gate only on explicit opt-in: MLX_OMARCHY_EAGER_SWIGLU_ROWS=N (1..8, e.g. 8 for
speculative decode). The single-row default is unchanged.
MLX_OMARCHY_EAGER_SWIGLU=0 keeps the compiled function for decode too (the switch the Qwen3-Next patcher already uses).
The flag line imports os under its own name, so the patch does not depend on another patcher having added `import os`.
Idempotent; refuses unrecognized content. Usage: patch-mlx-lm-qwen3-eager-swiglu.py [venv]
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

TARGET_FILENAME = "qwen3.py"
MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_TMP_ATTEMPTS = 32

_DIR_BASE_FLAGS = (
    getattr(os, "O_DIRECTORY", 0)
    | getattr(os, "O_NONBLOCK", 0)
    | getattr(os, "O_CLOEXEC", 0)
)
_DIR_OPEN_FLAGS = os.O_RDONLY | _DIR_BASE_FLAGS

OLD = """    def __call__(self, x) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

NEW = """    def __call__(self, x) -> mx.array:
        rows = x.shape[-2]
        k = x.shape[-1]
        prefill_fold = (
            rows >= 128 and k % 64 == 0
            and (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
            and getattr(self.gate_proj, "bits", None) == 4
            and getattr(self.gate_proj, "group_size", None) == 64
            and getattr(self.up_proj, "bits", None) == 4
            and getattr(self.up_proj, "group_size", None) == 64
            and (n := self.gate_proj.weight.shape[0]) % 32 == 0
            and self.gate_proj.weight.shape == (n, k // 8)
            and self.up_proj.weight.shape == (n, k // 8)
            and (mode := _os_eager_swiglu.getenv("MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU")) != "0"
            and (device := mx.device_info().get("device_name")) in ("Apple M2 Max (G14C B1)", "Apple M1 (G13G B1)")
            and (mode == "1" or (mode is None and (
                device == "Apple M1 (G13G B1)" or (rows in (2048, 4096) and n == 9728 and k == 2560))))
        )
        if (_EAGER_SWIGLU and x.shape[-2] <= _EAGER_SWIGLU_ROWS) or prefill_fold:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

# STQ-4 reports bits=4 but has trellis planes instead of an affine weight.
PREV_BITS_ONLY_UP = NEW.replace('            and getattr(self.up_proj, "group_size", None) == 64\n', "")

# The block this script installed while it read gate_proj.weight on every call, which fails
# on a LoRA-wrapped gate_proj or up_proj: the wrapper has no weight of its own.
PREV_UNGUARDED_NEW = PREV_BITS_ONLY_UP.replace(
    """        k = x.shape[-1]
        prefill_fold = (
            rows >= 128 and k % 64 == 0
            and (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
            and getattr(self.gate_proj, "bits", None) == 4
            and getattr(self.gate_proj, "group_size", None) == 64
            and getattr(self.up_proj, "bits", None) == 4
            and (n := self.gate_proj.weight.shape[0]) % 32 == 0
""",
    """        n, k = self.gate_proj.weight.shape[0], x.shape[-1]
        prefill_fold = (
            rows >= 128 and n % 32 == 0 and k % 64 == 0
            and (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
            and getattr(self.gate_proj, "bits", None) == 4
            and getattr(self.gate_proj, "group_size", None) == 64
""",
)

# The block this script installed while the fold took only the Qwen3-4B FFN shape.
PREV_M1_NEW = """    def __call__(self, x) -> mx.array:
        rows = x.shape[-2]
        prefill_fold = (
            rows >= 128 and x.shape[-1] == 2560
            and (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
            and self.gate_proj.weight.shape == (9728, 320)
            and self.up_proj.weight.shape == (9728, 320)
            and (mode := _os_eager_swiglu.getenv("MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU")) != "0"
            and (device := mx.device_info().get("device_name")) in ("Apple M2 Max (G14C B1)", "Apple M1 (G13G B1)")
            and (mode == "1" or (mode is None and (device == "Apple M1 (G13G B1)" or rows in (2048, 4096))))
        )
        if (_EAGER_SWIGLU and x.shape[-2] <= _EAGER_SWIGLU_ROWS) or prefill_fold:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

# The block this script installed while only the M2 Max had a default (2048 and 4096 rows).
PREV_M2MAX_NEW = """    def __call__(self, x) -> mx.array:
        rows = x.shape[-2]
        prefill_fold = (
            rows >= 128 and x.shape[-1] == 2560
            and (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
            and self.gate_proj.weight.shape == (9728, 320)
            and self.up_proj.weight.shape == (9728, 320)
            and (mode := _os_eager_swiglu.getenv("MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU")) != "0"
            and (mode == "1" or (mode is None and rows in (2048, 4096)))
            and mx.device_info().get("device_name") == "Apple M2 Max (G14C B1)"
        )
        if (_EAGER_SWIGLU and x.shape[-2] <= _EAGER_SWIGLU_ROWS) or prefill_fold:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

# The block this script installed while the fused prefill kernel needed rows % 512 == 0.
PREV_PREFILL512_NEW = """    def __call__(self, x) -> mx.array:
        rows = x.shape[-2]
        prefill_fold = (
            rows >= 1024 and rows % 512 == 0 and x.shape[-1] == 2560
            and (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
            and self.gate_proj.weight.shape == (9728, 320)
            and self.up_proj.weight.shape == (9728, 320)
            and (mode := _os_eager_swiglu.getenv("MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU")) != "0"
            and (mode == "1" or (mode is None and rows in (2048, 4096)))
            and mx.device_info().get("device_name") == "Apple M2 Max (G14C B1)"
        )
        if (_EAGER_SWIGLU and x.shape[-2] <= _EAGER_SWIGLU_ROWS) or prefill_fold:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

PREV_BOUNDED_NEW = """    def __call__(self, x) -> mx.array:
        # mlx-omarchy: single-token rows write silu(gate) * up as raw ops so the
        # backend can fold it into the gate/up GEMV dispatch (the compiled
        # swiglu is one opaque node the fold cannot match). Same operands and
        # rounding as swiglu(); wider rows keep the compiled function.
        # Kill switch: MLX_OMARCHY_EAGER_SWIGLU=0. Multi-token decode rows
        # opt in with MLX_OMARCHY_EAGER_SWIGLU_ROWS=N (1..8).
        if _EAGER_SWIGLU and x.shape[-2] <= _EAGER_SWIGLU_ROWS:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

# The block this script installed with an unconditional <= 8 row gate.
PREV8_NEW = """    def __call__(self, x) -> mx.array:
        # mlx-omarchy: decode rows (up to 8 tokens) write silu(gate) * up as
        # raw ops so the backend can fold them into the gate/up dispatch (the
        # compiled swiglu is one opaque node the fold cannot match). Same
        # operands and rounding as swiglu(); wider batches keep the compiled
        # function. Kill switch: MLX_OMARCHY_EAGER_SWIGLU=0.
        if _EAGER_SWIGLU and x.shape[-2] <= 8:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

# The block this script installed before the row gate covered multi-token decode.
PREV_NEW = """    def __call__(self, x) -> mx.array:
        # mlx-omarchy: single-token rows write silu(gate) * up as raw ops so the
        # backend can fold it into the gate/up GEMV dispatch (the compiled
        # swiglu is one opaque node the fold cannot match). Same operands and
        # rounding as swiglu(); prefill keeps the compiled function.
        # Kill switch: MLX_OMARCHY_EAGER_SWIGLU=0.
        if _EAGER_SWIGLU and x.shape[-2] == 1:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""

FLAG_ANCHOR = "class MLP(nn.Module):\n"
FLAG_LINE = '_EAGER_SWIGLU = _os_eager_swiglu.environ.get("MLX_OMARCHY_EAGER_SWIGLU", "1") != "0"\n'
ROWS_LINE = '_EAGER_SWIGLU_ROWS = min(8, max(1, int(_os_eager_swiglu.environ.get("MLX_OMARCHY_EAGER_SWIGLU_ROWS", "1"))))\n'
FLAG_NEW = "import os as _os_eager_swiglu\n" + FLAG_LINE + ROWS_LINE + "\n\n" + FLAG_ANCHOR
MARKER = "_EAGER_SWIGLU"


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


def _is_symlink_at(parent_fd: int, name: str) -> bool:
    try:
        return stat.S_ISLNK(os.lstat(name, dir_fd=parent_fd).st_mode)
    except OSError:
        return False


def _classify_dir_open_error(
    parent_fd: int | None,
    name: str,
    display_path: str,
    exc: OSError,
    *,
    follow_symlinks: bool,
) -> tuple[None, str | None, bool]:
    if exc.errno == errno.ENOENT:
        return None, None, False
    if exc.errno == errno.ELOOP:
        if not follow_symlinks:
            return None, f"{display_path}: refusing to traverse symlink", True
        return None, f"{display_path}: cannot open directory: {exc}", False
    if exc.errno == errno.ENOTDIR:
        if follow_symlinks:
            return None, None, False
        if parent_fd is not None and _is_symlink_at(parent_fd, name):
            return None, f"{display_path}: refusing to traverse symlink", True
        return None, f"{display_path}: not a directory", False
    return None, f"{display_path}: cannot open directory: {exc}", False


def _try_open_dir_fd(
    parent_fd: int | None,
    name: str,
    display_path: str,
    *,
    follow_symlinks: bool,
    allow_search_only: bool,
) -> tuple[int | None, str | None, bool]:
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
                            return _classify_dir_open_error(
                                parent_fd,
                                name,
                                display_path,
                                alt_exc,
                                follow_symlinks=follow_symlinks,
                            )
        if fd is None:
            return _classify_dir_open_error(
                parent_fd,
                name,
                display_path,
                exc,
                follow_symlinks=follow_symlinks,
            )

    try:
        os.lstat(".", dir_fd=fd)
    except OSError as check_exc:
        _close_fd(fd)
        if check_exc.errno == errno.ENOENT:
            return None, None, False
        return None, f"{display_path}: cannot open directory: {check_exc}", False
    except BaseException:
        _close_fd(fd)
        raise
    return fd, None, False


def _walk_subdirs(
    start_fd: int, names: tuple[str, ...], base_display: str
) -> tuple[int | None, str | None, bool]:
    cur_fd = start_fd
    owned = False
    cur_display = base_display
    try:
        for name in names:
            cur_display = os.path.join(cur_display, name)
            next_fd, refusal, is_symlink = _try_open_dir_fd(
                cur_fd,
                name,
                cur_display,
                follow_symlinks=False,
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
    name: str,
    *,
    dir_fd: int,
    display_path: str,
    max_bytes: int = MAX_SOURCE_BYTES,
    missing_ok: bool = False,
) -> str | None:
    if not isinstance(name, str) or not name or "\x00" in name:
        raise SystemExit(f"invalid path: {display_path!r}")
    if name in (".", "..") or "/" in name:
        raise SystemExit(f"{display_path}: not a regular file")
    if max_bytes < 0:
        raise SystemExit(f"{display_path}: invalid max_bytes: {max_bytes}")
    flags = os.O_RDONLY
    for flag_name in ("O_NONBLOCK", "O_NOFOLLOW", "O_CLOEXEC", "O_NOCTTY"):
        flags |= getattr(os, flag_name, 0)
    try:
        fd = os.open(name, flags, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ENOENT and missing_ok:
            return None
        if exc.errno == errno.ELOOP:
            raise SystemExit(f"{display_path}: refusing to read symlink") from exc
        if exc.errno in (errno.EISDIR, errno.ENXIO):
            raise SystemExit(f"{display_path}: not a regular file") from exc
        raise SystemExit(f"{display_path}: cannot open file: {exc}") from exc

    try:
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
                raise SystemExit(
                    f"{display_path}: cannot read file: {exc}"
                ) from exc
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
        raise SystemExit(
            f"{display_path}: target file does not exist"
        ) from exc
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
        candidate = (
            f".qwen3-eager-swiglu.{os.getpid()}.{secrets.token_hex(8)}.tmp"
        )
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
def _open_qwen3_target(venv: str) -> Iterator[tuple[int, str, str]]:
    if not isinstance(venv, str) or not venv or "\x00" in venv:
        raise SystemExit(f"invalid venv path: {venv!r}")
    venv_prefix = _normalize_venv_prefix(venv)
    models_fd: int | None = None
    found: tuple[str, str] | None = None
    saw_models_dir = False
    first_symlink_refusal: str | None = None
    first_hop_refusal: str | None = None
    try:
        # Follow caller-supplied venv root symlinks (compatible with
        # apply-mlx-lm-patches.sh and macOS /tmp -> /private/tmp,
        # /var -> /private/var), while enforcing O_NOFOLLOW beneath venv.
        venv_fd, venv_refusal, _ = _try_open_dir_fd(
            None,
            venv_prefix,
            venv_prefix,
            follow_symlinks=True,
            allow_search_only=True,
        )
        if venv_fd is None:
            if venv_refusal is None:
                raise SystemExit("mlx_lm/models not found under " + venv)
            raise SystemExit(venv_refusal)
        try:
            lib_display = os.path.join(venv_prefix, "lib")
            # lib must be opened with O_RDONLY for os.listdir(lib_fd); O_PATH
            # and O_SEARCH descriptors do not support directory enumeration.
            lib_fd, lib_refusal, _ = _try_open_dir_fd(
                venv_fd,
                "lib",
                lib_display,
                follow_symlinks=False,
                allow_search_only=False,
            )
            if lib_fd is None:
                if lib_refusal is not None:
                    raise SystemExit(lib_refusal)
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
                raise SystemExit(f"{TARGET_FILENAME} not found under " + venv)
            if first_hop_refusal is not None:
                raise SystemExit(first_hop_refusal)
            raise SystemExit("mlx_lm/models not found under " + venv)
        q_path, src = found
        yield models_fd, q_path, src
    finally:
        if models_fd is not None:
            _close_fd(models_fd)


def _has_unique_line_match(text: str, needle: str) -> bool:
    if text.count(needle) != 1:
        return False
    pos = text.find(needle)
    return pos == 0 or text[pos - 1] == "\n"


def _has_top_level_os_alias(tree: ast.Module) -> bool:
    return any(
        isinstance(node, ast.Import)
        and any(
            alias.name == "os" and alias.asname == "_os_eager_swiglu"
            for alias in node.names
        )
        for node in tree.body
    )


def patch_qwen3_source(text: str, path: str) -> tuple[str, str | None]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(f"{path}: invalid Python syntax: {exc}") from exc

    if MARKER in text:
        if (
            _has_unique_line_match(text, NEW)
            and _has_unique_line_match(text, ROWS_LINE)
            and _has_unique_line_match(text, FLAG_LINE)
            and PREV_BITS_ONLY_UP not in text
            and PREV_UNGUARDED_NEW not in text
            and PREV_M1_NEW not in text
            and PREV_M2MAX_NEW not in text
            and PREV_PREFILL512_NEW not in text
            and PREV_BOUNDED_NEW not in text
            and PREV8_NEW not in text
            and PREV_NEW not in text
            and OLD not in text
        ):
            if not _has_top_level_os_alias(tree):
                raise SystemExit(
                    f"{path}: patched file missing top-level import os as _os_eager_swiglu"
                )
            return "already_patched", None

        if NEW not in text and OLD not in text:
            present_prevs = [
                prev
                for prev in (PREV_BITS_ONLY_UP, PREV_UNGUARDED_NEW, PREV_M1_NEW, PREV_M2MAX_NEW, PREV_PREFILL512_NEW,
                             PREV_BOUNDED_NEW, PREV8_NEW, PREV_NEW)
                if prev in text
            ]
            if len(present_prevs) == 1 and _has_unique_line_match(
                text, present_prevs[0]
            ):
                new_text = text.replace(present_prevs[0], NEW, 1)
                if not _has_unique_line_match(new_text, FLAG_LINE):
                    raise SystemExit(
                        "flag line not unique in "
                        + path
                        + "; refusing to repatch"
                    )
                if ROWS_LINE in new_text:
                    if not _has_unique_line_match(new_text, ROWS_LINE):
                        raise SystemExit(
                            "rows line not unique in "
                            + path
                            + "; refusing to repatch"
                        )
                else:
                    new_text = new_text.replace(
                        FLAG_LINE, FLAG_LINE + ROWS_LINE, 1
                    )
                try:
                    upgraded_tree = ast.parse(new_text)
                except (SyntaxError, ValueError) as exc:
                    raise SystemExit(
                        f"{path}: repatched output failed syntax check: {exc}"
                    ) from exc
                if not _has_top_level_os_alias(upgraded_tree):
                    raise SystemExit(
                        f"{path}: repatched output missing top-level import os as _os_eager_swiglu"
                    )
                return "repatched", new_text

        raise SystemExit(
            "patched content not recognized in " + path + "; refusing to patch"
        )

    if not _has_unique_line_match(text, OLD):
        raise SystemExit(
            "MLP anchor not unique in " + path + "; refusing to patch"
        )
    if not _has_unique_line_match(text, FLAG_ANCHOR):
        raise SystemExit(
            "class anchor not unique in " + path + "; refusing to patch"
        )
    patched = text.replace(FLAG_ANCHOR, FLAG_NEW, 1).replace(OLD, NEW, 1)
    try:
        patched_tree = ast.parse(patched)
    except (SyntaxError, ValueError) as exc:
        raise SystemExit(
            f"{path}: patched output failed syntax check: {exc}"
        ) from exc
    if not _has_top_level_os_alias(patched_tree):
        raise SystemExit(
            f"{path}: patched output missing top-level import os as _os_eager_swiglu"
        )
    return "patched", patched


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) == 1 and args[0] in ("-h", "--help"):
        print("usage: patch-mlx-lm-qwen3-eager-swiglu.py [venv]")
        return 0
    if len(args) > 1:
        raise SystemExit("usage: patch-mlx-lm-qwen3-eager-swiglu.py [venv]")
    venv = args[0] if args else "."
    with _open_qwen3_target(venv) as (models_fd, path, text):
        status, updated = patch_qwen3_source(text, path)
        if updated is None:
            print("already patched:", path)
            return 0
        _write_text_atomic_at(
            models_fd, TARGET_FILENAME, updated, display_path=path
        )
        if status == "repatched":
            print("repatched (rows env-gated):", path)
        else:
            print("patched:", path)
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
