#!/usr/bin/env python3
"""DispatchFuse: route Hk<Hv GDN decode through the fused raw kernel.

mlx_lm gated_delta.py's dispatcher hands decode (T==1) to
mx.fast.gated_delta_update_raw, but the omarchy backend's
GatedDeltaUpdate::use_fallback requires Hk == Hv (Dk = Dv = 128). Models
with linear_num_key_heads < linear_num_value_heads (Qwen3.5-9B: 16 vs 32)
fall through to the composed per-token fallback: ~700 extra small
dispatches per decoded token (AsType/Multiply/Sum/Subtract F32 soup, per
the 2026-10-03 3-model census).

The backend now serves Hk < Hv natively (the composed-order tiled decode
kernel reads key head j / (Hv / Hk) itself), so this patch no longer
expands q/k by default: the 48 per-token expansion copies of the 9B are
gone. MLX_OMARCHY_GDN_RAW_REPEAT=1 restores the Python-side expansion
before the dispatch (the backend then sees equal head counts).
The 9B route's free-run tokens can differ from the composed path, but the updated bf16-ULP numerics bar accepts the measured
divergences: >=99% teacher-forced top-1 agreement and every free-run
first divergence within one bf16 ULP, alongside per-op fp64 and PPL gates.
Idempotent; refuses unrecognized content. Usage: patch <venv>
"""
import errno
import os
import re
import secrets
import stat
import sys

MAX_SOURCE_BYTES = 16 * 1024 * 1024
_READ_CHUNK_BYTES = 64 * 1024
_DIR_OPEN_FLAGS = (
    os.O_RDONLY
    | os.O_DIRECTORY
    | os.O_NONBLOCK
    | getattr(os, "O_CLOEXEC", 0)
)
_READ_OPEN_FLAGS = (
    os.O_RDONLY
    | os.O_NONBLOCK
    | os.O_NOFOLLOW
    | getattr(os, "O_CLOEXEC", 0)
    | getattr(os, "O_NOCTTY", 0)
)
_TMP_OPEN_FLAGS = (
    os.O_WRONLY
    | os.O_CREAT
    | os.O_EXCL
    | os.O_NOFOLLOW
    | getattr(os, "O_CLOEXEC", 0)
)

IMPORT_OLD = "from functools import partial\n"
IMPORT_NEW = "from functools import partial\nimport os\n"

DISPATCH_OLD = """    if not use_kernel or mx.default_device() != mx.gpu:
        return gated_delta_ops(q, k, v, g, beta, state, mask)
"""

DISPATCH_NEW = """    # mlx-omarchy decode fast-route (GQA repeat): the fused raw decode
    # kernel requires Hk == Hv (omarchy GatedDeltaUpdate::use_fallback);
    # expand q/k to the value-head count so Hk<Hv models take the fused
    # route instead of the composed per-token fallback. The backend now
    # serves Hk < Hv itself, so the expansion is opt-in. Gate:
    # MLX_OMARCHY_GDN_RAW_REPEAT (default OFF; set to 1 to expand here).
    if (
        os.environ.get("MLX_OMARCHY_GDN_RAW_REPEAT", "0") == "1"
        and use_kernel
        and q.shape[1] == 1
        and q.shape[-1] == 128
        and v.shape[-1] == 128
        and q.dtype == mx.bfloat16
        and v.shape[-2] % q.shape[-2] == 0
        and q.shape[-2] != v.shape[-2]
        and hasattr(mx.fast, "gated_delta_update_raw")
    ):
        q = mx.repeat(q, v.shape[-2] // q.shape[-2], -2)
        k = mx.repeat(k, v.shape[-2] // k.shape[-2], -2)
    if not use_kernel or mx.default_device() != mx.gpu:
        return gated_delta_ops(q, k, v, g, beta, state, mask)
"""


# Earlier versions of this patcher wrote the Python q/k expansion ON by default, in three
# forms: get(..., "1") != "0" (comment "default ON"), and get(..., "1") == "1" (comment
# "default 0 = exact existing dispatch", which does not match the code). A venv patched by
# any of them keeps the expansion through "already patched", so match the gate line itself
# (either operator) and rewrite it, and its comment, to the opt-in form.
GATE_RE = re.compile(r'os\.environ\.get\("MLX_OMARCHY_GDN_RAW_REPEAT", "1"\) (?:!= "0"|== "1")')
GATE_NEW = 'os.environ.get("MLX_OMARCHY_GDN_RAW_REPEAT", "0") == "1"'
OLD_COMMENTS = (
    "# MLX_OMARCHY_GDN_RAW_REPEAT (default ON; set to 0 to opt out).",
    "# MLX_OMARCHY_GDN_RAW_REPEAT (default 0 = exact existing dispatch).",
)
NEW_COMMENT = "# MLX_OMARCHY_GDN_RAW_REPEAT (default OFF; set to 1 to expand here)."


def _is_symlink_at(name, dir_fd):
    try:
        return stat.S_ISLNK(os.lstat(name, dir_fd=dir_fd).st_mode)
    except OSError:
        return False


def read_regular_utf8(path, *, dir_fd=None, display_path=None, max_bytes=MAX_SOURCE_BYTES):
    raw_name = os.fspath(path)
    label = display_path if display_path is not None else raw_name
    if not raw_name or "\x00" in raw_name:
        sys.exit(f"invalid file path: {label!r}")
    if raw_name.endswith("/"):
        sys.exit(f"not a regular file: {label}")
    if max_bytes < 0:
        sys.exit(f"invalid max_bytes: {max_bytes}")

    try:
        fd = os.open(raw_name, _READ_OPEN_FLAGS, dir_fd=dir_fd)
    except OSError as exc:
        if exc.errno == errno.ELOOP:
            sys.exit(f"refusing symlink: {label}")
        if exc.errno == errno.ENOENT:
            sys.exit(f"missing file: {label}")
        if exc.errno == errno.EISDIR:
            sys.exit(f"not a regular file: {label}")
        sys.exit(f"cannot open {label}: {exc.strerror or exc}")

    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            sys.exit(f"cannot stat {label}: {exc.strerror or exc}")
        if not stat.S_ISREG(st.st_mode):
            sys.exit(f"not a regular file: {label}")
        if st.st_size > max_bytes:
            sys.exit(f"file exceeds {max_bytes} byte limit: {label}")

        chunks = []
        total = 0
        try:
            while True:
                remaining = (max_bytes - total) + 1
                chunk = os.read(fd, min(_READ_CHUNK_BYTES, remaining))
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    sys.exit(f"file exceeds {max_bytes} byte limit: {label}")
                chunks.append(chunk)
        except OSError as exc:
            sys.exit(f"cannot read {label}: {exc.strerror or exc}")
    finally:
        os.close(fd)

    try:
        return b"".join(chunks).decode("utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        sys.exit(f"invalid UTF-8 in {label}: {exc}")


def _write_all(fd, data):
    view = memoryview(data)
    written = 0
    while written < len(view):
        n = os.write(fd, view[written:])
        if n <= 0:
            raise OSError(errno.EIO, "short write returned zero bytes")
        written += n


def write_atomic_utf8(name, text, *, dir_fd, display_path=None):
    label = display_path if display_path is not None else name
    if not name or name in (".", "..") or "/" in name or "\x00" in name:
        sys.exit(f"invalid target filename: {label!r}")

    try:
        data = text.encode("utf-8", errors="strict")
    except UnicodeEncodeError as exc:
        sys.exit(f"cannot encode UTF-8 for {label}: {exc}")

    existing_stat = None
    try:
        st = os.lstat(name, dir_fd=dir_fd)
    except FileNotFoundError:
        target_mode = 0o644
    except OSError as exc:
        sys.exit(f"cannot stat {label}: {exc.strerror or exc}")
    else:
        if stat.S_ISLNK(st.st_mode):
            sys.exit(f"refusing to overwrite symlink: {label}")
        if stat.S_ISDIR(st.st_mode):
            sys.exit(f"refusing to overwrite directory: {label}")
        if not stat.S_ISREG(st.st_mode):
            sys.exit(f"refusing to overwrite non-regular file: {label}")
        existing_stat = st
        target_mode = stat.S_IMODE(st.st_mode)

    tmp_name = None
    tmp_fd = None
    stem = name.encode("utf-8")[:180].decode("utf-8", errors="ignore")
    for _ in range(32):
        candidate = f".{stem}.tmp.{os.getpid()}.{secrets.token_hex(8)}"
        try:
            tmp_fd = os.open(candidate, _TMP_OPEN_FLAGS, 0o600, dir_fd=dir_fd)
            tmp_name = candidate
            break
        except FileExistsError:
            continue
        except OSError as exc:
            sys.exit(f"cannot create temporary file for {label}: {exc.strerror or exc}")
    if tmp_fd is None or tmp_name is None:
        sys.exit(f"cannot create temporary file for {label}: collisions exhausted")

    replaced = False
    try:
        _write_all(tmp_fd, data)
        if existing_stat is not None:
            try:
                os.fchown(tmp_fd, existing_stat.st_uid, existing_stat.st_gid)
            except OSError as exc:
                if exc.errno not in (
                    errno.EPERM,
                    errno.EACCES,
                    errno.EINVAL,
                    errno.EOPNOTSUPP,
                    errno.ENOTSUP,
                ):
                    raise
        os.fchmod(tmp_fd, target_mode)
        os.fsync(tmp_fd)
        fd_to_close, tmp_fd = tmp_fd, None
        os.close(fd_to_close)
        os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        replaced = True
    except BaseException as exc:
        if tmp_fd is not None:
            try:
                os.close(tmp_fd)
            except OSError:
                pass
        if not replaced:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
        if isinstance(exc, OSError):
            sys.exit(f"cannot write {label}: {exc.strerror or exc}")
        raise

    try:
        os.fsync(dir_fd)
    except OSError:
        pass


def patch_file(path, old, new, marker):
    raw_path = os.fspath(path)
    if not raw_path or "\x00" in raw_path:
        sys.exit(f"invalid file path: {raw_path!r}")
    if raw_path.endswith("/"):
        sys.exit(f"not a regular file: {raw_path}")
    parent, base = os.path.split(raw_path)
    if not base or base in (".", ".."):
        sys.exit(f"not a regular file: {raw_path}")
    parent_dir = parent or "."
    try:
        dir_fd = os.open(parent_dir, _DIR_OPEN_FLAGS)
    except OSError as exc:
        if exc.errno == errno.ENOENT:
            sys.exit(f"missing file: {raw_path}")
        sys.exit(f"cannot open parent directory for {raw_path}: {exc.strerror or exc}")
    try:
        text = read_regular_utf8(base, dir_fd=dir_fd, display_path=raw_path)
        if marker in text:
            print("already patched:", raw_path)
            return
        if old not in text:
            sys.exit("unrecognized content in " + raw_path + "; refusing to patch")
        write_atomic_utf8(
            base, text.replace(old, new, 1), dir_fd=dir_fd, display_path=raw_path
        )
        print("patched:", raw_path)
    finally:
        os.close(dir_fd)


def _open_models_dir(venv):
    venv_str = os.fspath(venv)
    if not venv_str or "\x00" in venv_str:
        sys.exit(f"invalid venv path: {venv_str!r}")
    stripped = venv_str.rstrip("/")
    prefix = "/" if stripped == "" else stripped

    try:
        venv_fd = os.open(prefix, _DIR_OPEN_FLAGS)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
            sys.exit("mlx_lm/models not found under " + venv_str)
        sys.exit(f"cannot open {venv_str}: {exc.strerror or exc}")

    try:
        lib_path = os.path.join(prefix, "lib")
        try:
            lib_fd = os.open("lib", _DIR_OPEN_FLAGS | os.O_NOFOLLOW, dir_fd=venv_fd)
        except OSError as exc:
            if exc.errno == errno.ELOOP or _is_symlink_at("lib", venv_fd):
                sys.exit(f"refusing symlink in venv path: {lib_path}")
            if exc.errno in (errno.ENOENT, errno.ENOTDIR):
                sys.exit("mlx_lm/models not found under " + venv_str)
            sys.exit(f"cannot open {lib_path}: {exc.strerror or exc}")
    finally:
        os.close(venv_fd)

    try:
        try:
            entries = sorted(
                name for name in os.listdir(lib_fd) if name.startswith("python3")
            )
        except OSError as exc:
            sys.exit(f"cannot list {lib_path}: {exc.strerror or exc}")

        symlink_hit = None
        for py_name in entries:
            cur_fd = None
            cur_path = lib_path
            parent_fd = lib_fd
            transferred = False
            try:
                for part in (py_name, "site-packages", "mlx_lm", "models"):
                    cur_path = os.path.join(cur_path, part)
                    try:
                        next_fd = os.open(
                            part, _DIR_OPEN_FLAGS | os.O_NOFOLLOW, dir_fd=parent_fd
                        )
                    except OSError as exc:
                        if exc.errno == errno.ELOOP or _is_symlink_at(part, parent_fd):
                            if symlink_hit is None:
                                symlink_hit = cur_path
                            break
                        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
                            break
                        sys.exit(f"cannot open {cur_path}: {exc.strerror or exc}")
                    if cur_fd is not None:
                        os.close(cur_fd)
                    cur_fd = next_fd
                    parent_fd = cur_fd
                else:
                    transferred = True
                    return cur_path, cur_fd
            finally:
                if not transferred and cur_fd is not None:
                    os.close(cur_fd)

        if symlink_hit is not None:
            sys.exit(f"refusing symlink in venv path: {symlink_hit}")
        sys.exit("mlx_lm/models not found under " + venv_str)
    finally:
        os.close(lib_fd)


def find_models_dir(venv):
    models_path, models_fd = _open_models_dir(venv)
    os.close(models_fd)
    return models_path


def patch_gated_delta(venv):
    site, models_fd = _open_models_dir(venv)
    try:
        g = os.path.join(site, "gated_delta.py")
        text = read_regular_utf8("gated_delta.py", dir_fd=models_fd, display_path=g)
        if "MLX_OMARCHY_GDN_RAW_REPEAT" in text:
            if GATE_RE.search(text):
                migrated = GATE_RE.sub(GATE_NEW, text)
                for old_comment in OLD_COMMENTS:
                    migrated = migrated.replace(old_comment, NEW_COMMENT)
                write_atomic_utf8(
                    "gated_delta.py", migrated, dir_fd=models_fd, display_path=g
                )
                print("migrated to the opt-in default:", g)
            else:
                print("already patched:", g)
        else:
            if text.count(DISPATCH_OLD) != 1:
                sys.exit("dispatch anchor not unique in " + g + "; refusing to patch")
            if IMPORT_NEW not in text:
                if text.count(IMPORT_OLD) != 1:
                    sys.exit("unrecognized import block in " + g + "; refusing to patch")
                text = text.replace(IMPORT_OLD, IMPORT_NEW, 1)
            text = text.replace(DISPATCH_OLD, DISPATCH_NEW, 1)
            write_atomic_utf8("gated_delta.py", text, dir_fd=models_fd, display_path=g)
            print("patched:", g)
    finally:
        os.close(models_fd)


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) > 1:
        sys.exit("usage: patch-mlx-lm-gdn-raw-repeat.py [venv]")
    venv = args[0] if args else "."
    patch_gated_delta(venv)


if __name__ == "__main__":
    main()
