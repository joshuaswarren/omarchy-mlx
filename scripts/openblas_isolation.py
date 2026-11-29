#!/usr/bin/env python3
"""Keep the wheel's OpenBLAS private so torch and mlx stop sharing one.

mlx's CPU backend calls cblas_sgemm/cblas_dgemm/cblas_cgemm, and on Linux
libmlx.so links the system OpenBLAS through the bare soname
``libopenblas.so.0`` (DT_NEEDED, no RUNPATH). torch CPU wheels bundle
their own ``libopenblas.so.0`` under the same soname with a different
symbol set: their libtorch_cpu.so needs ``sbgemm_``, which the Arch
system build does not define. One soname, two incompatible files: in
``import mlx.core; import torch`` the loader binds the soname to the
system copy first, and torch dies with
``libtorch_cpu.so: undefined symbol: sbgemm_``. Reverse order happens to
work because torch's copy is a superset for the three cblas symbols mlx
uses.

The vendor subcommand applies the standard auditwheel-style fix (numpy
ships its OpenBLAS the same way, as ``libscipy_openblas64_-<hash>.so``):
copy the build host's ``libopenblas.so.0`` into ``mlx/lib/`` under a
content-hashed soname, rewrite libmlx.so's NEEDED entry to that name,
and give libmlx.so a ``$ORIGIN`` RUNPATH. Nothing else in the process
uses the hashed name, so mlx and torch each keep their own BLAS and the
import order stops mattering.

The wheel's system requirements only shrink: it needed the system
openblas package before (which itself pulls the gcc runtime); it needs
only that runtime after. The PKGBUILD builds from source against system
openblas and does not use this script.

Subcommands:
  vendor WHEEL [--openblas PATH] [--patchelf BIN]
      Rewrite WHEEL in place. Needs the `patchelf` binary; the wheel is
      left untouched when libmlx.so has no bare libopenblas.so.0 NEEDED.
      Every non-glibc member in its transitive NEEDED chain must be in
      the same directory. GCC runtime licence texts (COPYING3,
      COPYING.RUNTIME, and COPYING.LIB where applicable) are copied from
      a licences directory next to the OpenBLAS library, then from the
      vendored scripts/gcc-licences directory, then from the toolchain's
      system licence directories; setting MLX_OMARCHY_GCC_LICENSE_DIR
      replaces that search with the given directory.
  check WHEEL [WHEEL ...]
      Exit nonzero if any wheel still carries the bare soname or an
      inconsistent vendored entry. Pure ELF parsing, no patchelf needed.

Both subcommands skip wheels whose libmlx.so is a Mach-O image (non-
Linux builds carry no DT_NEEDED table).
"""

import argparse
import base64
import contextlib
import errno
import hashlib
import os
import secrets
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

try:
    import lzma as _lzma
except ImportError:
    _lzma = None
try:
    from compression import zstd as _zstd
except ImportError:
    _zstd = None

_ZIP_READ_ERRORS = tuple(
    err
    for err in (
        zipfile.BadZipFile,
        zlib.error,
        EOFError,
        NotImplementedError,
        RuntimeError,
        OSError,
        getattr(_lzma, "LZMAError", None),
        getattr(_zstd, "ZstdError", None),
    )
    if err is not None
)

LIBMLX_MEMBER = "mlx/lib/libmlx.so"
LIBMLX_LIB64_MEMBER = "mlx/lib64/libmlx.so"
BARE_SONAME = "libopenblas.so.0"
# Sonames glibc always provides; never ship these in the wheel.
GIBC_SONAMES = {"libc.so.6", "libm.so.6", "libpthread.so.0", "libdl.so.2",
                "librt.so.1"}
MACHO_MAGICS = {
    b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf",
    b"\xce\xfa\xed\xfe",
    b"\xcf\xfa\xed\xfe",
    b"\xca\xfe\xba\xbe",
}

# ELF constants (ELF64 little-endian only; both supported wheel targets
# - aarch64 and x86_64 - use that format).
PT_LOAD = 1
PT_DYNAMIC = 2
DT_NULL = 0
DT_NEEDED = 1
DT_STRTAB = 5
DT_STRSZ = 10
DT_SONAME = 14
DT_RUNPATH = 29
GCC_RUNTIME_PREFIXES = ("libgfortran.", "libgomp.", "libquadmath.", "libgcc_s.")
LICENSE_DIR = "mlx/lib/licences"
# Licence texts shipped with this repository, so a wheel can carry the GCC
# runtime licence text without depending on the build host's toolchain
# licence directory. The x86_64 runtime closure also needs COPYING.LIB,
# whose text is toolchain specific and is not vendored here.
VENDORED_GCC_LICENCE_DIR = Path(__file__).resolve().parent / "gcc-licences"

MAX_RUNTIME_LIB_BYTES = 256 << 20  # 256 MiB cap for vendored runtime .so files
MAX_LICENSE_BYTES = 1 << 20        # 1 MiB cap for GCC runtime licence texts
_READ_CHUNK_BYTES = 1 << 20        # 1 MiB streaming chunk

_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NOCTTY = getattr(os, "O_NOCTTY", 0)


def _validate_fs_path(path, *, label="path"):
    if not isinstance(path, (str, os.PathLike)):
        raise ValueError(f"invalid {label}: {path!r}")
    try:
        raw = os.fspath(path)
    except TypeError as exc:
        raise ValueError(f"invalid {label}: {path!r}") from exc
    if not isinstance(raw, str) or not raw or "\x00" in raw:
        raise ValueError(f"invalid {label}: {path!r}")
    try:
        os.fsencode(raw)
    except UnicodeEncodeError as exc:
        raise ValueError(f"invalid {label}: {path!r}") from exc
    return raw


def _validate_max_bytes(max_bytes):
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise ValueError(
            f"max_bytes must be a non-negative integer, got {max_bytes!r}"
        )
    return max_bytes


def _is_safe_soname_component(dep):
    return (
        isinstance(dep, str)
        and bool(dep)
        and dep not in (".", "..")
        and "/" not in dep
        and "\\" not in dep
        and "\x00" not in dep
    )


def _validate_soname_component(dep):
    if not _is_safe_soname_component(dep):
        raise SystemExit(f"unsafe runtime library name in NEEDED chain: {dep!r}")
    return dep


def _open_regular_readonly(path, *, max_bytes=None, label="input path"):
    raw_path = _validate_fs_path(path, label=label)
    limit = None if max_bytes is None else _validate_max_bytes(max_bytes)
    fd = os.open(raw_path, os.O_RDONLY | _O_NONBLOCK | _O_CLOEXEC | _O_NOCTTY)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing non-regular file: {raw_path}")
        if limit is not None and st.st_size > limit:
            raise ValueError(f"file exceeds {limit} bytes: {raw_path}")
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise
    return fd, raw_path


def _read_regular_file(path, *, max_bytes, label="input path"):
    """Read a regular file up to max_bytes without blocking on FIFOs/devices.

    Follows symlinks to regular files (such as versioned soname links);
    symlinks to FIFOs, directories, or devices are refused after fstat.
    """
    limit = _validate_max_bytes(max_bytes)
    fd, raw_path = _open_regular_readonly(path, max_bytes=limit, label=label)
    try:
        parts = []
        total = 0
        read_cap = limit + 1
        while total < read_cap:
            want = min(_READ_CHUNK_BYTES, read_cap - total)
            chunk = os.read(fd, want)
            if not chunk:
                break
            total += len(chunk)
            if total > limit:
                raise ValueError(f"file exceeds {limit} bytes: {raw_path}")
            parts.append(chunk)
        return b"".join(parts)
    finally:
        os.close(fd)


def _sha256_file_and_size(path, *, chunk_size=_READ_CHUNK_BYTES):
    """Stream SHA-256 hex digest and byte length of a regular file."""
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size <= 0:
        raise ValueError(
            f"chunk_size must be a positive integer, got {chunk_size!r}"
        )
    fd, _ = _open_regular_readonly(path, label="wheel path")
    try:
        digest = hashlib.sha256()
        total = 0
        while True:
            chunk = os.read(fd, chunk_size)
            if not chunk:
                break
            digest.update(chunk)
            total += len(chunk)
        return digest.hexdigest(), total
    finally:
        os.close(fd)


@contextlib.contextmanager
def _open_wheel_zip(wheel_path):
    """Open a regular wheel file as a ZipFile without blocking on FIFOs."""
    fd, _ = _open_regular_readonly(wheel_path, label="wheel path")
    try:
        fh = os.fdopen(fd, "rb")
    except BaseException:
        with contextlib.suppress(OSError):
            os.close(fd)
        raise
    with fh, zipfile.ZipFile(fh) as zf:
        yield zf


def _cstr(buf, off, end=None):
    limit = len(buf) if end is None else end
    if off < 0 or off >= limit:
        raise ValueError("ELF string table offset out of bounds")
    nul = buf.find(b"\x00", off, limit)
    if nul < 0:
        raise ValueError("unterminated string in ELF string table")
    return buf[off:nul].decode("utf-8", "replace")


def parse_elf_needed(buf):
    """Return (needed_names, runpath_or_None, soname_or_None) for ELF64 LE."""
    if buf[:4] in MACHO_MAGICS:
        return None
    if buf[:4] != b"\x7fELF":
        raise ValueError("not an ELF or Mach-O image")
    if len(buf) < 64:
        raise ValueError("truncated ELF header")
    if buf[5] != 1:  # EI_DATA little-endian
        raise ValueError("only little-endian ELF is supported")
    if buf[4] != 2:  # ELFCLASS64
        raise ValueError("only ELF64 is supported")

    try:
        e_phoff = struct.unpack_from("<Q", buf, 0x20)[0]
        e_phentsize, e_phnum = struct.unpack_from("<HH", buf, 0x36)
        loads = []
        dynamic = None
        for i in range(e_phnum):
            base = e_phoff + i * e_phentsize
            p_type, _, p_offset, p_vaddr = struct.unpack_from("<IIQQ", buf, base)
            p_filesz = struct.unpack_from("<Q", buf, base + 0x20)[0]
            if p_type in (PT_LOAD, PT_DYNAMIC):
                if p_offset > len(buf) or p_filesz > len(buf) - p_offset:
                    raise ValueError("truncated ELF segment")
            if p_type == PT_LOAD:
                loads.append((p_vaddr, p_offset, p_filesz))
            elif p_type == PT_DYNAMIC:
                dynamic = (p_offset, p_filesz)
        if dynamic is None:
            raise ValueError("ELF has no PT_DYNAMIC segment")

        def vaddr_to_off(vaddr):
            for seg_vaddr, seg_off, seg_filesz in loads:
                if seg_vaddr <= vaddr < seg_vaddr + seg_filesz:
                    return seg_off + (vaddr - seg_vaddr), seg_off + seg_filesz
            raise ValueError(f"ELF vaddr {vaddr:#x} not in any PT_LOAD")

        dyn_off, dyn_size = dynamic
        strtab_off = None
        strtab_end = None
        strtab_size = None
        has_dt_null = False
        entries = []
        for i in range(dyn_size // 16):
            d_tag, d_val = struct.unpack_from("<qQ", buf, dyn_off + i * 16)
            if d_tag == DT_NULL:
                has_dt_null = True
                break
            entries.append((d_tag, d_val))
            if d_tag == DT_STRTAB:
                strtab_off, strtab_end = vaddr_to_off(d_val)
            elif d_tag == DT_STRSZ:
                strtab_size = d_val
    except (IndexError, OverflowError, struct.error) as exc:
        raise ValueError(f"truncated ELF image: {exc}") from exc
    if not has_dt_null:
        raise ValueError("ELF dynamic section has no DT_NULL terminator")
    if strtab_off is None:
        raise ValueError("ELF dynamic section has no DT_STRTAB")
    if strtab_off < 0 or strtab_off >= strtab_end or strtab_end > len(buf):
        raise ValueError("ELF DT_STRTAB offset out of bounds")
    if strtab_size is not None:
        if strtab_size > strtab_end - strtab_off:
            raise ValueError("ELF DT_STRSZ exceeds PT_LOAD segment")
        strtab_end = strtab_off + strtab_size

    needed, runpath, soname = [], None, None
    for d_tag, d_val in entries:
        if d_tag == DT_NEEDED:
            needed.append(_cstr(buf, strtab_off + d_val, strtab_end))
        elif d_tag == DT_RUNPATH:
            runpath = _cstr(buf, strtab_off + d_val, strtab_end)
        elif d_tag == DT_SONAME:
            soname = _cstr(buf, strtab_off + d_val, strtab_end)
    return needed, runpath, soname


def runtime_libraries(needed):
    """NEEDED entries not provided by glibc, so they must ship in the wheel
    (libgfortran.so.5, libgomp.so.1, libgcc_s.so.1, ...)."""
    return [n for n in needed
            if n not in GIBC_SONAMES and not n.startswith("ld-linux")]


def vendor_runtime_additions(openblas_src, blas_needed):
    """Copy the complete non-glibc NEEDED closure and GCC licence texts."""
    additions = {}
    src_dir = Path(openblas_src).parent
    validated_needed = [_validate_soname_component(dep) for dep in blas_needed]
    pending = list(runtime_libraries(validated_needed))
    seen = set()
    while pending:
        dep = _validate_soname_component(pending.pop(0))
        if dep in seen:
            continue
        seen.add(dep)
        dep_path = src_dir / dep
        try:
            data = _read_regular_file(
                dep_path,
                max_bytes=MAX_RUNTIME_LIB_BYTES,
                label="runtime library",
            )
        except FileNotFoundError as exc:
            raise SystemExit(
                f"runtime library in NEEDED chain not found: {dep_path}"
            ) from exc
        except (OSError, ValueError) as exc:
            raise SystemExit(
                f"cannot read runtime library {dep_path}: {exc}"
            ) from exc
        additions[f"mlx/lib/{dep}"] = data
        try:
            parsed = parse_elf_needed(data)
        except ValueError as exc:
            raise SystemExit(
                f"cannot inspect runtime library {dep_path}: {exc}"
            ) from exc
        if parsed is None:
            raise SystemExit(f"runtime library is not ELF: {dep_path}")
        dep_needed = [_validate_soname_component(n) for n in parsed[0]]
        pending.extend(n for n in runtime_libraries(dep_needed) if n not in seen)

    license_dirs = (src_dir / "licences", VENDORED_GCC_LICENCE_DIR,
                    Path("/usr/share/licenses/gcc-libs"),
                    Path("/usr/share/doc/gcc"))
    if licence_dir := os.environ.get("MLX_OMARCHY_GCC_LICENSE_DIR"):
        license_dirs = (Path(licence_dir),)
    required = set()
    if any(n.startswith(("libgfortran.", "libgomp.", "libgcc_s.")) for n in seen):
        required.update(("COPYING3", "COPYING.RUNTIME"))
    if any(n.startswith("libquadmath.") for n in seen):
        required.add("COPYING.LIB")
    for name in sorted(required):
        data = None
        for directory in license_dirs:
            candidate = directory / name
            try:
                data = _read_regular_file(
                    candidate,
                    max_bytes=MAX_LICENSE_BYTES,
                    label="licence path",
                )
                break
            except (FileNotFoundError, NotADirectoryError):
                continue
            except (OSError, ValueError) as exc:
                raise SystemExit(
                    f"cannot read GCC runtime licence text {candidate}: {exc}"
                ) from exc
        if data is None:
            raise SystemExit(f"GCC runtime licence text not found: {name}")
        additions[f"{LICENSE_DIR}/{name}"] = data
    return additions


def _fixed_info(info):
    """Copy a ZipInfo with a stable timestamp so rewrites are reproducible."""
    fixed = zipfile.ZipInfo(info.filename, date_time=(1980, 1, 1, 0, 0, 0))
    fixed.compress_type = zipfile.ZIP_DEFLATED
    fixed.external_attr = info.external_attr
    return fixed


def _record_name(infolist):
    records = [i.filename for i in infolist if i.filename.endswith(".dist-info/RECORD")]
    if len(records) != 1:
        raise SystemExit(f"expected exactly one dist-info/RECORD, found {records}")
    return records[0]


def _record_line(name, data):
    digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=")
    return f"{name},sha256={digest.decode('ascii')},{len(data)}\n"


def _rewrite_wheel(wheel_path, replace, additions):
    """Rewrite WHEEL with replaced members and additions; regenerate RECORD.

    Pins the parent directory via dir_fd, refuses symlink/directory/non-regular
    targets via lstat, stages into a unique sibling temp file created with
    O_CREAT|O_EXCL|O_NOFOLLOW, fsyncs and closes before atomic os.replace, and
    unlinks the temp file on any error without masking the original exception.
    Does not mutate replace or additions.
    """
    try:
        raw = _validate_fs_path(wheel_path, label="wheel path")
    except ValueError as exc:
        raise OSError(errno.EINVAL, str(exc), str(wheel_path)) from exc
    parent_str, name = os.path.split(raw)
    if not name or name in (".", ".."):
        raise OSError(errno.EINVAL, "invalid wheel path", raw)
    parent = parent_str or "."

    dir_fd = os.open(
        parent,
        os.O_RDONLY | _O_DIRECTORY | _O_NONBLOCK | _O_CLOEXEC,
    )
    try:
        dst_st = os.lstat(name, dir_fd=dir_fd)
        if stat.S_ISLNK(dst_st.st_mode):
            raise OSError(errno.ELOOP, "refusing to rewrite symlink", raw)
        if stat.S_ISDIR(dst_st.st_mode):
            raise OSError(errno.EISDIR, os.strerror(errno.EISDIR), raw)
        if not stat.S_ISREG(dst_st.st_mode):
            raise OSError(errno.EINVAL, "refusing to rewrite non-regular file", raw)

        in_fd = os.open(
            name,
            os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC | _O_NOCTTY,
            dir_fd=dir_fd,
        )
        try:
            in_st = os.fstat(in_fd)
            if not stat.S_ISREG(in_st.st_mode):
                raise OSError(errno.EINVAL, "refusing to rewrite non-regular file", raw)
            in_file = os.fdopen(in_fd, "rb")
        except BaseException:
            with contextlib.suppress(OSError):
                os.close(in_fd)
            raise

        tmp_name = None
        try:
            with in_file, zipfile.ZipFile(in_file) as zin:
                infolist = zin.infolist()
                record_name = _record_name(infolist)

                open_flags = (
                    os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC
                )
                tmp_fd = None
                for _ in range(16):
                    candidate = f".openblas_isolation.{secrets.token_hex(8)}.tmp"
                    try:
                        tmp_fd = os.open(candidate, open_flags, 0o600, dir_fd=dir_fd)
                    except FileExistsError:
                        continue
                    tmp_name = candidate
                    break
                if tmp_fd is None or tmp_name is None:
                    raise OSError(errno.EEXIST, "cannot create unique temp wheel", raw)

                try:
                    tmp_st = os.fstat(tmp_fd)
                    if not stat.S_ISREG(tmp_st.st_mode):
                        raise OSError(
                            errno.EINVAL, "staged wheel is not a regular file", raw
                        )
                    out_file = os.fdopen(tmp_fd, "wb")
                except BaseException:
                    with contextlib.suppress(OSError):
                        os.close(tmp_fd)
                    raise

                try:
                    lines = []
                    remaining_additions = dict(additions)
                    zout = zipfile.ZipFile(out_file, "w")
                    try:
                        for info in infolist:
                            if info.filename == record_name:
                                continue
                            if info.filename in replace:
                                data = replace[info.filename]
                                remaining_additions.pop(info.filename, None)
                            elif info.filename in remaining_additions:
                                data = remaining_additions.pop(info.filename)
                            else:
                                data = zin.read(info.filename)
                            fixed_info = _fixed_info(info)
                            zout.writestr(fixed_info, data)
                            lines.append(_record_line(fixed_info.filename, data))
                        for add_name in sorted(remaining_additions):
                            data = remaining_additions[add_name]
                            zout.writestr(_fixed_info(zipfile.ZipInfo(add_name)), data)
                            lines.append(_record_line(add_name, data))
                        lines.append(f"{record_name},,\n")
                        zout.writestr(
                            _fixed_info(zipfile.ZipInfo(record_name)), "".join(lines)
                        )
                    except BaseException:
                        with contextlib.suppress(Exception):
                            zout.close()
                        raise
                    zout.close()
                    out_file.flush()
                    os.fchmod(out_file.fileno(), stat.S_IMODE(in_st.st_mode) & 0o777)
                    os.fsync(out_file.fileno())
                except BaseException:
                    with contextlib.suppress(OSError):
                        out_file.close()
                    raise
                # Close before publication so delayed close errors abort cleanly.
                out_file.close()

            os.replace(tmp_name, name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except BaseException:
            if tmp_name is not None:
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name, dir_fd=dir_fd)
            raise
    finally:
        os.close(dir_fd)


def _run_patchelf(patchelf, args):
    result = subprocess.run(
        [patchelf, *args], capture_output=True, text=True
    )
    if result.returncode != 0:
        raise SystemExit(
            f"patchelf {' '.join(args)} failed:\n{result.stdout}{result.stderr}"
        )
    return result.stdout


def _wheel_label(wheel_path):
    try:
        raw = os.fspath(wheel_path)
    except TypeError:
        return repr(wheel_path)
    if isinstance(raw, str):
        return os.path.basename(raw.rstrip("/")) or raw or repr(wheel_path)
    return repr(wheel_path)


def vendor(wheel_path, openblas_src, patchelf):
    raw_wheel = _validate_fs_path(wheel_path, label="wheel path")
    wheel_display = Path(raw_wheel)
    with _open_wheel_zip(raw_wheel) as zf:
        try:
            libmlx = zf.read(LIBMLX_MEMBER)
        except KeyError:
            print(f"[vendor] {wheel_display.name}: no {LIBMLX_MEMBER}, nothing to do")
            return
    parsed = parse_elf_needed(libmlx)
    if parsed is None:
        print(f"[vendor] {wheel_display.name}: libmlx.so is Mach-O, nothing to do")
        return
    needed, runpath, _ = parsed
    for dep in needed:
        _validate_soname_component(dep)
    if BARE_SONAME not in needed:
        print(
            f"[vendor] {wheel_display.name}: libmlx.so has no bare {BARE_SONAME}"
            " NEEDED, already isolated"
        )
        return

    src = Path(openblas_src)
    try:
        src_bytes = _read_regular_file(
            src,
            max_bytes=MAX_RUNTIME_LIB_BYTES,
            label="openblas source library",
        )
    except FileNotFoundError as exc:
        raise SystemExit(
            f"openblas source library not found: {src}; "
            "install the distribution openblas package or pass --openblas"
        ) from exc
    except (OSError, ValueError) as exc:
        raise SystemExit(
            f"cannot read openblas source library {src}: {exc}"
        ) from exc
    short_hash = hashlib.sha256(src_bytes).hexdigest()[:10]
    vendored_name = f"libopenblas-{short_hash}.so.0"

    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        patched_mlx = work / "libmlx.so"
        patched_blas = work / vendored_name
        patched_blas.write_bytes(src_bytes)
        _run_patchelf(patchelf, ["--set-soname", vendored_name, str(patched_blas)])
        _run_patchelf(patchelf, ["--add-rpath", "$ORIGIN", str(patched_blas)])
        patched_mlx.write_bytes(libmlx)
        _run_patchelf(
            patchelf,
            ["--replace-needed", BARE_SONAME, vendored_name, str(patched_mlx)],
        )
        _run_patchelf(patchelf, ["--add-rpath", "$ORIGIN", str(patched_mlx)])

        # Read back through the ELF parser instead of trusting patchelf.
        blas_needed, _, blas_soname = parse_elf_needed(patched_blas.read_bytes())
        if blas_soname != vendored_name:
            raise SystemExit(f"vendored soname wrong: {blas_soname!r}")
        needed, runpath, soname = parse_elf_needed(patched_mlx.read_bytes())
        for dep in needed:
            _validate_soname_component(dep)
        if BARE_SONAME in needed or vendored_name not in needed:
            raise SystemExit(f"patched NEEDED set wrong: {needed}")
        if not runpath or "$ORIGIN" not in runpath.split(":"):
            raise SystemExit(f"patched RUNPATH wrong: {runpath!r}")

        additions = {f"mlx/lib/{vendored_name}": patched_blas.read_bytes()}
        runtime_additions = vendor_runtime_additions(src, blas_needed)
        for member in list(runtime_additions):
            if member.startswith("mlx/lib/") and runtime_additions[member][:4] == b"\x7fELF":
                path = work / Path(member).name
                path.write_bytes(runtime_additions[member])
                _run_patchelf(patchelf, ["--add-rpath", "$ORIGIN", str(path)])
                runtime_additions[member] = path.read_bytes()
        additions.update(runtime_additions)
        _rewrite_wheel(
            raw_wheel,
            replace={LIBMLX_MEMBER: patched_mlx.read_bytes()},
            additions=additions,
        )

    failures = check(raw_wheel)
    if failures:
        raise SystemExit("vendored wheel failed its own check:\n" + "\n".join(failures))
    digest, wheel_size = _sha256_file_and_size(raw_wheel)
    print(f"[vendor] vendored {src} as mlx/lib/{vendored_name}")
    print(f"[vendor] {wheel_display}: sha256={digest} size={wheel_size}")


def check_layout(wheel_path):
    """Refuse a wheel whose libmlx.so is not in mlx/lib/.

    A build on a libdir-lib64 host (Fedora convention) otherwise puts
    libmlx.so in mlx/lib64/ while core.so carries RUNPATH $ORIGIN/lib,
    and import mlx.core fails on the installed wheel.
    """
    label = _wheel_label(wheel_path)
    failures = []
    try:
        with _open_wheel_zip(wheel_path) as zf:
            names = set(zf.namelist())
    except (*_ZIP_READ_ERRORS, ValueError) as exc:
        return [f"{label}: unreadable wheel: {exc}"]
    if LIBMLX_MEMBER not in names:
        failures.append(f"missing {LIBMLX_MEMBER}: the wheel cannot load")
    if LIBMLX_LIB64_MEMBER in names:
        failures.append(
            f"{LIBMLX_LIB64_MEMBER} present: built with the host lib64 "
            "convention; rebuild with -DCMAKE_INSTALL_LIBDIR=lib"
        )
    return failures


def check(wheel_path):
    """Return a list of failure strings; empty means the wheel is isolated."""
    label = _wheel_label(wheel_path)
    try:
        with _open_wheel_zip(wheel_path) as zf:
            names = set(zf.namelist())
            if LIBMLX_MEMBER not in names:
                return []
            try:
                libmlx_bytes = zf.read(LIBMLX_MEMBER)
            except _ZIP_READ_ERRORS as exc:
                return [f"{label}: {LIBMLX_MEMBER} unreadable: {exc}"]
            try:
                parsed = parse_elf_needed(libmlx_bytes)
            except ValueError as exc:
                return [f"{label}: {LIBMLX_MEMBER} unreadable: {exc}"]
            if parsed is None:
                return []
            needed, runpath, _ = parsed
            members = {n for n in names if n.startswith("mlx/lib/libopenblas-")}

            failures = []
            safe_needed = []
            for dep in needed:
                if not _is_safe_soname_component(dep):
                    failures.append(
                        f"{label}: {LIBMLX_MEMBER} has unsafe NEEDED name {dep!r}"
                    )
                else:
                    safe_needed.append(dep)
            if BARE_SONAME in safe_needed:
                failures.append(
                    f"{label}: libmlx.so NEEDS bare {BARE_SONAME}; "
                    "run the vendor step (scripts/build-wheel.sh) so torch and mlx "
                    "do not resolve one soname to two different libraries"
                )
            vendored = [n for n in safe_needed if n.startswith("libopenblas-")]
            for name in vendored:
                member = f"mlx/lib/{name}"
                if member not in members:
                    failures.append(
                        f"{label}: NEEDED {name} but {member} is not in the wheel"
                    )
            if vendored and (not runpath or "$ORIGIN" not in runpath.split(":")):
                failures.append(f"{label}: libmlx.so RUNPATH {runpath!r} lacks $ORIGIN")
            if not vendored and members:
                failures.append(
                    f"{label}: carries {sorted(members)} but nothing NEEDS them"
                )
            chain = set(members)
            pending = list(members)
            while pending:
                member = pending.pop()
                try:
                    member_bytes = zf.read(member)
                except (KeyError, *_ZIP_READ_ERRORS) as exc:
                    failures.append(
                        f"{label}: cannot read vendored library {member}: {exc}"
                    )
                    continue
                try:
                    parsed_member = parse_elf_needed(member_bytes)
                except ValueError:
                    parsed_member = None
                if parsed_member is None:
                    failures.append(f"{label}: cannot parse vendored library {member}")
                    continue
                deps = parsed_member[0]
                if not parsed_member[1] or "$ORIGIN" not in parsed_member[1].split(":"):
                    failures.append(
                        f"{label}: {member} RUNPATH {parsed_member[1]!r} lacks $ORIGIN"
                    )
                safe_deps = []
                for dep in deps:
                    if not _is_safe_soname_component(dep):
                        failures.append(
                            f"{label}: {member} has unsafe NEEDED name {dep!r}"
                        )
                    else:
                        safe_deps.append(dep)
                for dep in runtime_libraries(safe_deps):
                    dep_member = f"mlx/lib/{dep}"
                    if dep_member not in names:
                        failures.append(
                            f"{label}: {member} NEEDS {dep} but {dep_member} is not in the wheel"
                        )
                    elif dep_member not in chain:
                        chain.add(dep_member)
                        pending.append(dep_member)
            for member in chain:
                lib = Path(member).name
                texts = (
                    ("COPYING3", "COPYING.RUNTIME")
                    if lib.startswith(("libgfortran.", "libgomp.", "libgcc_s."))
                    else ("COPYING.LIB",)
                    if lib.startswith("libquadmath.")
                    else ()
                )
                for text in texts:
                    licence = f"{LICENSE_DIR}/{text}"
                    if licence not in names:
                        failures.append(
                            f"{label}: {lib} lacks licence file {licence}"
                        )
            return failures
    except (*_ZIP_READ_ERRORS, ValueError) as exc:
        return [f"{label}: unreadable wheel: {exc}"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    p_vendor = sub.add_parser("vendor", help="isolate the wheel's OpenBLAS in place")
    p_vendor.add_argument("wheel")
    p_vendor.add_argument("--openblas", default="/usr/lib/libopenblas.so.0")
    p_vendor.add_argument("--patchelf", default=shutil.which("patchelf"))
    p_check = sub.add_parser("check", help="verify wheel isolation; nonzero on failure")
    p_check.add_argument("wheels", nargs="+")
    p_layout = sub.add_parser(
        "check-layout",
        help="verify libmlx.so lives in mlx/lib, not mlx/lib64; nonzero on failure",
    )
    p_layout.add_argument("wheels", nargs="+")
    args = parser.parse_args(argv)
    if args.command == "vendor":
        if not args.patchelf:
            raise SystemExit(
                "patchelf not found; install it (pip install patchelf works "
                "inside the build venv) or pass --patchelf"
            )
        vendor(args.wheel, args.openblas, args.patchelf)
    elif args.command == "check-layout":
        failures = []
        for wheel in args.wheels:
            failures.extend(check_layout(wheel))
        if failures:
            print("\n".join(failures), file=sys.stderr)
            sys.exit(1)
        print(f"OK: {len(args.wheels)} wheel(s) in mlx/lib layout")
    else:
        failures = []
        for wheel in args.wheels:
            failures.extend(check(wheel))
        if failures:
            print("\n".join(failures), file=sys.stderr)
            sys.exit(1)
        print(f"OK: {len(args.wheels)} wheel(s) isolated")


if __name__ == "__main__":
    main()
