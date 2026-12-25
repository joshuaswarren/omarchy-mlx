#!/usr/bin/env python3
"""check-compute-kernel-wiring: static consistency gate for ComputeKernel.

Commit 5f05b1ee2 ("Bonsai family") landed shader dispatch rows that
referenced 17 ComputeKernel::Bonsai* values the overlay compute.h never
declared, so the feature never compiled. Nothing caught it because the
wiring spans four places with no cross-check:

  overlay/.../compute.h   enum class ComputeKernel { ... };
  overlay/.../compute.cpp ShaderBytes shader_bytes(ComputeKernel) switch
  overlay/.../CMakeLists  omarchy_shader(<name> ...) embeds SPIR-V blobs
  overlay/**              ComputeKernel::<Value> dispatch references

This gate re-derives those sets from the tree and fails when:

  1. a referenced ComputeKernel::<Value> is not declared in compute.h;
  2. a shader_bytes() row returns a symbol with no omarchy_shader() target
     (missing shader/SPIR-V build line);
  3. an omarchy_shader() target is never returned by any row (counts drift);
  4. a referenced value has no dispatch row and is not a sentinel (Custom,
     Count): create_pipeline() would throw invalid_argument at runtime;
  5. a target name ending in _r<N> has missing, conflicting, or incorrect
     -DROWS_PER_SLOT defines (spec-constant/name drift);
  6. a shader_bytes() row pairs one blob with the size of another: the module
     is cut short, or read past its end;
  7. an omarchy_shader() target names a missing literal shader source.

INFO only (exit 0): declared values with no dispatch row and no reference.
These are dead entries kept for the append-only GPU-profile id convention;
the gate names them so the pile stays visible.

Pure stdlib text scan; no compiler, no network. Runtime is well under a
second on the full tree.

Usage:
  check_compute_kernel_wiring.py [repo_root]     (default: scripts/..)
Exit: 0 consistent, 1 inconsistent / unreadable inputs (fail-closed).
"""
import errno
import os
import re
import stat
import sys
from pathlib import Path

SENTINELS = {"Custom", "Count"}
SOURCE_SUFFIXES = {".cpp", ".cc", ".cu", ".h", ".hpp"}
MAX_SOURCE_BYTES = 16 << 20  # 16 MiB
_READ_CHUNK = 1 << 20
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_O_NOCTTY = getattr(os, "O_NOCTTY", 0)

ENUM_RE = re.compile(r"enum class ComputeKernel : uint16_t \{(.*?)\n\};", re.S)
ENUM_VALUE_RE = re.compile(r"^\s*([A-Za-z][A-Za-z0-9]*)\s*(?:=[^,]+)?,", re.M)
REF_RE = re.compile(r"ComputeKernel::([A-Za-z_]\w*)")
SWITCH_HEAD_RE = re.compile(r"ShaderBytes shader_bytes\(ComputeKernel kernel\) \{")
CASE_RE = re.compile(r"case ComputeKernel::([A-Za-z_]\w*):")
RETURN_RE = re.compile(r"return \{\s*(\w+),")
BLOB_SIZE_RE = re.compile(r"return\s*\{\s*(\w+),\s*(\w+)_size\s*\}")
SHADER_RE = re.compile(r"omarchy_shader\(\s*(\w+)\s+([^)]*)\)")
ROWS_PER_SLOT_RE = re.compile(r"_r(\d+)$")


def die(msg):
    sys.stderr.write("compute-kernel-wiring: %s\n" % msg)
    sys.exit(1)


def _validate_max_bytes(max_bytes):
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 0:
        raise ValueError("max_bytes must be a non-negative int: %r" % (max_bytes,))


def _validate_path(path, kind):
    try:
        raw_path = os.fspath(path)
    except TypeError as exc:
        raise ValueError("invalid %s: %r (%s)" % (kind, path, exc)) from exc
    if not isinstance(raw_path, str) or not raw_path or "\x00" in raw_path:
        raise ValueError("invalid %s: %r" % (kind, path))
    return raw_path


def _wrap_os_error(action, label, exc):
    detail = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
    msg = "%s %s: %s" % (action, label, detail)
    if isinstance(exc, OSError) and exc.errno is not None:
        return OSError(exc.errno, msg)
    return OSError(msg)


def _read_regular_bytes(path, max_bytes=MAX_SOURCE_BYTES, *, dir_fd=None,
                        display_path=None):
    """Read a regular file up to max_bytes without blocking on FIFOs.

    Follows symlinks so symlinked regular source files load normally; symlinks
    to FIFOs, devices, or directories (as well as dangling or looping symlinks)
    fail closed after open/fstat without blocking.
    """
    _validate_max_bytes(max_bytes)
    raw_path = _validate_path(path, "input path")
    label = display_path if display_path is not None else raw_path
    flags = os.O_RDONLY | _O_NONBLOCK | _O_CLOEXEC | _O_NOCTTY
    try:
        fd = os.open(raw_path, flags, dir_fd=dir_fd)
    except (OSError, ValueError) as exc:
        raise _wrap_os_error("cannot read", label, exc) from exc
    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            raise _wrap_os_error("cannot read", label, exc) from exc
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("refusing non-regular file: %s" % label)
        if st.st_size > max_bytes:
            raise ValueError("file exceeds %d bytes: %s" % (max_bytes, label))
        parts = []
        total = 0
        limit = max_bytes + 1
        while total < limit:
            want = min(_READ_CHUNK, limit - total)
            try:
                chunk = os.read(fd, want)
            except OSError as exc:
                raise _wrap_os_error("cannot read", label, exc) from exc
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError("file exceeds %d bytes: %s" % (max_bytes, label))
            parts.append(chunk)
        return b"".join(parts)
    finally:
        os.close(fd)


def _read_regular_text(path, max_bytes=MAX_SOURCE_BYTES, *, dir_fd=None,
                       display_path=None):
    """Read a regular UTF-8-with-replacement text file up to max_bytes."""
    raw = _read_regular_bytes(
        path, max_bytes=max_bytes, dir_fd=dir_fd, display_path=display_path,
    )
    text = raw.decode("utf-8", errors="replace")
    if "\r" in text:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
    return text


def _read_required_source(path, max_bytes=MAX_SOURCE_BYTES):
    try:
        return _read_regular_text(path, max_bytes=max_bytes)
    except FileNotFoundError:
        die("missing %s" % path)
    except OSError as exc:
        die(exc.strerror or str(exc))
    except ValueError as exc:
        die(str(exc))


def _open_directory(path, *, follow_symlinks):
    try:
        raw_path = _validate_path(path, "directory path")
    except ValueError as exc:
        die(str(exc))
    flags = os.O_RDONLY | _O_DIRECTORY | _O_NONBLOCK | _O_CLOEXEC | _O_NOCTTY
    if not follow_symlinks:
        flags |= _O_NOFOLLOW
    try:
        fd = os.open(raw_path, flags)
    except FileNotFoundError:
        die("missing %s" % path)
    except NotADirectoryError:
        die("not a directory: %s" % path)
    except (OSError, ValueError) as exc:
        detail = exc.strerror if isinstance(exc, OSError) and exc.strerror else str(exc)
        die("cannot traverse %s: %s" % (path, detail))
    try:
        try:
            st = os.fstat(fd)
        except OSError as exc:
            die("cannot traverse %s: %s" % (path, exc.strerror or exc))
        if not stat.S_ISDIR(st.st_mode):
            die("not a directory: %s" % path)
    except BaseException:
        os.close(fd)
        raise
    return fd


def parse_declared(header_text):
    m = ENUM_RE.search(header_text)
    if not m:
        die("cannot find 'enum class ComputeKernel : uint16_t' in compute.h")
    return set(ENUM_VALUE_RE.findall(m.group(1)))


def parse_references(overlay_root, max_bytes=MAX_SOURCE_BYTES):
    """Walk overlay_root fail-closed and collect ComputeKernel:: references.

    Traverses real directories iteratively (at most one directory descriptor
    open at a time), failing closed on unreadable or unsearchable directories,
    symlinked directories, symlink loops, unreadable/dangling/non-regular
    source files, and source files exceeding max_bytes. Symlinks to regular
    source files are followed and checked; dangling Emacs lock symlinks
    ('.#*') and non-source entries (other than symlinked directories, symlink
    loops, or symlinks whose target metadata cannot be inspected) are ignored.
    """
    _validate_max_bytes(max_bytes)
    try:
        root_path = Path(_validate_path(overlay_root, "directory path"))
    except ValueError as exc:
        die(str(exc))

    raw_refs = {}
    stack = [(root_path, True)]  # (dir_path, follow_symlinks_for_this_dir)
    while stack:
        current_dir, follow_dir = stack.pop()
        dir_fd = _open_directory(current_dir, follow_symlinks=follow_dir)
        subdirs = []
        try:
            # Verify search ('x') permission even on empty directories.
            try:
                os.stat(".", dir_fd=dir_fd)
                names = sorted(os.listdir(dir_fd))
            except OSError as exc:
                die("cannot traverse %s: %s" % (current_dir, exc.strerror or exc))

            for name in names:
                entry_path = current_dir / name
                try:
                    lst = os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
                except OSError as exc:
                    die("cannot inspect %s: %s" % (entry_path, exc.strerror or exc))

                mode = lst.st_mode
                if stat.S_ISDIR(mode):
                    subdirs.append(entry_path)
                    continue

                if stat.S_ISLNK(mode) and name.startswith(".#"):
                    try:
                        os.stat(name, dir_fd=dir_fd, follow_symlinks=True)
                    except FileNotFoundError:
                        continue
                    except OSError:
                        pass

                if stat.S_ISLNK(mode) and entry_path.suffix not in SOURCE_SUFFIXES:
                    try:
                        target_st = os.stat(name, dir_fd=dir_fd, follow_symlinks=True)
                    except OSError as exc:
                        if exc.errno in (errno.ENOENT, errno.ENOTDIR):
                            continue
                        die("cannot inspect %s: %s" % (entry_path, exc.strerror or exc))
                    if stat.S_ISDIR(target_st.st_mode):
                        die("refusing symlinked directory: %s" % entry_path)
                    continue

                if entry_path.suffix not in SOURCE_SUFFIXES:
                    continue

                if not stat.S_ISLNK(mode) and not stat.S_ISREG(mode):
                    die("refusing non-regular file: %s" % entry_path)

                try:
                    text = _read_regular_text(
                        name,
                        max_bytes=max_bytes,
                        dir_fd=dir_fd,
                        display_path=entry_path,
                    )
                except OSError as exc:
                    die(exc.strerror or str(exc))
                except ValueError as exc:
                    die(str(exc))
                for lineno, line in enumerate(text.splitlines(), 1):
                    for value in REF_RE.findall(line):
                        raw_refs.setdefault(value, []).append((entry_path, lineno))
        finally:
            os.close(dir_fd)

        for subdir in reversed(subdirs):
            stack.append((subdir, False))
    return {
        value: ["%s:%d" % (path, lineno) for path, lineno in sorted(locs)]
        for value, locs in raw_refs.items()
    }


def parse_switch(cpp_text):
    """Return (covered: value -> symbol, break_only: set(value))."""
    m = SWITCH_HEAD_RE.search(cpp_text)
    if not m:
        die("cannot find 'ShaderBytes shader_bytes(ComputeKernel kernel)' "
            "in compute.cpp")
    depth = 0
    start = cpp_text.index("{", m.start())
    for i in range(start, len(cpp_text)):
        if cpp_text[i] == "{":
            depth += 1
        elif cpp_text[i] == "}":
            depth -= 1
            if depth == 0:
                body = cpp_text[start + 1:i]
                break
    else:
        die("shader_bytes switch body is unbalanced")
    body = re.sub(r"\s+", " ", body)
    covered, break_only = {}, set()
    segments = CASE_RE.split(body)  # [pre, label, seg, label, seg, ...]
    for label, segment in zip(segments[1::2], segments[2::2]):
        ret = RETURN_RE.search(segment)
        if ret:
            covered[label] = ret.group(1)
        elif "break;" in segment:
            break_only.add(label)
    return covered, break_only


def parse_shader_targets(cmake_text):
    targets = {}
    for name, defs in SHADER_RE.findall(cmake_text):
        if name in targets:
            die("duplicate omarchy_shader target '%s'" % name)
        targets[name] = defs
    return targets


def main():
    if len(sys.argv) > 1:
        raw_root = sys.argv[1]
        if not raw_root or "\x00" in raw_root:
            die("invalid repo root: %r" % (raw_root,))
        root = Path(raw_root)
    else:
        root = Path(__file__).resolve().parent.parent
    omarchy = root / "overlay" / "mlx" / "backend" / "omarchy"
    header_text = _read_required_source(omarchy / "compute.h")
    cpp_text = _read_required_source(omarchy / "compute.cpp")
    cmake_text = _read_required_source(omarchy / "CMakeLists.txt")
    declared = parse_declared(header_text)
    refs = parse_references(root / "overlay")
    covered, break_only = parse_switch(cpp_text)
    targets = parse_shader_targets(cmake_text)

    failures = []

    undeclared = sorted(set(refs) - declared)
    if undeclared:
        failures.append(
            "referenced but not declared in compute.h:\n    " +
            "\n    ".join("%s (e.g. %s)" % (v, refs[v][0]) for v in undeclared))

    missing_shader = sorted({v for v, s in covered.items() if s not in targets})
    if missing_shader:
        failures.append(
            "dispatch rows with no omarchy_shader target:\n    " +
            "\n    ".join("%s -> %s" % (v, covered[v]) for v in missing_shader))

    unwired = sorted(set(targets) - set(covered.values()))
    if unwired:
        failures.append(
            "omarchy_shader targets never returned by a dispatch row:\n    " +
            "\n    ".join(unwired))

    unbacked = sorted(
        v for v in refs if v not in covered and v not in SENTINELS)
    if unbacked:
        failures.append(
            "referenced values with no shader_bytes dispatch row "
            "(create_pipeline would throw):\n    " +
            "\n    ".join("%s (e.g. %s)" % (v, refs[v][0]) for v in unbacked))

    bad_spec, missing_sources = [], []
    for name, defs in sorted(targets.items()):
        source, *flags = [arg.strip('"') for arg in defs.split()] or [""]
        # shortcut: check literal shader paths; use CMake's output if generated sources need checking.
        if source.startswith("shaders/") and not (omarchy / source).is_file():
            missing_sources.append(f"{name} -> {source}")
        m = ROWS_PER_SLOT_RE.search(name)
        if m:
            expected = f"-DROWS_PER_SLOT={m[1]}"
            if [flag for flag in flags if flag.startswith("-DROWS_PER_SLOT=")] != [expected]:
                bad_spec.append(f"{name}: expected exactly one {expected}")
    if bad_spec:
        failures.append(
            "_r<N> shader targets with wrong ROWS_PER_SLOT spec constant:\n    " +
            "\n    ".join(bad_spec))

    if missing_sources:
        failures.append(
            "omarchy_shader targets with no source file:\n    " +
            "\n    ".join(missing_sources))

    wrong_size = [
        "%s with %s_size" % (blob, size)
        for blob, size in BLOB_SIZE_RE.findall(cpp_text) if blob != size]
    if wrong_size:
        failures.append(
            "dispatch rows with the size of another blob:\n    " +
            "\n    ".join(wrong_size))

    dead = sorted(declared - set(covered) - set(break_only) - set(refs))
    dead = [v for v in dead if v not in SENTINELS]

    if failures:
        sys.stderr.write(
            "compute-kernel-wiring: %d problem(s)\n  - %s\n"
            % (len(failures), "\n  - ".join(failures)))
        sys.exit(1)

    print(
        "compute-kernel-wiring: ok — %d declared, %d referenced, "
        "%d dispatch rows, %d shader targets, %d dead entries"
        % (len(declared), len(refs), len(covered), len(targets), len(dead)))
    for v in dead:
        print("compute-kernel-wiring: info: declared but unreferenced and "
              "unwired (profile-id placeholder): %s" % v)


if __name__ == "__main__":
    main()
