#!/usr/bin/env python3
"""Verify the UPLOADED assets of a release, not a local build.

Local verification is not verification of what users download. This gate
downloads every wheel asset (plus any other hashed asset) from the named
GitHub release and checks each against what the release CLAIMS:

  1. sha256 matches the value recorded in the release notes, or in this
     repo's receipts/ when the notes carry none.
  2. Version metadata inside the wheel matches the wheel filename, the
     dist-info directory, and any version string the release records -
     a wheel named one generation while carrying another's metadata is
     the 2026-09-03 defect-1 shape.
  3. The build commit, when the artifact records one, is the tag's
     commit. A recorded commit that is NOT the tag's commit is a
     FAILURE. An artifact that records no commit at all is reported as
     a FINDING: it cannot be traced to a commit, which is the v0.3.2
     shape. (Builds since the stamping change record the commit in the
     version's local segment.)
  4. Feature strings the release claims are present in the compiled
     library. A ``-diag`` release must carry the profiling harness
     (MLX_OMARCHY_GPU_PROFILE) in libmlx.so; a stable release must NOT.
     Every string check runs against a positive control that is present
     in every build (MLX_DISABLE_COMPILE, baked in by
     overlay/mlx/backend/omarchy/compiled.cpp): if the control is
     missing, the check is broken, not passing.

Exit codes: 0 = verified (possibly with FINDINGs), 1 = FAILURE.

Usage:
  python3 scripts/verify-release-assets.py v0.3.3-diag.1
  python3 scripts/verify-release-assets.py v0.3.2 --repo OWNER/NAME
"""

import argparse
import hashlib
import json
import lzma
import os
import re
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

HASH_RE = re.compile(r"\b[0-9a-f]{64}\b")
PROFILE_STRING = b"MLX_OMARCHY_GPU_PROFILE"
CONTROL_STRING = b"MLX_DISABLE_COMPILE"
LIBMLX = "mlx/lib/libmlx.so"

HASH_CHUNK_BYTES = 1024 * 1024
MAX_ASSET_BYTES = 4 * 1024 * 1024 * 1024
MAX_TEXT_FILE_BYTES = 16 * 1024 * 1024
MAX_TOTAL_RECEIPT_BYTES = 64 * 1024 * 1024
MAX_METADATA_MEMBER_BYTES = 1 * 1024 * 1024
MAX_ZIP_MEMBER_SCAN_BYTES = 2 * 1024 * 1024 * 1024
MAX_ZIP_TOTAL_SCAN_BYTES = 4 * 1024 * 1024 * 1024
MAX_ZIP_MEMBERS = 50_000
MAX_ZIP_CENTRAL_DIR_BYTES = 16 * 1024 * 1024

_WHEEL_DIST_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9._]*[A-Za-z0-9])?$")

_PEP440_VERSION_RE = re.compile(
    r"^(?:[0-9]+!)?"
    r"[0-9]+(?:\.[0-9]+)*"
    r"(?:(?:a|b|rc)[0-9]+)?"
    r"(?:\.post[0-9]+)?"
    r"(?:\.dev[0-9]+)?"
    r"(?:\+[a-z0-9]+(?:[._][a-z0-9]+)*)?$",
    re.IGNORECASE,
)

_ZIP_READ_ERRORS = (
    zipfile.BadZipFile,
    zipfile.LargeZipFile,
    zlib.error,
    lzma.LZMAError,
    EOFError,
    MemoryError,
    RuntimeError,
    OSError,
    ValueError,
)
try:
    from compression.zstd import ZstdError as _ZstdError
except ImportError:
    _ZstdError = None
if _ZstdError is not None:
    _ZIP_READ_ERRORS = _ZIP_READ_ERRORS + (_ZstdError,)


def _open_regular_readonly(path, max_bytes=None):
    """Open an existing regular file without following symlinks or blocking."""
    if max_bytes is not None and max_bytes < 0:
        raise ValueError(f"max_bytes must be non-negative, got {max_bytes}")
    flags = (
        os.O_RDONLY
        | getattr(os, "O_NOFOLLOW", 0)
        | getattr(os, "O_NONBLOCK", 0)
        | getattr(os, "O_CLOEXEC", 0)
    )
    fd = os.open(os.fspath(path), flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError(f"refusing non-regular file: {path}")
        if max_bytes is not None and st.st_size > max_bytes:
            raise ValueError(
                f"file exceeds {max_bytes} bytes ({st.st_size} bytes): {path}"
            )
        return fd, st
    except BaseException:
        os.close(fd)
        raise


def _sha256_stream(fh, path, max_bytes=None, chunk_size=None):
    """Hash an open binary stream in fixed-size chunks, enforcing max_bytes."""
    if max_bytes is None:
        max_bytes = MAX_ASSET_BYTES
    if chunk_size is None:
        chunk_size = HASH_CHUNK_BYTES
    if max_bytes < 0:
        raise ValueError(f"max_bytes must be non-negative, got {max_bytes}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    h = hashlib.sha256()
    total = 0
    while True:
        remaining = max_bytes - total
        to_read = min(chunk_size, remaining + 1)
        chunk = fh.read(to_read)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"file exceeds {max_bytes} bytes: {path}")
        h.update(chunk)
    return h.hexdigest()


def _sha256_file(path, max_bytes=None, chunk_size=None):
    """Compute SHA-256 of a regular file via bounded chunked reads."""
    if max_bytes is None:
        max_bytes = MAX_ASSET_BYTES
    if chunk_size is None:
        chunk_size = HASH_CHUNK_BYTES
    fd, _ = _open_regular_readonly(path, max_bytes=max_bytes)
    try:
        fh = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        return _sha256_stream(fh, path, max_bytes=max_bytes,
                              chunk_size=chunk_size)


def _read_bytes_bounded(path, max_bytes=None, chunk_size=None):
    """Read a regular file's bytes up to max_bytes without blocking or following symlinks."""
    if max_bytes is None:
        max_bytes = MAX_TEXT_FILE_BYTES
    if chunk_size is None:
        chunk_size = HASH_CHUNK_BYTES
    if max_bytes < 0:
        raise ValueError(f"max_bytes must be non-negative, got {max_bytes}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    fd, _ = _open_regular_readonly(path, max_bytes=max_bytes)
    try:
        fh = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        chunks = []
        total = 0
        while True:
            remaining = max_bytes - total
            to_read = min(chunk_size, remaining + 1)
            chunk = fh.read(to_read)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"file exceeds {max_bytes} bytes: {path}")
            chunks.append(chunk)
    return b"".join(chunks)


def _read_text_bounded(path, max_bytes=None, chunk_size=None):
    """Read a regular UTF-8 text file up to max_bytes with replacement decoding."""
    return _read_bytes_bounded(
        path, max_bytes=max_bytes, chunk_size=chunk_size
    ).decode("utf-8", errors="replace")


def _read_zip_member_bounded(zf, member, max_bytes=None, chunk_size=None):
    """Read a zip member's uncompressed bytes, capped at max_bytes."""
    if max_bytes is None:
        max_bytes = MAX_METADATA_MEMBER_BYTES
    if chunk_size is None:
        chunk_size = HASH_CHUNK_BYTES
    if max_bytes < 0:
        raise ValueError(f"max_bytes must be non-negative, got {max_bytes}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    info = member if isinstance(member, zipfile.ZipInfo) else zf.getinfo(member)
    if info.file_size > max_bytes:
        raise ValueError(
            f"zip member {info.filename!r} exceeds {max_bytes} bytes "
            f"({info.file_size} bytes declared)"
        )
    chunks = []
    total = 0
    with zf.open(info, "r") as stream:
        while True:
            remaining = max_bytes - total
            to_read = min(chunk_size, remaining + 1)
            chunk = stream.read(to_read)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(
                    f"zip member {info.filename!r} exceeds {max_bytes} bytes"
                )
            chunks.append(chunk)
    return b"".join(chunks)


def _check_zip_directory_bounds(fh, max_members=None, max_cd_bytes=None):
    """Bound ZIP central-directory size and entry count before ZipFile parses it.

    Mirrors CPython zipfile._EndRecData/_EndRecData64/_RealGetContents and fails
    closed whenever the exact central directory cannot be validated.
    """
    if max_members is None:
        max_members = MAX_ZIP_MEMBERS
    if max_cd_bytes is None:
        max_cd_bytes = MAX_ZIP_CENTRAL_DIR_BYTES
    if max_members < 0:
        raise ValueError(f"max_members must be non-negative, got {max_members}")
    if max_cd_bytes < 0:
        raise ValueError(f"max_cd_bytes must be non-negative, got {max_cd_bytes}")
    file_size = fh.seek(0, os.SEEK_END)
    if file_size < 22:
        raise zipfile.BadZipFile("File is not a zip file")

    # Fast path: no archive comment (matches zipfile._EndRecData)
    fh.seek(file_size - 22)
    end_bytes = fh.read(22)
    if (len(end_bytes) == 22
            and end_bytes[:4] == b"PK\x05\x06"
            and end_bytes[-2:] == b"\x00\x00"):
        eocd_abs = file_size - 22
        eocd_rec = end_bytes
    else:
        tail_start = max(file_size - 65535 - 22, 0)
        fh.seek(tail_start)
        tail = fh.read(65535 + 22)
        start = tail.rfind(b"PK\x05\x06")
        if start < 0 or start + 22 > len(tail):
            raise zipfile.BadZipFile("File is not a zip file")
        eocd_abs = tail_start + start
        eocd_rec = tail[start:start + 22]

    _, _, entries_disk, entries_total, cd_size, _, _ = (
        struct.unpack_from("<HHHHIIH", eocd_rec, 4)
    )
    cd_end_abs = eocd_abs

    # ZIP64 EOCD locator and record (matches zipfile._EndRecData64)
    loc_offset = eocd_abs - 20
    if loc_offset >= 0:
        fh.seek(loc_offset)
        loc = fh.read(20)
        if len(loc) != 20:
            raise zipfile.BadZipFile("Truncated zip64 locator")
        sig, diskno, reloff, disks = struct.unpack("<4sIQI", loc)
        if sig == b"PK\x06\x07":
            if diskno != 0 or disks > 1:
                raise zipfile.BadZipFile(
                    "zipfiles that span multiple disks are not supported"
                )
            z64_offset = loc_offset - 56
            if reloff > z64_offset:
                raise zipfile.BadZipFile(
                    "Corrupt zip64 end of central directory locator"
                )
            fh.seek(reloff)
            extrasz = z64_offset - reloff
            z64 = fh.read(56)
            if len(z64) != 56:
                raise zipfile.BadZipFile("Truncated zip64 end of central directory")
            if not z64.startswith(b"PK\x06\x06") and reloff != z64_offset:
                fh.seek(z64_offset)
                extrasz = 0
                z64 = fh.read(56)
                if len(z64) != 56:
                    raise zipfile.BadZipFile(
                        "Truncated zip64 end of central directory"
                    )
            if not z64.startswith(b"PK\x06\x06"):
                raise zipfile.BadZipFile(
                    "Zip64 end of central directory record not found"
                )
            (_, sz, _, _, _, _, z64_disk_entries, z64_total_entries,
             z64_cd_size, z64_cd_offset) = struct.unpack("<4sQHHIIQQQQ", z64)
            if z64_cd_offset + z64_cd_size != reloff or sz + 12 != 56 + extrasz:
                raise zipfile.BadZipFile(
                    "Corrupt zip64 end of central directory record"
                )
            entries_disk = z64_disk_entries
            entries_total = z64_total_entries
            cd_size = z64_cd_size
            cd_end_abs = z64_offset - extrasz

    declared_entries = max(entries_disk, entries_total)
    if declared_entries > max_members:
        raise ValueError(
            f"archive has too many members ({declared_entries} > {max_members})"
        )
    if cd_size > max_cd_bytes:
        raise ValueError(
            f"archive central directory exceeds {max_cd_bytes} bytes "
            f"({cd_size} bytes)"
        )

    start_dir = cd_end_abs - cd_size
    if start_dir < 0 or start_dir + cd_size > file_size:
        raise zipfile.BadZipFile("Bad offset for central directory")
    fh.seek(start_dir)
    pos = 0
    actual_entries = 0
    while pos < cd_size:
        hdr = fh.read(46)
        if len(hdr) != 46:
            raise zipfile.BadZipFile("Truncated central directory")
        if hdr[:4] != b"PK\x01\x02":
            raise zipfile.BadZipFile("Bad magic number for central directory")
        actual_entries += 1
        if actual_entries > max_members:
            raise ValueError(
                f"archive has too many members (>{max_members})"
            )
        name_len, extra_len, comment_len = struct.unpack_from("<HHH", hdr, 28)
        pos += 46 + name_len + extra_len + comment_len
        if pos > cd_size:
            raise zipfile.BadZipFile("Truncated central directory")
        fh.seek(start_dir + pos)


def _scan_zip_member_needles(zf, member, needles, max_bytes=None,
                             chunk_size=None, stop_on_any=False,
                             bytes_scanned=None):
    """Stream-scan a zip member for byte needles with overlap, capped at max_bytes.

    Always drains the member to EOF (up to max_bytes) so zipfile verifies CRC-32
    and adds all read bytes to bytes_scanned[0] even if an error is raised.
    """
    if max_bytes is None:
        max_bytes = MAX_ZIP_MEMBER_SCAN_BYTES
    if chunk_size is None:
        chunk_size = HASH_CHUNK_BYTES
    if max_bytes < 0:
        raise ValueError(f"max_bytes must be non-negative, got {max_bytes}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    targets = tuple(n for n in needles if n)
    if not targets:
        return set(), 0
    info = member if isinstance(member, zipfile.ZipInfo) else zf.getinfo(member)
    if info.file_size > max_bytes:
        raise ValueError(
            f"zip member {info.filename!r} exceeds {max_bytes} bytes "
            f"({info.file_size} bytes declared)"
        )
    overlap = max(len(n) for n in targets) - 1
    found = set()
    remaining_targets = set(targets)
    searching = True
    total = 0
    tail = b""
    try:
        with zf.open(info, "r") as stream:
            while True:
                remaining = max_bytes - total
                to_read = min(chunk_size, remaining + 1)
                chunk = stream.read(to_read)
                if not chunk:
                    break
                total += len(chunk)
                if total > max_bytes:
                    raise ValueError(
                        f"zip member {info.filename!r} exceeds {max_bytes} bytes"
                    )
                if searching:
                    buf = tail + chunk
                    matched_now = [n for n in remaining_targets if n in buf]
                    for n in matched_now:
                        found.add(n)
                        remaining_targets.remove(n)
                    if (found and stop_on_any) or not remaining_targets:
                        searching = False
                        tail = b""
                    else:
                        tail = buf[-overlap:] if overlap else b""
    finally:
        if bytes_scanned is not None:
            bytes_scanned[0] += total
    return found, total


def _safe_asset_path(work, name):
    """Validate that an asset name is a flat filename inside work."""
    if not isinstance(name, str) or not name:
        raise ValueError("asset filename must be a non-empty string")
    if "\x00" in name:
        raise ValueError("asset filename contains NUL byte")
    if "/" in name or "\\" in name:
        raise ValueError("asset filename contains path separator")
    if name in (".", ".."):
        raise ValueError("asset filename is a relative directory reference")
    rel = Path(name)
    if rel.is_absolute() or rel.name != name or rel.parts != (name,):
        raise ValueError("asset filename is not a flat filename")
    work_dir = Path(work)
    candidate = work_dir / name
    if candidate.parent != work_dir:
        raise ValueError("asset path escapes work directory")
    return candidate


def _load_receipts(repo_root, tag, max_bytes=None, max_total_bytes=None):
    """Return [(filename, text), ...] for readable regular receipt files."""
    if max_bytes is None:
        max_bytes = MAX_TEXT_FILE_BYTES
    if max_total_bytes is None:
        max_total_bytes = MAX_TOTAL_RECEIPT_BYTES
    if max_bytes < 0:
        raise ValueError(f"max_bytes must be non-negative, got {max_bytes}")
    if max_total_bytes < 0:
        raise ValueError(
            f"max_total_bytes must be non-negative, got {max_total_bytes}"
        )
    loaded = []
    total_bytes = 0
    for r in receipt_paths(repo_root, tag):
        remaining = max_total_bytes - total_bytes
        if remaining <= 0:
            print(
                f"WARNING: skipping receipt {r.name}: total receipt budget "
                f"({max_total_bytes} bytes) exhausted",
                file=sys.stderr,
            )
            continue
        limit = min(max_bytes, remaining)
        try:
            raw = _read_bytes_bounded(r, max_bytes=limit)
        except (OSError, ValueError) as exc:
            if isinstance(exc, ValueError) and remaining < max_bytes:
                print(
                    f"WARNING: skipping receipt {r.name}: total receipt "
                    f"budget ({max_total_bytes} bytes) exceeded ({exc})",
                    file=sys.stderr,
                )
            else:
                print(f"WARNING: skipping unreadable receipt {r.name}: {exc}",
                      file=sys.stderr)
            continue
        total_bytes += len(raw)
        loaded.append((r.name, raw.decode("utf-8", errors="replace")))
    return loaded

# A release must carry a wheel for every platform the project serves.
# Stable releases serve x86_64 dev boxes AND aarch64 Apple Silicon (the
# target hardware); a stable release missing either cannot run the
# project's users and must not be announced. Diagnostics prereleases
# exist to profile the M1, so they require the aarch64 wheel. Where each
# wheel is built: docs/release.md.
REQUIRED_PLATFORMS = {
    False: ("linux_x86_64", "linux_aarch64"),
    True: ("linux_aarch64",),
}
WHERE_BUILT = {
    "linux_aarch64": "an aarch64 Apple Silicon host (cp314, glslc)",
    "linux_x86_64": "the dev box (cp311)",
}
# Fixed-name copy of the aarch64 wheel (no per-build stamp in the name), so omacom/omarchy-pkgs can follow the tag.
ALIAS_WHEEL = "omarchy-mlx-wheel-cp314-aarch64.whl"
# The Mesa commit this release was qualified on. omacom/omarchy-pkgs pins a Mesa commit by hand and its check() fails when
# the pin differs from this file in the tag tarball, so a release that needs a newer driver cannot publish unattended.
MESA_COMMIT_FILE = "packaging/qualified-mesa-commit"


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def die(msg):
    print(f"ERROR: {msg}", file=sys.stderr)
    sys.exit(2)


def release(repo, tag):
    proc = run(["gh", "release", "view", tag, "--repo", repo, "--json",
                "tagName,isPrerelease,isDraft,assets,body"])
    if proc.returncode != 0:
        die(f"gh release view {tag} failed: {proc.stderr.strip()}")
    return json.loads(proc.stdout)


def download_wheels(repo, tag, dest):
    proc = run(["gh", "release", "download", tag, "--repo", repo,
                "--pattern", "*.whl", "--dir", str(dest), "--clobber"])
    if proc.returncode != 0:
        die(f"gh release download {tag} failed: {proc.stderr.strip()}")
    return sorted(Path(dest).glob("*.whl"))


def download_asset(repo, tag, name, dest):
    """Download one asset. Works on drafts: gh resolves them for the owner."""
    proc = run(["gh", "release", "download", tag, "--repo", repo,
                "--pattern", name, "--dir", str(dest), "--clobber"])
    return proc.returncode == 0


def parse_sha256sums(text):
    """name -> sha256 from a SHA256SUMS asset (flat filenames)."""
    out = {}
    for line in text.splitlines():
        parts = line.split(None, 1)
        if len(parts) == 2 and HASH_RE.fullmatch(parts[0]):
            out[parts[1].strip().lstrip("*")] = parts[0]
    return out


def sums_coverage(asset_names, sums):
    """(stale, uncovered) between the uploaded assets and SHA256SUMS.

    A release must publish a SHA256SUMS that covers every asset; entries
    for assets that were not uploaded mean the sums were cut against a
    different asset set and the installer's `sha256sum -c` no longer
    describes what is actually there.
    """
    if not sums:
        return [], []
    stale = sorted(set(sums) - set(asset_names))
    uncovered = sorted(set(asset_names) - set(sums) - {"SHA256SUMS"})
    return stale, uncovered


def alias_failure(is_diag, alias, wheels):
    """None, or why the fixed-name wheel copy is missing or differs.

    A stable release carries ALIAS_WHEEL: byte-identical to its linux_aarch64
    wheel, so the distro package can name its source without the per-build
    stamp in the wheel's filename. A -diag release does not need it.
    """
    if is_diag:
        return None
    if alias is None:
        return (f"{ALIAS_WHEEL} is missing: a stable release carries a "
                "fixed-name copy of the linux_aarch64 wheel")
    stamped = [w for w in wheels if wheel_platform(w) == "linux_aarch64"]
    if not stamped:
        return f"{ALIAS_WHEEL} has no linux_aarch64 wheel to match"
    try:
        digest = _sha256_file(Path(alias))
    except (OSError, ValueError) as exc:
        return f"{ALIAS_WHEEL}: cannot read {Path(alias).name}: {exc}"
    read_errors = []
    for wheel in stamped:
        try:
            if _sha256_file(Path(wheel)) == digest:
                return None
        except (OSError, ValueError) as exc:
            read_errors.append(f"{Path(wheel).name}: {exc}")
    if read_errors:
        return (f"{ALIAS_WHEEL} could not be compared against the "
                f"linux_aarch64 wheel ({'; '.join(read_errors)})")
    return (f"{ALIAS_WHEEL} differs from the linux_aarch64 wheel "
            f"{', '.join(w.name for w in stamped)}: it must be a "
            "byte-identical copy")


def mesa_commit_failure(is_diag, text):
    """None, or why the tag's qualified Mesa commit file is missing or malformed."""
    if is_diag:
        return None
    if text is None:
        return (f"{MESA_COMMIT_FILE} is missing at the tag: a stable release records the Mesa commit it was "
                "qualified on")
    if not re.fullmatch(r"[0-9a-f]{40}\n?", text):
        return f"{MESA_COMMIT_FILE} must hold one full 40-digit lowercase commit, got {text.strip()[:60]!r}"
    return None


def tag_mesa_commit(repo, tag_commit_sha):
    """Text of MESA_COMMIT_FILE at the tag's commit, or None when it is absent."""
    proc = run(["gh", "api", f"repos/{repo}/contents/{MESA_COMMIT_FILE}?ref={tag_commit_sha}",
                "-H", "Accept: application/vnd.github.raw+json"])
    return proc.stdout if proc.returncode == 0 else None


def receipt_paths(repo_root, tag):
    """Receipt files recording a release: the dated vNNN name and legacy."""
    if not repo_root or not (repo_root / "receipts").is_dir():
        return []
    short = "v" + tag.lstrip("v").replace(".", "")
    found = []
    for pat in (f"*release-{tag}.md", f"*-{short}-release.md"):
        found += (repo_root / "receipts").glob(pat)
    return sorted(set(found))


def tag_commit(repo_root, repo, tag):
    """Full sha of the commit a tag points at (peels annotated tags)."""
    if repo_root:
        for spec in (f"{tag}^{{commit}}", tag):
            proc = run(["git", "-C", str(repo_root), "rev-parse", spec])
            if proc.returncode == 0:
                return proc.stdout.strip()
        proc = run(["git", "-C", str(repo_root), "fetch", "--quiet",
                    "origin", "tag", tag, "--no-tags", "--force"])
        if proc.returncode == 0:
            proc = run(["git", "-C", str(repo_root), "rev-parse",
                        f"{tag}^{{commit}}"])
            if proc.returncode == 0:
                return proc.stdout.strip()
    proc = run(["gh", "api", f"repos/{repo}/git/ref/tags/{tag}"])
    if proc.returncode != 0:
        die(f"cannot resolve commit for tag {tag}: {proc.stderr.strip()}")
    obj = json.loads(proc.stdout)["object"]
    if obj["type"] == "commit":
        return obj["sha"]
    proc = run(["gh", "api", f"repos/{repo}/git/tags/{obj['sha']}"])
    if proc.returncode != 0:
        die(f"cannot peel annotated tag {tag}: {proc.stderr.strip()}")
    return json.loads(proc.stdout)["object"]["sha"]


def recorded_hashes(body, repo_root, tag, asset_names, sums=None, receipts=None):
    """Map asset name -> recorded sha256, from SHA256SUMS, notes, receipts."""
    out = {}
    sources = [("release notes", body or "")]
    if receipts is None:
        receipts = _load_receipts(repo_root, tag)
    sources.extend(receipts)
    for name in asset_names:
        if sums and name in sums:
            out[name] = (sums[name], "SHA256SUMS asset")
            continue
        for src_name, text in sources:
            found = _hash_near(text, name)
            if found:
                out[name] = (found, src_name)
                break
        else:
            out[name] = (None, None)
    return out


def _hash_near(text, name):
    """A 64-hex token recorded within 300 chars of the asset name."""
    for variant in {name, name.replace("+", "%2B")}:
        for m in re.finditer(re.escape(variant), text):
            window = text[m.end():m.end() + 300]
            h = HASH_RE.search(window)
            if h:
                return h.group(0)
    return None


def _parse_wheel_filename(wheel_path):
    """Return (version, platform) for a valid PEP 427 wheel filename, else (None, '')."""
    name = Path(wheel_path).name
    if not name.endswith(".whl"):
        return None, ""
    parts = name[:-len(".whl")].split("-")
    if len(parts) not in (5, 6) or any(not p for p in parts):
        return None, ""
    if ("__" in parts[0] or ".." in parts[0]
            or not _WHEEL_DIST_RE.fullmatch(parts[0])):
        return None, ""
    if len(parts) == 6 and not parts[2][0].isdigit():
        return None, ""
    if not _PEP440_VERSION_RE.fullmatch(parts[1]):
        return None, ""
    return parts[1], parts[-1]


def wheel_platform(wheel_path):
    """Platform component of the wheel filename (e.g. linux_x86_64)."""
    _, platform = _parse_wheel_filename(wheel_path)
    return platform


def _wheel_filename_version(wheel_path):
    """Version component of the wheel filename, or None if malformed."""
    version, _ = _parse_wheel_filename(wheel_path)
    return version


def _wheel_metadata_from_zip(wheel_path, zf, max_metadata_bytes=None):
    """(filename_version, distinfo_version, metadata_version, members, meta_error, failed_member)."""
    if max_metadata_bytes is None:
        max_metadata_bytes = MAX_METADATA_MEMBER_BYTES
    filename_version = _wheel_filename_version(wheel_path)
    names = zf.namelist()
    distinfos = sorted({n.split("/")[0] for n in names
                        if n.split("/")[0].endswith(".dist-info")})
    meta = None
    distinfo_version = None
    meta_error = None
    failed_member = None
    for di in distinfos:
        for prefix in ("mlx_omarchy-", "mlx-"):
            if di.startswith(prefix):
                distinfo_version = di[len(prefix):-len(".dist-info")] or None
                meta_member = f"{di}/METADATA"
                try:
                    meta = _read_zip_member_bounded(
                        zf, meta_member, max_bytes=max_metadata_bytes
                    ).decode("utf-8", errors="replace")
                except KeyError:
                    meta_error = f"{meta_member} missing from wheel"
                except _ZIP_READ_ERRORS as exc:
                    meta_error = f"cannot read {meta_member}: {exc}"
                    failed_member = meta_member
                break
        if meta is not None or meta_error is not None:
            break
    metadata_version = None
    if meta:
        m = re.search(r"(?m)^Version: (.+)$", meta)
        metadata_version = (m.group(1).strip() or None) if m else None
    return (filename_version, distinfo_version, metadata_version, names,
            meta_error, failed_member)


def verify(wheel_path, expected_hash, expected_version_note, tag,
           tag_full, tag_short, is_diag):
    failures, findings, passes = [], [], []
    wheel_path = Path(wheel_path)
    try:
        fd, _ = _open_regular_readonly(wheel_path, max_bytes=MAX_ASSET_BYTES)
    except (OSError, ValueError) as exc:
        failures.append(f"cannot read wheel {wheel_path.name}: {exc}")
        return failures, findings, passes
    try:
        fh = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise

    with fh:
        try:
            actual = _sha256_stream(fh, wheel_path, max_bytes=MAX_ASSET_BYTES,
                                    chunk_size=HASH_CHUNK_BYTES)
        except (OSError, ValueError) as exc:
            failures.append(f"cannot read wheel {wheel_path.name}: {exc}")
            return failures, findings, passes

        if expected_hash is None:
            failures.append(
                f"no recorded sha256 anywhere: the release notes and this "
                f"repo's receipts/ record no hash for {wheel_path.name}; an "
                f"asset nobody can hash-verify must not be quoted as verified")
        elif actual != expected_hash:
            failures.append(
                f"sha256 mismatch: downloaded asset hashes {actual} but the "
                f"release records {expected_hash}; the uploaded bytes are not "
                f"the verified build")
        else:
            passes.append(f"sha256 matches recorded ({actual})")

        try:
            _check_zip_directory_bounds(
                fh,
                max_members=MAX_ZIP_MEMBERS,
                max_cd_bytes=MAX_ZIP_CENTRAL_DIR_BYTES,
            )
            fh.seek(0)
            zf_ctx = zipfile.ZipFile(fh, "r")
        except _ZIP_READ_ERRORS as exc:
            failures.append(f"invalid wheel archive {wheel_path.name}: {exc}")
            return failures, findings, passes

        with zf_ctx as zf:
            infos = zf.infolist()
            if len(infos) > MAX_ZIP_MEMBERS:
                failures.append(
                    f"wheel archive {wheel_path.name} has too many members "
                    f"({len(infos)} > {MAX_ZIP_MEMBERS})")
                return failures, findings, passes

            fn_ver, di_ver, md_ver, names, meta_error, failed_meta = (
                _wheel_metadata_from_zip(
                    wheel_path, zf,
                    max_metadata_bytes=MAX_METADATA_MEMBER_BYTES,
                )
            )
            failed_members = set()
            if failed_meta:
                failed_members.add(failed_meta)
            if meta_error:
                failures.append(meta_error)
            if not fn_ver or not (fn_ver == di_ver == md_ver):
                failures.append(
                    f"version identity disagreement: filename says {fn_ver!r}, "
                    f"dist-info directory says {di_ver!r}, METADATA says "
                    f"{md_ver!r}; this wheel is named one generation and carries "
                    f"another's metadata")
            else:
                passes.append(f"version consistent across filename/dist-info/"
                              f"METADATA: {fn_ver}")
            claim = re.search(r"\+(?:[a-z0-9]+\.)?([0-9a-f]{7,40})$",
                              md_ver or "")
            if claim and not tag_full.startswith(claim.group(1)):
                failures.append(
                    f"artifact records build commit {claim.group(1)} but tag "
                    f"{tag} is {tag_short}; the asset was not built from the "
                    f"tagged commit")
            elif claim:
                passes.append(f"records build commit {claim.group(1)}, matching "
                              f"tag {tag}")
            if expected_version_note and expected_version_note != md_ver:
                failures.append(
                    f"metadata version {md_ver!r} != the version the release "
                    f"records for this asset ({expected_version_note!r})")

            tag_full_b = tag_full.encode() if tag_full else b""
            tag_short_b = tag_short.encode() if tag_short else b""
            commit_needles = tuple(n for n in (tag_full_b, tag_short_b) if n)
            hits = []
            scanned_bytes = [0]
            lib_info = None

            has_lib = LIBMLX in names
            if has_lib:
                lib_info = zf.getinfo(LIBMLX)
                lib_needles = (CONTROL_STRING, PROFILE_STRING) + commit_needles
                lib_cap = min(MAX_ZIP_MEMBER_SCAN_BYTES,
                              MAX_ZIP_TOTAL_SCAN_BYTES)
                try:
                    found_lib, _ = _scan_zip_member_needles(
                        zf, lib_info, lib_needles,
                        max_bytes=lib_cap,
                        chunk_size=HASH_CHUNK_BYTES,
                        bytes_scanned=scanned_bytes,
                    )
                except _ZIP_READ_ERRORS as exc:
                    failures.append(f"cannot scan {LIBMLX}: {exc}")
                    return failures, findings, passes
                else:
                    if tag_full_b and tag_full_b in found_lib:
                        hits.append((LIBMLX, "full"))
                    elif tag_short_b and tag_short_b in found_lib:
                        hits.append((LIBMLX, "short"))
                    control = CONTROL_STRING in found_lib
                    profile = PROFILE_STRING in found_lib
                    if not control:
                        failures.append(
                            f"positive control {CONTROL_STRING.decode()} NOT "
                            f"found in {LIBMLX}: this is not an mlx-omarchy "
                            f"library or the check is broken; every "
                            f"feature-string result for this asset is invalid")
                    elif is_diag and not profile:
                        failures.append(
                            f"diagnostics release claims a working GPU "
                            f"profiling harness but {PROFILE_STRING.decode()} "
                            f"is NOT in {LIBMLX}: the harness is compiled OUT "
                            f"of the uploaded asset; MLX_DISABLE_COMPILE "
                            f"control was found, so the library was read "
                            f"correctly and the profiling code is genuinely "
                            f"absent")
                    elif not is_diag and profile:
                        failures.append(
                            f"stable release must compile the profiling "
                            f"harness OUT but {PROFILE_STRING.decode()} IS in "
                            f"{LIBMLX}")
                    elif control:
                        passes.append(
                            f"feature strings correct for a "
                            f"{'diagnostics' if is_diag else 'stable'} build "
                            f"(control {CONTROL_STRING.decode()} present; "
                            f"profile {'present' if profile else 'absent'})")
            else:
                failures.append(f"{LIBMLX} missing from wheel")

            if is_diag:
                tool = [n for n in names if n == "mlx/bin/mlx-omarchy-info"]
                if not tool:
                    failures.append(
                        "diagnostics release must ship "
                        "mlx/bin/mlx-omarchy-info; the asset does not carry "
                        "the profiling tool")

            wheel_tag_files = [n for n in names
                               if n.endswith(".dist-info/WHEEL")]
            if wheel_tag_files:
                try:
                    wheel_txt = _read_zip_member_bounded(
                        zf, wheel_tag_files[0],
                        max_bytes=MAX_METADATA_MEMBER_BYTES,
                        chunk_size=HASH_CHUNK_BYTES,
                    ).decode("utf-8", errors="replace")
                except (_ZIP_READ_ERRORS + (KeyError,)) as exc:
                    failures.append(
                        f"cannot read {wheel_tag_files[0]}: {exc}")
                    failed_members.add(wheel_tag_files[0])
                else:
                    m = re.search(r"(?m)^Tag: (\S+)$", wheel_txt)
                    if m:
                        fn_platform = wheel_platform(wheel_path)
                        wheel_tag_platform = m.group(1).split("-")[-1]
                        if not fn_platform or wheel_tag_platform != fn_platform:
                            failures.append(
                                f"platform tag disagreement: filename platform "
                                f"is {fn_platform}, dist-info WHEEL Tag is "
                                f"{wheel_tag_platform}; the asset was renamed "
                                f"or rebuilt under a different platform")
                        else:
                            passes.append(
                                f"platform tag agrees: {fn_platform}")

            scan_incomplete = bool(failed_members)
            if commit_needles:
                for info in infos:
                    if (info.is_dir()
                            or info is lib_info
                            or info.filename in failed_members):
                        continue
                    remaining_budget = (
                        MAX_ZIP_TOTAL_SCAN_BYTES - scanned_bytes[0]
                    )
                    per_member_limit = MAX_ZIP_MEMBER_SCAN_BYTES
                    if info.filename.endswith(
                        (".dist-info/METADATA", ".dist-info/WHEEL")
                    ):
                        per_member_limit = min(
                            per_member_limit, MAX_METADATA_MEMBER_BYTES
                        )
                    member_cap = min(per_member_limit,
                                     max(0, remaining_budget))
                    try:
                        found_member, _ = _scan_zip_member_needles(
                            zf, info, commit_needles,
                            max_bytes=member_cap,
                            chunk_size=HASH_CHUNK_BYTES,
                            stop_on_any=True,
                            bytes_scanned=scanned_bytes,
                        )
                    except _ZIP_READ_ERRORS as exc:
                        scan_incomplete = True
                        if (isinstance(exc, ValueError)
                                and remaining_budget < per_member_limit
                                and "exceeds" in str(exc)):
                            failures.append(
                                f"wheel uncompressed content exceeds "
                                f"{MAX_ZIP_TOTAL_SCAN_BYTES} byte scan limit "
                                f"while scanning {info.filename}")
                            break
                        failures.append(
                            f"cannot scan {info.filename} for build commit: "
                            f"{exc}")
                        break
                    if tag_full_b and tag_full_b in found_member:
                        hits.append((info.filename, "full"))
                    elif tag_short_b and tag_short_b in found_member:
                        hits.append((info.filename, "short"))

            if hits:
                where = ", ".join(sorted({n for n, _ in hits}))
                passes.append(f"records build commit {tag_short} (found in: "
                              f"{where}); matches tag {tag}")
            elif not claim and not scan_incomplete:
                findings.append(
                    f"records no build commit anywhere in the artifact: it "
                    f"cannot be traced to tag {tag} ({tag_full}); builds since "
                    f"the stamping change carry the commit in the version's "
                    f"local segment")
    return failures, findings, passes


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--repo", default="joshuaswarren/omarchy-mlx")
    ap.add_argument("--repo-root", default=None,
                    help="repo checkout for receipts/ and git tag "
                         "resolution (default: this script's repo)")
    ap.add_argument("--platforms", default=None,
                    help="comma-separated required-platform override for a "
                         "release that intentionally ships fewer platforms "
                         "than the stable default (e.g. linux_aarch64)")
    args = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="verify-release-") as work:
        run_checks(args, Path(work))


def run_checks(args, work):
    """Run every check. All downloads go into ``work``; main() removes it on any exit."""
    repo_root = Path(args.repo_root) if args.repo_root else \
        Path(__file__).resolve().parent.parent
    if not (repo_root / "receipts").is_dir():
        repo_root = None

    if not shutil.which("gh"):
        die("gh CLI not found; authenticate with `gh auth login`")

    is_diag = "-diag" in args.tag
    if args.platforms is not None:
        required = [p.strip() for p in args.platforms.split(",") if p.strip()]
        if not required:
            die("--platforms must name at least one platform")
    else:
        required = REQUIRED_PLATFORMS[is_diag]

    rel = release(args.repo, args.tag)
    tag_full = tag_commit(repo_root, args.repo, args.tag)
    tag_short = tag_full[:7]

    assets = rel["assets"]
    if not assets:
        die(f"release {args.tag} has no assets")

    unsafe_failures = []
    seen_unsafe = set()
    for asset in assets:
        asset_name = asset.get("name")
        try:
            _safe_asset_path(work, asset_name)
        except ValueError as exc:
            dedupe_key = (type(asset_name), repr(asset_name))
            if dedupe_key not in seen_unsafe:
                seen_unsafe.add(dedupe_key)
                unsafe_failures.append(
                    f"unsafe release asset filename {asset_name!r}: {exc}")
    if unsafe_failures:
        state = "draft" if rel.get("isDraft") else "published"
        print(f"release {args.tag} ({state}, "
              f"{'prerelease' if rel['isPrerelease'] else 'stable'})"
              f" tag commit {tag_full}")
        print("\n== summary")
        for f in unsafe_failures:
            print(f"FAIL {f}")
        print(f"VERIFICATION FAILED: {len(unsafe_failures)} failure(s), "
              f"0 finding(s)")
        sys.exit(1)

    asset_names = {a["name"] for a in assets}

    # SHA256SUMS is the hash source of record for the whole asset set and
    # works on a draft release (gh resolves drafts for the owner).
    sums = {}
    sums_read_error = None
    if download_asset(args.repo, args.tag, "SHA256SUMS", work):
        sums_file = work / "SHA256SUMS"
        try:
            sums = parse_sha256sums(_read_text_bounded(sums_file))
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            sums_read_error = f"cannot read SHA256SUMS: {exc}"

    wheels = download_wheels(args.repo, args.tag, work)
    downloaded_wheel_names = {w.name for w in wheels}
    listed_wheel_names = {n for n in asset_names if n.endswith(".whl")}
    missing_wheels = sorted(listed_wheel_names - downloaded_wheel_names)
    alias = next((w for w in wheels if w.name == ALIAS_WHEEL), None)
    wheels = [w for w in wheels if w.name != ALIAS_WHEEL]
    if not wheels:
        die(f"release {args.tag} has no wheel assets")

    receipts = _load_receipts(repo_root, args.tag)
    hashes = recorded_hashes(rel["body"], repo_root, args.tag,
                             asset_names, sums, receipts=receipts)
    versions = _versions_from_text(rel["body"], repo_root, args.tag,
                                   receipts=receipts)

    state = "draft" if rel.get("isDraft") else "published"
    print(f"release {args.tag} ({state}, "
          f"{'prerelease' if rel['isPrerelease'] else 'stable'})"
          f" tag commit {tag_full}")
    all_failures, all_findings = [], []
    for missing_wheel in missing_wheels:
        all_failures.append(
            f"{missing_wheel}: listed in release assets but missing from "
            f"downloaded wheels")
    if sums_read_error:
        all_failures.append(sums_read_error)
    else:
        stale_sums, uncovered = sums_coverage(asset_names, sums)
        if not sums:
            all_failures.append(
                "no SHA256SUMS asset: a release whose installer verifies with "
                "`sha256sum -c` must upload SHA256SUMS covering every asset")
        else:
            if stale_sums:
                all_failures.append(
                    "SHA256SUMS lists assets that are not uploaded: "
                    f"{', '.join(stale_sums)}; the sums were cut against a "
                    "different asset set")
            if uncovered:
                all_failures.append(
                    "uploaded assets missing from SHA256SUMS: "
                    f"{', '.join(uncovered)}; the installer's checksum step "
                    "does not cover them")
            if not stale_sums and not uncovered:
                print(f"== SHA256SUMS covers all {len(asset_names)} uploaded "
                      f"assets")
    for wheel in wheels:
        expected, src = hashes.get(wheel.name, (None, None))
        candidates = [v for v in versions
                      if v in wheel.name or wheel.name.endswith(v)]
        note = max(candidates, key=len) if candidates else None
        try:
            wheel_size = f"{wheel.lstat().st_size} bytes"
        except OSError:
            wheel_size = "size unavailable"
        print(f"\n== {wheel.name} ({wheel_size}, "
              f"platform {wheel_platform(wheel)})")
        if expected:
            print(f"   recorded sha256: {expected} ({src})")
        else:
            print("   recorded sha256: none found")
        failures, findings, passes = verify(
            wheel, expected, note, args.tag, tag_full, tag_short, is_diag)
        for p in passes:
            print(f"   PASS {p}")
        for f in failures:
            print(f"   FAIL {f}")
        for f in findings:
            print(f"   FINDING {f}")
        all_failures += failures
        all_findings += findings
    present = {wheel_platform(w) for w in wheels}
    if args.platforms is not None:
        print(f"\n== platform coverage override: required = "
              f"{', '.join(required)} (recorded in the invocation)")
    alias_problem = alias_failure(is_diag, alias, wheels)
    if alias is not None and sums.get(ALIAS_WHEEL):
        listed = sums[ALIAS_WHEEL]
        try:
            actual = _sha256_file(alias)
        except (OSError, ValueError) as exc:
            all_failures.append(f"{ALIAS_WHEEL}: cannot read asset: {exc}")
        else:
            if listed != actual:
                all_failures.append(
                    f"{ALIAS_WHEEL}: SHA256SUMS lists {listed} but the "
                    f"uploaded bytes hash to {actual}; the installer's "
                    "checksum step would fail")
    mesa_problem = mesa_commit_failure(is_diag, tag_mesa_commit(args.repo, tag_full))
    if mesa_problem:
        all_failures.append(mesa_problem)
    if alias_problem:
        all_failures.append(alias_problem)
    elif alias is not None and not is_diag:
        print(f"\n== {ALIAS_WHEEL}: byte-identical to the linux_aarch64 wheel")
    missing = [p for p in required if p not in present]
    if missing:
        where = "; ".join(
            f"{p} is built on {WHERE_BUILT[p]}" if p in WHERE_BUILT
            else f"{p} has no documented build host"
            for p in missing
        )
        all_failures.append(
            f"required platform coverage failure: this release is "
            f"missing {', '.join(missing)}; the release cannot run on "
            f"the project's target hardware and must not be announced "
            f"as usable ({where}; docs/release.md names the required "
            f"platforms)")

    # Non-wheel assets with a recorded hash (e.g. the staged info tool).
    wheel_names = {w.name for w in wheels}
    for asset in assets:
        asset_name = asset.get("name")
        if (asset_name in wheel_names
                or asset_name == ALIAS_WHEEL
                or asset_name.endswith(".whl")):
            continue
        expected, src = hashes.get(asset_name, (None, None))
        if not expected:
            continue
        asset_path = _safe_asset_path(work, asset_name)
        print(f"\n== {asset_name} (recorded in {src})")
        proc = run(["gh", "release", "download", args.tag, "--repo",
                    args.repo, "--pattern", asset_name, "--dir",
                    str(work), "--clobber"])
        if proc.returncode != 0:
            all_failures.append(f"{asset_name}: download failed")
            continue
        try:
            got = _sha256_file(asset_path)
        except (OSError, ValueError) as exc:
            msg = f"{asset_name}: cannot read downloaded asset: {exc}"
            all_failures.append(msg)
            print(f"   FAIL {msg}")
            continue
        if got == expected:
            print(f"   PASS sha256 matches recorded ({got})")
        else:
            all_failures.append(
                f"{asset_name}: sha256 {got} != recorded {expected}")
            print(f"   FAIL sha256 {got} != recorded {expected}")

    print("\n== summary")
    if all_failures:
        for f in all_failures:
            print(f"FAIL {f}")
        for f in all_findings:
            print(f"FINDING {f}")
        print(f"VERIFICATION FAILED: {len(all_failures)} failure(s), "
              f"{len(all_findings)} finding(s)")
        sys.exit(1)
    for f in all_findings:
        print(f"FINDING {f}")
    if all_findings:
        print(f"VERIFIED WITH FINDINGS: 0 failures, "
              f"{len(all_findings)} finding(s)")
    else:
        print("VERIFIED: every uploaded asset matches what the release "
              "claims")


def _versions_from_text(body, repo_root, tag, receipts=None):
    """Version strings (0.32.2.devNNNNNNNNNNNN+seg) the release records."""
    texts = [body or ""]
    if receipts is None:
        receipts = _load_receipts(repo_root, tag)
    texts.extend(text for _, text in receipts)
    found = set()
    for t in texts:
        t = t.replace("%2B", "+").replace("%2b", "+")
        found.update(re.findall(
            r"\b0\.\d+\.\d+\.dev\d{6,12}(?:\+[a-z0-9.]+)?", t))
    return sorted(found)


if __name__ == "__main__":
    main()
