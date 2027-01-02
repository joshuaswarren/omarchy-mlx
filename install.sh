#!/usr/bin/env bash
# mlx-omarchy installer for Omarchy on Apple M1 (Asahi Linux, Honeykrisp Vulkan).
#
#   curl -fsSL https://raw.githubusercontent.com/joshuaswarren/omarchy-mlx/main/install.sh | bash
#   bash install.sh --ane
#   bash install.sh --voice
#   bash install.sh --uninstall   (add --purge to also remove chat history, saved pairs and converted models)
#   bash install.sh --patch-venv ~/.venvs/mlx   (apply the vendored mlx-lm serve patches to an existing venv)
#
# The default install writes only under $HOME, except for runtime packages
# installed through pacman. --ane also provisions host-global ANE ownership.
# --voice adds the optional local speech dependencies (mlx-audio: speech
# input and read-aloud; text chat never needs them).

set -euo pipefail

# Name table of record for every install path: serve/mlx_omarchy_paths.py
# (packaging/paths.sh is generated from it and sourced by --system).
# Piped into bash (curl | bash) there is no script file and BASH_SOURCE[0] is unset, which set -u
# rejects. ROOT stays empty then: only --system reads it, and --system needs a checkout.
ROOT=""
if [[ -n ${BASH_SOURCE[0]:-} ]]; then
  ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
fi

REPO=joshuaswarren/omarchy-mlx
PREFIX="${MLX_OMARCHY_HOME:-$HOME/.local/share/mlx-omarchy}"
VENV="$PREFIX/venv"
BIN="$HOME/.local/bin"
APPS="$HOME/.local/share/applications"
MLX_LM_VERSION=0.31.3
TRANSFORMERS_VERSION=5.16.1
MLX_AUDIO_VERSION=0.5.6
ANE=0
VOICE=0
say() { printf '\033[1;32m==>\033[0m %s\n' "$*"; }
die() { printf '\033[1;31merror:\033[0m %s\n' "$*" >&2; exit 1; }

# Sets VERSION ($1 labels the say line): the MLX_OMARCHY_VERSION pin, else the
# latest published release (unauthenticated GitHub API, 60 req/h/IP).
resolve_release() {
  local label="${1:-Using}"
  if [[ -n "${MLX_OMARCHY_VERSION:-}" ]]; then
    VERSION=$MLX_OMARCHY_VERSION
    say "$label mlx-omarchy $VERSION (pinned by MLX_OMARCHY_VERSION)"
    return
  fi
  say "Resolving the latest mlx-omarchy release"
  VERSION=$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" |
    python3 -c 'import json, sys; print(json.load(sys.stdin)["tag_name"])' 2>/dev/null) ||
    die "could not resolve the latest release from api.github.com (offline, or the unauthenticated 60 req/h limit is exhausted); install a known version with MLX_OMARCHY_VERSION=v0.7.1"
  say "$label mlx-omarchy $VERSION"
}

# Download the vendored mlx-lm serve patches for $VERSION into $PREFIX: the
# apply script itself plus every patch and helper script it names. The patch
# names span BOTH series (patches/ for the mlx-lm 0.31.3 line,
# patches/mlx-lm-0.32/ for the 0.32 line); a name that exists in only one
# series 404s on the other and is skipped. The apply script stays the loud
# checker: if the series it selects lacks a file it needs, it exits 5.
fetch_patch_assets() {
  curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/scripts/apply-mlx-lm-patches.sh" \
    -o "$PREFIX/apply-mlx-lm-patches.sh"
  mkdir -p "$PREFIX/patches" "$PREFIX/patches/mlx-lm-0.32" "$PREFIX/scripts" "$PREFIX/omarchy_mlx"
  local p s
  # Each patch lives at exactly one of the two paths; probing both 404s by
  # design. -s without -S keeps the probe quiet (a missing file is the
  # expected outcome, handled by || rm -f) — every other curl in this
  # script stays -S so real failures still print.
  for p in $(grep -oE 'mlx-lm-[a-z0-9-]+\.patch' "$PREFIX/apply-mlx-lm-patches.sh" | sort -u); do
    curl -fsL "https://raw.githubusercontent.com/$REPO/$VERSION/patches/$p" -o "$PREFIX/patches/$p" ||
      rm -f "$PREFIX/patches/$p"
    curl -fsL "https://raw.githubusercontent.com/$REPO/$VERSION/patches/mlx-lm-0.32/$p" \
      -o "$PREFIX/patches/mlx-lm-0.32/$p" || rm -f "$PREFIX/patches/mlx-lm-0.32/$p"
  done
  # The optional mlx-audio series patch (same grep, wider pattern; the audio
  # patch is referenced by the apply script only, and an absent download is
  # left absent so the apply step skips it cleanly).
  for p in $(grep -oE 'mlx-audio-[a-z0-9-]+\.patch' "$PREFIX/apply-mlx-lm-patches.sh" | sort -u); do
    curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/patches/$p" -o "$PREFIX/patches/$p" ||
      rm -f "$PREFIX/patches/$p"
  done
  # Every helper the apply script calls, .py and .sh alike: it runs from
  # $PREFIX, so a helper left out of the prefix is a step that fails with
  # "No such file or directory" (the vendored-model installer is a .sh).
  # The list comes from the "$ROOT/scripts/..." invocations, not from every
  # path the file names: a path in a comment or an error message is not a
  # call, and fetching one of those fails the install on a tag that does not
  # ship it.
  local -a vendor=()
  for s in $(grep -oE '\$ROOT/scripts/[a-z0-9_.-]+' "$PREFIX/apply-mlx-lm-patches.sh" \
               | sed 's|^\$ROOT/||' | sort -u); do
    curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/$s" -o "$PREFIX/$s"
    # These helpers silently skip missing inputs. Older tags may not call them.
    case "$s" in
      scripts/install-vendored-mlx-lm-models.sh)
        vendor+=(mlx_lm_qwen4_exp/models/qwen4_exp/{__init__,_sparse_attention,checkpoint,config,layers,model}.py
                 mlx_lm_qwen4_exp/models/qwen4_moe/__init__.py) ;;
      scripts/patch-mlx-lm-qwen4-loop.py) vendor+=(mlx_lm_qwen4_exp/loop.py) ;;
      scripts/patch-mlx-lm-qwen35-loopres.py) vendor+=(mlx_lm_qwen35_loopres/loopres.py) ;;
    esac
  done
  for s in "${vendor[@]}"; do
    mkdir -p "$PREFIX/scripts/vendor/${s%/*}"
    curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/scripts/vendor/$s" \
      -o "$PREFIX/scripts/vendor/$s"
  done
  # Model modules copied by the installer, not imported or run during fetch.
  for s in $(grep -oE '\$ROOT/omarchy_mlx/[a-z0-9_.-]+' "$PREFIX/apply-mlx-lm-patches.sh" \
               | sed 's|^\$ROOT/||' | sort -u); do
    curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/$s" -o "$PREFIX/$s"
  done
}

# scripts/mlx_dist_alias.py lives in the checkout, but the default install
# runs under `curl | bash` where $ROOT is empty — and fetching it from
# $VERSION fails on every tag older than its first ship (w8E: rc=22 on
# v0.7.49). With no checkout the same stamper runs inline, so piped
# installs have zero tag-fetch dependency.
stamp_mlx_alias() {
  local py="$1"
  if [[ -n $ROOT && -f $ROOT/scripts/mlx_dist_alias.py ]]; then
    "$py" "$ROOT/scripts/mlx_dist_alias.py" --self
    return
  fi
  "$py" - <<'PYEOF'
from __future__ import annotations

import contextlib
import errno
import os
import re
import secrets
import stat
import sys
import sysconfig

DIST_DIR_RE = re.compile(r"mlx_omarchy-(.*)\.dist-info\Z")
ALIAS_DIR_RE = re.compile(r"mlx-(.+)\.dist-info\Z")
SAFE_VERSION_RE = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9._+!]*\Z")
INSTALLER_TAG = b"omarchy-mlx"

MAX_METADATA_BYTES = 1024 * 1024  # 1 MiB
MAX_INSTALLER_BYTES = 1024  # 1 KiB
MAX_VERSION_LEN = 128
_READ_CHUNK_BYTES = 65536
_TEMP_MAX_ATTEMPTS = 64

_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_CLOEXEC = getattr(os, "O_CLOEXEC", 0)
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)


class _SizeLimitError(ValueError):
    """Raised when a bounded read exceeds its byte cap."""


@contextlib.contextmanager
def _closing_propagate(close_fn):
    """Close normally on success; close quietly on error without double-close."""
    close_attempted = False
    try:
        yield
        close_attempted = True
        close_fn()
    finally:
        if not close_attempted:
            try:
                close_fn()
            except OSError:
                pass


def _fsync_dir_fd_best_effort(dir_fd: int) -> None:
    try:
        os.fsync(dir_fd)
    except OSError:
        pass


def _validate_version(version: str) -> str:
    if (
        not isinstance(version, str)
        or not version
        or len(version) > MAX_VERSION_LEN
        or ".." in version
        or not SAFE_VERSION_RE.match(version)
    ):
        sys.exit(f"invalid mlx-omarchy version: {version!r}")
    return version


def _validate_path_arg(path: str, label: str) -> str:
    if not isinstance(path, str) or not path or "\x00" in path:
        sys.exit(f"invalid {label}: {path!r}")
    return path


def _open_dir_fd_at(
    parent_fd: int | None,
    name: str,
    *,
    nofollow: bool,
) -> int:
    flags = os.O_RDONLY | _O_DIRECTORY | _O_NONBLOCK | _O_CLOEXEC
    if nofollow:
        flags |= _O_NOFOLLOW
    fd = os.open(name, flags, dir_fd=parent_fd)
    try:
        if not stat.S_ISDIR(os.fstat(fd).st_mode):
            raise OSError(errno.ENOTDIR, f"{name} is not a directory")
    except BaseException:
        os.close(fd)
        raise
    return fd


def _open_dir_fd(path: str, label: str) -> int:
    _validate_path_arg(path, label)
    try:
        return _open_dir_fd_at(None, path, nofollow=False)
    except OSError as exc:
        sys.exit(f"{label} unavailable ({path}): {exc}")


def _read_bounded_chunks(read_fn, max_bytes: int, label: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        to_read = min(_READ_CHUNK_BYTES, max_bytes - total + 1)
        chunk = read_fn(to_read)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise _SizeLimitError(f"{label} exceeds {max_bytes} byte limit")
        chunks.append(chunk)
    return b"".join(chunks)


def _read_regular_file_bounded(
    dir_fd: int,
    name: str,
    max_bytes: int,
    label: str,
) -> bytes:
    flags = os.O_RDONLY | _O_NOFOLLOW | _O_NONBLOCK | _O_CLOEXEC
    fd = os.open(name, flags, dir_fd=dir_fd)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise OSError(errno.EINVAL, f"{label} is not a regular file")
        if st.st_size > max_bytes:
            raise _SizeLimitError(
                f"{label} exceeds {max_bytes} byte limit ({st.st_size} bytes)"
            )
        return _read_bounded_chunks(lambda n: os.read(fd, n), max_bytes, label)
    finally:
        os.close(fd)


def _alias_metadata(main_meta: bytes, version: str) -> bytes:
    _validate_version(version)
    if len(main_meta) > MAX_METADATA_BYTES:
        sys.exit(f"mlx-omarchy METADATA exceeds {MAX_METADATA_BYTES} byte limit")
    try:
        text = main_meta.decode("utf-8")
    except UnicodeDecodeError as exc:
        sys.exit(f"invalid UTF-8 in mlx-omarchy METADATA: {exc}")
    text = re.sub(r"^Name: .+$", "Name: mlx", text, count=1, flags=re.M)
    if not re.search(r"^Version: ", text, flags=re.M):
        text = text.rstrip("\n") + f"\nVersion: {version}\n"
    return text.encode("utf-8")


def _read_site_metadata_fd(site_fd: int, site_dir: str) -> tuple[bytes, str]:
    try:
        entries = os.listdir(site_fd)
    except OSError as exc:
        sys.exit(f"failed to list {site_dir}: {exc}")
    infos = [n for n in entries if DIST_DIR_RE.match(n)]
    if not infos:
        sys.exit(f"no mlx_omarchy-*.dist-info in {site_dir}")
    info = sorted(infos)[-1]
    match = DIST_DIR_RE.match(info)
    assert match is not None
    version = _validate_version(match.group(1))
    info_path = os.path.join(site_dir, info)
    try:
        info_fd = _open_dir_fd_at(site_fd, info, nofollow=True)
    except OSError as exc:
        sys.exit(f"invalid mlx-omarchy dist-info directory {info_path}: {exc}")
    try:
        meta_path = os.path.join(info_path, "METADATA")
        try:
            data = _read_regular_file_bounded(
                info_fd, "METADATA", MAX_METADATA_BYTES, meta_path
            )
        except (OSError, ValueError) as exc:
            sys.exit(f"failed to read {meta_path}: {exc}")
    finally:
        os.close(info_fd)
    return data, version


def _write_all(fd: int, data: bytes) -> None:
    view = memoryview(data)
    written = 0
    total = len(view)
    while written < total:
        n = os.write(fd, view[written:])
        if n <= 0:
            raise OSError(errno.EIO, "short write returned 0 bytes")
        written += n


def _write_and_sync_fd(fd: int, data: bytes) -> None:
    with _closing_propagate(lambda: os.close(fd)):
        _write_all(fd, data)
        os.fsync(fd)


def _open_new_reg_fd(dir_fd: int, name: str, mode: int = 0o666) -> int:
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | _O_NOFOLLOW | _O_CLOEXEC
    return os.open(name, flags, mode, dir_fd=dir_fd)


def _open_unique_temp(dir_fd: int, prefix: str, mode: int = 0o666) -> tuple[int, str]:
    pid = os.getpid()
    for _ in range(_TEMP_MAX_ATTEMPTS):
        tmp_name = f".{prefix}.{pid}.{secrets.token_hex(8)}.tmp"
        try:
            return _open_new_reg_fd(dir_fd, tmp_name, mode), tmp_name
        except FileExistsError:
            continue
    raise OSError(errno.EEXIST, f"failed to create unique temp file for {prefix}")


def _clear_dir_fd(dir_fd: int, *, defer_name: str | None = None) -> None:
    children = os.listdir(dir_fd)
    if defer_name is not None and defer_name in children:
        children.remove(defer_name)
        children.append(defer_name)
    for child in children:
        st = os.lstat(child, dir_fd=dir_fd)
        if stat.S_ISDIR(st.st_mode):
            child_fd = _open_dir_fd_at(dir_fd, child, nofollow=True)
            try:
                _clear_dir_fd(child_fd)
            finally:
                os.close(child_fd)
            os.rmdir(child, dir_fd=dir_fd)
        else:
            os.unlink(child, dir_fd=dir_fd)


def _rmtree_dir_fd(parent_fd: int, name: str) -> None:
    dir_fd = _open_dir_fd_at(parent_fd, name, nofollow=True)
    try:
        _clear_dir_fd(dir_fd)
    finally:
        os.close(dir_fd)
    os.rmdir(name, dir_fd=parent_fd)


def _make_unique_temp_dir(dir_fd: int, prefix: str) -> tuple[int, str]:
    pid = os.getpid()
    for _ in range(_TEMP_MAX_ATTEMPTS):
        # Crash-only (SIGKILL) leftovers use this hidden .tmp prefix and are
        # never matched as active distributions.
        tmp_name = f".{prefix}.{pid}.{secrets.token_hex(8)}.tmp"
        try:
            os.mkdir(tmp_name, 0o777, dir_fd=dir_fd)
        except FileExistsError:
            continue
        try:
            tmp_fd = _open_dir_fd_at(dir_fd, tmp_name, nofollow=True)
        except BaseException:
            try:
                os.rmdir(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
            raise
        return tmp_fd, tmp_name
    raise OSError(errno.EEXIST, f"failed to create unique temp dir for {prefix}")


def _drop_stale_aliases(site_fd: int, site_dir: str, keep_name: str) -> None:
    try:
        entries = os.listdir(site_fd)
    except OSError as exc:
        sys.exit(f"failed to list {site_dir}: {exc}")
    for entry in entries:
        if not ALIAS_DIR_RE.match(entry) or entry == keep_name:
            continue
        try:
            entry_fd = _open_dir_fd_at(site_fd, entry, nofollow=True)
        except OSError:
            continue
        try:
            try:
                installer = _read_regular_file_bounded(
                    entry_fd, "INSTALLER", MAX_INSTALLER_BYTES, "INSTALLER"
                )
            except (OSError, ValueError):
                continue
            if installer.strip() != INSTALLER_TAG:
                continue
            # Remove INSTALLER last so a partial failure leaves the stale marker
            # intact for retry on the next run.
            _clear_dir_fd(entry_fd, defer_name="INSTALLER")
        except OSError as exc:
            sys.exit(
                f"failed to remove stale alias {os.path.join(site_dir, entry)}: {exc}"
            )
        finally:
            os.close(entry_fd)
        try:
            os.rmdir(entry, dir_fd=site_fd)
        except OSError as exc:
            sys.exit(
                f"failed to remove stale alias {os.path.join(site_dir, entry)}: {exc}"
            )


def _stamp_new_dir_fd(
    site_fd: int,
    alias_name: str,
    files: tuple[tuple[str, bytes], ...],
) -> None:
    tmp_fd, tmp_name = _make_unique_temp_dir(site_fd, alias_name)
    try:
        with _closing_propagate(lambda: os.close(tmp_fd)):
            for fname, payload in files:
                fd = _open_new_reg_fd(tmp_fd, fname)
                _write_and_sync_fd(fd, payload)
            _fsync_dir_fd_best_effort(tmp_fd)
        os.rename(tmp_name, alias_name, src_dir_fd=site_fd, dst_dir_fd=site_fd)
    except BaseException:
        try:
            _rmtree_dir_fd(site_fd, tmp_name)
        except OSError:
            pass
        raise
    _fsync_dir_fd_best_effort(site_fd)


def _snapshot_existing_file_fd(
    alias_fd: int,
    fname: str,
    alias: str,
) -> str | None:
    try:
        st = os.lstat(fname, dir_fd=alias_fd)
    except FileNotFoundError:
        return None
    if stat.S_ISLNK(st.st_mode):
        raise OSError(
            errno.ELOOP, f"refusing symlink at {os.path.join(alias, fname)}"
        )
    if not stat.S_ISREG(st.st_mode):
        raise OSError(
            errno.EINVAL,
            f"refusing non-regular file at {os.path.join(alias, fname)}",
        )
    pid = os.getpid()
    for _ in range(_TEMP_MAX_ATTEMPTS):
        snap_name = f".{fname}.{pid}.{secrets.token_hex(8)}.orig"
        try:
            # Hard link preserves the original inode and permissions with zero
            # extra space; abort before publication if linking is unavailable.
            os.link(fname, snap_name, src_dir_fd=alias_fd, dst_dir_fd=alias_fd)
            return snap_name
        except FileExistsError:
            continue
    raise OSError(errno.EEXIST, f"failed to snapshot existing {fname}")


def _stamp_existing_dir_fd(
    alias_fd: int,
    alias: str,
    files: tuple[tuple[str, bytes], ...],
) -> None:
    snapshots: dict[str, str] = {}
    staged: list[tuple[str, str]] = []
    published: list[str] = []
    try:
        for fname, _ in files:
            snap_name = _snapshot_existing_file_fd(alias_fd, fname, alias)
            if snap_name is not None:
                snapshots[fname] = snap_name
        for fname, payload in files:
            tmp_fd, tmp_name = _open_unique_temp(alias_fd, fname)
            staged.append((tmp_name, fname))
            _write_and_sync_fd(tmp_fd, payload)
        while staged:
            tmp_name, fname = staged[0]
            os.replace(tmp_name, fname, src_dir_fd=alias_fd, dst_dir_fd=alias_fd)
            staged.pop(0)
            published.append(fname)
        _fsync_dir_fd_best_effort(alias_fd)
    except BaseException as orig_exc:
        preserved: list[str] = []
        for fname in reversed(published):
            snap_name = snapshots.get(fname)
            try:
                if snap_name is not None:
                    os.replace(
                        snap_name, fname, src_dir_fd=alias_fd, dst_dir_fd=alias_fd
                    )
                    snapshots.pop(fname, None)
                else:
                    os.unlink(fname, dir_fd=alias_fd)
            except OSError:
                if snap_name is not None:
                    snapshots.pop(fname, None)
                    preserved.append(os.path.join(alias, snap_name))
        for tmp_name, _ in staged:
            try:
                os.unlink(tmp_name, dir_fd=alias_fd)
            except OSError:
                pass
        if preserved:
            raise OSError(
                getattr(orig_exc, "errno", errno.EIO),
                f"{orig_exc} (rollback failed; original snapshot preserved at "
                f"{', '.join(preserved)})",
            ) from orig_exc
        raise
    finally:
        for snap_name in snapshots.values():
            try:
                os.unlink(snap_name, dir_fd=alias_fd)
            except OSError:
                pass


def stamp_site_packages(site_dir: str) -> str:
    site_fd = _open_dir_fd(site_dir, "site-packages directory")
    try:
        meta, version = _read_site_metadata_fd(site_fd, site_dir)
        alias_name = f"mlx-{version}.dist-info"
        alias = os.path.join(site_dir, alias_name)
        alias_meta = _alias_metadata(meta, version)
        files = (
            ("INSTALLER", INSTALLER_TAG + b"\n"),
            (
                "RECORD",
                (
                    f"{alias_name}/METADATA,,\n"
                    f"{alias_name}/INSTALLER,,\n"
                    f"{alias_name}/RECORD,,\n"
                ).encode("utf-8"),
            ),
            ("METADATA", alias_meta),
        )

        # Inspect target and publish the replacement BEFORE dropping stale
        # aliases so a refused target or failed stamp never removes the last
        # working alias.
        try:
            target_st = os.lstat(alias_name, dir_fd=site_fd)
        except FileNotFoundError:
            target_st = None
        except OSError as exc:
            sys.exit(f"failed to inspect alias target {alias}: {exc}")

        if target_st is not None:
            if stat.S_ISLNK(target_st.st_mode):
                sys.exit(f"refusing symlink at alias target: {alias}")
            if not stat.S_ISDIR(target_st.st_mode):
                sys.exit(f"refusing non-directory at alias target: {alias}")
            try:
                alias_fd = _open_dir_fd_at(site_fd, alias_name, nofollow=True)
            except OSError as exc:
                sys.exit(f"failed to open alias directory {alias}: {exc}")
            already = False
            try:
                try:
                    meta_st = os.lstat("METADATA", dir_fd=alias_fd)
                except FileNotFoundError:
                    meta_st = None
                if meta_st is not None:
                    if stat.S_ISLNK(meta_st.st_mode):
                        sys.exit(
                            f"refusing symlink at {os.path.join(alias, 'METADATA')}"
                        )
                    if not stat.S_ISREG(meta_st.st_mode):
                        sys.exit(
                            f"refusing non-regular file at {os.path.join(alias, 'METADATA')}"
                        )
                    already = True
                else:
                    _stamp_existing_dir_fd(alias_fd, alias, files)
            except OSError as exc:
                sys.exit(f"failed to stamp alias {alias}: {exc}")
            finally:
                os.close(alias_fd)
            _drop_stale_aliases(site_fd, site_dir, alias_name)
            return f"already aliased: {alias}" if already else f"stamped {alias}"

        try:
            _stamp_new_dir_fd(site_fd, alias_name, files)
        except OSError as exc:
            sys.exit(f"failed to stamp alias {alias}: {exc}")
        # Drop stale alias dirs from earlier versions — but only ones WE
        # stamped (INSTALLER: omarchy-mlx). A real `mlx` distribution is
        # untouched.
        _drop_stale_aliases(site_fd, site_dir, alias_name)
        return f"stamped {alias}"
    finally:
        os.close(site_fd)


if __name__ == "__main__":
    print(stamp_site_packages(sysconfig.get_path("purelib") or ""))
PYEOF
}

# --patch-venv: apply the vendored mlx-lm serve patches to an EXISTING venv.
# It serves the release-wheel path of docs/INSTALL.md and the Muse quick start, which
# upgrades the installer venv to mlx-lm 0.32.0 after the install patched it as
# 0.31.3. Runs with the installer's own download logic and before the hardware
# and interpreter gates: patching only edits mlx-lm's .py files, so it also
# works on an x86_64 dev box (no Apple GPU, no ANE, any Python that has mlx-lm).
apply_to_existing_venv() {
  local target="${1:-}"
  [[ -n "$target" && -d "$target" ]] || die "usage: install.sh --patch-venv /path/to/existing/venv"
  mkdir -p "$PREFIX"
  resolve_release "Patching from"
  fetch_patch_assets
  say "Patching mlx-lm in $target (vendored serve patches)"
  MLX_OMARCHY_CONV_RING="${MLX_OMARCHY_CONV_RING:-0}" bash "$PREFIX/apply-mlx-lm-patches.sh" "$target"
  # Stamp the `mlx` metadata alias into pre-alias installs
  # (omarchy-mlx#566); a foreign venv without mlx-omarchy just notes.
  if [[ -x $target/bin/python ]]; then
    stamp_mlx_alias "$target/bin/python" \
      || echo "note: no mlx-omarchy dist-info in $target; skipped the mlx metadata alias"
  fi
}

# ---------------------------------------------------------------------------
# System-layout install (packaging lane). A PKGBUILD runs this in build()
# against vendored, hash-locked wheels and stages the /usr tree under
# --dest-root; package() copies the staged tree. Nothing here touches the
# network, pacman, systemd state, or the running machine's $HOME.
install_system() {
  local dest_root="" vendor="" lock="" serve_src="" python_bin="" import_smoke=0
  [[ -n $ROOT ]] || die "--system runs from a checkout: clone the repository and run bash install.sh --system there (it cannot be piped into bash)"
  while (($#)); do
    case "$1" in
      --dest-root) dest_root="$2"; shift 2 ;;
      --vendor) vendor="$2"; shift 2 ;;
      --lock) lock="$2"; shift 2 ;;
      --serve-src) serve_src="$2"; shift 2 ;;
      --python) python_bin="$2"; shift 2 ;;
      --import-smoke) import_smoke=1; shift ;;
      *) die "unknown --system option: $1 (supported: --dest-root, --vendor, --lock, --serve-src, --python, --import-smoke)" ;;
    esac
  done
  if [[ -z $vendor || -z $lock ]]; then
    die "--system requires --vendor DIR and --lock FILE (vendored, hash-locked wheels)"
  fi
  if [[ -z $serve_src ]]; then
    serve_src="$ROOT/serve"
  fi
  [[ -d $vendor ]] || die "vendor directory not found: $vendor"
  [[ -f $lock ]] || die "lock file not found: $lock"
  [[ -d $serve_src ]] || die "serve sources not found: $serve_src"
  [[ -f "$ROOT/packaging/paths.sh" ]] || die "--system runs from a checkout; packaging/paths.sh is missing"
  command -v patch >/dev/null || die "patch is missing; the mlx-lm serve patches need it (add patch to makedepends)."

  # Every staged path comes from the generated name table.
  # shellcheck disable=SC1091
  source "$ROOT/packaging/paths.sh"

  local system_root="${dest_root%/}$SYSTEM_PREFIX"
  local venv="$system_root/$VENV_DIR"
  local bindir="${dest_root%/}/usr/bin"
  # Generated launcher/unit/desktop contents carry the FINAL system paths:
  # a PKGBUILD stages under --dest-root and copies the tree to / in
  # package(), so an embedded staging path would break at runtime.
  local final_venv="$SYSTEM_PREFIX/$VENV_DIR"
  local final_bindir="/usr/bin"
  say "Verifying vendored wheels against $lock"
  bash "$ROOT/packaging/verify-vendor.sh" "$vendor" "$lock"

  local build_args=(--vendor "$vendor" --lock "$lock" --venv "$venv")
  if [[ -n $python_bin ]]; then
    build_args+=(--python "$python_bin")
  fi
  say "Building $venv offline from vendored wheels"
  bash "$ROOT/packaging/build-venv.sh" "${build_args[@]}"

  # The venv was created at the staging absolute path, so its own bin
  # scripts (pip, activate, entry points) embed that path. A PKGBUILD
  # copies the tree to / in package(), which would orphan every one of
  # them; point them at the final venv before staging completes.
  local bin_script total nul
  while IFS= read -r -d '' bin_script; do
    [[ -f $bin_script && ! -L $bin_script ]] || continue
    total=$(head -c 4096 -- "$bin_script" | wc -c)
    nul=$(head -c 4096 -- "$bin_script" | LC_ALL=C tr -d '\0' | wc -c)
    [[ $total == "$nul" ]] || continue  # NUL bytes: leave binaries alone
    grep -qF -- "$venv" "$bin_script" || continue
    sed -i "s|$venv|$final_venv|g" -- "$bin_script"
  done < <(find "$venv/bin" -maxdepth 1 -type f -print0)

  local site_dir
  site_dir="$(printf '%s\n' "$venv"/lib/python3.*/site-packages)"
  [[ -d $site_dir ]] || die "no site-packages under $venv"

  # The staged share tree becomes the package. A recipe (or a human) that
  # swaps ANE bytes into it after the wheel install — a locally rebuilt
  # libane-strict.so or worker — must fail HERE, not ship a package whose
  # worker seal refuses its own pin at first transcribe.
  say "Verifying staged runtime assets against the wheel pin"
  python3 "$ROOT/scripts/verify_runtime_assets.py" \
    "$site_dir/mlx/share/mlx-omarchy/parakeet-1"
  local pkg
  for pkg in $SERVE_PACKAGES; do
    [[ -d "$serve_src/$pkg" ]] || die "serve package missing: $serve_src/$pkg"
    mkdir -p "$site_dir/$pkg"
    cp -a "$serve_src/$pkg/." "$site_dir/$pkg/"
  done
  cp "$ROOT/serve/mlx_omarchy_paths.py" "$site_dir/mlx_omarchy_paths.py"
  install -Dm644 "$ROOT/omarchy_mlx/managed_batch.py" "$site_dir/omarchy_mlx/managed_batch.py"
  # Stamp the serve copies so _mlxlm_server can refuse a mismatched wheel both
  # at staging time and after a later wheel-only upgrade:
  # - From a git checkout: use git HEAD (so staging a checkout against a wheel
  #   from a different commit fails closed below).
  # - With explicit MLX_OMARCHY_VERSION: use that release version (fails closed
  #   below if it disagrees with the wheel).
  # - From a source tarball / PKGBUILD (no .git, no MLX_OMARCHY_VERSION): read
  #   the staged wheel's build token instead of writing 'unknown' (which makes
  #   every packaged chat worker exit 4 at startup).
  local stamp="$site_dir/mlx_omarchy_serve/.build-commit"
  local build_stamp=""
  if commit=$(git -C "$ROOT" rev-parse --short=10 HEAD 2>/dev/null); then
    build_stamp="$commit"
  elif [[ -n "${MLX_OMARCHY_VERSION:-}" ]]; then
    build_stamp="${MLX_OMARCHY_VERSION#v}"
  else
    build_stamp=$(env -u PYTHONPATH "$venv/bin/python" -c '
import importlib.metadata as md
from mlx_omarchy_serve import _mlxlm_server as shim
try:
    ver = md.version("mlx-omarchy")
except md.PackageNotFoundError:
    ver = None
print(shim._wheel_commit(ver) or "")
') || die "failed to read installed mlx-omarchy wheel version from $venv"
    [[ -n "$build_stamp" ]] || die "cannot determine serve build stamp: installed mlx-omarchy wheel has no version token and neither git HEAD nor MLX_OMARCHY_VERSION is available"
  fi
  printf '%s\n' "$build_stamp" > "$stamp"
  # Fail staging immediately if the recorded stamp disagrees with the installed
  # wheel (with drift override stripped); shipping a package whose chat workers
  # all exit 4 is a release fault.
  env -u MLX_OMARCHY_ALLOW_SERVE_DRIFT -u PYTHONPATH "$venv/bin/python" -c '
from mlx_omarchy_serve import _mlxlm_server as shim
shim.check_build_stamp()
' || die "staged serve build stamp does not match the installed mlx-omarchy wheel"

  if [[ -d "$site_dir/mlx_lm" ]]; then
    say "Applying mlx-lm serve patches (conv-ring off unless MLX_OMARCHY_CONV_RING=1)"
    : "${MLX_OMARCHY_CONV_RING:=0}"
    bash "$ROOT/scripts/apply-mlx-lm-patches.sh" "$venv"
  else
    echo "note: mlx-lm is not in this venv; skipped the mlx-lm serve patches (every real vendor lock carries mlx-lm==0.31.3)"
  fi
  # Stamp the `mlx` metadata alias for wheels that predate it
  # (omarchy-mlx#566); a missing mlx-omarchy dist-info means a broken
  # wheel and should fail the staging here.
  stamp_mlx_alias "$venv/bin/python"

  say "Installing launchers into $bindir"
  mkdir -p "$bindir" "$system_root"
  cp "$ROOT/demo/chat.py" "$system_root/chat.py"
  cat >"$bindir/mlx-omarchy" <<EOF
#!/usr/bin/env bash
exec "$final_venv/bin/python" "\$@"
EOF
  cat >"$bindir/mlx-omarchy-demo" <<EOF
#!/usr/bin/env bash
exec "$final_venv/bin/python" "$SYSTEM_PREFIX/chat.py" "\$@"
EOF
  cat >"$bindir/mlx-omarchy-chat" <<EOF
#!/usr/bin/env bash
exec "$final_venv/bin/python" -m mlx_omarchy_assistant "\$@"
EOF
  cat >"$bindir/mlx-omarchy-serve" <<EOF
#!/usr/bin/env bash
exec "$final_venv/bin/python" -m mlx_omarchy_serve "\$@"
EOF
  cat >"$bindir/omarchy-mlx-serve" <<EOF
#!/usr/bin/env bash
# omarchy:group=mlx
# omarchy:name=serve
# omarchy:summary=Serve a vetted local model on the Apple GPU (memory-checked, approve-first)
# omarchy:args=[target] [--context N] [--server mlx-lm|omlx] [--host H] [--port P] [--yes]
# omarchy:examples=omarchy mlx serve | omarchy mlx serve recommend | omarchy mlx serve plan <model> | omarchy mlx serve catalog list
exec "$final_venv/bin/python" -m mlx_omarchy_serve "\$@"
EOF
  chmod +x "$bindir/mlx-omarchy" "$bindir/mlx-omarchy-demo" "$bindir/mlx-omarchy-chat" \
    "$bindir/mlx-omarchy-serve" "$bindir/omarchy-mlx-serve"
  local info info_final
  if info="$("$venv/bin/python" -I -c 'import os, mlx
print(next(p for root in mlx.__path__
           if os.access(p := os.path.join(root, "bin", "mlx-omarchy-info"), os.X_OK)))' 2>/dev/null)"; then
    info_final="${info#"$dest_root"}"
    printf '#!/usr/bin/env bash\nexec %q "$@"\n' "$info_final" >"$bindir/mlx-omarchy-info"
    chmod +x "$bindir/mlx-omarchy-info"
  else
    die "the installed wheel provides no mlx/bin/mlx-omarchy-info; cannot stage the info launcher"
  fi
  # The parakeet CLI is a data file with an `env python3` shebang; run it
  # through this venv's interpreter so the vendored numpy/protobuf are
  # the ones that load. aarch64 wheels only — absent elsewhere by design.
  if para="$("$venv/bin/python" -I -c 'import os, mlx
print(next(p for root in mlx.__path__
           if os.access(p := os.path.join(root, "bin", "mlx-omarchy-parakeet"), os.X_OK)))' 2>/dev/null)"; then
    para_final="${para#"$dest_root"}"
    printf '#!/usr/bin/env bash\nexec "%s/bin/python" %q "$@"\n' \
      "$final_venv" "$para_final" >"$bindir/mlx-omarchy-parakeet"
    chmod +x "$bindir/mlx-omarchy-parakeet"
  else
    say "note: no mlx/bin/mlx-omarchy-parakeet in this wheel (aarch64-only runtime); launcher skipped"
  fi
  install -m 755 "$ROOT/packaging/mlx-omarchy-retire-legacy" "$bindir/$RETIRE_CMD"
  local sharedir="${dest_root%/}$SYSTEM_SHARE_PREFIX"
  install -d -m 755 "$sharedir"
  install -m 644 "$ROOT/packaging/paths.sh" "$sharedir/paths.sh"

  # PM-QoS access for the CPU deep-idle hold (overlay/.../cpu_pd_hold.h).
  local udevdir="${dest_root%/}/usr/lib/udev/rules.d"
  install -d -m 755 "$udevdir"
  install -m 644 "$ROOT/packaging/udev/70-omarchy-mlx-cpu-dma-latency.rules" \
    "$udevdir/70-omarchy-mlx-cpu-dma-latency.rules"

  local unitdir="${dest_root%/}/usr/lib/systemd/user"
  mkdir -p "$unitdir"
  cat >"$unitdir/$UNIT_NAME" <<EOF
[Unit]
Description=MLX Chat resident pair
After=default.target

[Service]
ExecStart=$final_bindir/mlx-omarchy-chat --resume --no-browser
Restart=on-failure
RestartSec=15

[Install]
WantedBy=default.target
EOF

  local appsdir="${dest_root%/}/usr/share/applications"
  mkdir -p "$appsdir"
  cat >"$appsdir/mlx-omarchy-chat.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=MLX Chat (Apple GPU)
Comment=Local chat and typed decisions on the Apple GPU via mlx-omarchy
Exec=$final_bindir/mlx-omarchy-chat
Icon=applications-internet
Categories=Development;Utility;
EOF

  local docdir="${dest_root%/}/usr/share/doc/$HOME_NAME"
  mkdir -p "$docdir"
  cp "$ROOT/README.md" "$docdir/README.md"

  if (( import_smoke )); then
    say "Import smoke"
    "$venv/bin/python" -c 'import mlx.core, mlx_omarchy_paths, mlx_omarchy_serve'
  fi

  say "System tree staged under ${dest_root:-/}"
  echo "  venv:      $venv"
  echo "  launchers: $bindir/{mlx-omarchy,mlx-omarchy-demo,mlx-omarchy-chat,mlx-omarchy-serve,mlx-omarchy-info,mlx-omarchy-parakeet,$RETIRE_CMD,omarchy-mlx-serve}"
  echo "  unit:      $unitdir/$UNIT_NAME (staged only; never enabled at build time)"
  echo "  desktop:   $appsdir/mlx-omarchy-chat.desktop"
  echo "  packaging: the recipe declares pacman depends=(python=$PYTHON_VERSION openblas lapack blas)"
}

case "${1:-}" in
  --system)
    install_system "${@:2}"
    exit 0
    ;;
  --patch-venv)
    [[ ${2:-} != -* ]] || die "unknown option: $2 (usage: install.sh --patch-venv PATH)"
    (($# <= 2)) || die "unknown option: $3 (usage: install.sh --patch-venv PATH)"
    apply_to_existing_venv "${2:-}"
    exit 0
    ;;
  --uninstall)
    # The data home is also the install prefix, so chat history, the saved
    # pairs (assistant/history, assistant/pair-locks) and the converted decision
    # models a saved pair points at (models/) live inside it. Keep them unless
    # --purge is given, so a reinstall can resume the saved pair.
    purge=0
    for arg in "${@:2}"; do
      case "$arg" in
        --purge) purge=1 ;;
        *) die "unknown option: $arg (usage: install.sh --uninstall [--purge])" ;;
      esac
    done
    if command -v systemctl >/dev/null 2>&1; then
      systemctl --user disable --now mlx-omarchy-chat.service >/dev/null 2>&1 || true
    fi
    rm -rf "$BIN/mlx-omarchy" "$BIN/mlx-omarchy-demo" "$BIN/mlx-omarchy-chat" "$BIN/mlx-omarchy-info" \
      "$BIN/mlx-omarchy-parakeet" "$BIN/mlx-omarchy-serve" "$BIN/omarchy-mlx-serve" \
      "$APPS/mlx-omarchy-chat.desktop" "$APPS/mlx-omarchy-demo.desktop" \
      "$HOME/.config/systemd/user/mlx-omarchy-chat.service"
    if ((purge)); then
      rm -rf "$PREFIX"
    else
      for entry in "$PREFIX"/* "$PREFIX"/.[!.]*; do
        [[ -e "$entry" || -L "$entry" ]] || continue
        [[ "$entry" == "$PREFIX/assistant" || "$entry" == "$PREFIX/models" ]] && continue
        rm -rf "$entry"
      done
      if [[ -d "$PREFIX/assistant" ]]; then
        for entry in "$PREFIX"/assistant/* "$PREFIX"/assistant/.[!.]*; do
          [[ -e "$entry" || -L "$entry" ]] || continue
          case "$entry" in "$PREFIX/assistant/history" | "$PREFIX/assistant/pair-locks") continue ;; esac
          rm -rf "$entry"
        done
        rmdir "$PREFIX/assistant" 2>/dev/null || true
      fi
      rmdir "$PREFIX" 2>/dev/null || true
    fi
    if command -v omarchy >/dev/null 2>&1; then
      omarchy_target="$(dirname "$(command -v omarchy)")/omarchy-mlx-serve"
      if [[ -w "$(dirname "$omarchy_target")" ]] && grep -qs 'mlx_omarchy_serve' "$omarchy_target" 2>/dev/null; then
        rm -f "$omarchy_target"
      fi
    fi
    if ((purge)); then
      say "mlx-omarchy removed, including chat history, saved pairs and converted models. Model downloads stay in ~/.cache/huggingface; delete them yourself if you want the space back."
    else
      say "mlx-omarchy removed. Chat history, saved pairs and their converted models stay in $PREFIX (assistant and models), so a reinstall can resume them; run 'bash install.sh --uninstall --purge' to remove those too. Model downloads stay in ~/.cache/huggingface; delete them yourself if you want the space back."
    fi
    exit 0
    ;;
esac
for arg in "$@"; do
  case "$arg" in
    --ane) ANE=1 ;;
    --voice) VOICE=1 ;;
    *) die "unknown option: $arg (supported: --ane, --voice, --system, --uninstall, --patch-venv PATH)" ;;
  esac
done

# 1. Hardware and interpreter checks. The release wheel is cp314 linux_aarch64
#    and is supported on the M1 family (t8103, t6000, t6001, t6002 — same GPU
#    generation and driver path; per-chip measurements live in the README)
#    and M2 Max (t6021).
#    The ANE gate runs BEFORE any network access: a missing device is a
#    local fact and must refuse the install without depending on the
#    GitHub API (rate-limited runners otherwise see the release-resolution
#    error instead of the device refusal).
if (( ANE )); then
  [[ -c /dev/accel/accel0 ]] || die "ANE installation requires /dev/accel/accel0."
  command -v sudo >/dev/null || die "ANE installation requires sudo."
  command -v systemd-tmpfiles >/dev/null || die "ANE installation requires systemd-tmpfiles."
fi

# MLX_OMARCHY_VERSION pins a release explicitly; otherwise the latest published
# release is resolved from the GitHub API (unauthenticated limit: 60 req/h/IP).
resolve_release "Installing"
[[ "$(uname -m)" == aarch64 ]] || die "mlx-omarchy runs on Apple Silicon (aarch64); this machine is $(uname -m)."
if [[ -r /proc/device-tree/compatible ]] &&
   ! tr '\0' ' ' </proc/device-tree/compatible | grep -qE 'apple,t(8103|6000|6001|6002|6021)'; then
  echo "warning: this SoC is outside mlx-omarchy's supported list (M1 family t8103/t6000/t6001/t6002, M2 Max t6021); it is untested here." >&2
fi
command -v python3 >/dev/null || die "python3 is missing."
command -v patch >/dev/null || die "patch is missing; the mlx-lm serve patches need it (e.g. pacman -S patch)."
python3 -c 'import sys; sys.exit(sys.version_info[:2] != (3, 14))' \
  || die "Python 3.14 is required (found $(python3 --version)); the wheel is built for cp314."

# 2. Runtime packages. omarchy-pkg-add is Omarchy's own helper; plain pacman
#    is the fallback on any other Asahi Arch install.
# openblas provides libopenblas.so.0, which the wheel's BLAS calls resolve
# against at import time. Without it `import mlx.core` fails on a fresh install.
say "Installing runtime packages (lapack, blas, openblas)"
if command -v omarchy-pkg-add >/dev/null; then
  omarchy-pkg-add lapack blas openblas
else
  sudo pacman -S --needed --noconfirm lapack blas openblas
fi
# Voice playback (--voice) needs the PortAudio shared library: sounddevice
# ships no Linux binary and loads the system libportaudio.so.2. Text chat
# never needs it.
if (( VOICE )); then
  say "Installing voice runtime package (portaudio)"
  if command -v omarchy-pkg-add >/dev/null; then
    omarchy-pkg-add portaudio
  else
    sudo pacman -S --needed --noconfirm portaudio
  fi
fi

# 3. Download the release wheel and verify it against the SHA256SUMS asset.
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
base="${MLX_OMARCHY_RELEASE_BASE:-https://github.com/$REPO/releases/download/$VERSION}"
say "Fetching $VERSION checksums"
curl -fsSL "$base/SHA256SUMS" -o "$tmp/SHA256SUMS"
wheel="$(grep -o 'mlx_omarchy-[^ ]*cp314-cp314-linux_aarch64\.whl' "$tmp/SHA256SUMS" | head -n 1)"
[[ -n "$wheel" ]] || die "no aarch64 wheel listed in $base/SHA256SUMS"
say "Fetching $wheel"
curl -fsSL "$base/$wheel" -o "$tmp/$wheel"
(cd "$tmp" && sha256sum -c --ignore-missing --quiet SHA256SUMS) || die "checksum mismatch for $wheel"

if (( ANE )); then
  ane_conf="$tmp/mlx-omarchy-ane.conf"
  python3 - "$tmp/$wheel" "$ane_conf" <<'PY'
import sys
import zipfile
from pathlib import Path

wheel, destination = sys.argv[1:]
with zipfile.ZipFile(wheel) as archive:
    names = archive.namelist()
    configs = [name for name in names if name.endswith("lib/tmpfiles.d/mlx-omarchy-ane.conf")]
    workers = [name for name in names if name.endswith("bin/mlx-omarchy-ane-worker")]
    if len(configs) != 1 or len(workers) != 1:
        raise SystemExit("wheel does not contain exactly one ANE worker and tmpfiles policy")
    Path(destination).write_bytes(archive.read(configs[0]))
PY
  say "Provisioning host-global ANE ownership"
  sudo install -D -m0644 "$ane_conf" /usr/lib/tmpfiles.d/mlx-omarchy-ane.conf
  sudo systemd-tmpfiles --create /usr/lib/tmpfiles.d/mlx-omarchy-ane.conf

  sudo python3 - <<'PY'
import os
import stat

device = os.stat("/dev/accel/accel0", follow_symlinks=False)
if not stat.S_ISCHR(device.st_mode):
    raise SystemExit("/dev/accel/accel0 is not a character device")
expected = (
    ("/run/lock/mlx-omarchy-ane", stat.S_ISDIR, 0o1777, False),
    ("/run/lock/mlx-omarchy-ane/device.lock", stat.S_ISREG, 0o666, True),
    ("/run/lock/mlx-omarchy-ane/quarantine", stat.S_ISREG, 0o666, True),
)
for path, type_check, mode, single_link in expected:
    status = os.stat(path, follow_symlinks=False)
    valid = (
        type_check(status.st_mode)
        and status.st_uid == 0
        and stat.S_IMODE(status.st_mode) == mode
        and (not single_link or status.st_nlink == 1)
    )
    if not valid:
        raise SystemExit(f"invalid ANE ownership path: {path}")
    print(f"  {status.st_uid}:{status.st_gid} {mode:o} {path}")
PY
fi

# 4. Private venv. Nothing is installed into the system Python.
say "Creating $VENV"
mkdir -p "$PREFIX" "$BIN" "$APPS"
python3 -m venv --clear "$VENV"
"$VENV/bin/pip" install --quiet --upgrade pip
"$VENV/bin/pip" install --quiet "$tmp/$wheel"
# Wheels built before the alias existed carry only the mlx-omarchy
# dist-info; stamp the plain-name metadata alias so version lookups by
# the module name resolve (omarchy-mlx#566).
stamp_mlx_alias "$VENV/bin/python"
# mlx-lm declares a dependency on upstream mlx, which provides the same module
# and would conflict, so it is installed without dependencies and its real
# runtime dependencies are pinned explicitly.
"$VENV/bin/pip" install --quiet --no-deps "mlx-lm==$MLX_LM_VERSION"
# soundfile: the Parakeet CLI decodes its FLAC fixture with it; without it the CLI
# spawns ffprobe/ffmpeg three times (measured on an M1: audio_load 181 ms vs 4.7 ms,
# total_pipeline_ms 567 vs 363 ms, transcript sha unchanged).
"$VENV/bin/pip" install --quiet "transformers[sentencepiece]==$TRANSFORMERS_VERSION" numpy protobuf pyyaml jinja2 huggingface_hub soundfile

# 4a. Optional voice dependencies (--voice), used by the assistant's local
#     speech input and synthesis. mlx-audio declares an mlx requirement (>= 0.31.1)
#     that the custom wheel installed above satisfies, so it goes in with
#     --no-deps: letting pip resolve it would pull upstream mlx over the
#     vendored mlx-omarchy build. The remaining lines are the verified
#     mlx-audio $MLX_AUDIO_VERSION runtime floors, extras excluded;
#     transformers, numpy, and huggingface_hub are usually already
#     satisfied by the base pins above.
if (( VOICE )); then
  say "Installing voice dependencies (mlx-audio $MLX_AUDIO_VERSION, no deps)"
  "$VENV/bin/pip" install --quiet --no-deps "mlx-audio==$MLX_AUDIO_VERSION"
  # The default speech engine is Kokoro-82M (pins mirror KOKORO_PACK's
  # runtime.requires/constraints in serve/mlx_omarchy_assistant/synthesis.py;
  # tests/test_install_sh_contract.py enforces the mirror). misaki's English
  # G2P runs through the espeakng-loader user-space wheel (libespeak-ng +
  # data, no root); en_core_web_sm ships as a GitHub release wheel because
  # it has no PyPI package.
  "$VENV/bin/pip" install --quiet "huggingface_hub>=1.0" "miniaudio>=1.61" "numpy>=1.26.4" \
    "scipy>=1.10.0" "sounddevice>=0.5.3" "tqdm>=4.67.1" "transformers>=5.14.0" \
    "misaki==0.7.4" "num2words==0.5.14" "spacy>=3.8.0" "phonemizer>=3.2.1" \
    "espeakng-loader==0.2.4"
  # Wake word (--wake-word, off by default): openwakeword goes in with
  # --no-deps because its legacy runtime requirement has no wheel for
  # this interpreter and the ONNX inference path never imports it.
  # The verified ONNX-path floors are onnxruntime, requests, scikit-learn,
  # scipy (above), numpy (above), and tqdm (above).
  "$VENV/bin/pip" install --quiet --no-deps "openwakeword==0.6.0"
  "$VENV/bin/pip" install --quiet "onnxruntime>=1.17.0" "requests>=2.31.0" "scikit-learn>=1.3.0"
  "$VENV/bin/pip" install --quiet \
    "en-core-web-sm @ https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
fi

# 4b. Vendored mlx-lm serve patches. The apply script decides which patches
#     run (conv-ring stays OFF unless MLX_OMARCHY_CONV_RING=1). The installer
#     downloads exactly the patches that script names, so a patch added to the
#     script can never be missing here. Served models pick them up from the venv.
say "Applying mlx-lm serve patches (conv-ring off unless MLX_OMARCHY_CONV_RING=1)"
fetch_patch_assets
MLX_OMARCHY_CONV_RING="${MLX_OMARCHY_CONV_RING:-0}" bash "$PREFIX/apply-mlx-lm-patches.sh" "$VENV"

# 5. Demo and launchers.
say "Installing launchers into $BIN"
curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/demo/chat.py" -o "$PREFIX/chat.py"
cat >"$BIN/mlx-omarchy" <<EOF
#!/usr/bin/env bash
# Python interpreter with mlx-omarchy and mlx-lm installed.
exec "$VENV/bin/python" "\$@"
EOF
cat >"$BIN/mlx-omarchy-demo" <<EOF
#!/usr/bin/env bash
# Terminal face of MLX Chat: attaches to the shared coordinator (see 5d).
export PYTHONPATH="$PREFIX\${PYTHONPATH:+:\$PYTHONPATH}"
exec "$VENV/bin/python" "$PREFIX/chat.py" "\$@"
EOF
cat >"$BIN/mlx-omarchy-chat" <<EOF
#!/usr/bin/env bash
# MLX Chat web application: loopback coordinator + local UI, opens the browser.
export PYTHONPATH="$PREFIX\${PYTHONPATH:+:\$PYTHONPATH}"
exec "$VENV/bin/python" -m mlx_omarchy_assistant "\$@"
EOF
INFO=$("$VENV/bin/python" -I -c 'import os, mlx
print(next(p for root in mlx.__path__
           if os.access(p := os.path.join(root, "bin", "mlx-omarchy-info"), os.X_OK)))')
printf '#!/usr/bin/env bash\nexec %q "$@"\n' "$INFO" >"$BIN/mlx-omarchy-info"
chmod +x "$BIN/mlx-omarchy" "$BIN/mlx-omarchy-demo" "$BIN/mlx-omarchy-chat" "$BIN/mlx-omarchy-info"

# Parakeet CLI through this venv's interpreter: the wheel ships it as a
# data file with an `env python3` shebang, which would otherwise bind to
# the system python (no numpy/protobuf). aarch64 wheels only.
if PARA=$("$VENV/bin/python" -I -c 'import os, mlx
print(next(p for root in mlx.__path__
           if os.access(p := os.path.join(root, "bin", "mlx-omarchy-parakeet"), os.X_OK)))' 2>/dev/null); then
  printf '#!/usr/bin/env bash\nexec %q %q "$@"\n' "$VENV/bin/python" "$PARA" >"$BIN/mlx-omarchy-parakeet"
  chmod +x "$BIN/mlx-omarchy-parakeet"
else
  say "note: no mlx/bin/mlx-omarchy-parakeet in this wheel (aarch64-only runtime); launcher skipped"
fi

# 5b. Serve CLI: catalog-driven serving with memory admission and an
#     approve-first download gate. The package ships from the same release
#     tag as the wheel, so an install is internally consistent.
say "Installing serve CLI"
# The resolved tag's git tree, fetched once. A per-file list on main can
# name a file merged after the tag was cut; absent-from-the-tree means
# "added after the tag" and skips with a note. A listed file that IS in
# the tree still dies on any fetch failure, and an empty, truncated or
# unparseable listing dies here — a real outage must never look like a
# post-tag file.
TAG_LISTING="$(curl -fsSL "https://api.github.com/repos/$REPO/git/trees/$VERSION?recursive=1")" \
  || die "could not fetch the $VERSION tree listing; cannot tell a post-tag file from a failed fetch"
TAG_LISTING="$(printf '%s' "$TAG_LISTING" | tr -d ' \n')"
printf '%s' "$TAG_LISTING" | grep -qF '"truncated":false' \
  || die "the $VERSION tree listing is empty, truncated or unparseable; cannot tell a post-tag file from a failed fetch"
printf '%s' "$TAG_LISTING" | grep -qF '"path":"serve/mlx_omarchy_assistant/__init__.py"' \
  || die "$VERSION does not contain serve/mlx_omarchy_assistant; this installer requires the assistant package at the resolved tag"
in_tag_tree() { printf '%s' "$TAG_LISTING" | grep -qF "\"path\":\"$1\""; }
# Uniform skip note for a listed file absent at the tag; the flag feeds the
# one remediation hint printed after the last package loop.
TAG_SKIP_SEEN=
note_tag_skip() { say "note: $1 not in $VERSION (added after the tag); skipped"; TAG_SKIP_SEEN=1; }
# Shared name module first: venv discovery and the install name table,
# imported by the serve CLI, the assistant, and the retire tooling.
curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/serve/mlx_omarchy_paths.py" \
  -o "$PREFIX/mlx_omarchy_paths.py"
SERVE_PKG="$PREFIX/mlx_omarchy_serve"
mkdir -p "$SERVE_PKG"
for serve_file in __init__.py catalog.py budget.py device_pool.py thermal.py warm_cache.py vram_kv.py perf_placement.py w8a8_prefill.py export_fit_table.py __main__.py _mlxlm_server.py catalog.json; do
  if in_tag_tree "serve/mlx_omarchy_serve/$serve_file"; then
    curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/serve/mlx_omarchy_serve/$serve_file" \
      -o "$SERVE_PKG/$serve_file"
  else
    rm -f "$SERVE_PKG/$serve_file"
    note_tag_skip "serve/mlx_omarchy_serve/$serve_file"
  fi
done
if in_tag_tree "omarchy_mlx/managed_batch.py"; then
  mkdir -p "$PREFIX/omarchy_mlx"
  curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/omarchy_mlx/managed_batch.py" \
    -o "$PREFIX/omarchy_mlx/managed_batch.py"
fi

# Laya typed-decisions server (serve/mlx_omarchy_laya/), same release tag;
# its catalog entries route to it via serve.backend == "module".
LAYA_PKG="$PREFIX/mlx_omarchy_laya"
mkdir -p "$LAYA_PKG"
for laya_file in __init__.py jsonfile.py model.py sequence.py api.py server.py convert.py qualify.py; do
  if in_tag_tree "serve/mlx_omarchy_laya/$laya_file"; then
    curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/serve/mlx_omarchy_laya/$laya_file" \
      -o "$LAYA_PKG/$laya_file"
  else
    rm -f "$LAYA_PKG/$laya_file"
    note_tag_skip "serve/mlx_omarchy_laya/$laya_file"
  fi
done
# Bonsai2 packed-runtime server (serve/mlx_omarchy_bonsai2/), same release
# tag; catalog entries route to it via serve.backend == "module".
BONSAI2_PKG="$PREFIX/mlx_omarchy_bonsai2"
mkdir -p "$BONSAI2_PKG"
for bonsai2_file in __init__.py packed.py loader.py server.py; do
  if in_tag_tree "serve/mlx_omarchy_bonsai2/$bonsai2_file"; then
    curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/serve/mlx_omarchy_bonsai2/$bonsai2_file" \
      -o "$BONSAI2_PKG/$bonsai2_file"
  else
    rm -f "$BONSAI2_PKG/$bonsai2_file"
    note_tag_skip "serve/mlx_omarchy_bonsai2/$bonsai2_file"
  fi
done
cat >"$BIN/mlx-omarchy-serve" <<EOF
#!/usr/bin/env bash
# Serve CLI: recommend/plan/serve/catalog; memory-admitted, approve-first.
export PYTHONPATH="$PREFIX\${PYTHONPATH:+:\$PYTHONPATH}"
exec "$VENV/bin/python" -m mlx_omarchy_serve "\$@"
EOF
chmod +x "$BIN/mlx-omarchy-serve"

# 5c. Omarchy command-center integration: our own self-describing binary in
#     the command center's conventions (omarchy:group metadata header). This
#     never modifies an Omarchy-owned file; it adds ours next to them.
#     An existing non-mlx-omarchy binary is never overwritten.
write_omarchy_serve_launcher() {
  local dest="$1"
  cat >"$dest" <<OMLX
#!/usr/bin/env bash
# omarchy:group=mlx
# omarchy:name=serve
# omarchy:summary=Serve a vetted local model on the Apple GPU (memory-checked, approve-first)
# omarchy:args=[target] [--context N] [--server mlx-lm|omlx] [--host H] [--port P] [--yes]
# omarchy:examples=omarchy mlx serve | omarchy mlx serve recommend | omarchy mlx serve plan <model> | omarchy mlx serve catalog list
export PYTHONPATH="$PREFIX\${PYTHONPATH:+:\$PYTHONPATH}"
exec "$VENV/bin/python" -m mlx_omarchy_serve "\$@"
OMLX
  chmod +x "$dest"
}
if command -v omarchy >/dev/null 2>&1; then
  omarchy_bin_dir="$(dirname "$(command -v omarchy)")"
  omarchy_target="$omarchy_bin_dir/omarchy-mlx-serve"
  if [[ -e "$omarchy_target" ]] &&
     ! grep -qs 'mlx_omarchy_serve' "$omarchy_target"; then
    echo "note: $omarchy_target exists and is not mlx-omarchy's; left untouched."
    write_omarchy_serve_launcher "$BIN/omarchy-mlx-serve"
    echo "note: 'omarchy mlx serve' routes only from $omarchy_bin_dir; until then use: mlx-omarchy-serve"
  elif [[ -w "$omarchy_bin_dir" ]]; then
    write_omarchy_serve_launcher "$omarchy_target"
  else
    write_omarchy_serve_launcher "$BIN/omarchy-mlx-serve"
    echo "note: to register 'omarchy mlx serve' in the system command center, run:"
    echo "  sudo install -m 755 $BIN/omarchy-mlx-serve $omarchy_target"
    echo "note: mlx-omarchy-serve works right now without that step."
  fi
fi

# 5d. MLX Chat assistant: the local web application — static UI plus the
#     shared conversation coordinator — that both the desktop entry and the
#     terminal demo attach to. Same release tag as the wheel, so an install
#     is internally consistent. Voice assets are NOT shipped: they download
#     approve-first at runtime from the pinned revision recorded in the
#     synthesis module's manifest.
say "Installing MLX Chat"
ASSISTANT_PKG="$PREFIX/mlx_omarchy_assistant"
mkdir -p "$ASSISTANT_PKG/static/css" "$ASSISTANT_PKG/static/js/worklet"
for assistant_file in __init__.py __main__.py card_promotion.py routing.py coordinator.py history.py server.py pairs.py managed.py transfer.py components.py theme.py recognition.py synthesis.py kokoro_stream.py kokoro_gen_stats.npz speech_yield.py gpu_stt.py gpu_stt_tdt.py gpu_stt_encoder.py gpu_stt_worker.py wake_word.py wake_eval.py vad.py voice_loop.py prefetch.py; do
  if in_tag_tree "serve/mlx_omarchy_assistant/$assistant_file"; then
    curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/serve/mlx_omarchy_assistant/$assistant_file" \
      -o "$ASSISTANT_PKG/$assistant_file"
  else
    rm -f "$ASSISTANT_PKG/$assistant_file"
    note_tag_skip "$assistant_file"
  fi
done

# Silero VAD model: the voice loop's default speech decision. Pinned
# commit + sha-256 — the pin's source of truth is
# serve/mlx_omarchy_assistant/vad.py (a test asserts the two agree).
# An existing file is re-verified with O_NOFOLLOW|O_NONBLOCK (refusing
# symlinks, non-regular files and files over 16 MiB); downloads stage
# through a private temp file and are accepted only up to 16 MiB. A
# non-directory VAD path skips staging, and a bad fetch or corrupt file
# falls back to the energy gate, which says so once at startup.
VAD_PIN_COMMIT="066409f3d9db45a30d21dfcbf9147826ffdd7052"
VAD_PIN_SHA="1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
VAD_MAX_BYTES=16777216
VAD_MODEL="$PREFIX/vad/silero_vad.onnx"
VAD_URL="https://raw.githubusercontent.com/snakers4/silero-vad/$VAD_PIN_COMMIT/src/silero_vad/data/silero_vad.onnx"
vad_model_ok() {
  local path="${1:-}"
  [[ -n "$path" ]] || return 1
  python3 -I - "$path" "$VAD_PIN_SHA" "$VAD_MAX_BYTES" <<'PY'
import hashlib, os, stat, sys

path, expected, limit = sys.argv[1], sys.argv[2], int(sys.argv[3])
try:
    fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW | os.O_CLOEXEC)
except (OSError, ValueError):
    sys.exit(1)
try:
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
        sys.exit(1)
    sha, size, left = hashlib.sha256(), 0, limit + 1
    while left > 0:
        chunk = os.read(fd, min(1 << 20, left))
        if not chunk:
            break
        size += len(chunk)
        left -= len(chunk)
        sha.update(chunk)
    sys.exit(0 if size <= limit and sha.hexdigest() == expected else 1)
except OSError:
    sys.exit(1)
finally:
    os.close(fd)
PY
}
stage_silero_vad() {
  local vad_dir="$PREFIX/vad"
  if [[ -L "$vad_dir" || ( -e "$vad_dir" && ! -d "$vad_dir" ) ]]; then
    say "Silero VAD directory is not a regular directory; skipping VAD model staging."
    return 0
  fi
  if vad_model_ok "$VAD_MODEL"; then
    return 0
  fi
  if [[ -d "$VAD_MODEL" && ! -L "$VAD_MODEL" ]]; then
    say "Silero VAD model path is a directory; the voice loop falls back to the energy gate."
    return 0
  fi
  local cancelled="" stage_pid="" rc=0 old_int old_term
  old_int="$(trap -p INT)"
  old_term="$(trap -p TERM)"
  cancel_silero_vad() {
    [[ -z "$cancelled" ]] || return 0
    cancelled="$1"
    rc=1
    if [[ -n "$stage_pid" ]]; then
      local sp="$stage_pid"
      stage_pid=""
      kill -TERM "$sp" 2>/dev/null || true
      wait "$sp" 2>/dev/null || true
    fi
  }
  trap 'cancel_silero_vad INT' INT
  trap 'cancel_silero_vad TERM' TERM
  if [[ -z "$cancelled" ]]; then
    (
      [[ -z "$cancelled" ]] || exit 143
      set -uo pipefail
      vad_tmp=""
      vad_fd=""
      dl_pid=""
      dl_started=0
      dl_done=0
      pre_dl_bang="${!:-}"
      # Walk descendants bottom-up via procps ps --ppid so cancellation stops
      # curl and head before reparenting.
      kill_vad_tree() {
        local pid="$1" child
        for child in $(ps -o pid= --ppid "$pid" 2>/dev/null); do
          kill_vad_tree "$child"
        done
        kill -TERM "$pid" 2>/dev/null || true
      }
      cleanup_vad_tmp() {
        trap '' INT TERM
        local p="$dl_pid" f="$vad_tmp" fd="$vad_fd"
        if [[ -z "$p" && "$dl_started" -eq 1 && "$dl_done" -eq 0 && -n "${!:-}" && "${!:-}" != "$pre_dl_bang" ]]; then
          p="$!"
        fi
        dl_pid=""
        dl_done=1
        vad_tmp=""
        vad_fd=""
        if [[ -n "$p" ]]; then
          kill_vad_tree "$p"
          wait "$p" 2>/dev/null || true
        fi
        if [[ -n "$fd" ]]; then
          exec {fd}>&-
        fi
        if [[ -n "$f" ]]; then
          rm -f -- "$f"
        fi
      }
      # Non-interactive async subshells ignore SIGINT per POSIX; the parent
      # cancel_silero_vad trap converts both INT and TERM into SIGTERM here.
      trap 'cleanup_vad_tmp; exit 143' TERM
      trap 'cleanup_vad_tmp' EXIT
      mkdir -p -- "$vad_dir" || exit 1
      [[ ! -L "$vad_dir" && -d "$vad_dir" ]] || exit 1
      vad_tmp="$(mktemp -- "$vad_dir/.silero_vad.onnx.part.XXXXXX")" || exit 1
      exec {vad_fd}>"$vad_tmp" || exit 1
      pre_dl_bang="${!:-}"
      dl_started=1
      (
        curl -fsSL --max-filesize "$VAD_MAX_BYTES" --max-time 120 -- "$VAD_URL" \
          | head -c $((VAD_MAX_BYTES + 1)) >&"$vad_fd"
      ) &
      dl_pid=$!
      wait "$dl_pid" || exit 1
      dl_pid=""
      dl_done=1
      exec {vad_fd}>&-
      vad_fd=""
      vad_model_ok "$vad_tmp" || exit 1
      chmod =rw -- "$vad_tmp" || exit 1
      mv -Tf -- "$vad_tmp" "$VAD_MODEL" || exit 1
      vad_tmp=""
    ) &
    stage_pid=$!
    if [[ -n "$cancelled" ]]; then
      if [[ -n "$stage_pid" ]]; then
        kill -TERM "$stage_pid" 2>/dev/null || true
        wait "$stage_pid" 2>/dev/null || true
      fi
    else
      wait "$stage_pid" || rc=$?
    fi
    stage_pid=""
  fi
  eval "${old_int:-trap - INT}"
  eval "${old_term:-trap - TERM}"
  unset -f cancel_silero_vad
  if [[ -n "$cancelled" ]]; then
    kill -"$cancelled" "$BASHPID"
    return 0
  fi
  if (( rc == 0 )); then
    say "Silero VAD model staged (voice loop default; MIT)."
  else
    say "Silero VAD model download failed; the voice loop falls back to the energy gate."
  fi
}
stage_silero_vad
for assistant_static in index.html css/app.css js/api.js js/app.js js/chat.js js/composer.js js/dom.js js/genui.js js/markdown.js js/setup.js js/theme.js js/transfer.js js/util.js js/voice.js js/worklet/capture-worklet.js; do
  if in_tag_tree "serve/mlx_omarchy_assistant/static/$assistant_static"; then
    curl -fsSL "https://raw.githubusercontent.com/$REPO/$VERSION/serve/mlx_omarchy_assistant/static/$assistant_static" \
      -o "$ASSISTANT_PKG/static/$assistant_static"
  else
    rm -f "$ASSISTANT_PKG/static/$assistant_static"
    note_tag_skip "static/$assistant_static"
  fi
done
[ -z "$TAG_SKIP_SEEN" ] || \
  say "note: files skipped above were merged after $VERSION; they land in the next release tag — re-run this installer then to fetch them (a feature needing one stays off until then)"

# Desktop entry: MLX Chat opens the same loopback web application the
# launcher starts — no terminal wrapper, no model dialog. The coordinator
# mints a one-use session URL per launch. Upgrades from the old terminal
# entry must not leave it behind in the launcher.
rm -f "$APPS/mlx-omarchy-demo.desktop"
cat >"$APPS/mlx-omarchy-chat.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=MLX Chat (Apple GPU)
Comment=Local chat and typed decisions on the Apple GPU via mlx-omarchy
Exec=$BIN/mlx-omarchy-chat
Icon=applications-internet
Categories=Development;Utility;
EOF

# Login service: after reboot, load the saved pair before the first message.
# A reboot clears GPU memory. This starts the saved pair once at login.
# No saved pair exits immediately. Enable only for a real user home so a
# test install cannot enable a service on the machine running the test.
UNIT_DIR="$HOME/.config/systemd/user"
mkdir -p "$UNIT_DIR"
cat >"$UNIT_DIR/mlx-omarchy-chat.service" <<EOF
[Unit]
Description=MLX Chat resident pair
After=default.target

[Service]
ExecStart=$BIN/mlx-omarchy-chat --resume --no-browser
Restart=on-failure
RestartSec=15

[Install]
WantedBy=default.target
EOF
REAL_HOME="$(getent passwd "$(id -un)" | cut -d: -f6)"
if [ "$HOME" = "$REAL_HOME" ] && command -v systemctl >/dev/null 2>&1; then
  systemctl --user daemon-reload >/dev/null 2>&1 || true
  systemctl --user enable mlx-omarchy-chat.service >/dev/null 2>&1 || true
fi
if command -v omarchy-menu >/dev/null 2>&1; then
  # The Omarchy shell scans desktop entries at startup; ask it to rescan so
  # the entry shows up in the launcher (Super+Space) without a re-login.
  omarchy-menu refresh >/dev/null 2>&1 || true
fi

# 6. Smoke test on the real GPU: import, device, one matmul. Always runs.
say "Smoke test"
"$VENV/bin/python" - <<'EOF'
import mlx.core as mx
info = mx.device_info()
a = mx.random.normal((256, 256))
b = mx.random.normal((256, 256))
c = (a @ b).sum()
mx.eval(c)
assert mx.isfinite(c).item(), "matmul produced a non-finite result"
print(f"  device: {info.get('device_name', info)}")
print(f"  mlx-omarchy {mx.__version__}: matmul OK")
EOF

# 7. ANE smoke only when the accelerator node exists. Missing accel0 is a
#    GPU-only success. Present accel0 without an FDT ANE node or loaded
#    ane module refuses the install. This never installs kmod-ane.
if [[ -c "${MLX_OMARCHY_ACCEL_DEV:-/dev/accel/accel0}" ]]; then
  say "ANE smoke"
  "$VENV/bin/python" - <<'ANE_SMOKE' || die "ANE smoke failed"
import os
import stat
import sys

accel = os.environ.get("MLX_OMARCHY_ACCEL_DEV", "/dev/accel/accel0")
sysroot = os.environ.get("MLX_OMARCHY_SYSROOT", "/")
try:
    status = os.stat(accel, follow_symlinks=False)
except OSError as exc:
    raise SystemExit(f"ANE smoke: cannot stat {accel}: {exc}") from exc
if not stat.S_ISCHR(status.st_mode):
    raise SystemExit("ANE smoke: accel0 is not a character device")
dt = (
    "/sys/firmware/devicetree/base"
    if sysroot in ("", "/")
    else os.path.join(sysroot, "sys/firmware/devicetree/base")
)
# The loaded ANE driver registers as `ane` on the M1 family and as
# `ane_t6021` on the M2 Max (omarchy-ane installs a per-chip module there).
module = next(
    (
        m
        for m in (
            os.path.join(sysroot, "sys/module/ane"),
            os.path.join(sysroot, "sys/module/ane_t6021"),
        )
        if os.path.isdir(m)
    ),
    None,
)

def ane_fdt(base):
    matches = []
    if not os.path.isdir(base):
        return False, None
    for dirpath, _dirs, _files in os.walk(base):
        name = os.path.basename(dirpath)
        named = name == "ane" or name.startswith("ane@")
        tokens = []
        try:
            with open(os.path.join(dirpath, "compatible"), "rb") as fh:
                tokens = [t.decode("utf-8", "replace") for t in fh.read().split(b"\0") if t]
        except OSError:
            pass
        hit = [t for t in tokens if t == "apple,ane" or t.endswith("-ane")]
        if named or hit:
            matches.extend(hit or tokens or [name])
    if not matches:
        return False, None
    return True, sorted(set(matches))[:8]

fdt_node, compatible = ane_fdt(dt)
module_present = module is not None
version = None
if module_present:
    try:
        with open(os.path.join(module, "version"), encoding="utf-8") as fh:
            version = fh.read().strip() or None
    except OSError:
        version = None
print(
    "  ANE fdt: "
    + ("yes" if fdt_node else "no")
    + " compatible="
    + (",".join(compatible or []) or "none")
)
print("  ANE module: " + ("yes" if module_present else "no") + (f" ({version})" if version else ""))
print("  ANE accel0: yes")
if not (fdt_node and module_present):
    raise SystemExit("ANE smoke failed: missing FDT node or ane module")
print("  ANE smoke OK")
ANE_SMOKE
else
  echo "  ANE: unavailable (no /dev/accel/accel0); GPU-only install"
fi

say "Done."
echo "  Open MLX Chat:       mlx-omarchy-chat      (also in the Omarchy app launcher as 'MLX Chat')"
echo "  Terminal chat:       mlx-omarchy-demo      (the same local coordinator, no browser)"
echo "  Use in your scripts: mlx-omarchy your_script.py   (import mlx.core as mx)"
echo "  Serve a model:       mlx-omarchy-serve     (also 'omarchy mlx serve' when registered)"
echo "  Voice:               bash install.sh --voice   (adds local speech input and read-aloud deps)"
echo "  Remove it:           bash install.sh --uninstall   (keeps chat history, saved pairs and their converted models; add --purge to remove those too)"
case ":$PATH:" in *":$BIN:"*) ;; *) echo "  note: $BIN is not on your PATH in this shell; open a new terminal or add it." ;; esac
