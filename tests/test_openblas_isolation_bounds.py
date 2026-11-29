"""Security, atomicity, and bounds tests for scripts/openblas_isolation.py."""

import contextlib
import errno
import hashlib
import importlib.util
import io
import os
import stat
import struct
import tempfile
import unittest
import zipfile
import zlib
from pathlib import Path
from unittest import mock

_SPEC = importlib.util.spec_from_file_location(
    "openblas_isolation_bounds_target",
    Path(__file__).resolve().parents[1] / "scripts/openblas_isolation.py",
)
MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(MOD)

_SIBLING_SPEC = importlib.util.spec_from_file_location(
    "test_openblas_isolation_sibling",
    Path(__file__).resolve().parent / "test_openblas_isolation.py",
)
_SIBLING = importlib.util.module_from_spec(_SIBLING_SPEC)
_SIBLING_SPEC.loader.exec_module(_SIBLING)

elf64 = _SIBLING.elf64
record_is_valid = _SIBLING.record_is_valid

LIBMLX_MEMBER = MOD.LIBMLX_MEMBER
BARE_SONAME = MOD.BARE_SONAME
RECORD_NAME = "mlx_omarchy-0.32.4.dist-info/RECORD"
VENDORED = "libopenblas-deadbeef12.so.0"


def _make_wheel(
    path: Path,
    libmlx_bytes: bytes,
    extra: dict[str, bytes] | None = None,
    *,
    libmlx_info: zipfile.ZipInfo | None = None,
) -> Path:
    with zipfile.ZipFile(path, "w") as zf:
        if libmlx_info is not None:
            zf.writestr(libmlx_info, libmlx_bytes)
        else:
            zf.writestr(LIBMLX_MEMBER, libmlx_bytes)
        for name, data in (extra or {}).items():
            zf.writestr(name, data)
        zf.writestr(RECORD_NAME, f"{RECORD_NAME},,\n")
    return path


class RewriteWheelAtomicTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_refuses_symlink_target_without_modifying_target(self):
        real_wheel = _make_wheel(self.tmp / "real.whl", elf64([BARE_SONAME]))
        original = real_wheel.read_bytes()
        link = self.tmp / "link.whl"
        link.symlink_to(real_wheel)

        with self.assertRaises(OSError) as ctx:
            MOD._rewrite_wheel(link, replace={}, additions={})
        self.assertEqual(ctx.exception.errno, errno.ELOOP)
        self.assertTrue(link.is_symlink())
        self.assertEqual(real_wheel.read_bytes(), original)
        self.assertEqual(sorted(p.name for p in self.tmp.iterdir()), ["link.whl", "real.whl"])

    def test_refuses_dangling_symlink(self):
        link = self.tmp / "dangling.whl"
        link.symlink_to(self.tmp / "missing.whl")
        with self.assertRaises(OSError) as ctx:
            MOD._rewrite_wheel(link, replace={}, additions={})
        self.assertEqual(ctx.exception.errno, errno.ELOOP)

    def test_refuses_directory_and_invalid_paths(self):
        subdir = self.tmp / "dir.whl"
        subdir.mkdir()
        with self.assertRaises(OSError) as ctx:
            MOD._rewrite_wheel(subdir, replace={}, additions={})
        self.assertEqual(ctx.exception.errno, errno.EISDIR)

        for bad in ("", f"{subdir}/", f"{self.tmp}/.", f"{self.tmp}/..", "a\x00b"):
            with self.subTest(bad=bad):
                with self.assertRaises(OSError) as bad_ctx:
                    MOD._rewrite_wheel(bad, replace={}, additions={})
                self.assertEqual(bad_ctx.exception.errno, errno.EINVAL)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX mkfifo")
    def test_refuses_fifo_target_without_blocking(self):
        fifo = self.tmp / "pipe.whl"
        os.mkfifo(fifo)
        opened = []
        real_open = os.open

        def spy_open(path, flags, *args, **kwargs):
            opened.append(path)
            return real_open(path, flags, *args, **kwargs)

        with mock.patch.object(MOD.os, "open", side_effect=spy_open):
            with self.assertRaises(OSError) as ctx:
                MOD._rewrite_wheel(fifo, replace={}, additions={})
        self.assertEqual(ctx.exception.errno, errno.EINVAL)
        self.assertNotIn("pipe.whl", opened)

    def test_ignores_preexisting_predictable_tmp_file_and_symlink(self):
        wheel = _make_wheel(self.tmp / "pkg.whl", elf64([BARE_SONAME]))
        decoy = self.tmp / "decoy.txt"
        decoy.write_text("do not touch")
        predictable_tmp = self.tmp / "pkg.whl.tmp"
        predictable_tmp.symlink_to(decoy)

        patched = elf64([VENDORED], runpath="$ORIGIN")
        MOD._rewrite_wheel(
            wheel,
            replace={LIBMLX_MEMBER: patched},
            additions={f"mlx/lib/{VENDORED}": elf64([], runpath="$ORIGIN")},
        )
        self.assertTrue(predictable_tmp.is_symlink())
        self.assertEqual(decoy.read_text(), "do not touch")
        self.assertTrue(record_is_valid(wheel))

    def test_uses_dir_fd_excl_nofollow_and_fsyncs_before_replace(self):
        wheel = _make_wheel(self.tmp / "pkg.whl", elf64([BARE_SONAME]))
        events = []
        real_open = os.open
        real_fchmod = os.fchmod
        real_fsync = os.fsync
        real_replace = os.replace
        created_tmp_fds = []

        def spy_open(path, flags, *args, **kwargs):
            fd = real_open(path, flags, *args, **kwargs)
            if flags & os.O_CREAT:
                self.assertTrue(flags & os.O_EXCL)
                if hasattr(os, "O_NOFOLLOW"):
                    self.assertTrue(flags & os.O_NOFOLLOW)
                self.assertEqual(args[0], 0o600)
                self.assertIsNotNone(kwargs.get("dir_fd"))
                self.assertNotEqual(path, wheel.name + ".tmp")
                created_tmp_fds.append(fd)
                events.append(("create", path))
            return fd

        def spy_fchmod(fd, mode):
            if fd in created_tmp_fds:
                events.append(("fchmod", fd, mode))
            return real_fchmod(fd, mode)

        def spy_fsync(fd):
            if fd in created_tmp_fds:
                events.append(("fsync", fd))
            return real_fsync(fd)

        def spy_replace(src, dst, **kwargs):
            self.assertIsNotNone(kwargs.get("src_dir_fd"))
            self.assertIsNotNone(kwargs.get("dst_dir_fd"))
            self.assertEqual(kwargs["src_dir_fd"], kwargs["dst_dir_fd"])
            events.append(("replace", src, dst))
            return real_replace(src, dst, **kwargs)

        with (
            mock.patch.object(MOD.os, "open", side_effect=spy_open),
            mock.patch.object(MOD.os, "fchmod", side_effect=spy_fchmod),
            mock.patch.object(MOD.os, "fsync", side_effect=spy_fsync),
            mock.patch.object(MOD.os, "replace", side_effect=spy_replace),
        ):
            MOD._rewrite_wheel(
                wheel,
                replace={LIBMLX_MEMBER: elf64([VENDORED], runpath="$ORIGIN")},
                additions={},
            )

        kinds = [e[0] for e in events]
        self.assertEqual(kinds, ["create", "fchmod", "fsync", "replace"])

    def test_preserves_original_wheel_permissions(self):
        for mode in (0o600, 0o640, 0o644):
            with self.subTest(mode=oct(mode)):
                wheel = _make_wheel(self.tmp / f"mode_{mode:o}.whl", elf64([BARE_SONAME]))
                os.chmod(wheel, mode)
                MOD._rewrite_wheel(
                    wheel,
                    replace={LIBMLX_MEMBER: elf64([VENDORED], runpath="$ORIGIN")},
                    additions={},
                )
                self.assertEqual(stat.S_IMODE(wheel.stat().st_mode), mode)

    def test_unlinks_temp_on_fsync_error_and_preserves_original_wheel(self):
        wheel = _make_wheel(self.tmp / "pkg.whl", elf64([BARE_SONAME]))
        original = wheel.read_bytes()

        with mock.patch.object(MOD.os, "fsync", side_effect=OSError(errno.EIO, "fsync failed")):
            with self.assertRaises(OSError) as ctx:
                MOD._rewrite_wheel(
                    wheel,
                    replace={LIBMLX_MEMBER: elf64([VENDORED], runpath="$ORIGIN")},
                    additions={},
                )
        self.assertEqual(ctx.exception.errno, errno.EIO)
        self.assertEqual(wheel.read_bytes(), original)
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["pkg.whl"])

    def test_cleanup_unlink_error_does_not_mask_original_exception(self):
        wheel = _make_wheel(self.tmp / "pkg.whl", elf64([BARE_SONAME]))

        with (
            mock.patch.object(MOD.os, "replace", side_effect=RuntimeError("replace boom")),
            mock.patch.object(MOD.os, "unlink", side_effect=OSError(errno.EACCES, "unlink boom")),
        ):
            with self.assertRaisesRegex(RuntimeError, "replace boom"):
                MOD._rewrite_wheel(wheel, replace={}, additions={})

    def test_writestr_error_not_masked_by_zip_close_error(self):
        wheel = _make_wheel(self.tmp / "pkg.whl", elf64([BARE_SONAME]))
        original = wheel.read_bytes()
        real_zipfile = zipfile.ZipFile

        class FailingZipFile(real_zipfile):
            def writestr(self, *args, **kwargs):
                raise RuntimeError("writestr boom")

            def close(self):
                if self.mode == "w" and self.fp is not None:
                    self.fp = None
                    raise OSError(errno.ENOSPC, "close boom")
                return super().close()

        with mock.patch.object(MOD.zipfile, "ZipFile", FailingZipFile):
            with self.assertRaisesRegex(RuntimeError, "writestr boom"):
                MOD._rewrite_wheel(wheel, replace={}, additions={})
        self.assertEqual(wheel.read_bytes(), original)
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["pkg.whl"])

    def test_does_not_mutate_caller_dicts_and_avoids_overlap_duplicates(self):
        wheel = _make_wheel(
            self.tmp / "pkg.whl",
            elf64([BARE_SONAME]),
            extra={"mlx/lib/existing.txt": b"old"},
        )
        patched = elf64([VENDORED], runpath="$ORIGIN")
        replace_dict = {LIBMLX_MEMBER: patched}
        additions_dict = {
            LIBMLX_MEMBER: b"should-not-duplicate",
            "mlx/lib/existing.txt": b"updated",
            f"mlx/lib/{VENDORED}": elf64([], runpath="$ORIGIN"),
        }
        replace_snapshot = dict(replace_dict)
        additions_snapshot = dict(additions_dict)

        MOD._rewrite_wheel(wheel, replace=replace_dict, additions=additions_dict)

        self.assertEqual(replace_dict, replace_snapshot)
        self.assertEqual(additions_dict, additions_snapshot)
        self.assertTrue(record_is_valid(wheel))
        with zipfile.ZipFile(wheel) as zf:
            names = zf.namelist()
            self.assertEqual(names.count(LIBMLX_MEMBER), 1)
            self.assertEqual(zf.read(LIBMLX_MEMBER), patched)
            self.assertEqual(zf.read("mlx/lib/existing.txt"), b"updated")

    def test_applies_fixed_info_to_replaced_members(self):
        info = zipfile.ZipInfo(LIBMLX_MEMBER, date_time=(2026, 11, 28, 15, 30, 0))
        info.compress_type = zipfile.ZIP_STORED
        info.external_attr = 0o100755 << 16
        wheel = _make_wheel(self.tmp / "pkg.whl", elf64([BARE_SONAME]), libmlx_info=info)

        MOD._rewrite_wheel(
            wheel,
            replace={LIBMLX_MEMBER: elf64([VENDORED], runpath="$ORIGIN")},
            additions={},
        )
        with zipfile.ZipFile(wheel) as zf:
            rewritten = zf.getinfo(LIBMLX_MEMBER)
            self.assertEqual(rewritten.date_time, (1980, 1, 1, 0, 0, 0))
            self.assertEqual(rewritten.compress_type, zipfile.ZIP_DEFLATED)
            self.assertEqual(rewritten.external_attr, 0o100755 << 16)

    def test_relative_wheel_filename_in_cwd(self):
        wheel = _make_wheel(self.tmp / "rel.whl", elf64([BARE_SONAME]))
        prev = os.getcwd()
        os.chdir(self.tmp)
        try:
            MOD._rewrite_wheel(
                "rel.whl",
                replace={LIBMLX_MEMBER: elf64([VENDORED], runpath="$ORIGIN")},
                additions={},
            )
        finally:
            os.chdir(prev)
        self.assertTrue(record_is_valid(wheel))

    def test_temp_collision_retries_and_exhaustion(self):
        wheel = _make_wheel(self.tmp / "pkg.whl", elf64([BARE_SONAME]))
        real_open = os.open

        def always_exists(path, flags, *args, **kwargs):
            if flags & os.O_CREAT:
                raise FileExistsError(errno.EEXIST, "exists", path)
            return real_open(path, flags, *args, **kwargs)

        with mock.patch.object(MOD.os, "open", side_effect=always_exists):
            with self.assertRaises(OSError) as ctx:
                MOD._rewrite_wheel(wheel, replace={}, additions={})
        self.assertEqual(ctx.exception.errno, errno.EEXIST)

    def test_close_error_before_replace_aborts_and_unlinks_temp(self):
        wheel = _make_wheel(self.tmp / "pkg.whl", elf64([BARE_SONAME]))
        original = wheel.read_bytes()
        real_fdopen = os.fdopen

        class FailingCloseFile:
            def __init__(self, inner):
                self._inner = inner
                self._failed = False

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def close(self):
                self._inner.close()
                if not self._failed:
                    self._failed = True
                    raise OSError(errno.ENOSPC, "delayed close failed")

        def spy_fdopen(fd, mode="r", *args, **kwargs):
            fh = real_fdopen(fd, mode, *args, **kwargs)
            if mode == "wb":
                return FailingCloseFile(fh)
            return fh

        with mock.patch.object(MOD.os, "fdopen", side_effect=spy_fdopen):
            with self.assertRaises(OSError) as ctx:
                MOD._rewrite_wheel(
                    wheel,
                    replace={LIBMLX_MEMBER: elf64([VENDORED], runpath="$ORIGIN")},
                    additions={},
                )
        self.assertEqual(ctx.exception.errno, errno.ENOSPC)
        self.assertEqual(wheel.read_bytes(), original)
        self.assertEqual([p.name for p in self.tmp.iterdir()], ["pkg.whl"])


class StreamingSha256Tests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_sha256_file_and_size_streams_across_multiple_chunks(self):
        payload = bytes(range(256)) * 17 + b"tail"
        target = self.tmp / "sample.whl"
        target.write_bytes(payload)

        digest, size = MOD._sha256_file_and_size(target, chunk_size=13)
        self.assertEqual(digest, hashlib.sha256(payload).hexdigest())
        self.assertEqual(size, len(payload))

    def test_sha256_file_and_size_validates_chunk_size_and_file_type(self):
        target = self.tmp / "sample.whl"
        target.write_bytes(b"abc")
        for bad in (0, -1, True, "16"):
            with self.assertRaises(ValueError):
                MOD._sha256_file_and_size(target, chunk_size=bad)
        with self.assertRaises(ValueError):
            MOD._sha256_file_and_size(self.tmp)

    def test_vendor_streams_rewritten_wheel_without_read_bytes(self):
        wheel = _make_wheel(self.tmp / "pkg.whl", elf64([BARE_SONAME]))
        openblas = self.tmp / BARE_SONAME
        blas_bytes = elf64([])
        openblas.write_bytes(blas_bytes)
        short_hash = hashlib.sha256(blas_bytes).hexdigest()[:10]
        vendored_name = f"libopenblas-{short_hash}.so.0"

        def fake_patchelf(_patchelf, args):
            out_path = Path(args[-1])
            if "--set-soname" in args:
                out_path.write_bytes(elf64([], runpath="$ORIGIN", soname=vendored_name))
            elif "--replace-needed" in args:
                out_path.write_bytes(elf64([vendored_name], runpath="$ORIGIN"))
            return ""

        real_read_bytes = Path.read_bytes

        def guarded_read_bytes(path_self):
            if path_self.resolve() == wheel.resolve():
                raise AssertionError("vendor() must stream wheel SHA-256 instead of Path.read_bytes()")
            return real_read_bytes(path_self)

        stdout = io.StringIO()
        with (
            mock.patch.object(MOD, "_run_patchelf", side_effect=fake_patchelf),
            mock.patch.object(Path, "read_bytes", guarded_read_bytes),
            contextlib.redirect_stdout(stdout),
        ):
            MOD.vendor(wheel, openblas, "/usr/bin/true")

        want_digest = hashlib.sha256(real_read_bytes(wheel)).hexdigest()
        want_size = wheel.stat().st_size
        self.assertIn(f"sha256={want_digest} size={want_size}", stdout.getvalue())


class VendorRuntimeAdditionsBoundsTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_rejects_unsafe_needed_soname_components_direct_and_transitive(self):
        src_dir = self.tmp / "libs"
        src_dir.mkdir()
        (self.tmp / "escape.so").write_bytes(elf64([]))
        (src_dir / "sub").mkdir()
        (src_dir / "sub" / "nested.so").write_bytes(elf64([]))
        openblas = src_dir / BARE_SONAME
        openblas.write_bytes(elf64([]))

        unsafe_names = [
            "",
            ".",
            "..",
            "../escape.so",
            "/etc/passwd",
            "sub/nested.so",
            "sub\\nested.so",
            "libfoo.so\x00.txt",
            "ld-linux/../escape.so",
        ]
        for bad in unsafe_names:
            with self.subTest(direct=bad):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.vendor_runtime_additions(openblas, [bad])
                self.assertIn("unsafe runtime library name", str(ctx.exception))

        # Also test transitive NEEDED entries (including ld-linux-prefixed traversal).
        for bad in ("../escape.so", "ld-linux/../escape.so"):
            with self.subTest(transitive=bad):
                (src_dir / "libfirst.so.1").write_bytes(elf64([bad]))
                with self.assertRaises(SystemExit) as ctx:
                    MOD.vendor_runtime_additions(openblas, ["libfirst.so.1"])
                self.assertIn("unsafe runtime library name", str(ctx.exception))

    def test_follows_symlink_to_regular_runtime_library_and_licence(self):
        src_dir = self.tmp / "libs"
        src_dir.mkdir()
        (src_dir / "libgomp.so.1.0.0").write_bytes(elf64([], runpath="$ORIGIN"))
        (src_dir / "libgomp.so.1").symlink_to("libgomp.so.1.0.0")
        lic_dir = src_dir / "licences"
        lic_dir.mkdir()
        (lic_dir / "COPYING3.real").write_text("gpl3")
        (lic_dir / "COPYING3").symlink_to("COPYING3.real")
        (lic_dir / "COPYING.RUNTIME").write_text("runtime")

        additions = MOD.vendor_runtime_additions(
            src_dir / BARE_SONAME, ["libgomp.so.1"]
        )
        self.assertEqual(additions["mlx/lib/libgomp.so.1"], elf64([], runpath="$ORIGIN"))
        self.assertEqual(additions["mlx/lib/licences/COPYING3"], b"gpl3")
        self.assertEqual(additions["mlx/lib/licences/COPYING.RUNTIME"], b"runtime")

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX mkfifo")
    def test_refuses_fifo_runtime_library_and_fifo_licence_without_blocking(self):
        src_dir = self.tmp / "libs"
        src_dir.mkdir()
        os.mkfifo(src_dir / "libgomp.so.1")
        with self.assertRaises(SystemExit) as ctx:
            MOD.vendor_runtime_additions(src_dir / BARE_SONAME, ["libgomp.so.1"])
        self.assertIn("non-regular", str(ctx.exception))

        # Symlink pointing to a FIFO must also be refused without blocking.
        (src_dir / "libgomp.link.so.1").symlink_to(src_dir / "libgomp.so.1")
        with self.assertRaises(SystemExit) as ctx:
            MOD.vendor_runtime_additions(src_dir / BARE_SONAME, ["libgomp.link.so.1"])
        self.assertIn("non-regular", str(ctx.exception))

        # Now regular libgomp, but FIFO licence text.
        (src_dir / "libgomp.so.1").unlink()
        (src_dir / "libgomp.so.1").write_bytes(elf64([]))
        lic_dir = src_dir / "licences"
        lic_dir.mkdir()
        os.mkfifo(lic_dir / "COPYING3")
        (lic_dir / "COPYING.RUNTIME").write_text("runtime")
        with self.assertRaises(SystemExit) as ctx:
            MOD.vendor_runtime_additions(src_dir / BARE_SONAME, ["libgomp.so.1"])
        self.assertIn("non-regular", str(ctx.exception))

    def test_rejects_truncated_elf_runtime_library_cleanly(self):
        src_dir = self.tmp / "libs"
        src_dir.mkdir()
        for stub in (b"\x7fELF", b"\x7fELF\x02\x01" + bytes(10)):
            with self.subTest(stub=stub):
                (src_dir / "libgomp.so.1").write_bytes(stub)
                with self.assertRaises(SystemExit) as ctx:
                    MOD.vendor_runtime_additions(src_dir / BARE_SONAME, ["libgomp.so.1"])
                self.assertIn("cannot inspect runtime library", str(ctx.exception))

    def test_refuses_directory_runtime_library(self):
        src_dir = self.tmp / "libs"
        src_dir.mkdir()
        (src_dir / "libgomp.so.1").mkdir()
        with self.assertRaises(SystemExit) as ctx:
            MOD.vendor_runtime_additions(src_dir / BARE_SONAME, ["libgomp.so.1"])
        self.assertIn("non-regular", str(ctx.exception))

    def test_refuses_oversized_runtime_library_and_licence_text(self):
        src_dir = self.tmp / "libs"
        src_dir.mkdir()
        lib_bytes = elf64([])
        (src_dir / "libgomp.so.1").write_bytes(lib_bytes)
        lic_dir = src_dir / "licences"
        lic_dir.mkdir()
        (lic_dir / "COPYING3").write_bytes(b"A" * 64)
        (lic_dir / "COPYING.RUNTIME").write_bytes(b"B" * 16)

        with mock.patch.object(MOD, "MAX_RUNTIME_LIB_BYTES", len(lib_bytes)):
            with mock.patch.object(MOD, "MAX_LICENSE_BYTES", 64):
                additions = MOD.vendor_runtime_additions(
                    src_dir / BARE_SONAME, ["libgomp.so.1"]
                )
                self.assertEqual(additions["mlx/lib/libgomp.so.1"], lib_bytes)
                self.assertEqual(additions["mlx/lib/licences/COPYING3"], b"A" * 64)

        with mock.patch.object(MOD, "MAX_RUNTIME_LIB_BYTES", len(lib_bytes) - 1):
            with self.assertRaises(SystemExit) as ctx:
                MOD.vendor_runtime_additions(src_dir / BARE_SONAME, ["libgomp.so.1"])
            self.assertIn("exceeds", str(ctx.exception))

        with mock.patch.object(MOD, "MAX_LICENSE_BYTES", 32):
            with self.assertRaises(SystemExit) as ctx:
                MOD.vendor_runtime_additions(src_dir / BARE_SONAME, ["libgomp.so.1"])
            self.assertIn("exceeds", str(ctx.exception))

    def test_read_regular_file_enforces_cap_during_read_loop_even_if_st_size_lies(self):
        target = self.tmp / "grow.bin"
        target.write_bytes(b"0123456789ABCDEF")
        real_fstat = os.fstat

        def zero_size_fstat(fd):
            st = real_fstat(fd)
            return os.stat_result((st.st_mode, st.st_ino, st.st_dev, st.st_nlink, st.st_uid, st.st_gid, 0, st.st_atime, st.st_mtime, st.st_ctime))

        with mock.patch.object(MOD.os, "fstat", side_effect=zero_size_fstat):
            with self.assertRaisesRegex(ValueError, "exceeds 8 bytes"):
                MOD._read_regular_file(target, max_bytes=8)

    @unittest.skipUnless(hasattr(os, "mkfifo"), "requires POSIX mkfifo")
    def test_vendor_refuses_fifo_openblas_source(self):
        wheel = _make_wheel(self.tmp / "pkg.whl", elf64([BARE_SONAME]))
        fifo = self.tmp / BARE_SONAME
        os.mkfifo(fifo)
        with self.assertRaises(SystemExit) as ctx:
            MOD.vendor(wheel, fifo, "/usr/bin/true")
        self.assertIn("non-regular", str(ctx.exception))

    def test_vendor_rejects_unsafe_top_level_needed_without_modifying_wheel(self):
        openblas = self.tmp / BARE_SONAME
        openblas.write_bytes(elf64([]))
        for needed in ([BARE_SONAME, "../evil.so"], ["../evil.so"]):
            with self.subTest(needed=needed):
                wheel = _make_wheel(self.tmp / "bad_top.whl", elf64(needed))
                original = wheel.read_bytes()
                with self.assertRaises(SystemExit) as ctx:
                    MOD.vendor(wheel, openblas, "/usr/bin/true")
                self.assertIn("unsafe runtime library name", str(ctx.exception))
                self.assertEqual(wheel.read_bytes(), original)

    def test_vendor_runtime_additions_accepts_single_pass_iterator(self):
        src_dir = self.tmp / "iter_libs"
        src_dir.mkdir()
        with self.assertRaises(SystemExit) as ctx:
            MOD.vendor_runtime_additions(
                src_dir / BARE_SONAME,
                (name for name in ["libmissing.so.1"]),
            )
        self.assertIn("libmissing.so.1", str(ctx.exception))

        (src_dir / "libgomp.so.1").write_bytes(elf64([], runpath="$ORIGIN"))
        lic_dir = src_dir / "licences"
        lic_dir.mkdir()
        (lic_dir / "COPYING3").write_text("gpl3")
        (lic_dir / "COPYING.RUNTIME").write_text("runtime")
        additions = MOD.vendor_runtime_additions(
            src_dir / BARE_SONAME,
            (name for name in ["libgomp.so.1"]),
        )
        self.assertIn("mlx/lib/libgomp.so.1", additions)


class CheckReuseAndCorruptZipTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

    def test_check_opens_zipfile_once_across_transitive_vendored_chain(self):
        wheel = _make_wheel(
            self.tmp / "chain.whl",
            elf64([VENDORED], runpath="$ORIGIN"),
            extra={
                f"mlx/lib/{VENDORED}": elf64(["libgfortran.so.5", "libgomp.so.1"], runpath="$ORIGIN", soname=VENDORED),
                "mlx/lib/libgfortran.so.5": elf64(["libquadmath.so.0"], runpath="$ORIGIN"),
                "mlx/lib/libquadmath.so.0": elf64([], runpath="$ORIGIN"),
                "mlx/lib/libgomp.so.1": elf64([], runpath="$ORIGIN"),
                "mlx/lib/licences/COPYING3": b"gpl3",
                "mlx/lib/licences/COPYING.RUNTIME": b"runtime",
                "mlx/lib/licences/COPYING.LIB": b"lgpl",
            },
        )
        open_count = 0
        real_zipfile = zipfile.ZipFile

        def counting_zipfile(*args, **kwargs):
            nonlocal open_count
            open_count += 1
            return real_zipfile(*args, **kwargs)

        with mock.patch.object(MOD.zipfile, "ZipFile", side_effect=counting_zipfile):
            self.assertEqual(MOD.check(wheel), [])
        self.assertEqual(open_count, 1)

    def test_check_and_check_layout_handle_corrupt_and_unreadable_wheels(self):
        corrupt = self.tmp / "corrupt.whl"
        corrupt.write_bytes(b"not a zip archive at all")

        empty = self.tmp / "empty.whl"
        empty.write_bytes(b"")

        valid = _make_wheel(self.tmp / "valid.whl", elf64([]))
        truncated = self.tmp / "truncated.whl"
        raw_valid = valid.read_bytes()
        truncated.write_bytes(raw_valid[: len(raw_valid) // 2])

        missing = self.tmp / "missing.whl"
        directory = self.tmp / "adir.whl"
        directory.mkdir()

        cases = [corrupt, empty, truncated, missing, directory, "", "bad\x00.whl"]
        if hasattr(os, "mkfifo"):
            fifo = self.tmp / "fifo.whl"
            os.mkfifo(fifo)
            cases.append(fifo)

        for target in cases:
            with self.subTest(target=target):
                check_failures = MOD.check(target)
                self.assertEqual(len(check_failures), 1, check_failures)
                self.assertIn("unreadable wheel", check_failures[0])

                layout_failures = MOD.check_layout(target)
                self.assertEqual(len(layout_failures), 1, layout_failures)
                self.assertIn("unreadable wheel", layout_failures[0])

    def test_check_handles_corrupt_member_crc_cleanly(self):
        def corrupt_member_crc(src_wheel: Path, member_name: str, out_wheel: Path) -> Path:
            data = bytearray(src_wheel.read_bytes())
            with zipfile.ZipFile(src_wheel) as zf:
                info = zf.getinfo(member_name)
                # Flip a payload byte right after the local header (30 + name + extra).
                payload_off = (
                    info.header_offset + 30 + len(info.filename.encode("utf-8")) + len(info.extra)
                )
                data[payload_off] ^= 0xFF
            out_wheel.write_bytes(bytes(data))
            return out_wheel

        w1 = _make_wheel(self.tmp / "w1.whl", elf64([VENDORED], runpath="$ORIGIN"))
        bad_libmlx = corrupt_member_crc(w1, LIBMLX_MEMBER, self.tmp / "bad_libmlx.whl")
        failures1 = MOD.check(bad_libmlx)
        self.assertEqual(len(failures1), 1, failures1)
        self.assertIn(LIBMLX_MEMBER, failures1[0])

        w2 = _make_wheel(
            self.tmp / "w2.whl",
            elf64([VENDORED], runpath="$ORIGIN"),
            extra={f"mlx/lib/{VENDORED}": elf64([], runpath="$ORIGIN")},
        )
        bad_blas = corrupt_member_crc(w2, f"mlx/lib/{VENDORED}", self.tmp / "bad_blas.whl")
        failures2 = MOD.check(bad_blas)
        self.assertEqual(len(failures2), 1, failures2)
        self.assertIn("cannot read vendored library", failures2[0])
        self.assertIn(VENDORED, failures2[0])

    def test_check_rejects_unsafe_needed_entries_before_filtering(self):
        # Unsafe NEEDED in vendored library (including ld-linux-prefixed traversal).
        for bad_dep, member_key in (
            ("../evil.so", "mlx/lib/../evil.so"),
            ("ld-linux/../evil.so", "mlx/lib/ld-linux/../evil.so"),
        ):
            with self.subTest(vendored_dep=bad_dep):
                wheel = _make_wheel(
                    self.tmp / "unsafe_needed.whl",
                    elf64([VENDORED], runpath="$ORIGIN"),
                    extra={
                        f"mlx/lib/{VENDORED}": elf64([bad_dep], runpath="$ORIGIN"),
                        member_key: elf64([], runpath="$ORIGIN"),
                    },
                )
                failures = MOD.check(wheel)
                self.assertTrue(any("unsafe NEEDED name" in f for f in failures), failures)

        # Unsafe top-level NEEDED in libmlx.so (libopenblas- and ld-linux-prefixed).
        for bad_dep in ("libopenblas-../evil.so.0", "ld-linux/../evil.so"):
            with self.subTest(libmlx_dep=bad_dep):
                wheel = _make_wheel(
                    self.tmp / "unsafe_top.whl",
                    elf64([bad_dep], runpath="$ORIGIN"),
                    extra={f"mlx/lib/{bad_dep}": elf64([], runpath="$ORIGIN")},
                )
                failures = MOD.check(wheel)
                self.assertTrue(any("unsafe NEEDED name" in f for f in failures), failures)

    def test_check_and_check_layout_handle_encrypted_and_unsupported_zip(self):
        def patch_member_header(src_wheel: Path, member_name: str, out_wheel: Path, *, flag_bit: int = 0, compress_type: int | None = None) -> Path:
            data = bytearray(src_wheel.read_bytes())
            with zipfile.ZipFile(src_wheel) as zf:
                info = zf.getinfo(member_name)
                lh_off = info.header_offset
            # Patch local file header flag_bits (+6) and compress_type (+8).
            if flag_bit:
                cur = struct.unpack_from("<H", data, lh_off + 6)[0]
                struct.pack_into("<H", data, lh_off + 6, cur | flag_bit)
            if compress_type is not None:
                struct.pack_into("<H", data, lh_off + 8, compress_type)
            # Patch matching central directory header too.
            name_bytes = member_name.encode("utf-8")
            cd_sig = b"PK\x01\x02"
            pos = 0
            while True:
                idx = data.find(cd_sig, pos)
                self.assertNotEqual(idx, -1)
                name_len = struct.unpack_from("<H", data, idx + 28)[0]
                if data[idx + 46 : idx + 46 + name_len] == name_bytes:
                    if flag_bit:
                        cur = struct.unpack_from("<H", data, idx + 8)[0]
                        struct.pack_into("<H", data, idx + 8, cur | flag_bit)
                    if compress_type is not None:
                        struct.pack_into("<H", data, idx + 10, compress_type)
                    break
                pos = idx + 4
            out_wheel.write_bytes(bytes(data))
            return out_wheel

        w1 = _make_wheel(self.tmp / "plain1.whl", elf64([VENDORED], runpath="$ORIGIN"))
        enc_libmlx = patch_member_header(w1, LIBMLX_MEMBER, self.tmp / "enc_libmlx.whl", flag_bit=0x1)
        f_enc1 = MOD.check(enc_libmlx)
        self.assertEqual(len(f_enc1), 1, f_enc1)
        self.assertIn(LIBMLX_MEMBER, f_enc1[0])

        unsup_libmlx = patch_member_header(w1, LIBMLX_MEMBER, self.tmp / "unsup_libmlx.whl", compress_type=99)
        f_unsup1 = MOD.check(unsup_libmlx)
        self.assertEqual(len(f_unsup1), 1, f_unsup1)
        self.assertIn(LIBMLX_MEMBER, f_unsup1[0])

        w2 = _make_wheel(
            self.tmp / "plain2.whl",
            elf64([VENDORED], runpath="$ORIGIN"),
            extra={f"mlx/lib/{VENDORED}": elf64([], runpath="$ORIGIN")},
        )
        enc_blas = patch_member_header(w2, f"mlx/lib/{VENDORED}", self.tmp / "enc_blas.whl", flag_bit=0x1)
        f_enc2 = MOD.check(enc_blas)
        self.assertEqual(len(f_enc2), 1, f_enc2)
        self.assertIn("cannot read vendored library", f_enc2[0])

        unsup_blas = patch_member_header(w2, f"mlx/lib/{VENDORED}", self.tmp / "unsup_blas.whl", compress_type=99)
        f_unsup2 = MOD.check(unsup_blas)
        self.assertEqual(len(f_unsup2), 1, f_unsup2)
        self.assertIn("cannot read vendored library", f_unsup2[0])

        # ZipFile constructor raising NotImplementedError / zlib.error / EOFError / RuntimeError.
        for exc_obj in (
            NotImplementedError("unsupported version"),
            zlib.error("corrupt stream"),
            EOFError("unexpected EOF"),
            RuntimeError("unsupported archive"),
        ):
            with self.subTest(exc=type(exc_obj).__name__):
                with mock.patch.object(MOD.zipfile, "ZipFile", side_effect=exc_obj):
                    for subcmd in ("check", "check-layout"):
                        stderr = io.StringIO()
                        with contextlib.redirect_stderr(stderr):
                            with self.assertRaises(SystemExit) as ctx:
                                MOD.main([subcmd, str(w1)])
                        self.assertEqual(ctx.exception.code, 1)
                        self.assertIn("unreadable wheel", stderr.getvalue())

        # Corrupt LZMA-compressed member stream (raises lzma.LZMAError).
        if getattr(MOD, "_lzma", None) is not None:
            lzma_wheel = self.tmp / "lzma_bad.whl"
            with zipfile.ZipFile(lzma_wheel, "w", compression=zipfile.ZIP_LZMA) as zf:
                zf.writestr(LIBMLX_MEMBER, elf64([VENDORED], runpath="$ORIGIN"))
                zf.writestr(RECORD_NAME, f"{RECORD_NAME},,\n")
            data = bytearray(lzma_wheel.read_bytes())
            with zipfile.ZipFile(lzma_wheel) as zf:
                info = zf.getinfo(LIBMLX_MEMBER)
                payload_off = (
                    info.header_offset + 30 + len(info.filename.encode("utf-8")) + len(info.extra)
                )
            data[payload_off + 4 : payload_off + 8] = b"\xff" * 4
            lzma_wheel.write_bytes(bytes(data))
            f_lzma = MOD.check(lzma_wheel)
            self.assertEqual(len(f_lzma), 1, f_lzma)
            self.assertIn(LIBMLX_MEMBER, f_lzma[0])

    def test_check_and_parse_elf_handle_truncated_elf_cleanly(self):
        with self.assertRaises(ValueError):
            MOD._cstr(b"abc\x00", -1)
        valid_elf = elf64([VENDORED], runpath="$ORIGIN")
        empty_needed_elf = elf64([])
        overflow_phoff = bytearray(valid_elf)
        struct.pack_into("<Q", overflow_phoff, 0x20, (1 << 64) - 1)
        truncated_cases = [
            b"\x7fELF",
            b"\x7fELF\x02\x01" + bytes(10),
            valid_elf[:64],  # header without program headers
            valid_elf[: 64 + 56],  # truncated program headers
            valid_elf[:-4],  # truncated string table
            empty_needed_elf[:-1],  # truncated empty-NEEDED ELF (DT_STRTAB at EOF)
            bytes(overflow_phoff),  # 64-bit e_phoff overflowing C ssize_t
        ]
        for stub in truncated_cases:
            with self.subTest(length=len(stub)):
                with self.assertRaises(ValueError):
                    MOD.parse_elf_needed(stub)

                w_main = _make_wheel(self.tmp / f"trunc_main_{len(stub)}.whl", stub)
                failures_main = MOD.check(w_main)
                self.assertEqual(len(failures_main), 1, failures_main)
                self.assertIn(LIBMLX_MEMBER, failures_main[0])

                w_dep = _make_wheel(
                    self.tmp / f"trunc_dep_{len(stub)}.whl",
                    elf64([VENDORED], runpath="$ORIGIN"),
                    extra={f"mlx/lib/{VENDORED}": stub},
                )
                failures_dep = MOD.check(w_dep)
                self.assertEqual(len(failures_dep), 1, failures_dep)
                self.assertIn("cannot parse vendored library", failures_dep[0])

    def test_parse_elf_enforces_strtab_segment_strsz_and_dt_null_bounds(self):
        # 1. Truncated DT_NULL terminator (PT_DYNAMIC p_filesz cut by 8 or 16 bytes).
        base_elf = elf64([VENDORED], runpath="$ORIGIN")
        dyn_phdr = 64 + 56  # second phdr in elf64() is PT_DYNAMIC
        orig_dyn_size = struct.unpack_from("<Q", base_elf, dyn_phdr + 0x20)[0]
        for cut in (8, 16):
            with self.subTest(dt_null_cut=cut):
                no_null = bytearray(base_elf)
                struct.pack_into("<Q", no_null, dyn_phdr + 0x20, orig_dyn_size - cut)
                with self.assertRaisesRegex(ValueError, "DT_NULL"):
                    MOD.parse_elf_needed(bytes(no_null))
                w = _make_wheel(self.tmp / f"no_null_{cut}.whl", bytes(no_null))
                failures = MOD.check(w)
                self.assertEqual(len(failures), 1, failures)
                self.assertIn(LIBMLX_MEMBER, failures[0])

        # 2. Dependency string NUL terminator lies outside PT_LOAD even though
        # trailing file bytes contain NUL.
        load_phdr = 64  # first phdr in elf64() is PT_LOAD
        orig_load_size = struct.unpack_from("<Q", base_elf, load_phdr + 0x20)[0]
        shrunk_load = bytearray(base_elf) + b"\x00\x00"
        # Shrink PT_LOAD by 1 byte so the final string's NUL falls past PT_LOAD.
        struct.pack_into("<Q", shrunk_load, load_phdr + 0x20, orig_load_size - 1)
        with self.assertRaises(ValueError):
            MOD.parse_elf_needed(bytes(shrunk_load))

        # 3. DT_STRSZ narrows the string table (and rejects DT_STRSZ > PT_LOAD).
        def elf64_with_strsz(dep_name: str, strsz: int) -> bytes:
            strs = b"\x00" + dep_name.encode() + b"\x00"
            ehdr_size, phdr_size, dynent = 64, 56, 16
            dyn_off = ehdr_size + 2 * phdr_size
            dyn_count = 4  # DT_NEEDED, DT_STRTAB, DT_STRSZ, DT_NULL
            strtab_off = dyn_off + dyn_count * dynent
            seg_size = strtab_off + len(strs)
            buf = bytearray(struct.pack(
                "<16sHHIQQQIHHHHHH",
                b"\x7fELF" + bytes([2, 1, 1, 0]) + bytes(8),
                3, 183, 1, 0, ehdr_size, 0, 0,
                ehdr_size, phdr_size, 2, phdr_size, 0, 0,
            ))
            buf += struct.pack("<IIQQQQQQ", 1, 5, 0, 0, 0, seg_size, seg_size, 0x1000)
            buf += struct.pack(
                "<IIQQQQQQ",
                2, 6, dyn_off, dyn_off, dyn_off,
                dyn_count * dynent, dyn_count * dynent, 8,
            )
            for tag, val in (
                (MOD.DT_NEEDED, 1),
                (MOD.DT_STRTAB, strtab_off),
                (MOD.DT_STRSZ, strsz),
                (MOD.DT_NULL, 0),
            ):
                buf += struct.pack("<qQ", tag, val)
            buf += strs
            return bytes(buf)

        # Full DT_STRSZ succeeds.
        full_strsz = len(b"\x00" + VENDORED.encode() + b"\x00")
        self.assertEqual(
            MOD.parse_elf_needed(elf64_with_strsz(VENDORED, full_strsz))[0],
            [VENDORED],
        )
        # DT_STRSZ excluding the trailing NUL fails.
        with self.assertRaises(ValueError):
            MOD.parse_elf_needed(elf64_with_strsz(VENDORED, full_strsz - 1))
        # DT_STRSZ exceeding PT_LOAD segment fails.
        with self.assertRaisesRegex(ValueError, "DT_STRSZ"):
            MOD.parse_elf_needed(elf64_with_strsz(VENDORED, full_strsz + 1))

    def test_cli_check_and_check_layout_exit_cleanly_on_corrupt_wheel(self):
        corrupt = self.tmp / "corrupt.whl"
        corrupt.write_bytes(b"corrupt")
        for subcmd in ("check", "check-layout"):
            with self.subTest(subcmd=subcmd):
                stderr = io.StringIO()
                with contextlib.redirect_stderr(stderr):
                    with self.assertRaises(SystemExit) as ctx:
                        MOD.main([subcmd, str(corrupt)])
                self.assertEqual(ctx.exception.code, 1)
                self.assertIn("corrupt.whl", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
