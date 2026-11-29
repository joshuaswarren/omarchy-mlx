import contextlib
import hashlib
import io
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/verify-release-assets.py"
MODULE = runpy.run_path(str(SCRIPT))
LIVE = MODULE["main"].__globals__


def _build_wheel(
    directory,
    name="mlx_omarchy-0.32.4.dev1+12345678-cp314-cp314-linux_aarch64.whl",
    *,
    version="0.32.4.dev1+12345678",
    dist_info_version=None,
    wheel_tag="cp314-cp314-linux_aarch64",
    lib_bytes=b"MLX_DISABLE_COMPILE",
    include_metadata=True,
    include_wheel_tag=True,
    include_lib=True,
    include_tool=False,
    extra_members=None,
    compression=zipfile.ZIP_DEFLATED,
):
    dist_ver = version if dist_info_version is None else dist_info_version
    dist_info = f"mlx_omarchy-{dist_ver}.dist-info"
    wheel = Path(directory) / name
    with zipfile.ZipFile(wheel, "w", compression=compression) as zf:
        if include_metadata:
            zf.writestr(f"{dist_info}/METADATA", f"Version: {version}\n")
        if include_wheel_tag:
            zf.writestr(f"{dist_info}/WHEEL", f"Tag: {wheel_tag}\n")
        if include_lib:
            zf.writestr("mlx/lib/libmlx.so", lib_bytes)
        if include_tool:
            zf.writestr("mlx/bin/mlx-omarchy-info", b"info-tool")
        for member_name, payload in (extra_members or {}).items():
            zf.writestr(member_name, payload)
    return wheel


def _patch_globals(overrides):
    class _Ctx:
        def __enter__(self):
            self.saved = {k: LIVE[k] for k in overrides}
            LIVE.update(overrides)
            return self

        def __exit__(self, *exc):
            LIVE.update(self.saved)
            return False

    return _Ctx()


def _open_fd_count():
    return len(os.listdir("/proc/self/fd"))


class BoundedFileHelpersTests(unittest.TestCase):
    def test_sha256_file_streams_in_chunks_and_enforces_exact_cap(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "blob.bin"
            data = b"0123456789abcdef" * 7  # 112 bytes
            p.write_bytes(data)
            expected = hashlib.sha256(data).hexdigest()
            self.assertEqual(
                MODULE["_sha256_file"](p, max_bytes=len(data), chunk_size=7),
                expected,
            )
            with self.assertRaisesRegex(ValueError, "exceeds"):
                MODULE["_sha256_file"](p, max_bytes=len(data) - 1, chunk_size=7)

    def test_sha256_stream_enforces_cap_on_growing_stream(self):
        stream = io.BytesIO(b"a" * 25)
        with self.assertRaisesRegex(ValueError, "exceeds 20 bytes"):
            MODULE["_sha256_stream"](stream, Path("growing"), max_bytes=20, chunk_size=8)
        empty = io.BytesIO(b"")
        self.assertEqual(
            MODULE["_sha256_stream"](empty, Path("empty"), max_bytes=0, chunk_size=8),
            hashlib.sha256(b"").hexdigest(),
        )
        one = io.BytesIO(b"x")
        with self.assertRaisesRegex(ValueError, "exceeds 0 bytes"):
            MODULE["_sha256_stream"](one, Path("one"), max_bytes=0, chunk_size=8)

    def test_negative_or_zero_bounds_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "f"
            p.write_bytes(b"ok")
            with self.assertRaises(ValueError):
                MODULE["_open_regular_readonly"](p, max_bytes=-1)
            with self.assertRaises(ValueError):
                MODULE["_sha256_stream"](io.BytesIO(b"ok"), p, max_bytes=-1)
            with self.assertRaises(ValueError):
                MODULE["_sha256_stream"](io.BytesIO(b"ok"), p, chunk_size=0)
            with self.assertRaises(ValueError):
                MODULE["_read_bytes_bounded"](p, max_bytes=-1)
            with self.assertRaises(ValueError):
                MODULE["_read_bytes_bounded"](p, chunk_size=0)
            with self.assertRaises(ValueError):
                MODULE["_load_receipts"](Path(td), "v1.0.0", max_bytes=-1)
            with self.assertRaises(ValueError):
                MODULE["_load_receipts"](Path(td), "v1.0.0", max_total_bytes=-1)

    def test_refuses_symlinks_fifos_dirs_and_sparse_oversized_without_leaking_fds(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            real = root / "real.bin"
            real.write_bytes(b"hello")
            sym = root / "sym.bin"
            sym.symlink_to(real)
            fifo = root / "pipe"
            os.mkfifo(fifo)
            sym_fifo = root / "sym_pipe"
            sym_fifo.symlink_to(fifo)
            subdir = root / "dir"
            subdir.mkdir()
            sparse = root / "sparse.bin"
            with open(sparse, "wb") as f:
                f.truncate(5 * 1024 * 1024 * 1024)  # 5 GiB sparse > 4 GiB cap

            fds_before = _open_fd_count()
            for target in (sym, sym_fifo):
                with self.assertRaises(OSError):
                    MODULE["_sha256_file"](target)
                with self.assertRaises(OSError):
                    MODULE["_read_text_bounded"](target)
            for target in (fifo, subdir):
                with self.assertRaisesRegex(ValueError, "non-regular"):
                    MODULE["_sha256_file"](target)
                with self.assertRaisesRegex(ValueError, "non-regular"):
                    MODULE["_read_text_bounded"](target)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                MODULE["_sha256_file"](sparse)
            with self.assertRaisesRegex(ValueError, "exceeds"):
                MODULE["_read_text_bounded"](sparse)
            # _open_regular_readonly rejects oversized st_size upfront before any read
            with self.assertRaisesRegex(ValueError, "exceeds 100 bytes"):
                MODULE["_open_regular_readonly"](sparse, max_bytes=100)
            # _read_bytes_bounded enforces streaming cap even when st_size underreports
            big_text = root / "growing.txt"
            big_text.write_bytes(b"z" * 50)
            real_fstat = os.fstat

            def fake_fstat(fd):
                st = real_fstat(fd)
                return os.stat_result(
                    (st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                     st.st_uid, st.st_gid, 0, st.st_atime, st.st_mtime, st.st_ctime)
                )

            with mock.patch.object(os, "fstat", side_effect=fake_fstat):
                with self.assertRaisesRegex(ValueError, "exceeds 20 bytes"):
                    MODULE["_read_bytes_bounded"](big_text, max_bytes=20, chunk_size=7)
            self.assertEqual(_open_fd_count(), fds_before)

    def test_alias_failure_handles_symlink_and_fifo_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            stamped = root / "mlx_omarchy-0.32.4.dev1+abc1234-cp314-cp314-linux_aarch64.whl"
            stamped.write_bytes(b"aarch64")
            sym_alias = root / MODULE["ALIAS_WHEEL"]
            sym_alias.symlink_to(stamped)
            msg = MODULE["alias_failure"](False, sym_alias, [stamped])
            self.assertIsNotNone(msg)
            self.assertIn("cannot read", msg)

            fifo_wheel = root / "mlx_omarchy-0.32.4.dev2+abc1234-cp314-cp314-linux_aarch64.whl"
            os.mkfifo(fifo_wheel)
            real_alias = root / "alias.whl"
            real_alias.write_bytes(b"aarch64")
            msg2 = MODULE["alias_failure"](False, real_alias, [fifo_wheel])
            self.assertIsNotNone(msg2)
            self.assertIn("could not be compared", msg2)


class WheelVerifyBoundsTests(unittest.TestCase):
    TAG_FULL = "12345678" + "a" * 32
    TAG_SHORT = "1234567"

    def test_verify_opens_zipfile_once_and_never_calls_zf_read(self):
        with tempfile.TemporaryDirectory() as td:
            wheel = _build_wheel(
                td,
                lib_bytes=b"prefix" + MODULE["CONTROL_STRING"] + b"suffix",
                extra_members={"mlx/_commit.txt": self.TAG_FULL.encode()},
            )
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            open_count = 0
            real_zipfile = zipfile.ZipFile

            class CountingZipFile(real_zipfile):
                def __init__(self, *args, **kwargs):
                    nonlocal open_count
                    open_count += 1
                    super().__init__(*args, **kwargs)

                def read(self, *args, **kwargs):
                    raise AssertionError("verify() must stream zip members, not call ZipFile.read()")

            with mock.patch.object(zipfile, "ZipFile", CountingZipFile):
                failures, findings, passes = MODULE["verify"](
                    wheel,
                    digest,
                    "0.32.4.dev1+12345678",
                    "v0.9.0",
                    self.TAG_FULL,
                    self.TAG_SHORT,
                    False,
                )
            self.assertEqual(failures, [])
            self.assertEqual(findings, [])
            self.assertEqual(open_count, 1)
            self.assertTrue(any("mlx/_commit.txt" in p for p in passes))

    def test_streaming_needle_search_finds_strings_across_tiny_chunk_boundaries(self):
        with tempfile.TemporaryDirectory() as td:
            # Place control, profile, and commit strings across 5-byte boundaries
            lib_payload = (
                b"xx"
                + MODULE["CONTROL_STRING"]
                + b"yyy"
                + MODULE["PROFILE_STRING"]
                + b"zzzz"
            )
            commit_payload = b"123" + self.TAG_FULL.encode() + b"456"
            wheel = _build_wheel(
                td,
                lib_bytes=lib_payload,
                include_tool=True,
                extra_members={"mlx/info.bin": commit_payload},
            )
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            with _patch_globals({"HASH_CHUNK_BYTES": 5}):
                failures, findings, passes = MODULE["verify"](
                    wheel,
                    digest,
                    "0.32.4.dev1+12345678",
                    "v0.9.0-diag.1",
                    self.TAG_FULL,
                    self.TAG_SHORT,
                    True,
                )
            self.assertEqual(failures, [])
            self.assertEqual(findings, [])
            self.assertTrue(any("feature strings correct for a diagnostics build" in p for p in passes))
            self.assertTrue(any("mlx/info.bin" in p for p in passes))

            # Stable build must fail when PROFILE_STRING spans chunk boundaries
            with _patch_globals({"HASH_CHUNK_BYTES": 5}):
                failures_stable, _, _ = MODULE["verify"](
                    wheel,
                    digest,
                    "0.32.4.dev1+12345678",
                    "v0.9.0",
                    self.TAG_FULL,
                    self.TAG_SHORT,
                    False,
                )
            self.assertTrue(any("compile the profiling harness OUT" in f for f in failures_stable))

    def test_verify_handles_bad_zip_missing_metadata_malformed_name_and_special_files(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # 1. Corrupt non-zip bytes -> clean failure (sha256 still checked)
            corrupt = root / "mlx_omarchy-0.32.4.dev1+12345678-cp314-cp314-linux_aarch64.whl"
            corrupt.write_bytes(b"not a zip archive")
            digest = hashlib.sha256(b"not a zip archive").hexdigest()
            failures, _, passes = MODULE["verify"](
                corrupt, digest, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
            )
            self.assertTrue(any("sha256 matches" in p for p in passes))
            self.assertTrue(any("invalid wheel archive" in f for f in failures))

            # 2. Missing METADATA inside matching dist-info -> clean failure, no KeyError
            no_meta = _build_wheel(root, name="mlx_omarchy-0.32.4.dev1+12345678-cp314-cp314-linux_aarch64.whl", include_metadata=False)
            d2 = hashlib.sha256(no_meta.read_bytes()).hexdigest()
            failures, _, _ = MODULE["verify"](
                no_meta, d2, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
            )
            self.assertTrue(any("METADATA missing from wheel" in f for f in failures))
            self.assertTrue(any("version identity disagreement" in f for f in failures))

            # 3. Malformed wheel filenames (no hyphens, missing tags, bad build tag) fail cleanly
            broken = root / "broken.whl"
            with zipfile.ZipFile(broken, "w") as zf:
                zf.writestr("mlx/lib/libmlx.so", MODULE["CONTROL_STRING"])
            d3 = hashlib.sha256(broken.read_bytes()).hexdigest()
            failures, _, passes = MODULE["verify"](
                broken, d3, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
            )
            self.assertTrue(any("version identity disagreement" in f for f in failures))
            self.assertFalse(any("version consistent" in p for p in passes))
            self.assertEqual(MODULE["wheel_platform"](broken), "")

            # PEP 427/440 filename validation: dist name, tags, build tag, and PEP 440 version
            for bad_whl in (
                "mlx_omarchy-1-linux_aarch64.whl",
                "mlx_omarchy-1-abc-cp314-cp314-linux_aarch64.whl",
                "mlx_omarchy-1..0-cp314-cp314-linux_aarch64.whl",
                "mlx_omarchy-1.-cp314-cp314-linux_aarch64.whl",
                "mlx_omarchy-notaver-cp314-cp314-linux_aarch64.whl",
                "mlx__omarchy-1.0-cp314-cp314-linux_aarch64.whl",
                "_mlx-1.0-cp314-cp314-linux_aarch64.whl",
                "mlx_-1.0-cp314-cp314-linux_aarch64.whl",
                "mlx_omarchy--cp314-cp314-linux_aarch64.whl",
                "mlx_omarchy-1-cp314-cp314-linux_aarch64.tar",
            ):
                self.assertEqual(MODULE["wheel_platform"](Path(bad_whl)), "", bad_whl)
                self.assertIsNone(MODULE["_wheel_filename_version"](Path(bad_whl)), bad_whl)
            valid_6 = Path("mlx_omarchy-0.32.4-1build-cp314-cp314-linux_aarch64.whl")
            self.assertEqual(MODULE["_wheel_filename_version"](valid_6), "0.32.4")
            self.assertEqual(MODULE["wheel_platform"](valid_6), "linux_aarch64")

            # 4. Symlink and FIFO wheels -> clean failure without blocking
            sym = root / "sym.whl"
            sym.symlink_to(no_meta)
            failures, _, _ = MODULE["verify"](
                sym, None, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
            )
            self.assertTrue(any("cannot read wheel" in f for f in failures))

            fifo = root / "fifo.whl"
            os.mkfifo(fifo)
            failures, _, _ = MODULE["verify"](
                fifo, None, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
            )
            self.assertTrue(any("non-regular" in f for f in failures))

    def test_zip_bomb_caps_on_metadata_wheel_lib_and_total_scan(self):
        with tempfile.TemporaryDirectory() as td:
            # Oversized METADATA and WHEEL are rejected upfront and NEVER opened even during commit scan
            wheel = _build_wheel(
                td,
                extra_members={
                    "mlx/pad.bin": b"A" * 100_000,
                    "other-1.0.dist-info/METADATA": b"Version: 1.0\n" + b"X" * 50,
                },
            )
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            opened_meta = []
            real_zipfile_meta = zipfile.ZipFile

            class _MetaSpyZip(real_zipfile_meta):
                def open(self, name, *args, **kwargs):
                    opened_meta.append(
                        name.filename if isinstance(name, zipfile.ZipInfo) else name
                    )
                    return super().open(name, *args, **kwargs)

            with mock.patch.object(zipfile, "ZipFile", _MetaSpyZip), \
                    _patch_globals({"MAX_METADATA_MEMBER_BYTES": 10}):
                failures, _, _ = MODULE["verify"](
                    wheel, digest, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
                )
            self.assertTrue(any("METADATA" in f and "exceeds 10 bytes" in f for f in failures))
            self.assertTrue(any("WHEEL" in f and "exceeds 10 bytes" in f for f in failures))
            self.assertTrue(any("other-1.0.dist-info/METADATA" in f and "exceeds 10 bytes" in f for f in failures))
            self.assertFalse(any(m.endswith((".dist-info/METADATA", ".dist-info/WHEEL")) for m in opened_meta))

            # Forged ZipInfo.file_size header (underreported stream) caught by streaming reader
            class _ForgedZip:
                def getinfo(self, name):
                    zi = zipfile.ZipInfo(name)
                    zi.file_size = 5  # Lie: actual stream yields 200 bytes
                    return zi

                def open(self, info, mode="r"):
                    return io.BytesIO(b"A" * 200)

            forged_zf = _ForgedZip()
            with self.assertRaisesRegex(ValueError, "exceeds 20 bytes"):
                MODULE["_read_zip_member_bounded"](
                    forged_zf, "mlx/pad.bin", max_bytes=20, chunk_size=7
                )
            with self.assertRaisesRegex(ValueError, "exceeds 20 bytes"):
                MODULE["_scan_zip_member_needles"](
                    forged_zf, "mlx/pad.bin", (b"NEEDLE",), max_bytes=20, chunk_size=7
                )

            # Declared file_size > max_bytes rejects upfront before opening the member
            class _NoOpenZip:
                def getinfo(self, name):
                    zi = zipfile.ZipInfo(name)
                    zi.file_size = 500
                    return zi

                def open(self, info, mode="r"):
                    raise AssertionError("must reject declared oversized member before open()")

            with self.assertRaisesRegex(ValueError, "500 bytes declared"):
                MODULE["_read_zip_member_bounded"](_NoOpenZip(), "big", max_bytes=100)
            with self.assertRaisesRegex(ValueError, "500 bytes declared"):
                MODULE["_scan_zip_member_needles"](_NoOpenZip(), "big", (b"x",), max_bytes=100)

            # Single-member scan cap on LIBMLX
            with _patch_globals({"MAX_ZIP_MEMBER_SCAN_BYTES": 10}):
                failures, _, _ = MODULE["verify"](
                    wheel, digest, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
                )
            self.assertTrue(any("cannot scan mlx/lib/libmlx.so" in f for f in failures))

            # Total uncompressed scan cap when a single extra member pushes total past budget
            wheel_multi = _build_wheel(
                td,
                name="mlx_omarchy-0.32.4.dev1+12345678-cp314-cp314-linux_aarch64.whl",
                lib_bytes=MODULE["CONTROL_STRING"],
                extra_members={"a.bin": b"x" * 60},
            )
            d_multi = hashlib.sha256(wheel_multi.read_bytes()).hexdigest()
            with _patch_globals({"MAX_ZIP_MEMBER_SCAN_BYTES": 100, "MAX_ZIP_TOTAL_SCAN_BYTES": 100}):
                failures, _, _ = MODULE["verify"](
                    wheel_multi, d_multi, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
                )
            self.assertTrue(any("scan limit" in f for f in failures))

            # Exact budget exhaustion skips opening subsequent non-empty members
            wheel_exact = _build_wheel(
                td,
                name="mlx_omarchy-0.32.4.dev1+12345678-cp314-cp314-linux_aarch64.whl",
                lib_bytes=MODULE["CONTROL_STRING"],  # 19 bytes
                extra_members={"a.bin": b"x" * 10},
            )
            d_exact = hashlib.sha256(wheel_exact.read_bytes()).hexdigest()
            opened_members = []
            real_zipfile = zipfile.ZipFile

            class _TrackingZip(real_zipfile):
                def open(self, name, *args, **kwargs):
                    member_name = name.filename if isinstance(name, zipfile.ZipInfo) else name
                    opened_members.append(member_name)
                    return super().open(name, *args, **kwargs)

            with mock.patch.object(zipfile, "ZipFile", _TrackingZip), \
                    _patch_globals({"MAX_ZIP_MEMBER_SCAN_BYTES": 100, "MAX_ZIP_TOTAL_SCAN_BYTES": len(MODULE["CONTROL_STRING"])}):
                failures, _, _ = MODULE["verify"](
                    wheel_exact, d_exact, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
                )
            self.assertTrue(any("scan limit" in f for f in failures))
            self.assertNotIn("a.bin", opened_members)

            # Member count and central-directory caps reject BEFORE ZipFile() is constructed
            zip_opens = 0
            real_zf = zipfile.ZipFile

            class _FailIfOpenedZip(real_zf):
                def __init__(self, *args, **kwargs):
                    nonlocal zip_opens
                    zip_opens += 1
                    super().__init__(*args, **kwargs)

            with mock.patch.object(zipfile, "ZipFile", _FailIfOpenedZip), \
                    _patch_globals({"MAX_ZIP_MEMBERS": 2}):
                failures, _, _ = MODULE["verify"](
                    wheel_multi, d_multi, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
                )
            self.assertTrue(any("too many members" in f for f in failures))
            self.assertEqual(zip_opens, 0)

            with mock.patch.object(zipfile, "ZipFile", _FailIfOpenedZip), \
                    _patch_globals({"MAX_ZIP_CENTRAL_DIR_BYTES": 32}):
                failures, _, _ = MODULE["verify"](
                    wheel_multi, d_multi, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
                )
            self.assertTrue(any("central directory exceeds" in f for f in failures))
            self.assertEqual(zip_opens, 0)

            # Forged EOCD claiming 1 entry when central directory holds 4 entries
            forged_eocd_wheel = Path(td) / "forged-eocd.whl"
            raw = bytearray(wheel_multi.read_bytes())
            eocd_idx = raw.rfind(b"PK\x05\x06")
            raw[eocd_idx + 8:eocd_idx + 12] = b"\x01\x00\x01\x00"
            forged_eocd_wheel.write_bytes(bytes(raw))
            d_forged = hashlib.sha256(bytes(raw)).hexdigest()
            with mock.patch.object(zipfile, "ZipFile", _FailIfOpenedZip), \
                    _patch_globals({"MAX_ZIP_MEMBERS": 2}):
                failures, _, _ = MODULE["verify"](
                    forged_eocd_wheel, d_forged, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
                )
            self.assertTrue(any("too many members" in f for f in failures))
            self.assertEqual(zip_opens, 0)

            # Trailing byte (raw + b"\x00") and mismatched comment_len still enforce bounds before ZipFile()
            trailing_wheel = Path(td) / "trailing-byte.whl"
            trailing_bytes = wheel_multi.read_bytes() + b"\x00"
            trailing_wheel.write_bytes(trailing_bytes)
            d_trailing = hashlib.sha256(trailing_bytes).hexdigest()
            with mock.patch.object(zipfile, "ZipFile", _FailIfOpenedZip), \
                    _patch_globals({"MAX_ZIP_MEMBERS": 2}):
                failures, _, _ = MODULE["verify"](
                    trailing_wheel, d_trailing, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
                )
            self.assertTrue(any("too many members" in f for f in failures))
            self.assertEqual(zip_opens, 0)

            bad_comment_wheel = Path(td) / "mismatched-comment-len.whl"
            cm_raw = bytearray(wheel_multi.read_bytes())
            e_pos = cm_raw.rfind(b"PK\x05\x06")
            cm_raw[e_pos + 20:e_pos + 22] = b"\x05\x00"  # claims 5-byte comment, actual 0
            bad_comment_wheel.write_bytes(bytes(cm_raw))
            d_cm = hashlib.sha256(bytes(cm_raw)).hexdigest()
            with mock.patch.object(zipfile, "ZipFile", _FailIfOpenedZip), \
                    _patch_globals({"MAX_ZIP_MEMBERS": 2}):
                failures, _, _ = MODULE["verify"](
                    bad_comment_wheel, d_cm, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
                )
            self.assertTrue(any("too many members" in f for f in failures))
            self.assertEqual(zip_opens, 0)

            # Non-zip fails closed in _check_zip_directory_bounds before ZipFile()
            with self.assertRaises(zipfile.BadZipFile):
                MODULE["_check_zip_directory_bounds"](io.BytesIO(b"not a zip"))

            # Declared EOCD count > max_members rejects even when central directory is empty
            import struct
            empty_eocd = io.BytesIO(
                struct.pack("<4sHHHHIIH", b"PK\x05\x06", 0, 0, 10, 10, 0, 0, 0)
            )
            with self.assertRaisesRegex(ValueError, r"too many members \(10 > 2\)"):
                MODULE["_check_zip_directory_bounds"](empty_eocd, max_members=2)

            # ZIP64 EOCD entry count > max_members (> 65535 so only ZIP64 parsing catches it)
            z64_eocd = struct.pack(
                "<4sQHHIIQQQQ", b"PK\x06\x06", 44, 45, 45, 0, 0, 100_000, 100_000, 0, 0
            )
            z64_loc = struct.pack("<4sIQI", b"PK\x06\x07", 0, 0, 1)
            std_eocd = struct.pack(
                "<4sHHHHIIH", b"PK\x05\x06", 0, 0, 0xFFFF, 0xFFFF, 0, 0, 0
            )
            z64_buf = io.BytesIO(z64_eocd + z64_loc + std_eocd)
            with self.assertRaisesRegex(ValueError, r"too many members \(100000 > 70000\)"):
                MODULE["_check_zip_directory_bounds"](z64_buf, max_members=70_000)

    def test_verify_drains_matched_member_for_crc_and_charges_failed_member_budget(self):
        with tempfile.TemporaryDirectory() as td:
            # 1. Trailing CRC corruption beyond ZipExtFile's 4 KiB buffer after early match must fail
            payload = self.TAG_FULL.encode() + b"Z" * 10_000
            wheel = _build_wheel(
                td,
                lib_bytes=MODULE["CONTROL_STRING"],
                extra_members={"mlx/big.txt": payload},
                compression=zipfile.ZIP_STORED,
            )
            raw = bytearray(wheel.read_bytes())
            idx = raw.find(b"Z" * 20)
            self.assertGreater(idx, 0)
            raw[idx + 9_500] ^= 0xFF
            wheel.write_bytes(bytes(raw))
            digest = hashlib.sha256(bytes(raw)).hexdigest()
            with _patch_globals({"HASH_CHUNK_BYTES": 64}):
                failures, _, _ = MODULE["verify"](
                    wheel, digest, "0.32.4.dev1+12345678", "v0.9.0",
                    self.TAG_FULL, self.TAG_SHORT, False,
                )
            self.assertTrue(any("cannot scan mlx/big.txt" in f for f in failures))

            # 2. Failed LIBMLX scan stops commit scan so subsequent members stay unopened
            lib_bad = _build_wheel(
                td,
                name="mlx_omarchy-0.32.4.dev1+12345678-cp314-cp314-linux_aarch64.whl",
                lib_bytes=b"MLX_DISABLE_COMPILE" + b"Q" * 60,  # 79 bytes
                extra_members={"mlx/extra.bin": b"R" * 60},
                compression=zipfile.ZIP_STORED,
            )
            raw2 = bytearray(lib_bad.read_bytes())
            q_idx = raw2.find(b"Q" * 20)
            raw2[q_idx + 10] ^= 0xFF  # bad CRC on libmlx.so
            lib_bad.write_bytes(bytes(raw2))
            d2 = hashlib.sha256(bytes(raw2)).hexdigest()
            opened_after_lib_fail = []
            real_zf = zipfile.ZipFile

            class _LibFailSpyZip(real_zf):
                def open(self, name, *args, **kwargs):
                    opened_after_lib_fail.append(
                        name.filename if isinstance(name, zipfile.ZipInfo) else name
                    )
                    return super().open(name, *args, **kwargs)

            with mock.patch.object(zipfile, "ZipFile", _LibFailSpyZip):
                failures2, findings2, _ = MODULE["verify"](
                    lib_bad, d2, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
                )
            self.assertTrue(any("cannot scan mlx/lib/libmlx.so" in f for f in failures2))
            self.assertEqual(opened_after_lib_fail[-1], "mlx/lib/libmlx.so")
            self.assertNotIn("mlx/extra.bin", opened_after_lib_fail)
            self.assertFalse(any(m.endswith(".dist-info/WHEEL") for m in opened_after_lib_fail))
            self.assertEqual(findings2, [])

            # Unstamped wheel whose commit scan aborts emits no misleading no-commit FINDING
            unstamped_bad = _build_wheel(
                td,
                name="mlx_omarchy-0.32.4-cp314-cp314-linux_aarch64.whl",
                version="0.32.4",
                lib_bytes=MODULE["CONTROL_STRING"],
                extra_members={"m0.bin": b"B" * 30},
                compression=zipfile.ZIP_STORED,
            )
            raw_u = bytearray(unstamped_bad.read_bytes())
            raw_u[raw_u.find(b"B" * 30)] ^= 0xFF
            unstamped_bad.write_bytes(bytes(raw_u))
            d_u = hashlib.sha256(bytes(raw_u)).hexdigest()
            failures_u, findings_u, _ = MODULE["verify"](
                unstamped_bad, d_u, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
            )
            self.assertTrue(any("cannot scan m0.bin" in f for f in failures_u))
            self.assertEqual(findings_u, [])

            # Also verify _scan_zip_member_needles debits bytes_scanned in finally on mid-stream error
            counter = [0]

            class _FailingMidStreamZip:
                def getinfo(self, name):
                    zi = zipfile.ZipInfo(name)
                    zi.file_size = 50
                    return zi

                def open(self, info, mode="r"):
                    class _S:
                        def __init__(self):
                            self.n = 0

                        def __enter__(self):
                            return self

                        def __exit__(self, *a):
                            return False

                        def read(self, size):
                            self.n += 1
                            if self.n == 1:
                                return b"A" * 16
                            raise zipfile.BadZipFile("Bad CRC-32")

                    return _S()

            with self.assertRaises(zipfile.BadZipFile):
                MODULE["_scan_zip_member_needles"](
                    _FailingMidStreamZip(), "x", (b"NEEDLE",),
                    max_bytes=100, chunk_size=16, bytes_scanned=counter,
                )
            self.assertEqual(counter[0], 16)

            # 3. Multiple bad-CRC members stop on the first scan error without exceeding budget
            multi_bad = _build_wheel(
                td,
                name="mlx_omarchy-0.32.4.dev1+12345678-cp314-cp314-linux_aarch64.whl",
                lib_bytes=MODULE["CONTROL_STRING"],
                extra_members={f"m{i}.bin": bytes([65 + i]) * 30 for i in range(5)},
                compression=zipfile.ZIP_STORED,
            )
            raw3 = bytearray(multi_bad.read_bytes())
            for i in range(5):
                pos = raw3.find(bytes([65 + i]) * 30)
                raw3[pos] ^= 0xFF
            multi_bad.write_bytes(bytes(raw3))
            d3 = hashlib.sha256(bytes(raw3)).hexdigest()
            opened = []
            real_zf = zipfile.ZipFile

            class _SpyZip(real_zf):
                def open(self, name, *args, **kwargs):
                    opened.append(name.filename if isinstance(name, zipfile.ZipInfo) else name)
                    return super().open(name, *args, **kwargs)

            with mock.patch.object(zipfile, "ZipFile", _SpyZip), \
                    _patch_globals({"MAX_ZIP_MEMBER_SCAN_BYTES": 200, "MAX_ZIP_TOTAL_SCAN_BYTES": 130}):
                failures3, _, _ = MODULE["verify"](
                    multi_bad, d3, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
                )
            self.assertTrue(any("cannot scan m0.bin" in f for f in failures3))
            self.assertNotIn("m1.bin", opened)

    @unittest.skipUnless(hasattr(zipfile, "ZIP_ZSTANDARD"), "ZIP_ZSTANDARD requires Python 3.14+")
    def test_verify_handles_corrupt_zstd_member_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            wheel = _build_wheel(
                td,
                lib_bytes=b"MLX_DISABLE_COMPILE" + b"0123456789" * 50,
                compression=zipfile.ZIP_ZSTANDARD,
            )
            raw = bytearray(wheel.read_bytes())
            with zipfile.ZipFile(wheel, "r") as zf:
                info = zf.getinfo("mlx/lib/libmlx.so")
                pos = info.header_offset + 30 + len(info.filename)
                raw[pos:pos + 4] = b"\x00\x00\x00\x00"  # corrupt zstd magic/frame descriptor
            wheel.write_bytes(bytes(raw))
            digest = hashlib.sha256(bytes(raw)).hexdigest()
            failures, _, _ = MODULE["verify"](
                wheel, digest, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
            )
            self.assertTrue(any("cannot scan mlx/lib/libmlx.so" in f for f in failures))

    def test_verify_handles_corrupt_compressed_member_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            wheel = _build_wheel(
                td,
                lib_bytes=b"MLX_DISABLE_COMPILE" + b"0123456789" * 50,
                compression=zipfile.ZIP_DEFLATED,
            )
            # Corrupt compressed payload bytes inside libmlx.so entry
            raw = bytearray(wheel.read_bytes())
            with zipfile.ZipFile(wheel, "r") as zf:
                info = zf.getinfo("mlx/lib/libmlx.so")
                # Flip bytes past the local file header
                pos = info.header_offset + 30 + len(info.filename) + 5
                raw[pos] ^= 0xFF
                raw[pos + 1] ^= 0xFF
            wheel.write_bytes(bytes(raw))
            digest = hashlib.sha256(wheel.read_bytes()).hexdigest()
            failures, _, _ = MODULE["verify"](
                wheel, digest, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
            )
            self.assertTrue(any("cannot scan mlx/lib/libmlx.so" in f for f in failures))

            # Decompressor MemoryError (e.g. huge ZIP_LZMA dictionary under memory limit) fails cleanly
            clean_wheel = _build_wheel(
                td,
                name="mlx_omarchy-0.32.4.dev1+12345678-cp314-cp314-linux_aarch64.whl",
                lib_bytes=MODULE["CONTROL_STRING"],
            )
            d_clean = hashlib.sha256(clean_wheel.read_bytes()).hexdigest()
            real_open = zipfile.ZipFile.open

            def _oom_on_lib(self_zf, name, *args, **kwargs):
                member_name = name.filename if isinstance(name, zipfile.ZipInfo) else name
                if member_name == MODULE["LIBMLX"]:
                    raise MemoryError("lzma dictionary allocation failed")
                return real_open(self_zf, name, *args, **kwargs)

            with mock.patch.object(zipfile.ZipFile, "open", _oom_on_lib):
                failures_oom, _, _ = MODULE["verify"](
                    clean_wheel, d_clean, None, "v0.9.0", self.TAG_FULL, self.TAG_SHORT, False
                )
            self.assertTrue(any("cannot scan mlx/lib/libmlx.so" in f for f in failures_oom))


class ReceiptsAndTextBoundsTests(unittest.TestCase):
    def test_load_receipts_skips_fifo_symlink_dir_and_oversized_keeps_valid(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rcpts = root / "receipts"
            rcpts.mkdir()
            valid = rcpts / "2026-10-01-v090-release.md"
            digest = "c" * 64
            valid.write_text(
                f"mlx_omarchy-0.32.4.dev123456+abc1234-cp314-cp314-linux_aarch64.whl {digest}\n"
            )
            fifo = rcpts / "2026-10-02-v090-release.md"
            os.mkfifo(fifo)
            sym = rcpts / "2026-10-03-v090-release.md"
            sym.symlink_to(valid)
            dir_match = rcpts / "2026-10-04-v090-release.md"
            dir_match.mkdir()
            big = rcpts / "2026-10-05-v090-release.md"
            big.write_text("x" * 200)

            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                loaded = MODULE["_load_receipts"](root, "v0.9.0", max_bytes=150)
            self.assertEqual([name for name, _ in loaded], [valid.name])
            self.assertIn("WARNING: skipping unreadable receipt", err.getvalue())

            # Total receipt budget enforced across sibling receipts
            second = rcpts / "2026-10-06-v090-release.md"
            second.write_text("y" * 80)
            valid_size = valid.stat().st_size
            err2 = io.StringIO()
            with contextlib.redirect_stderr(err2):
                loaded2 = MODULE["_load_receipts"](
                    root, "v0.9.0", max_bytes=150, max_total_bytes=valid_size + 20
                )
            self.assertEqual([name for name, _ in loaded2], [valid.name])

            # Exact total receipt budget exhaustion skips remaining receipts immediately
            err3 = io.StringIO()
            with contextlib.redirect_stderr(err3):
                loaded3 = MODULE["_load_receipts"](
                    root, "v0.9.0", max_bytes=150, max_total_bytes=valid_size
                )
            self.assertEqual([name for name, _ in loaded3], [valid.name])
            self.assertIn("total receipt budget", err3.getvalue())
            self.assertIn("exhausted", err3.getvalue())

    def test_recorded_hashes_and_versions_accept_none_body(self):
        h = MODULE["recorded_hashes"](None, None, "v0.9.0", {"a.whl"}, sums=None)
        self.assertEqual(h, {"a.whl": (None, None)})
        v = MODULE["_versions_from_text"](None, None, "v0.9.0")
        self.assertEqual(v, [])


class SafeAssetPathAndRunChecksTests(unittest.TestCase):
    STAMPED = "mlx_omarchy-0.32.4.dev1+abc1234-cp314-cp314-linux_aarch64.whl"
    X86 = "mlx_omarchy-0.32.4.dev1+abc1234-cp311-cp311-linux_x86_64.whl"

    def test_safe_asset_path_rejects_traversal_and_accepts_flat_names(self):
        work = Path("/tmp/fake-work")
        cases = [
            ("", "non-empty"),
            (None, "non-empty"),
            (123, "non-empty"),
            ("bad\x00name.tar", "NUL"),
            ("../secret.tar", "path separator"),
            ("a/b.tar", "path separator"),
            ("a\\b.tar", "path separator"),
            ("/etc/passwd", "path separator"),
            (".", "relative directory"),
            ("..", "relative directory"),
        ]
        for bad, pattern in cases:
            with self.assertRaisesRegex(ValueError, pattern, msg=repr(bad)):
                MODULE["_safe_asset_path"](work, bad)
        self.assertEqual(
            MODULE["_safe_asset_path"](work, "vendor-whl-bundle.tar"),
            work / "vendor-whl-bundle.tar",
        )
        self.assertEqual(
            MODULE["_safe_asset_path"](work, "foo.whl.asc"),
            work / "foo.whl.asc",
        )

    def _run_main(
        self,
        tag,
        files,
        *,
        extra_argv=(),
        extra_assets=(),
        sums_raw=None,
        sums_maker=None,
        non_wheel_maker=None,
        repo_root=None,
        body="",
    ):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for name, data in files.items():
                (root / name).write_bytes(data)
            sums = {n: hashlib.sha256(d).hexdigest() for n, d in files.items()}
            sums_text = (
                sums_raw
                if sums_raw is not None
                else "".join(f"{digest}  {name}\n" for name, digest in sums.items())
            )
            downloaded_patterns = []

            def fake_download_asset(repo, release_tag, name, dest):
                if sums_maker is not None:
                    sums_maker(Path(dest) / name)
                else:
                    (Path(dest) / name).write_text(sums_text)
                return True

            def fake_verify(wheel, *args):
                return [], [], []

            def fake_run(cmd, **kw):
                name = cmd[cmd.index("--pattern") + 1]
                dest = Path(cmd[cmd.index("--dir") + 1])
                downloaded_patterns.append(name)
                if non_wheel_maker is not None:
                    non_wheel_maker(dest, name)
                else:
                    (dest / name).write_bytes(files[name])
                return subprocess.CompletedProcess(cmd, 0, "", "")

            all_asset_names = list(files) + list(extra_assets) + ["SHA256SUMS"]
            patches = {
                "release": lambda repo, t: {
                    "tagName": t,
                    "isPrerelease": "-diag" in t,
                    "isDraft": True,
                    "body": body,
                    "assets": [{"name": n} for n in all_asset_names],
                },
                "download_wheels": lambda repo, t, dest: sorted(
                    root / n for n in files if n.endswith(".whl")
                ),
                "download_asset": fake_download_asset,
                "tag_commit": lambda *a: "a" * 40,
                "tag_mesa_commit": lambda *a: "b" * 40 + "\n",
                "verify": fake_verify,
                "run": fake_run,
            }
            argv = ["verify-release-assets.py", tag]
            if repo_root is not None:
                argv += ["--repo-root", str(repo_root)]
            argv += list(extra_argv)
            out = io.StringIO()
            code = 0
            with _patch_globals(patches), \
                    mock.patch.object(shutil, "which", return_value="gh"), \
                    mock.patch.object(sys, "argv", argv), \
                    contextlib.redirect_stdout(out), \
                    contextlib.redirect_stderr(out):
                try:
                    MODULE["main"]()
                except SystemExit as exc:
                    code = exc.code or 0
            return code, out.getvalue(), downloaded_patterns

    def test_unknown_platform_in_cli_flag_fails_cleanly_without_keyerror(self):
        files = {
            self.STAMPED: b"aarch64",
            self.X86: b"x86",
            MODULE["ALIAS_WHEEL"]: b"aarch64",
        }
        code, out, _ = self._run_main(
            "v9.9.9", files, extra_argv=("--platforms", "linux_aarch64,linux_riscv64")
        )
        self.assertEqual(code, 1, out)
        self.assertIn("linux_riscv64 has no documented build host", out)
        self.assertNotIn("Traceback", out)

        for empty_arg in ("", " , "):
            code2, out2, _ = self._run_main(
                "v9.9.9", files, extra_argv=("--platforms", empty_arg)
            )
            self.assertEqual(code2, 2, out2)
            self.assertIn("--platforms must name at least one platform", out2)

    def test_non_wheel_asset_containing_whl_substring_is_verified(self):
        whl_bundle = "omarchy-mlx-whl-bundle-v9.9.9.tar"
        whl_sig = "mlx_omarchy-0.32.4.dev1+abc1234.whl.asc"
        files = {
            self.STAMPED: b"aarch64",
            self.X86: b"x86",
            MODULE["ALIAS_WHEEL"]: b"aarch64",
            whl_bundle: b"tar-contents",
            whl_sig: b"sig-contents",
        }
        code, out, downloaded = self._run_main("v9.9.9", files)
        self.assertEqual(code, 0, out)
        self.assertIn(whl_bundle, downloaded)
        self.assertIn(whl_sig, downloaded)
        self.assertNotIn(self.STAMPED, downloaded)
        self.assertNotIn(MODULE["ALIAS_WHEEL"], downloaded)

        # Hash mismatch on a non-wheel asset whose name contains "whl" must fail
        bad_sums = "".join(
            f"{('0' * 64 if n == whl_bundle else hashlib.sha256(d).hexdigest())}  {n}\n"
            for n, d in files.items()
        )
        code2, out2, _ = self._run_main("v9.9.9", files, sums_raw=bad_sums)
        self.assertEqual(code2, 1, out2)
        self.assertIn(f"{whl_bundle}: sha256", out2)

    def test_listed_wheel_missing_from_download_fails_verification(self):
        ghost = "mlx_omarchy-0.32.4.dev1+abc1234-cp312-cp312-linux_x86_64.whl"
        files = {
            self.STAMPED: b"aarch64",
            self.X86: b"x86",
            MODULE["ALIAS_WHEEL"]: b"aarch64",
        }
        sums_text = "".join(
            f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in files.items()
        ) + f"{'d' * 64}  {ghost}\n"
        code, out, _ = self._run_main(
            "v9.9.9", files, extra_assets=(ghost,), sums_raw=sums_text
        )
        self.assertEqual(code, 1, out)
        self.assertIn(f"{ghost}: listed in release assets but missing from downloaded wheels", out)

    def test_path_traversal_asset_name_rejected_before_download_or_open(self):
        files = {
            self.STAMPED: b"aarch64",
            self.X86: b"x86",
            MODULE["ALIAS_WHEEL"]: b"aarch64",
        }
        download_calls = []

        def fail_download_wheels(*args, **kwargs):
            download_calls.append(("wheels", args))
            raise AssertionError("download_wheels must not run when release has unsafe asset names")

        def fail_download_asset(*args, **kwargs):
            download_calls.append(("asset", args))
            raise AssertionError("download_asset must not run when release has unsafe asset names")

        for evil_list in (
            ("../evil.whl",),
            ("../escape.tar", "/etc/passwd", "sub/a.tar"),
            (["unhashable"], {"also": "unhashable"}),
        ):
            with _patch_globals({
                "release": lambda repo, t, evils=evil_list: {
                    "tagName": t,
                    "isPrerelease": False,
                    "isDraft": True,
                    "body": "",
                    "assets": [{"name": n} for n in list(files) + list(evils) + ["SHA256SUMS"]],
                },
                "download_wheels": fail_download_wheels,
                "download_asset": fail_download_asset,
                "tag_commit": lambda *a: "a" * 40,
                "run": lambda *a, **kw: (_ for _ in ()).throw(AssertionError("run must not be called")),
            }), mock.patch.object(shutil, "which", return_value="gh"), \
                    mock.patch.object(sys, "argv", ["verify-release-assets.py", "v9.9.9"]):
                out = io.StringIO()
                code = 0
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                    try:
                        MODULE["main"]()
                    except SystemExit as exc:
                        code = exc.code or 0
                self.assertEqual(code, 1, out.getvalue())
                self.assertIn("unsafe release asset filename", out.getvalue())
                self.assertEqual(download_calls, [])

    def test_fifo_and_symlink_sha256sums_and_non_wheel_assets_fail_cleanly(self):
        files = {
            self.STAMPED: b"aarch64",
            self.X86: b"x86",
            MODULE["ALIAS_WHEEL"]: b"aarch64",
        }
        # SHA256SUMS as FIFO -> no hang, clean failure
        code, out, _ = self._run_main(
            "v9.9.9", files, sums_maker=lambda p: os.mkfifo(p)
        )
        self.assertEqual(code, 1, out)
        self.assertIn("cannot read SHA256SUMS", out)
        self.assertNotIn("Traceback", out)

        # Downloaded non-wheel asset as symlink -> refused cleanly
        extra = "tool-bundle.tar"
        files2 = dict(files)
        files2[extra] = b"payload"

        def make_symlink(dest, name):
            target = dest / "real.bin"
            target.write_bytes(b"payload")
            (dest / name).symlink_to(target)

        code2, out2, _ = self._run_main(
            "v9.9.9", files2, non_wheel_maker=make_symlink
        )
        self.assertEqual(code2, 1, out2)
        self.assertIn(f"{extra}: cannot read downloaded asset", out2)

    def test_receipts_read_once_per_run_checks(self):
        with tempfile.TemporaryDirectory() as repo_td:
            repo_root = Path(repo_td)
            (repo_root / "receipts").mkdir()
            receipt = repo_root / "receipts" / "2026-10-01-v999-release.md"
            receipt.write_text(
                "mlx_omarchy-0.32.4.dev123456+abc1234-cp314-cp314-linux_aarch64.whl "
                + "a" * 64 + "\n"
            )
            files = {
                self.STAMPED: b"aarch64",
                self.X86: b"x86",
                MODULE["ALIAS_WHEEL"]: b"aarch64",
            }
            read_calls = []
            real_read_bytes = LIVE["_read_bytes_bounded"]

            def spy_read_bytes(path, *args, **kwargs):
                if Path(path) == receipt:
                    read_calls.append(path)
                return real_read_bytes(path, *args, **kwargs)

            with _patch_globals({"_read_bytes_bounded": spy_read_bytes}):
                code, out, _ = self._run_main("v9.9.9", files, repo_root=repo_root)
            self.assertEqual(code, 0, out)
            self.assertEqual(len(read_calls), 1)


if __name__ == "__main__":
    unittest.main()
