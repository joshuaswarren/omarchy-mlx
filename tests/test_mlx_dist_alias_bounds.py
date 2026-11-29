"""Bounds, atomicity, and safety tests for scripts/mlx_dist_alias.py.

Stdlib unittest only, no network.
"""

from __future__ import annotations

import errno
import importlib.util
import io
import os
import resource
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "mlx_dist_alias.py"
VERSION = "0.32.4.dev202611210237"


def _load_module():
    spec = importlib.util.spec_from_file_location("mlx_dist_alias_mod", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module()


def _make_wheel(
    path: Path,
    version: str = VERSION,
    meta_bytes: bytes | None = None,
    dist_name: str | None = None,
    compress_type: int = zipfile.ZIP_DEFLATED,
    external_attr: int = 0o644 << 16,
) -> Path:
    dist = dist_name if dist_name is not None else f"mlx_omarchy-{version}.dist-info"
    if meta_bytes is None:
        meta_bytes = (
            f"Metadata-Version: 2.1\nName: mlx-omarchy\nVersion: {version}\n"
        ).encode("utf-8")
    with zipfile.ZipFile(path, "w", compress_type) as zf:
        zi = zipfile.ZipInfo(f"{dist}/METADATA", date_time=(1980, 1, 1, 0, 0, 0))
        zi.compress_type = compress_type
        zi.external_attr = external_attr
        zf.writestr(zi, meta_bytes, compress_type=compress_type)
    return path


def _install_site_dist(
    site: Path,
    version: str = VERSION,
    meta_bytes: bytes | None = None,
) -> Path:
    dist = site / f"mlx_omarchy-{version}.dist-info"
    dist.mkdir(parents=True, exist_ok=True)
    if meta_bytes is None:
        meta_bytes = (
            f"Metadata-Version: 2.1\nName: mlx-omarchy\nVersion: {version}\n"
        ).encode("utf-8")
    (dist / "METADATA").write_bytes(meta_bytes)
    return dist


def _open_fd_count() -> int | None:
    proc_fd = Path("/proc/self/fd")
    if proc_fd.is_dir():
        return len(os.listdir(proc_fd))
    return None


class VersionValidationTests(unittest.TestCase):
    def test_valid_versions_accepted(self):
        valid = [
            "0.32.4",
            VERSION,
            "0.32.2.dev20261121+a1b2c3d",
            "0.32.2.dev20261121+diag.a1b2c3d",
            "1!0.32.4rc1_local",
            "1" * MOD.MAX_VERSION_LEN,
        ]
        for ver in valid:
            with self.subTest(version=ver):
                self.assertEqual(MOD._validate_version(ver), ver)

    def test_invalid_versions_rejected(self):
        invalid = [
            "",
            ".",
            "..",
            "../evil",
            "1.0/2.0",
            "1.0\\evil",
            "1.0\x00evil",
            "1.0\nevil",
            "1.0\revil",
            "1.0\tevil",
            "1.0 evil",
            " 1.0",
            "1.0\x07",
            "1.0\x7f",
            "1.0\u0085",
            "1.0,evil",
            "1.0-rc1",
            "-1.0",
            ".1.0",
            "1..0",
            "1" * (MOD.MAX_VERSION_LEN + 1),
            123,
        ]
        for ver in invalid:
            with self.subTest(version=ver):
                with self.assertRaises(SystemExit):
                    MOD._validate_version(ver)

    def test_crafted_wheel_dist_info_cannot_traverse(self):
        bad_dists = [
            "mlx_omarchy-../evil.dist-info",
            "mlx_omarchy-..dist-info",
            "mlx_omarchy-...dist-info",
            "mlx_omarchy-.dist-info",
            "mlx_omarchy-1.0\\evil.dist-info",
            "mlx_omarchy-1.0 evil.dist-info",
            "mlx_omarchy-1.0\nevil.dist-info",
        ]
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "out"
            out_dir.mkdir()
            for idx, dist_name in enumerate(bad_dists):
                with self.subTest(dist_name=dist_name):
                    whl = _make_wheel(
                        root / f"bad_{idx}.whl",
                        version="0.1.0",
                        dist_name=dist_name,
                    )
                    with self.assertRaises(SystemExit):
                        MOD.emit_alias_wheel(str(whl), str(out_dir))
                    self.assertEqual(list(out_dir.iterdir()), [])
                    self.assertFalse((root / "evil-py3-none-any.whl").exists())

    def test_crafted_site_dist_info_rejected(self):
        for bad_ver in ["", ".", "..", "1.0 evil", "1.0\n2"]:
            with self.subTest(bad_ver=bad_ver):
                with tempfile.TemporaryDirectory() as td:
                    site = Path(td)
                    dist = site / f"mlx_omarchy-{bad_ver}.dist-info"
                    dist.mkdir()
                    (dist / "METADATA").write_text(
                        "Metadata-Version: 2.1\nName: mlx-omarchy\n"
                    )
                    with self.assertRaises(SystemExit):
                        MOD.stamp_site_packages(str(site))


class MetadataBoundsTests(unittest.TestCase):
    def test_wheel_metadata_exact_limit_passes_and_over_limit_fails(self):
        self.assertEqual(MOD.MAX_METADATA_BYTES, 1024 * 1024)
        header = f"Metadata-Version: 2.1\nName: mlx-omarchy\nVersion: {VERSION}\n\n".encode()
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            exact = header + b"a" * (1024 * 1024 - len(header))
            whl_ok = _make_wheel(root / "ok.whl", meta_bytes=exact)
            data, ver = MOD._main_metadata(str(whl_ok))
            self.assertEqual(ver, VERSION)
            self.assertEqual(len(data), MOD.MAX_METADATA_BYTES)

            over = exact + b"b"
            whl_big = _make_wheel(root / "big.whl", meta_bytes=over)
            # Compressed size is tiny (zip bomb), uncompressed is MAX + 1.
            self.assertLess(whl_big.stat().st_size, 32768)
            with self.assertRaises(SystemExit) as ctx:
                MOD._main_metadata(str(whl_big))
            self.assertIn("limit", str(ctx.exception))

    def test_wheel_spoofed_file_size_still_bounded(self):
        with tempfile.TemporaryDirectory() as td:
            whl = _make_wheel(Path(td) / "spoof.whl")
            with zipfile.ZipFile(whl, "r") as zf:
                info = zf.infolist()[0]
                # Understate header file_size to bypass the upfront header check
                # and verify the streaming read loop enforces the byte cap.
                info.file_size = 16
                stream = io.BytesIO(b"z" * (MOD.MAX_METADATA_BYTES + 128))
                with mock.patch.object(zf, "open", return_value=stream):
                    with self.assertRaises(SystemExit) as ctx:
                        MOD._read_zip_member_bounded(
                            zf, info, MOD.MAX_METADATA_BYTES, "spoof"
                        )
                self.assertIn("limit", str(ctx.exception))

    def test_wheel_multi_chunk_allowed_and_unsupported_codecs_rejected(self):
        header = f"Metadata-Version: 2.1\nName: mlx-omarchy\nVersion: {VERSION}\n\n".encode()
        multi_chunk = header + (b"0123456789abcdef\n" * 16000)  # ~272 KiB (> 64 KiB)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Valid multi-chunk STORED and DEFLATED wheels read back byte-identical.
            for label, comp in [
                ("stored", zipfile.ZIP_STORED),
                ("deflated", zipfile.ZIP_DEFLATED),
            ]:
                with self.subTest(allowed=label):
                    whl = _make_wheel(
                        root / f"ok_{label}.whl",
                        meta_bytes=multi_chunk,
                        compress_type=comp,
                    )
                    data, ver = MOD._main_metadata(str(whl))
                    self.assertEqual(ver, VERSION)
                    self.assertEqual(data, multi_chunk)

            # Real 2 MiB DEFLATED zip bomb with spoofed 128 KiB header fails cleanly.
            bomb_payload = b"A" * (2 * 1024 * 1024)
            bomb_whl = _make_wheel(
                root / "bomb_deflate.whl",
                meta_bytes=bomb_payload,
                compress_type=zipfile.ZIP_DEFLATED,
            )
            raw = bytearray(bomb_whl.read_bytes())
            needle = struct.pack("<I", len(bomb_payload))
            fake_bytes = struct.pack("<I", 128 * 1024)
            pos = 0
            while True:
                idx = raw.find(needle, pos)
                if idx < 0:
                    break
                raw[idx : idx + 4] = fake_bytes
                pos = idx + 4
            spoofed = root / "spoof_deflate.whl"
            spoofed.write_bytes(bytes(raw))
            with self.assertRaises(SystemExit) as ctx:
                MOD._main_metadata(str(spoofed))
            self.assertIn("corrupt or unreadable wheel", str(ctx.exception))

            # Non-PEP-427 codecs (valid, oversized, and corrupt) are rejected
            # cleanly before touching any decoder.
            unsupported = [("bzip2", zipfile.ZIP_BZIP2), ("lzma", zipfile.ZIP_LZMA)]
            if hasattr(zipfile, "ZIP_ZSTANDARD"):
                unsupported.append(("zstd", zipfile.ZIP_ZSTANDARD))
            for label, comp in unsupported:
                with self.subTest(unsupported=label):
                    uwhl = _make_wheel(
                        root / f"unsupported_{label}.whl",
                        meta_bytes=header + b"hello\n" * 64,
                        compress_type=comp,
                    )
                    with self.assertRaises(SystemExit) as ctx:
                        MOD._main_metadata(str(uwhl))
                    self.assertIn("unsupported wheel compression", str(ctx.exception))

                    # Corrupt bitstream of an unsupported codec also exits cleanly.
                    buf = bytearray(uwhl.read_bytes())
                    with zipfile.ZipFile(uwhl, "r") as zf:
                        zi = zf.infolist()[0]
                        corrupt_at = zi.header_offset + 30 + len(zi.filename) + 12
                    for off in range(corrupt_at, min(corrupt_at + 8, len(buf))):
                        buf[off] ^= 0xFF
                    cwhl = root / f"corrupt_{label}.whl"
                    cwhl.write_bytes(bytes(buf))
                    with self.assertRaises(SystemExit) as ctx:
                        MOD._main_metadata(str(cwhl))
                    self.assertIn("unsupported wheel compression", str(ctx.exception))

    def test_wheel_corrupt_symlink_and_non_utf8_fail_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            corrupt = root / "corrupt.whl"
            corrupt.write_bytes(b"not a zip at all")
            res = subprocess.run(
                [sys.executable, str(SCRIPT), "--emit-wheel", str(corrupt), "--out", td],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("Traceback", res.stderr)
            self.assertIn("corrupt or unreadable wheel", res.stderr)

            bad_utf8 = _make_wheel(
                root / "bad_utf8.whl",
                meta_bytes=b"Name: mlx-omarchy\n\xff\xfe\n",
            )
            with self.assertRaises(SystemExit) as ctx:
                MOD.emit_alias_wheel(str(bad_utf8), str(root))
            self.assertIn("UTF-8", str(ctx.exception))

            symlink_member = _make_wheel(
                root / "symlink_member.whl",
                external_attr=(stat.S_IFLNK | 0o777) << 16,
            )
            with self.assertRaises(SystemExit):
                MOD._main_metadata(str(symlink_member))

            empty_zip = root / "empty.whl"
            with zipfile.ZipFile(empty_zip, "w"):
                pass
            with self.assertRaises(SystemExit) as ctx:
                MOD._main_metadata(str(empty_zip))
            self.assertIn("no mlx_omarchy-*.dist-info/METADATA", str(ctx.exception))

    def test_wheel_bad_crc_and_corrupt_deflate_fail_cleanly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            whl = _make_wheel(
                root / "crc.whl",
                compress_type=zipfile.ZIP_STORED,
            )
            raw = bytearray(whl.read_bytes())
            idx = raw.index(b"mlx-omarchy")
            raw[idx] ^= 0xFF
            whl.write_bytes(bytes(raw))
            with self.assertRaises(SystemExit) as ctx:
                MOD._main_metadata(str(whl))
            self.assertIn("corrupt or unreadable wheel", str(ctx.exception))

            dwhl = _make_wheel(
                root / "corrupt_deflate.whl",
                meta_bytes=(
                    f"Metadata-Version: 2.1\nName: mlx-omarchy\nVersion: {VERSION}\n\n"
                    + ("metadata line\n" * 64)
                ).encode("utf-8"),
                compress_type=zipfile.ZIP_DEFLATED,
            )
            buf = bytearray(dwhl.read_bytes())
            with zipfile.ZipFile(dwhl, "r") as zf:
                zi = zf.infolist()[0]
                corrupt_at = zi.header_offset + 30 + len(zi.filename) + 4
            for off in range(corrupt_at, min(corrupt_at + 8, len(buf))):
                buf[off] ^= 0xFF
            dwhl.write_bytes(bytes(buf))
            with self.assertRaises(SystemExit) as ctx:
                MOD._main_metadata(str(dwhl))
            self.assertIn("corrupt or unreadable wheel", str(ctx.exception))

    def test_source_fifo_device_missing_and_invalid_args_fail_without_hanging(self):
        with tempfile.TemporaryDirectory() as td:
            fifo = Path(td) / "source.fifo"
            os.mkfifo(fifo)
            res = subprocess.run(
                [sys.executable, str(SCRIPT), "--emit-wheel", str(fifo), "--out", td],
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("Traceback", res.stderr)

        for bad_source in ["/dev/null", "/nonexistent/mlx.whl", "", "a\x00b"]:
            with self.subTest(bad_source=bad_source):
                with self.assertRaises(SystemExit):
                    MOD._main_metadata(bad_source)

    def test_site_dist_info_symlink_and_non_dir_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outside = root / "outside"
            outside.mkdir()
            (outside / "METADATA").write_text(
                f"Metadata-Version: 2.1\nName: mlx-omarchy\nVersion: {VERSION}\n"
            )
            site = root / "site"
            site.mkdir()
            (site / f"mlx_omarchy-{VERSION}.dist-info").symlink_to(outside)
            with self.assertRaises(SystemExit):
                MOD._main_metadata(str(site))

            site2 = root / "site2"
            site2.mkdir()
            (site2 / f"mlx_omarchy-{VERSION}.dist-info").write_text("file")
            with self.assertRaises(SystemExit):
                MOD._main_metadata(str(site2))

    def test_site_metadata_symlink_fifo_dir_oversize_and_non_utf8_refused(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outside_meta = root / "outside_meta"
            outside_meta.write_text(
                f"Metadata-Version: 2.1\nName: mlx-omarchy\nVersion: {VERSION}\n"
            )

            # Symlink METADATA
            site_sym = root / "site_sym"
            dist_sym = site_sym / f"mlx_omarchy-{VERSION}.dist-info"
            dist_sym.mkdir(parents=True)
            (dist_sym / "METADATA").symlink_to(outside_meta)
            with self.assertRaises(SystemExit):
                MOD._main_metadata(str(site_sym))

            # FIFO METADATA (must not hang)
            site_fifo = root / "site_fifo"
            dist_fifo = site_fifo / f"mlx_omarchy-{VERSION}.dist-info"
            dist_fifo.mkdir(parents=True)
            os.mkfifo(dist_fifo / "METADATA")
            res = subprocess.run(
                [sys.executable, str(SCRIPT), "--site-packages", str(site_fifo)],
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("Traceback", res.stderr)

            # Directory METADATA
            site_dir = root / "site_dir"
            (site_dir / f"mlx_omarchy-{VERSION}.dist-info" / "METADATA").mkdir(
                parents=True
            )
            with self.assertRaises(SystemExit):
                MOD._main_metadata(str(site_dir))

            # Exact limit passes, sparse over-limit fails
            header = f"Metadata-Version: 2.1\nName: mlx-omarchy\nVersion: {VERSION}\n\n".encode()
            site_ok = root / "site_ok"
            _install_site_dist(
                site_ok,
                meta_bytes=header + b"x" * (MOD.MAX_METADATA_BYTES - len(header)),
            )
            data, ver = MOD._main_metadata(str(site_ok))
            self.assertEqual(ver, VERSION)
            self.assertEqual(len(data), MOD.MAX_METADATA_BYTES)

            site_sparse = root / "site_sparse"
            dist_sparse = site_sparse / f"mlx_omarchy-{VERSION}.dist-info"
            dist_sparse.mkdir(parents=True)
            with open(dist_sparse / "METADATA", "wb") as f:
                f.truncate(MOD.MAX_METADATA_BYTES + 1)
            with self.assertRaises(SystemExit) as ctx:
                MOD._main_metadata(str(site_sparse))
            self.assertIn("limit", str(ctx.exception))

            # Non-UTF-8 METADATA
            site_utf8 = root / "site_utf8"
            _install_site_dist(site_utf8, meta_bytes=b"Name: mlx-omarchy\n\x80\xff\n")
            with self.assertRaises(SystemExit) as ctx:
                MOD.stamp_site_packages(str(site_utf8))
            self.assertIn("UTF-8", str(ctx.exception))

    def test_read_regular_file_bounded_understated_st_size(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            target = root / "grow.txt"
            target.write_bytes(b"a" * 33)
            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                real_fstat = os.fstat

                def fake_fstat(fd):
                    st = real_fstat(fd)
                    return os.stat_result(
                        (
                            st.st_mode,
                            st.st_ino,
                            st.st_dev,
                            st.st_nlink,
                            st.st_uid,
                            st.st_gid,
                            0,  # understated st_size
                            st.st_atime,
                            st.st_mtime,
                            st.st_ctime,
                        )
                    )

                with mock.patch.object(os, "fstat", side_effect=fake_fstat):
                    with self.assertRaises(ValueError):
                        MOD._read_regular_file_bounded(dir_fd, "grow.txt", 32, "grow")
            finally:
                os.close(dir_fd)

    def test_alias_metadata_direct_validation_and_missing_version(self):
        out = MOD._alias_metadata(b"Metadata-Version: 2.1\nName: mlx-omarchy\n", VERSION)
        self.assertIn(b"Name: mlx\n", out)
        self.assertIn(f"Version: {VERSION}\n".encode(), out)

        with self.assertRaises(SystemExit):
            MOD._alias_metadata(b"\xff", VERSION)
        with self.assertRaises(SystemExit):
            MOD._alias_metadata(b"Name: mlx-omarchy\n", "../bad")
        with self.assertRaises(SystemExit):
            MOD._alias_metadata(b"a" * (MOD.MAX_METADATA_BYTES + 1), VERSION)

    def test_no_fd_leak_on_success_and_error(self):
        before = _open_fd_count()
        if before is None:
            self.skipTest("/proc/self/fd unavailable")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            whl = _make_wheel(root / "ok.whl")
            MOD.emit_alias_wheel(str(whl), str(root))
            site = root / "site"
            _install_site_dist(site)
            MOD.stamp_site_packages(str(site))
            MOD.stamp_site_packages(str(site))
            with self.assertRaises(SystemExit):
                MOD._main_metadata(str(root / "missing.whl"))
        after = _open_fd_count()
        self.assertEqual(before, after)


class EmitWheelAtomicTests(unittest.TestCase):
    def test_reproducible_fixed_timestamps_and_atomic_replace_inode(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            whl = _make_wheel(root / f"mlx_omarchy-{VERSION}-py3-none-any.whl")
            out1_dir = root / "o1"
            out2_dir = root / "o2"
            out1_dir.mkdir()
            out2_dir.mkdir()

            p1 = Path(MOD.emit_alias_wheel(str(whl), str(out1_dir)))
            p2 = Path(MOD.emit_alias_wheel(str(whl), str(out2_dir)))
            self.assertEqual(p1.read_bytes(), p2.read_bytes())

            with zipfile.ZipFile(p1, "r") as zf:
                for info in zf.infolist():
                    self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))

            # Re-emitting into out1_dir replaces atomically (new inode, no leftovers)
            old_ino = p1.stat().st_ino
            p1_again = Path(MOD.emit_alias_wheel(str(whl), str(out1_dir)))
            self.assertEqual(p1_again, p1)
            self.assertNotEqual(p1_again.stat().st_ino, old_ino)
            self.assertEqual([p.name for p in out1_dir.iterdir()], [p1.name])

    def test_refuses_symlink_dir_and_fifo_at_target(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            whl = _make_wheel(root / "src.whl")
            target_name = f"mlx-{VERSION}-py3-none-any.whl"

            # Symlink target
            out_sym = root / "out_sym"
            out_sym.mkdir()
            victim = root / "victim.bin"
            victim.write_bytes(b"KEEP_ME")
            (out_sym / target_name).symlink_to(victim)
            with self.assertRaises(SystemExit) as ctx:
                MOD.emit_alias_wheel(str(whl), str(out_sym))
            self.assertIn("symlink", str(ctx.exception))
            self.assertEqual(victim.read_bytes(), b"KEEP_ME")
            self.assertTrue((out_sym / target_name).is_symlink())
            self.assertEqual([p.name for p in out_sym.iterdir()], [target_name])

            # Directory target
            out_dir = root / "out_dir"
            out_dir.mkdir()
            (out_dir / target_name).mkdir()
            with self.assertRaises(SystemExit) as ctx:
                MOD.emit_alias_wheel(str(whl), str(out_dir))
            self.assertIn("directory", str(ctx.exception))
            self.assertTrue((out_dir / target_name).is_dir())
            self.assertEqual([p.name for p in out_dir.iterdir()], [target_name])

            # FIFO target (must not block)
            out_fifo = root / "out_fifo"
            out_fifo.mkdir()
            os.mkfifo(out_fifo / target_name)
            res = subprocess.run(
                [sys.executable, str(SCRIPT), "--emit-wheel", str(whl), "--out", str(out_fifo)],
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("Traceback", res.stderr)
            self.assertTrue(stat.S_ISFIFO((out_fifo / target_name).lstat().st_mode))
            self.assertEqual([p.name for p in out_fifo.iterdir()], [target_name])

    def test_invalid_out_dir_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            whl = _make_wheel(root / "src.whl")
            reg = root / "not_a_dir"
            reg.write_text("hi")
            fifo = root / "dir.fifo"
            os.mkfifo(fifo)
            for bad_out in ["", "a\x00b", str(root / "missing"), str(reg), str(fifo)]:
                with self.subTest(bad_out=bad_out):
                    with self.assertRaises(SystemExit):
                        MOD.emit_alias_wheel(str(whl), bad_out)

    def test_temp_collision_retry_and_exhaustion(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            whl = _make_wheel(root / "src.whl")
            out_dir = root / "out"
            out_dir.mkdir()

            # One collision followed by success
            real_open = os.open
            calls = {"n": 0}

            def collide_once(path, flags, *args, **kwargs):
                if flags & os.O_EXCL:
                    calls["n"] += 1
                    if calls["n"] == 1:
                        raise FileExistsError(errno.EEXIST, "exists")
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(os, "open", side_effect=collide_once):
                out = Path(MOD.emit_alias_wheel(str(whl), str(out_dir)))
            self.assertTrue(out.is_file())
            self.assertGreaterEqual(calls["n"], 2)

            # Exhaust all attempts
            def always_collide(path, flags, *args, **kwargs):
                if flags & os.O_EXCL:
                    raise FileExistsError(errno.EEXIST, "exists")
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(os, "open", side_effect=always_collide):
                with self.assertRaises(SystemExit):
                    MOD.emit_alias_wheel(str(whl), str(out_dir))

    def test_fsync_close_and_replace_errors_preserve_prior_and_cleanup(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            whl = _make_wheel(root / "src.whl")
            out_dir = root / "out"
            out_dir.mkdir()
            target = out_dir / f"mlx-{VERSION}-py3-none-any.whl"
            target.write_bytes(b"PRIOR_WHEEL")
            prior_ino = target.stat().st_ino

            # fsync failure
            with mock.patch.object(
                os, "fsync", side_effect=OSError(errno.EIO, "fsync boom")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.emit_alias_wheel(str(whl), str(out_dir))
            self.assertIn("fsync boom", str(ctx.exception))
            self.assertEqual(target.read_bytes(), b"PRIOR_WHEEL")
            self.assertEqual(target.stat().st_ino, prior_ino)
            self.assertEqual([p.name for p in out_dir.iterdir()], [target.name])

            # replace failure
            with mock.patch.object(
                os, "replace", side_effect=OSError(errno.EXDEV, "replace boom")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.emit_alias_wheel(str(whl), str(out_dir))
            self.assertIn("replace boom", str(ctx.exception))
            self.assertEqual(target.read_bytes(), b"PRIOR_WHEEL")
            self.assertEqual(target.stat().st_ino, prior_ino)
            self.assertEqual([p.name for p in out_dir.iterdir()], [target.name])

            # delayed close error aborts before os.replace
            real_fdopen = os.fdopen

            class FailingCloseFile:
                def __init__(self, inner):
                    self._inner = inner
                    self._closed_once = False

                def __getattr__(self, item):
                    return getattr(self._inner, item)

                def close(self):
                    self._inner.close()
                    if not self._closed_once:
                        self._closed_once = True
                        raise OSError(errno.ENOSPC, "delayed close boom")

            def wrap_fdopen(fd, mode="r", *a, **kw):
                inner = real_fdopen(fd, mode, *a, **kw)
                if "w" in mode:
                    return FailingCloseFile(inner)
                return inner

            with mock.patch.object(os, "fdopen", side_effect=wrap_fdopen):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.emit_alias_wheel(str(whl), str(out_dir))
            self.assertIn("delayed close boom", str(ctx.exception))
            self.assertEqual(target.read_bytes(), b"PRIOR_WHEEL")
            self.assertEqual(target.stat().st_ino, prior_ino)
            self.assertEqual([p.name for p in out_dir.iterdir()], [target.name])

    def test_rlimit_fsize_preserves_prior_wheel_and_leaves_no_temp(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            whl = _make_wheel(root / "src.whl")
            out_dir = root / "out"
            out_dir.mkdir()
            target = out_dir / f"mlx-{VERSION}-py3-none-any.whl"
            target.write_bytes(b"EXISTING_GOOD_WHEEL")
            prior_ino = target.stat().st_ino

            def set_fsize():
                resource.setrlimit(resource.RLIMIT_FSIZE, (64, 64))

            res = subprocess.run(
                [sys.executable, str(SCRIPT), "--emit-wheel", str(whl), "--out", str(out_dir)],
                capture_output=True,
                text=True,
                preexec_fn=set_fsize,
                timeout=10,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("Traceback", res.stderr)
            self.assertEqual(target.read_bytes(), b"EXISTING_GOOD_WHEEL")
            self.assertEqual(target.stat().st_ino, prior_ino)
            self.assertEqual([p.name for p in out_dir.iterdir()], [target.name])


class StampSitePackagesSafetyTests(unittest.TestCase):
    def test_stale_cleanup_skips_symlinks_fifos_oversize_and_never_follows(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            site = root / "site"
            _install_site_dist(site)

            # Victim dirs that must NEVER be touched
            victim_dir = root / "victim_dir"
            victim_dir.mkdir()
            (victim_dir / "INSTALLER").write_text("omarchy-mlx\n")
            (victim_dir / "keep.txt").write_text("safe")

            victim_nested = root / "victim_nested"
            victim_nested.mkdir()
            (victim_nested / "keep2.txt").write_text("safe2")

            # 1. Symlink stale alias dir -> victim_dir (must be skipped)
            sym_stale = site / "mlx-0.32.1.dist-info"
            sym_stale.symlink_to(victim_dir)

            # 2. Regular file matching alias pattern (must be skipped)
            reg_stale = site / "mlx-0.32.2.dist-info"
            reg_stale.write_text("not a dir")

            # 3. FIFO matching alias pattern (must not hang, must be skipped)
            fifo_stale = site / "mlx-0.32.3.dist-info"
            os.mkfifo(fifo_stale)

            # 4. Real dir with FIFO INSTALLER (must not hang, must be skipped)
            fifo_inst_dir = site / "mlx-0.32.4.dist-info"
            fifo_inst_dir.mkdir()
            os.mkfifo(fifo_inst_dir / "INSTALLER")

            # 5. Real dir with symlink INSTALLER -> omarchy-mlx file (must be skipped)
            sym_inst_dir = site / "mlx-0.32.5.dist-info"
            sym_inst_dir.mkdir()
            (sym_inst_dir / "INSTALLER").symlink_to(victim_dir / "INSTALLER")

            # 6. Real dir with oversized INSTALLER (> 1 KiB) (must be skipped)
            self.assertEqual(MOD.MAX_INSTALLER_BYTES, 1024)
            big_inst_dir = site / "mlx-0.32.6.dist-info"
            big_inst_dir.mkdir()
            (big_inst_dir / "INSTALLER").write_bytes(
                b" " * (1025 - len(b"omarchy-mlx\n")) + b"omarchy-mlx\n"
            )

            # 7. Real dir with exact 1 KiB INSTALLER (must be removed)
            exact_inst_dir = site / "mlx-0.32.7.dist-info"
            exact_inst_dir.mkdir()
            pad = 1024 - len(b"omarchy-mlx\n")
            (exact_inst_dir / "INSTALLER").write_bytes(b" " * pad + b"omarchy-mlx\n")

            # 8. Real stale dir containing symlinks to victim_dir & nested subdir symlink
            real_stale = site / "mlx-0.32.0.dist-info"
            real_stale.mkdir()
            (real_stale / "INSTALLER").write_text("omarchy-mlx\n")
            (real_stale / "link_to_victim").symlink_to(victim_dir)
            (real_stale / "sub").mkdir()
            (real_stale / "sub" / "link_to_nested").symlink_to(victim_nested)

            res = subprocess.run(
                [sys.executable, str(SCRIPT), "--site-packages", str(site)],
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            self.assertIn("stamped ", res.stdout)

            # Real stale dirs removed without touching symlink targets
            self.assertFalse(real_stale.exists())
            self.assertFalse(exact_inst_dir.exists())
            self.assertEqual((victim_dir / "keep.txt").read_text(), "safe")
            self.assertEqual((victim_nested / "keep2.txt").read_text(), "safe2")

            # Unsafe entries skipped and intact
            self.assertTrue(sym_stale.is_symlink())
            self.assertTrue(reg_stale.is_file())
            self.assertTrue(stat.S_ISFIFO(fifo_stale.lstat().st_mode))
            self.assertTrue(fifo_inst_dir.is_dir())
            self.assertTrue(sym_inst_dir.is_dir())
            self.assertTrue(big_inst_dir.is_dir())

            # New alias properly stamped
            alias = site / f"mlx-{VERSION}.dist-info"
            self.assertTrue((alias / "METADATA").is_file())
            self.assertTrue((alias / "INSTALLER").is_file())
            self.assertTrue((alias / "RECORD").is_file())

    def test_refuses_symlink_file_or_fifo_at_alias_target(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            victim = root / "victim"
            victim.mkdir()
            alias_name = f"mlx-{VERSION}.dist-info"

            # Symlink at alias (must refuse BEFORE deleting stale aliases)
            s1 = root / "s1"
            _install_site_dist(s1)
            stale1 = s1 / "mlx-0.32.0.dist-info"
            stale1.mkdir()
            (stale1 / "INSTALLER").write_text("omarchy-mlx\n")
            (s1 / alias_name).symlink_to(victim)
            with self.assertRaises(SystemExit) as ctx:
                MOD.stamp_site_packages(str(s1))
            self.assertIn("symlink", str(ctx.exception))
            self.assertEqual(list(victim.iterdir()), [])
            self.assertTrue(stale1.is_dir())

            # Regular file at alias
            s2 = root / "s2"
            _install_site_dist(s2)
            (s2 / alias_name).write_text("file")
            with self.assertRaises(SystemExit):
                MOD.stamp_site_packages(str(s2))
            self.assertEqual((s2 / alias_name).read_text(), "file")

            # FIFO at alias (must not hang)
            s3 = root / "s3"
            _install_site_dist(s3)
            os.mkfifo(s3 / alias_name)
            res = subprocess.run(
                [sys.executable, str(SCRIPT), "--site-packages", str(s3)],
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("Traceback", res.stderr)

    def test_already_aliased_refuses_symlink_fifo_and_dir_metadata(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            alias_name = f"mlx-{VERSION}.dist-info"
            victim_file = root / "victim_meta"
            victim_file.write_text("DO_NOT_TOUCH")

            # Valid symlink at METADATA (must NOT return "already aliased")
            s1 = root / "s1"
            _install_site_dist(s1)
            (s1 / alias_name).mkdir()
            (s1 / alias_name / "METADATA").symlink_to(victim_file)
            with self.assertRaises(SystemExit) as ctx:
                MOD.stamp_site_packages(str(s1))
            self.assertIn("symlink", str(ctx.exception))
            self.assertEqual(victim_file.read_text(), "DO_NOT_TOUCH")

            # Dangling symlink at METADATA (must NOT write through symlink!)
            s2 = root / "s2"
            _install_site_dist(s2)
            (s2 / alias_name).mkdir()
            dangling_target = root / "dangling_victim"
            (s2 / alias_name / "METADATA").symlink_to(dangling_target)
            with self.assertRaises(SystemExit) as ctx:
                MOD.stamp_site_packages(str(s2))
            self.assertIn("symlink", str(ctx.exception))
            self.assertFalse(dangling_target.exists())

            # FIFO at METADATA (must not hang)
            s3 = root / "s3"
            _install_site_dist(s3)
            (s3 / alias_name).mkdir()
            os.mkfifo(s3 / alias_name / "METADATA")
            res = subprocess.run(
                [sys.executable, str(SCRIPT), "--site-packages", str(s3)],
                capture_output=True,
                text=True,
                timeout=5,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("Traceback", res.stderr)

            # Directory at METADATA
            s4 = root / "s4"
            _install_site_dist(s4)
            (s4 / alias_name / "METADATA").mkdir(parents=True)
            with self.assertRaises(SystemExit):
                MOD.stamp_site_packages(str(s4))

    def test_partial_recovery_refuses_planted_symlinks_and_cleans_on_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            alias_name = f"mlx-{VERSION}.dist-info"
            victim = root / "victim_file"
            victim.write_text("UNTOUCHED")

            # Planted symlink at INSTALLER inside partial alias dir
            s1 = root / "s1"
            _install_site_dist(s1)
            (s1 / alias_name).mkdir()
            (s1 / alias_name / "INSTALLER").symlink_to(victim)
            with self.assertRaises(SystemExit) as ctx:
                MOD.stamp_site_packages(str(s1))
            self.assertIn("symlink", str(ctx.exception))
            self.assertEqual(victim.read_text(), "UNTOUCHED")
            self.assertFalse((s1 / alias_name / "METADATA").exists())

            # Planted FIFO at RECORD inside partial alias dir
            s2 = root / "s2"
            _install_site_dist(s2)
            (s2 / alias_name).mkdir()
            os.mkfifo(s2 / alias_name / "RECORD")
            with self.assertRaises(SystemExit):
                MOD.stamp_site_packages(str(s2))
            self.assertFalse((s2 / alias_name / "METADATA").exists())

            # Failure during staging leaves no temp files and no METADATA
            s3 = root / "s3"
            _install_site_dist(s3)
            partial = s3 / alias_name
            partial.mkdir()
            with mock.patch.object(
                os, "fsync", side_effect=OSError(errno.EIO, "partial fsync fail")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.stamp_site_packages(str(s3))
            self.assertIn("partial fsync fail", str(ctx.exception))
            self.assertEqual(list(partial.iterdir()), [])

            # Failure mid-replace restores pre-existing INSTALLER (exact bytes &
            # inode), leaves no METADATA/RECORD/temp files, and preserves stale alias.
            s4 = root / "s4"
            _install_site_dist(s4)
            stale4 = s4 / "mlx-0.32.3.dist-info"
            stale4.mkdir()
            (stale4 / "INSTALLER").write_text("omarchy-mlx\n")
            partial4 = s4 / alias_name
            partial4.mkdir()
            prior_inst = partial4 / "INSTALLER"
            prior_inst.write_bytes(b"prior-installer\n")
            prior_inst_ino = prior_inst.stat().st_ino
            real_replace = os.replace
            calls = {"n": 0}

            def fail_second_replace(src, dst, **kwargs):
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError(errno.EIO, "second replace fail")
                return real_replace(src, dst, **kwargs)

            with mock.patch.object(os, "replace", side_effect=fail_second_replace):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.stamp_site_packages(str(s4))
            self.assertIn("second replace fail", str(ctx.exception))
            names = [p.name for p in partial4.iterdir()]
            self.assertEqual(names, ["INSTALLER"])
            self.assertEqual(prior_inst.read_bytes(), b"prior-installer\n")
            self.assertEqual(prior_inst.stat().st_ino, prior_inst_ino)
            self.assertTrue(stale4.is_dir())

            # Empty partial dir mid-replace failure removes newly-published INSTALLER.
            s5 = root / "s5"
            _install_site_dist(s5)
            partial5 = s5 / alias_name
            partial5.mkdir()
            calls5 = {"n": 0}

            def fail_second_replace_empty(src, dst, **kwargs):
                calls5["n"] += 1
                if calls5["n"] == 2:
                    raise OSError(errno.EIO, "empty mid replace fail")
                return real_replace(src, dst, **kwargs)

            with mock.patch.object(os, "replace", side_effect=fail_second_replace_empty):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.stamp_site_packages(str(s5))
            self.assertIn("empty mid replace fail", str(ctx.exception))
            self.assertEqual(list(partial5.iterdir()), [])

            # When os.link is unavailable (EPERM), abort BEFORE publication so
            # private permissions, inode, content, and stale alias stay intact.
            s6 = root / "s6"
            _install_site_dist(s6)
            stale6 = s6 / "mlx-0.32.3.dist-info"
            stale6.mkdir()
            (stale6 / "INSTALLER").write_text("omarchy-mlx\n")
            partial6 = s6 / alias_name
            partial6.mkdir()
            priv_inst = partial6 / "INSTALLER"
            priv_inst.write_bytes(b"private-prior\n")
            os.chmod(priv_inst, 0o600)
            priv_ino = priv_inst.stat().st_ino
            with mock.patch.object(
                os, "link", side_effect=OSError(errno.EPERM, "no link")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.stamp_site_packages(str(s6))
            self.assertIn("no link", str(ctx.exception))
            self.assertEqual([p.name for p in partial6.iterdir()], ["INSTALLER"])
            self.assertEqual(priv_inst.read_bytes(), b"private-prior\n")
            self.assertEqual(priv_inst.stat().st_ino, priv_ino)
            self.assertEqual(stat.S_IMODE(priv_inst.stat().st_mode), 0o600)
            self.assertTrue(stale6.is_dir())

            # If even rollback os.replace fails, finally still cleans .orig snapshot.
            s7 = root / "s7"
            _install_site_dist(s7)
            partial7 = s7 / alias_name
            partial7.mkdir()
            (partial7 / "INSTALLER").write_bytes(b"prior7\n")
            calls7 = {"n": 0}

            def fail_second_and_rollback(src, dst, **kwargs):
                calls7["n"] += 1
                if calls7["n"] >= 2:
                    raise OSError(errno.EIO, "replace and rollback fail")
                return real_replace(src, dst, **kwargs)

            with mock.patch.object(os, "replace", side_effect=fail_second_and_rollback):
                with self.assertRaises(SystemExit):
                    MOD.stamp_site_packages(str(s7))
            leftovers7 = [p.name for p in partial7.iterdir()]
            self.assertFalse(any(n.endswith((".tmp", ".orig")) for n in leftovers7))

    def test_stale_cleanup_defers_installer_deletion(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            site = root / "site"
            _install_site_dist(site)
            stale = site / "mlx-0.32.2.dist-info"
            stale.mkdir()
            (stale / "INSTALLER").write_text("omarchy-mlx\n")
            (stale / "METADATA").write_text("Metadata-Version: 2.1\nName: mlx\n")

            real_unlink = os.unlink

            def fail_on_metadata(path, *args, **kwargs):
                if path == "METADATA":
                    raise OSError(errno.EACCES, "cannot unlink METADATA")
                return real_unlink(path, *args, **kwargs)

            with mock.patch.object(os, "unlink", side_effect=fail_on_metadata):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.stamp_site_packages(str(site))
            self.assertIn("cannot unlink METADATA", str(ctx.exception))
            # INSTALLER is still present so a subsequent retry cleans the stale dir.
            self.assertTrue((stale / "INSTALLER").is_file())
            out = MOD.stamp_site_packages(str(site))
            self.assertTrue(out.startswith("already aliased: "))
            self.assertFalse(stale.exists())

    def test_fresh_stamp_failure_leaves_no_half_stamped_dir_or_temp(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            site = root / "site"
            _install_site_dist(site)
            stale_name = "mlx-0.32.3.dist-info"
            stale = site / stale_name
            stale.mkdir()
            (stale / "INSTALLER").write_text("omarchy-mlx\n")
            (stale / "METADATA").write_text("Metadata-Version: 2.1\nName: mlx\nVersion: 0.32.3\n")
            alias_name = f"mlx-{VERSION}.dist-info"
            dist_name = f"mlx_omarchy-{VERSION}.dist-info"
            expected = sorted([dist_name, stale_name])

            # Simulated fsync error on fresh stamp preserves prior working alias
            with mock.patch.object(
                os, "fsync", side_effect=OSError(errno.ENOSPC, "disk full")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.stamp_site_packages(str(site))
            self.assertIn("disk full", str(ctx.exception))
            self.assertEqual(sorted(p.name for p in site.iterdir()), expected)

            # Simulated rename error on fresh stamp preserves prior working alias
            with mock.patch.object(
                os, "rename", side_effect=OSError(errno.EACCES, "rename fail")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.stamp_site_packages(str(site))
            self.assertIn("rename fail", str(ctx.exception))
            self.assertEqual(sorted(p.name for p in site.iterdir()), expected)

            # Real RLIMIT_FSIZE failure on fresh stamp preserves prior working alias
            def set_fsize():
                resource.setrlimit(resource.RLIMIT_FSIZE, (16, 16))

            res = subprocess.run(
                [sys.executable, str(SCRIPT), "--site-packages", str(site)],
                capture_output=True,
                text=True,
                preexec_fn=set_fsize,
                timeout=10,
            )
            self.assertNotEqual(res.returncode, 0)
            self.assertNotIn("Traceback", res.stderr)
            self.assertFalse((site / alias_name).exists())
            self.assertEqual(sorted(p.name for p in site.iterdir()), expected)

            # Subsequent healthy stamp publishes new alias and drops the stale one
            out = MOD.stamp_site_packages(str(site))
            self.assertTrue(out.startswith("stamped "))
            self.assertFalse(stale.exists())
            self.assertTrue((site / alias_name / "METADATA").is_file())

    def test_write_all_handles_short_writes_and_zero_return(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "short.bin"
            fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                real_write = os.write

                def write_3_bytes(f, buf):
                    return real_write(f, bytes(buf[:3]))

                with mock.patch.object(os, "write", side_effect=write_3_bytes):
                    MOD._write_all(fd, b"abcdefghij")
            finally:
                os.close(fd)
            self.assertEqual(p.read_bytes(), b"abcdefghij")

            with mock.patch.object(os, "write", return_value=0):
                with self.assertRaises(OSError) as ctx:
                    MOD._write_all(999, b"x")
            self.assertEqual(ctx.exception.errno, errno.EIO)

    def test_site_packages_rejects_wheel_file_and_empty_cli_args(self):
        with tempfile.TemporaryDirectory() as td:
            whl = _make_wheel(Path(td) / "a.whl")
            with self.assertRaises(SystemExit):
                MOD.stamp_site_packages(str(whl))

            for args in [
                ["--site-packages", ""],
                ["--emit-wheel", "", "--out", td],
                ["--emit-wheel", str(whl), "--out", ""],
            ]:
                with self.subTest(args=args):
                    res = subprocess.run(
                        [sys.executable, str(SCRIPT), *args],
                        capture_output=True,
                        text=True,
                        timeout=5,
                    )
                    self.assertNotEqual(res.returncode, 0)
                    self.assertNotIn("Traceback", res.stderr)


if __name__ == "__main__":
    unittest.main()
