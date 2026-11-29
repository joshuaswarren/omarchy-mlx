"""Focused stdlib regression tests for qualification-kit/qualification_reference.py."""

import contextlib
import errno
import hashlib
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]
KIT_DIR = REPO_ROOT / 'qualification-kit'
if str(KIT_DIR) not in sys.path:
    sys.path.insert(0, str(KIT_DIR))

import qualification_reference as qr  # noqa: E402


def _sample_receipt(wheel_sha='b' * 64):
    return {
        'schema': 'omarchy-mlx-qualification-v4',
        'utc': '2026-11-22T18:00:00+00:00',
        'suite_source': 'a' * 40,
        'icd_manifest_sha256': 'c' * 64,
        'versions': {'mlx': '0.32.4', 'os': '7.1'},
        'wheel': {'name': 'w.whl', 'sha256': wheel_sha, 'vendor_sha256': 'd' * 64},
        'benchmark': {'device': 'Apple M1 Max (G13C C0)'},
        'suite': {
            'files': {
                'test_a.py': {'seconds': 1.5, 'ids_complete': True},
                'test_b.py': {'seconds': 0.25, 'ids_complete': True},
            },
            'expected_files': 2,
            'failures': {
                'test_a.py::x': 'assertion',
                'test_b.py::y': 'vulkan_refusal',
            },
            'skips': ['test_a.py::s'],
            'passed': 10,
            'failed': 2,
            'skipped': 1,
        },
    }


def _fake_qualify(wheel_tag='r7', wheel_name='w.whl', wheel_sha='b' * 64):
    mod = types.ModuleType('qualify')
    mod.WHEEL_TAG = wheel_tag
    mod.WHEEL = wheel_name
    mod.ASSETS = {wheel_name: wheel_sha}
    return mod


class ReadReceiptBoundsTest(unittest.TestCase):
    def test_single_read_sha256_and_json_parity_under_concurrent_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / 'receipt.json'
            v1_bytes = json.dumps({'version': 1, 'ok': True}).encode('utf-8')
            v2_bytes = json.dumps({'version': 2, 'ok': False}).encode('utf-8')
            src.write_bytes(v1_bytes)

            open_calls = []
            real_open = os.open

            def spy_open(path, flags, *args, **kwargs):
                open_calls.append((path, flags))
                fd = real_open(path, flags, *args, **kwargs)
                # Replace the path on disk right after opening so a second open
                # would see different bytes than the first open.
                if os.fspath(path) == str(src):
                    alt = Path(tmp) / 'v2.json'
                    alt.write_bytes(v2_bytes)
                    os.replace(alt, src)
                return fd

            with mock.patch.object(qr.os, 'open', side_effect=spy_open):
                data, digest = qr.read_receipt(src)

            self.assertEqual(len(open_calls), 1)
            flags = open_calls[0][1]
            self.assertTrue(flags & os.O_NONBLOCK)
            self.assertTrue(flags & os.O_CLOEXEC)
            self.assertTrue(flags & os.O_NOFOLLOW)
            self.assertTrue(flags & os.O_NOCTTY)
            self.assertEqual(data, {'version': 1, 'ok': True})
            self.assertEqual(digest, hashlib.sha256(v1_bytes).hexdigest())
            self.assertEqual(src.read_bytes(), v2_bytes)

    def test_refuses_symlink_broken_symlink_directory_and_fifo(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_file = root / 'real.json'
            real_file.write_text('{}', encoding='utf-8')

            sym = root / 'link.json'
            sym.symlink_to(real_file)
            with self.assertRaisesRegex(ValueError, 'symlink'):
                qr.read_receipt(sym)

            broken = root / 'broken.json'
            broken.symlink_to(root / 'missing.json')
            with self.assertRaisesRegex(ValueError, 'symlink'):
                qr.read_receipt(broken)

            sub = root / 'dir.json'
            sub.mkdir()
            with self.assertRaisesRegex(ValueError, 'regular file'):
                qr.read_receipt(sub)

            fifo = root / 'pipe.json'
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, 'regular file'):
                qr.read_receipt(fifo)

    def test_invalid_paths_and_negative_max_bytes_rejected(self):
        with self.assertRaisesRegex(ValueError, 'non-negative'):
            qr._read_regular_bytes('unused', max_bytes=-1)
        with self.assertRaisesRegex(TypeError, 'PathLike'):
            qr._read_regular_bytes(b'bytes-path')
        with self.assertRaisesRegex(ValueError, 'invalid receipt path'):
            qr._read_regular_bytes('')
        with self.assertRaisesRegex(ValueError, 'invalid receipt path'):
            qr._read_regular_bytes('bad\x00path')
        with self.assertRaises(FileNotFoundError):
            qr.read_receipt('/nonexistent-qualification-reference-receipt.json')

    def test_exact_byte_cap_passes_and_plus_one_fails_fast_and_streamed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            exact = root / 'exact.json'
            payload = b'{"k":"1234"}'
            exact.write_bytes(payload)

            with mock.patch.object(qr, '_READ_CHUNK_BYTES', 4):
                data, digest = qr.read_receipt(exact, max_bytes=len(payload))
            self.assertEqual(data, {'k': '1234'})
            self.assertEqual(digest, hashlib.sha256(payload).hexdigest())

            # Fast st_size reject should not call os.read at all.
            with mock.patch.object(qr.os, 'read', side_effect=AssertionError('must not read')):
                with self.assertRaisesRegex(ValueError, 'exceeds'):
                    qr.read_receipt(exact, max_bytes=len(payload) - 1)

            # Streaming limit+1 reject when fstat reports st_size == 0.
            real_fstat = os.fstat

            def zero_size_fstat(fd):
                st = real_fstat(fd)
                return os.stat_result((
                    st.st_mode, st.st_ino, st.st_dev, st.st_nlink,
                    st.st_uid, st.st_gid, 0, st.st_atime, st.st_mtime, st.st_ctime,
                ))

            read_sizes = []
            real_read = os.read

            def spy_read(fd, n):
                read_sizes.append(n)
                return real_read(fd, n)

            with mock.patch.object(qr, '_READ_CHUNK_BYTES', 4), \
                 mock.patch.object(qr.os, 'fstat', side_effect=zero_size_fstat), \
                 mock.patch.object(qr.os, 'read', side_effect=spy_read):
                with self.assertRaisesRegex(ValueError, 'exceeds'):
                    qr.read_receipt(exact, max_bytes=5)
            self.assertEqual(read_sizes, [4, 2])

    def test_utf8_json_depth_nonfinite_and_root_object_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            bad_utf8 = root / 'bad_utf8.json'
            bad_utf8.write_bytes(b'\xff\xfe')
            with self.assertRaises(UnicodeDecodeError):
                qr.read_receipt(bad_utf8)

            bom = root / 'bom.json'
            bom.write_bytes(b'\xef\xbb\xbf{}')
            with self.assertRaises(json.JSONDecodeError):
                qr.read_receipt(bom)

            # Depth 32 passes.
            d32 = root / 'd32.json'
            d32.write_text('{"a":' * 32 + '1' + '}' * 32, encoding='utf-8')
            parsed, _ = qr.read_receipt(d32)
            self.assertIsInstance(parsed, dict)

            # Depth 33 dict and list fail before json.loads.
            d33 = root / 'd33.json'
            d33.write_text('{"a":' * 33 + '1' + '}' * 33, encoding='utf-8')
            with mock.patch.object(qr.json, 'loads', side_effect=AssertionError('must not parse')):
                with self.assertRaisesRegex(ValueError, 'depth exceeds 32'):
                    qr.read_receipt(d33)

            d33_list = root / 'd33_list.json'
            d33_list.write_text('{"a":' + '[' * 32 + '1' + ']' * 32 + '}', encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'depth exceeds 32'):
                qr.read_receipt(d33_list)

            # Very deep nesting does not hit RecursionError.
            deep = root / 'deep.json'
            deep.write_text('[' * 5000 + ']' * 5000, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'depth exceeds 32'):
                qr.read_receipt(deep)

            # Braces inside strings (with escapes) do not count toward depth.
            tricky = root / 'tricky.json'
            tricky.write_text(
                json.dumps({'braces': '{' * 100 + '[' * 100, 'quote': '"{{}}"', 'slash': '\\'}),
                encoding='utf-8',
            )
            parsed_tricky, _ = qr.read_receipt(tricky)
            self.assertEqual(parsed_tricky['slash'], '\\')

            # Escaped backslash immediately before closing quote must still close the string.
            esc_then_deep = root / 'esc_deep.json'
            esc_then_deep.write_text(
                '{"a": "\\\\", "b": ' + '[' * 32 + '1' + ']' * 32 + '}',
                encoding='utf-8',
            )
            with self.assertRaisesRegex(ValueError, 'depth exceeds 32'):
                qr.read_receipt(esc_then_deep)

            # Leading extra closing braces cannot underflow depth to bypass the cap.
            underflow = root / 'underflow.json'
            underflow.write_text('}}}}' + '{' * 33 + '}' * 33, encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'depth exceeds 32'):
                qr.read_receipt(underflow)

            with self.assertRaisesRegex(ValueError, 'positive'):
                qr._check_json_depth('{}', max_depth=0)

            # Non-finite JSON constants and overflowing float literals rejected.
            for raw in ('{"x": NaN}', '{"x": Infinity}', '{"x": -Infinity}',
                        '{"x": 1e500}', '{"x": -1e500}'):
                p = root / 'nonfinite.json'
                p.write_text(raw, encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'non-finite'):
                    qr.read_receipt(p)

            # Non-object JSON roots rejected.
            for raw in ('[]', '"text"', '42', 'true', 'null'):
                p = root / 'nonobj.json'
                p.write_text(raw, encoding='utf-8')
                with self.assertRaisesRegex(ValueError, 'must be an object'):
                    qr.read_receipt(p)


class WriteJsonAtomicTest(unittest.TestCase):
    def test_allow_nan_false_fails_before_touching_disk(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'ref.json'
            out.write_text('{"keep": true}\n', encoding='utf-8')
            for bad in (float('nan'), float('inf'), float('-inf')):
                with mock.patch.object(qr.os, 'open', side_effect=AssertionError('touched disk')):
                    with self.assertRaises(ValueError):
                        qr.write_json_atomic(out, {'bad': bad})
            self.assertEqual(out.read_text(encoding='utf-8'), '{"keep": true}\n')
            self.assertEqual(os.listdir(tmp), ['ref.json'])

    def test_invalid_output_paths_rejected_before_touching_disk(self):
        with self.assertRaisesRegex(TypeError, 'PathLike'):
            qr.write_json_atomic(b'out.json', {'a': 1})
        for bad in ('', 'bad\x00.json', '/', '.', '..', '/tmp/dir/', '/tmp/dir/.', '/tmp/dir/..'):
            with mock.patch.object(qr.os, 'open', side_effect=AssertionError('touched disk')):
                with self.assertRaisesRegex(ValueError, 'regular file'):
                    qr.write_json_atomic(bad, {'a': 1})

    def test_refuses_symlink_dangling_symlink_directory_and_fifo_targets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            real_target = root / 'real.json'
            real_target.write_text('{"original": 1}\n', encoding='utf-8')

            sym = root / 'sym.json'
            sym.symlink_to(real_target)
            with self.assertRaisesRegex(ValueError, 'regular file'):
                qr.write_json_atomic(sym, {'new': 2})
            self.assertTrue(sym.is_symlink())
            self.assertEqual(real_target.read_text(encoding='utf-8'), '{"original": 1}\n')

            dangling = root / 'dangling.json'
            dangling.symlink_to(root / 'never-created.json')
            with self.assertRaisesRegex(ValueError, 'regular file'):
                qr.write_json_atomic(dangling, {'new': 2})
            self.assertTrue(dangling.is_symlink())
            self.assertFalse((root / 'never-created.json').exists())

            subdir = root / 'subdir'
            subdir.mkdir()
            with self.assertRaisesRegex(ValueError, 'regular file'):
                qr.write_json_atomic(subdir, {'new': 2})

            fifo = root / 'out.fifo'
            os.mkfifo(fifo)
            with self.assertRaisesRegex(ValueError, 'regular file'):
                qr.write_json_atomic(fifo, {'new': 2})

            # No leftover temp files.
            self.assertEqual(
                sorted(os.listdir(root)),
                ['dangling.json', 'out.fifo', 'real.json', 'subdir', 'sym.json'],
            )

    def test_mode_creation_preservation_and_special_bit_masking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fresh = root / 'fresh.json'
            qr.write_json_atomic(fresh, {'b': 1, 'a': 2})
            self.assertEqual(stat.S_IMODE(fresh.stat().st_mode), 0o600)
            self.assertEqual(fresh.read_text(encoding='utf-8'), '{\n  "a": 2,\n  "b": 1\n}\n')

            os.chmod(fresh, 0o644)
            qr.write_json_atomic(fresh, {'c': 3})
            self.assertEqual(stat.S_IMODE(fresh.stat().st_mode), 0o644)

            os.chmod(fresh, 0o640)
            qr.write_json_atomic(fresh, {'d': 4})
            self.assertEqual(stat.S_IMODE(fresh.stat().st_mode), 0o640)

            # Special bits (setuid/setgid/sticky) must be masked off before fchmod.
            real_lstat = os.lstat
            fchmod_modes = []
            real_fchmod = os.fchmod

            def fake_lstat(path, *, dir_fd=None):
                st = real_lstat(path, dir_fd=dir_fd)
                return os.stat_result((
                    stat.S_IFREG | 0o4755, st.st_ino, st.st_dev, st.st_nlink,
                    st.st_uid, st.st_gid, st.st_size, st.st_atime, st.st_mtime, st.st_ctime,
                ))

            def spy_fchmod(fd, mode):
                fchmod_modes.append(mode)
                return real_fchmod(fd, mode)

            with mock.patch.object(qr.os, 'lstat', side_effect=fake_lstat), \
                 mock.patch.object(qr.os, 'fchmod', side_effect=spy_fchmod):
                qr.write_json_atomic(fresh, {'e': 5})
            self.assertEqual(fchmod_modes, [0o755])

    def test_dir_fd_pinning_close_before_replace_short_writes_and_relative_name(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / ('x' * 200 + '.json')
            events = []
            real_open = os.open
            real_write = os.write
            real_fsync = os.fsync
            real_close = os.close
            real_replace = os.replace
            dir_fd_seen = []
            tmp_fd_seen = []

            def spy_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if kwargs.get('dir_fd') is None:
                    self.assertTrue(flags & os.O_DIRECTORY)
                    self.assertTrue(flags & os.O_CLOEXEC)
                    dir_fd_seen.append(fd)
                    events.append(('open_dir', fd))
                else:
                    self.assertTrue(flags & os.O_CREAT)
                    self.assertTrue(flags & os.O_EXCL)
                    self.assertTrue(flags & os.O_NOFOLLOW)
                    self.assertTrue(flags & os.O_CLOEXEC)
                    self.assertEqual(kwargs['dir_fd'], dir_fd_seen[0])
                    tmp_fd_seen.append(fd)
                    events.append(('open_tmp', fd))
                return fd

            def short_write(fd, buf):
                return real_write(fd, buf[:7])

            def spy_fsync(fd):
                events.append(('fsync', fd))
                return real_fsync(fd)

            def spy_close(fd):
                events.append(('close', fd))
                return real_close(fd)

            def spy_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
                self.assertEqual(src_dir_fd, dir_fd_seen[0])
                self.assertEqual(dst_dir_fd, dir_fd_seen[0])
                events.append(('replace', src_dir_fd, dst_dir_fd))
                return real_replace(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)

            with mock.patch.object(qr.os, 'open', side_effect=spy_open), \
                 mock.patch.object(qr.os, 'write', side_effect=short_write), \
                 mock.patch.object(qr.os, 'fsync', side_effect=spy_fsync), \
                 mock.patch.object(qr.os, 'close', side_effect=spy_close), \
                 mock.patch.object(qr.os, 'replace', side_effect=spy_replace):
                qr.write_json_atomic(out, {'long': list(range(20))})

            self.assertEqual(json.loads(out.read_text(encoding='utf-8')), {'long': list(range(20))})
            dir_fd = dir_fd_seen[0]
            tmp_fd = tmp_fd_seen[0]
            self.assertEqual(
                events,
                [
                    ('open_dir', dir_fd),
                    ('open_tmp', tmp_fd),
                    ('fsync', tmp_fd),
                    ('close', tmp_fd),
                    ('replace', dir_fd, dir_fd),
                    ('fsync', dir_fd),
                    ('close', dir_fd),
                ],
            )
            self.assertEqual(os.listdir(root), [out.name])

            # Relative filename in cwd uses Path('.') as parent.
            old_cwd = os.getcwd()
            try:
                os.chdir(root)
                qr.write_json_atomic('relative.json', {'rel': True})
            finally:
                os.chdir(old_cwd)
            self.assertEqual(json.loads((root / 'relative.json').read_text(encoding='utf-8')), {'rel': True})

            # Long multibyte UTF-8 filename (<=255 bytes) stays within NAME_MAX when staging.
            mb_out = root / ('\U00010000' * 62 + '.json')
            qr.write_json_atomic(mb_out, {'mb': True})
            self.assertEqual(json.loads(mb_out.read_text(encoding='utf-8')), {'mb': True})

    def test_tmp_collision_retry_and_exhaustion(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'ref.json'
            real_open = os.open
            tmp_attempts = 0

            def collide_once(path, flags, *args, **kwargs):
                nonlocal tmp_attempts
                if kwargs.get('dir_fd') is not None:
                    tmp_attempts += 1
                    if tmp_attempts == 1:
                        raise FileExistsError(errno.EEXIST, 'exists', path)
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(qr.os, 'open', side_effect=collide_once):
                qr.write_json_atomic(out, {'ok': 1})
            self.assertEqual(tmp_attempts, 2)

            def always_collide(path, flags, *args, **kwargs):
                if kwargs.get('dir_fd') is not None:
                    raise FileExistsError(errno.EEXIST, 'exists', path)
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(qr.os, 'open', side_effect=always_collide):
                with self.assertRaises(FileExistsError):
                    qr.write_json_atomic(out, {'ok': 2})
            self.assertEqual(json.loads(out.read_text(encoding='utf-8')), {'ok': 1})

    def test_atomic_preservation_and_cleanup_without_masking_on_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'ref.json'
            original = '{"preserved": true}\n'
            out.write_text(original, encoding='utf-8')

            # 1) Write returns 0 bytes.
            with mock.patch.object(qr.os, 'write', return_value=0):
                with self.assertRaisesRegex(OSError, '0 bytes'):
                    qr.write_json_atomic(out, {'new': 1})
            self.assertEqual(out.read_text(encoding='utf-8'), original)
            self.assertEqual(os.listdir(root), ['ref.json'])

            # 2) Write fails with ENOSPC and cleanup unlink also fails -> original ENOSPC preserved.
            with mock.patch.object(qr.os, 'write', side_effect=OSError(errno.ENOSPC, 'no space')), \
                 mock.patch.object(qr.os, 'unlink', side_effect=OSError(errno.EIO, 'unlink failed')):
                with self.assertRaises(OSError) as cm:
                    qr.write_json_atomic(out, {'new': 1})
            self.assertEqual(cm.exception.errno, errno.ENOSPC)
            self.assertEqual(out.read_text(encoding='utf-8'), original)
            # Clean up the temp file left because unlink was mocked to fail.
            for entry in os.listdir(root):
                if entry != 'ref.json':
                    (root / entry).unlink()

            # 3) os.close(tmp_fd) raises -> not double-closed, temp unlinked, original error preserved.
            real_close = os.close
            closed_fds = []

            def fail_first_close(fd):
                closed_fds.append(fd)
                real_close(fd)
                if len(closed_fds) == 1:
                    raise OSError(errno.EIO, 'close error')

            with mock.patch.object(qr.os, 'close', side_effect=fail_first_close):
                with self.assertRaises(OSError) as cm:
                    qr.write_json_atomic(out, {'new': 1})
            self.assertEqual(cm.exception.errno, errno.EIO)
            self.assertEqual(len(closed_fds), 2)
            self.assertNotEqual(closed_fds[0], closed_fds[1])
            self.assertEqual(out.read_text(encoding='utf-8'), original)
            self.assertEqual(os.listdir(root), ['ref.json'])

            # 4) os.replace fails -> original preserved and temp unlinked.
            with mock.patch.object(qr.os, 'replace', side_effect=OSError(errno.EXDEV, 'cross-dev')):
                with self.assertRaises(OSError) as cm:
                    qr.write_json_atomic(out, {'new': 1})
            self.assertEqual(cm.exception.errno, errno.EXDEV)
            self.assertEqual(out.read_text(encoding='utf-8'), original)
            self.assertEqual(os.listdir(root), ['ref.json'])

            # 5) Cleanup close(tmp_fd) failure does not mask write failure.
            real_open = os.open
            dir_fds = set()

            def track_open(path, flags, *args, **kwargs):
                fd = real_open(path, flags, *args, **kwargs)
                if kwargs.get('dir_fd') is None:
                    dir_fds.add(fd)
                return fd

            def fail_tmp_close(fd):
                real_close(fd)
                if fd not in dir_fds:
                    raise OSError(errno.EIO, 'cleanup close failed')

            with mock.patch.object(qr.os, 'open', side_effect=track_open), \
                 mock.patch.object(qr.os, 'write', side_effect=OSError(errno.ENOSPC, 'disk full')), \
                 mock.patch.object(qr.os, 'close', side_effect=fail_tmp_close):
                with self.assertRaises(OSError) as cm:
                    qr.write_json_atomic(out, {'new': 1})
            self.assertEqual(cm.exception.errno, errno.ENOSPC)
            self.assertEqual(os.listdir(root), ['ref.json'])

            # 6) Cleanup close(dir_fd) failure during an active error does not mask original error.
            def fail_dir_close(fd):
                real_close(fd)
                if fd in dir_fds:
                    raise OSError(errno.EIO, 'dir close failed')

            dir_fds.clear()
            with mock.patch.object(qr.os, 'open', side_effect=track_open), \
                 mock.patch.object(qr.os, 'write', side_effect=OSError(errno.ENOSPC, 'disk full')), \
                 mock.patch.object(qr.os, 'close', side_effect=fail_dir_close):
                with self.assertRaises(OSError) as cm:
                    qr.write_json_atomic(out, {'new': 1})
            self.assertEqual(cm.exception.errno, errno.ENOSPC)
            self.assertEqual(os.listdir(root), ['ref.json'])

    def test_dir_fsync_unsupported_errno_suppressed_and_eio_raised_without_unlink(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'ref.json'
            real_fsync = os.fsync
            calls = []

            def fail_dir_fsync_einval(fd):
                calls.append(fd)
                if len(calls) == 2:
                    raise OSError(errno.EINVAL, 'not supported')
                return real_fsync(fd)

            with mock.patch.object(qr.os, 'fsync', side_effect=fail_dir_fsync_einval):
                qr.write_json_atomic(out, {'v': 1})
            self.assertEqual(json.loads(out.read_text(encoding='utf-8')), {'v': 1})

            calls.clear()

            def fail_dir_fsync_eio(fd):
                calls.append(fd)
                if len(calls) == 2:
                    raise OSError(errno.EIO, 'io error')
                return real_fsync(fd)

            with mock.patch.object(qr.os, 'fsync', side_effect=fail_dir_fsync_eio), \
                 mock.patch.object(qr.os, 'unlink', side_effect=AssertionError('must not unlink after replace')):
                with self.assertRaises(OSError) as cm:
                    qr.write_json_atomic(out, {'v': 2})
            self.assertEqual(cm.exception.errno, errno.EIO)


class CliMainTest(unittest.TestCase):
    def test_missing_extra_empty_and_help_cli_args(self):
        for bad_argv in ([], ['a', 'b'], ['']):
            with self.assertRaises(SystemExit) as cm:
                qr.main(bad_argv)
            self.assertIn('usage:', str(cm.exception))

        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = qr.main(['--help'])
        self.assertEqual(rc, 0)
        self.assertIn('usage:', buf.getvalue())

        # argv=None reads sys.argv[1:].
        with mock.patch.object(qr.sys, 'argv', ['qualification_reference.py']):
            with self.assertRaises(SystemExit) as cm:
                qr.main()
        self.assertIn('usage:', str(cm.exception))

        # Subprocess with missing argument exits cleanly without IndexError/traceback.
        proc = subprocess.run(
            [sys.executable, str(KIT_DIR / 'qualification_reference.py')],
            capture_output=True, text=True, timeout=15,
        )
        self.assertEqual(proc.returncode, 1)
        self.assertIn('usage:', proc.stderr)
        self.assertNotIn('Traceback', proc.stderr)
        self.assertNotIn('IndexError', proc.stderr)

    def test_main_converts_read_json_validation_and_write_errors_to_system_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root / 'out.json'
            fake_q = _fake_qualify()

            # Missing receipt.
            with mock.patch.dict(sys.modules, {'qualify': fake_q}):
                with self.assertRaises(SystemExit) as cm:
                    qr.main([str(root / 'missing.json')], out_path=out)
            self.assertTrue(str(cm.exception).startswith('error:'))

            # Malformed receipt structure (AttributeError / KeyError inside reference_from_receipt).
            bad_struct = root / 'bad_struct.json'
            bad_struct.write_text('{"wheel": null}', encoding='utf-8')
            with mock.patch.dict(sys.modules, {'qualify': fake_q}):
                with self.assertRaises(SystemExit) as cm:
                    qr.main([str(bad_struct)], out_path=out)
            self.assertTrue(str(cm.exception).startswith('error:'))

            # Symlink target refused without printing stdout.
            valid = root / 'valid.json'
            valid.write_text(json.dumps(_sample_receipt()), encoding='utf-8')
            sym_out = root / 'sym_out.json'
            sym_out.symlink_to(root / 'other.json')
            buf = io.StringIO()
            with mock.patch.dict(sys.modules, {'qualify': fake_q}), \
                 contextlib.redirect_stdout(buf):
                with self.assertRaises(SystemExit) as cm:
                    qr.main([str(valid)], out_path=sym_out)
            self.assertIn('regular file', str(cm.exception))
            self.assertEqual(buf.getvalue(), '')

            # Subprocess with nonexistent receipt emits clean error line, no traceback.
            proc = subprocess.run(
                [sys.executable, str(KIT_DIR / 'qualification_reference.py'), str(root / 'missing.json')],
                capture_output=True, text=True, timeout=15,
            )
            self.assertEqual(proc.returncode, 1)
            self.assertIn('error:', proc.stderr)
            self.assertNotIn('Traceback', proc.stderr)

    def test_main_happy_path_and_repo_r7_receipt_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / 'receipt.json'
            raw = json.dumps(_sample_receipt()).encode('utf-8')
            src.write_bytes(raw)
            out = root / 'm1-max-reference.json'
            buf = io.StringIO()

            with mock.patch.dict(sys.modules, {'qualify': _fake_qualify()}), \
                 contextlib.redirect_stdout(buf):
                rc = qr.main([str(src)], out_path=out)

            self.assertEqual(rc, 0)
            self.assertEqual(
                buf.getvalue().strip(),
                f"{out}: {{'failed': 2, 'passed': 10, 'skipped': 1}}",
            )
            written = json.loads(out.read_text(encoding='utf-8'))
            self.assertEqual(written['capture_sha256'], hashlib.sha256(raw).hexdigest())
            self.assertEqual(written['release'], 'r7')

            # End-to-end parity against the committed r7 receipt and reference.
            r7_receipt = REPO_ROOT / 'receipts/2026-11-22-qualification-r7/m1-max-r7-linux.json'
            r7_ref = KIT_DIR / 'm1-max-reference.json'
            if r7_receipt.is_file() and r7_ref.is_file():
                r7_out = root / 'r7-rebuilt.json'
                r7_buf = io.StringIO()
                with contextlib.redirect_stdout(r7_buf):
                    rc = qr.main([str(r7_receipt)], out_path=r7_out)
                self.assertEqual(rc, 0)
                self.assertEqual(r7_out.read_bytes(), r7_ref.read_bytes())


if __name__ == '__main__':
    unittest.main()
