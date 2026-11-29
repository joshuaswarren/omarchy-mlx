"""Hardening and bounds regression tests for scripts/patch-mlx-lm-gdn-raw-repeat.py."""

import contextlib
import errno
import importlib.util
import io
import os
import pathlib
import stat
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parents[1]
PATCHER_PATH = REPO / "scripts" / "patch-mlx-lm-gdn-raw-repeat.py"

FRESH = (
    "from functools import partial\n\n"
    "import mlx.core as mx\n\n\n"
    "def gated_delta_update(q, k, v, g, beta, state, mask, use_kernel):\n"
    "    if not use_kernel or mx.default_device() != mx.gpu:\n"
    "        return gated_delta_ops(q, k, v, g, beta, state, mask)\n"
    "    return None\n"
)

OLD_DEFAULT_ON = (
    "from functools import partial\n"
    "import os\n\n"
    "def gated_delta_update(q, k, v, g, beta, state, mask, use_kernel):\n"
    "    # MLX_OMARCHY_GDN_RAW_REPEAT (default ON; set to 0 to opt out).\n"
    "    if (\n"
    '        os.environ.get("MLX_OMARCHY_GDN_RAW_REPEAT", "1") != "0"\n'
    "        and use_kernel\n"
    "    ):\n"
    "        q = mx.repeat(q, v.shape[-2] // q.shape[-2], -2)\n"
    "    if not use_kernel or mx.default_device() != mx.gpu:\n"
    "        return gated_delta_ops(q, k, v, g, beta, state, mask)\n"
)


def load_patcher_module():
    spec = importlib.util.spec_from_file_location("patch_gdn_raw_repeat", PATCHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def make_models_dir(venv_root: pathlib.Path, py_ver: str = "python3.14") -> pathlib.Path:
    models = venv_root / "lib" / py_ver / "site-packages" / "mlx_lm" / "models"
    models.mkdir(parents=True, exist_ok=True)
    return models


def run_cli(*args: str, cwd: pathlib.Path | None = None, timeout: float = 5.0):
    return subprocess.run(
        [sys.executable, "-W", "error::ResourceWarning", str(PATCHER_PATH), *args],
        cwd=str(cwd) if cwd is not None else None,
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


def open_fd_count() -> int | None:
    proc_fd = pathlib.Path("/proc/self/fd")
    if proc_fd.is_dir():
        return len(os.listdir(proc_fd))
    return None


class GdnRawRepeatPatcherBoundsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.mod = load_patcher_module()

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.root = pathlib.Path(self._td.name)

    def test_import_has_no_cli_side_effects(self):
        with mock.patch.object(sys, "argv", ["patch-mlx-lm-gdn-raw-repeat.py", "/nonexistent/path"]):
            mod = load_patcher_module()
        self.assertTrue(callable(mod.main))
        self.assertTrue(callable(mod.patch_gated_delta))
        self.assertTrue(callable(mod.patch_file))

    def test_glob_metacharacter_venv_paths_do_not_expand(self):
        # Create a sibling venv1 that an unescaped glob "venv[1]" would match.
        decoy = self.root / "venv1"
        decoy_target = make_models_dir(decoy) / "gated_delta.py"
        decoy_target.write_text(FRESH, encoding="utf-8")

        for name in ("venv[1]", "venv*star", "venv?q"):
            with self.subTest(name=name):
                venv = self.root / name
                target = make_models_dir(venv) / "gated_delta.py"
                target.write_text(FRESH, encoding="utf-8")
                first = run_cli(str(venv))
                self.assertEqual(first.returncode, 0, first.stderr)
                self.assertIn("patched:", first.stdout)
                self.assertEqual(first.stderr, "")
                second = run_cli(str(venv))
                self.assertEqual(second.returncode, 0, second.stderr)
                self.assertIn("already patched:", second.stdout)
                self.assertEqual(second.stderr, "")
                self.assertEqual(decoy_target.read_text(encoding="utf-8"), FRESH)

    def test_deterministic_sorted_python3_selection_and_symlink_skip(self):
        venv = self.root / "multi"
        # Create 3.14 first to catch insertion-order or unsorted filesystem selection.
        m314 = make_models_dir(venv, "python3.14")
        t314 = m314 / "gated_delta.py"
        t314.write_text(FRESH, encoding="utf-8")

        m311 = make_models_dir(venv, "python3.11")
        t311 = m311 / "gated_delta.py"
        t311.write_text(FRESH, encoding="utf-8")

        # Symlink "python3" sorts before "python3.11" and must be skipped, not followed.
        (venv / "lib" / "python3").symlink_to(venv / "lib" / "python3.14")

        selected = self.mod.find_models_dir(str(venv))
        self.assertEqual(selected, str(m311))

        # Remove models from 3.11 so discovery skips empty 3.11 and picks real 3.14.
        t311.unlink()
        m311.rmdir()
        selected2 = self.mod.find_models_dir(str(venv))
        self.assertEqual(selected2, str(m314))

    def test_trailing_slash_root_empty_and_nul_venv_paths(self):
        venv = self.root / "trailing"
        target = make_models_dir(venv) / "gated_delta.py"
        target.write_text(FRESH, encoding="utf-8")
        res = run_cli(str(venv) + "///")
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("patched:", res.stdout)
        self.assertNotIn("///", res.stdout)

        for bad in ("", "a\x00b"):
            with self.subTest(bad=bad):
                with self.assertRaises(SystemExit) as cm:
                    self.mod.find_models_dir(bad)
                self.assertIn("invalid venv path", str(cm.exception))

        # Root "/" and "///" open "/" directly (never "" or "//lib") and exit cleanly.
        for root_arg in ("/", "///"):
            seen = []
            real_open = os.open

            def spy_open(path, flags, *args, **kwargs):
                seen.append((path, flags, kwargs.get("dir_fd")))
                return real_open(path, flags, *args, **kwargs)

            with mock.patch.object(os, "open", side_effect=spy_open):
                with self.assertRaises(SystemExit) as cm:
                    self.mod.find_models_dir(root_arg)
            self.assertEqual(seen[0][0], "/")
            self.assertTrue(seen[0][1] & os.O_NONBLOCK)
            self.assertTrue(seen[0][1] & os.O_DIRECTORY)
            self.assertNotIn("//lib", str(cm.exception))

    def test_symlink_components_in_venv_tree_are_refused(self):
        outside = self.root / "outside_models"
        outside.mkdir()
        victim = outside / "gated_delta.py"
        victim.write_text(FRESH, encoding="utf-8")

        # 1. Symlink at lib/
        v_lib = self.root / "sym_lib"
        v_lib.mkdir()
        real_lib = self.root / "real_lib"
        (make_models_dir(real_lib) / "gated_delta.py").write_text(FRESH, encoding="utf-8")
        (v_lib / "lib").symlink_to(real_lib / "lib")
        res = run_cli(str(v_lib))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("symlink", res.stderr.lower())

        # 2. Symlink at models/
        v_models = self.root / "sym_models"
        pkg = v_models / "lib" / "python3.14" / "site-packages" / "mlx_lm"
        pkg.mkdir(parents=True)
        (pkg / "models").symlink_to(outside)
        res = run_cli(str(v_models))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("symlink", res.stderr.lower())
        self.assertEqual(victim.read_text(encoding="utf-8"), FRESH)

        # 3. Symlink at gated_delta.py (live, already-patched read-only, and dangling)
        v_file = self.root / "sym_file"
        models = make_models_dir(v_file)
        (models / "gated_delta.py").symlink_to(victim)
        with self.assertRaises(SystemExit) as cm:
            self.mod.read_regular_utf8(models / "gated_delta.py")
        self.assertIn("symlink", str(cm.exception).lower())
        res = run_cli(str(v_file))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("symlink", res.stderr.lower())
        self.assertEqual(victim.read_text(encoding="utf-8"), FRESH)

        # Even if the symlink target already contains the marker, read must refuse it.
        patched_victim = outside / "already.py"
        patched_victim.write_text("# MLX_OMARCHY_GDN_RAW_REPEAT\n", encoding="utf-8")
        (models / "gated_delta.py").unlink()
        (models / "gated_delta.py").symlink_to(patched_victim)
        res = run_cli(str(v_file))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("symlink", res.stderr.lower())

        dangling_target = self.root / "never_created.py"
        (models / "gated_delta.py").unlink()
        (models / "gated_delta.py").symlink_to(dangling_target)
        res = run_cli(str(v_file))
        self.assertNotEqual(res.returncode, 0)
        self.assertFalse(dangling_target.exists())

    def test_fifo_directory_and_missing_targets_fail_fast_without_blocking(self):
        # FIFO at gated_delta.py
        v_fifo = self.root / "fifo_target"
        models = make_models_dir(v_fifo)
        os.mkfifo(models / "gated_delta.py")
        res = run_cli(str(v_fifo), timeout=3.0)
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("not a regular file", res.stderr)

        # FIFO passed as venv path itself
        fifo_venv = self.root / "fifo_venv"
        os.mkfifo(fifo_venv)
        res = run_cli(str(fifo_venv), timeout=3.0)
        self.assertNotEqual(res.returncode, 0)

        # Directory at gated_delta.py
        v_dir = self.root / "dir_target"
        (make_models_dir(v_dir) / "gated_delta.py").mkdir()
        res = run_cli(str(v_dir))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("not a regular file", res.stderr)

        # Missing gated_delta.py
        v_miss = self.root / "missing_target"
        make_models_dir(v_miss)
        res = run_cli(str(v_miss))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("missing file", res.stderr)

        # Trailing slash on symlinked directory refused before calling os.open
        real_dir = self.root / "real_dir"
        real_dir.mkdir()
        link_dir = self.root / "link_dir"
        link_dir.symlink_to(real_dir)
        with mock.patch.object(os, "open", side_effect=AssertionError("must not open")):
            with self.assertRaises(SystemExit) as cm:
                self.mod.read_regular_utf8(str(link_dir) + "/")
        self.assertIn("not a regular file", str(cm.exception))

    def test_size_cap_enforced_by_fstat_and_streaming_loop(self):
        sample = self.root / "bounded.py"
        sample.write_bytes(b"a" * 64)
        self.assertEqual(self.mod.read_regular_utf8(sample, max_bytes=64), "a" * 64)

        # fstat fast-fail must reject oversize files before calling os.read.
        with mock.patch.object(os, "read", side_effect=AssertionError("must not read")):
            with self.assertRaises(SystemExit) as cm:
                self.mod.read_regular_utf8(sample, max_bytes=63)
        self.assertIn("byte limit", str(cm.exception))

        # Force st_size=0 to prove the chunked read loop enforces the cap too.
        real_fstat = os.fstat

        def zero_size_fstat(fd):
            st = real_fstat(fd)
            fields = list(st)
            fields[stat.ST_SIZE] = 0
            return os.stat_result(fields)

        with mock.patch.object(os, "fstat", side_effect=zero_size_fstat):
            with self.assertRaises(SystemExit) as cm:
                self.mod.read_regular_utf8(sample, max_bytes=63)
            self.assertIn("byte limit", str(cm.exception))

        # CLI-level > MAX_SOURCE_BYTES check (sparse file so it uses almost zero disk).
        v_big = self.root / "oversize"
        big_file = make_models_dir(v_big) / "gated_delta.py"
        with open(big_file, "wb") as f:
            f.truncate(self.mod.MAX_SOURCE_BYTES + 1)
        res = run_cli(str(v_big))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("byte limit", res.stderr)

    def test_invalid_utf8_fails_cleanly_without_traceback(self):
        venv = self.root / "bad_utf8"
        target = make_models_dir(venv) / "gated_delta.py"
        target.write_bytes(b"\xff\xfe\x00invalid")
        res = run_cli(str(venv))
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("invalid UTF-8", res.stderr)
        self.assertNotIn("Traceback", res.stderr)

    def test_atomic_write_short_writes_and_mode_preservation(self):
        venv = self.root / "modes"
        models = make_models_dir(venv)
        target = models / "gated_delta.py"
        target.write_text(FRESH, encoding="utf-8")
        os.chmod(target, 0o640)

        real_write = os.write

        def short_write(fd, data):
            return real_write(fd, bytes(data)[:7])

        buf = io.StringIO()
        with mock.patch.object(os, "write", side_effect=short_write):
            with contextlib.redirect_stdout(buf):
                self.mod.patch_gated_delta(str(venv))

        self.assertIn("patched:", buf.getvalue())
        self.assertEqual(stat.S_IMODE(os.lstat(target).st_mode), 0o640)
        self.assertEqual(os.listdir(models), ["gated_delta.py"])
        self.assertIn("MLX_OMARCHY_GDN_RAW_REPEAT", target.read_text(encoding="utf-8"))

        # Special mode bits (setuid/setgid/sticky) are preserved intact and fchown runs before fchmod.
        d = self.root / "special_mode"
        d.mkdir()
        special_target = d / "file.py"
        special_target.write_text("before\n", encoding="utf-8")
        dir_fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, dir_fd)
        real_lstat = os.lstat
        real_fchmod = os.fchmod
        call_order = []

        def fake_lstat(name, *, dir_fd=None):
            st = real_lstat(name, dir_fd=dir_fd)
            fields = list(st)
            fields[stat.ST_MODE] = stat.S_IFREG | 0o1640
            return os.stat_result(fields)

        def spy_fchown(fd, uid, gid):
            call_order.append(("fchown", uid, gid))
            raise PermissionError(errno.EPERM, "not permitted")

        def spy_fchmod(fd, mode):
            call_order.append(("fchmod", mode))
            return real_fchmod(fd, mode & 0o777)

        with (
            mock.patch.object(os, "lstat", side_effect=fake_lstat),
            mock.patch.object(os, "fchown", side_effect=spy_fchown),
            mock.patch.object(os, "fchmod", side_effect=spy_fchmod),
        ):
            self.mod.write_atomic_utf8("file.py", "after\n", dir_fd=dir_fd)

        self.assertEqual(special_target.read_text(encoding="utf-8"), "after\n")
        self.assertEqual([c[0] for c in call_order], ["fchown", "fchmod"])
        self.assertEqual(call_order[1][1], 0o1640)

        # Long multi-byte filename truncates by UTF-8 bytes so temp name stays within NAME_MAX.
        mb_name = "é" * 120  # 240 UTF-8 bytes
        self.mod.write_atomic_utf8(mb_name, "ok\n", dir_fd=dir_fd)
        self.assertEqual((d / mb_name).read_text(encoding="utf-8"), "ok\n")

    def test_atomic_write_preserves_target_and_cleans_temp_on_errors(self):
        for stage in ("write", "zero_write", "fsync", "replace"):
            with self.subTest(stage=stage):
                venv = self.root / f"err_{stage}"
                models = make_models_dir(venv)
                target = models / "gated_delta.py"
                target.write_text(FRESH, encoding="utf-8")
                before_ino = os.lstat(target).st_ino

                if stage == "write":
                    real_write = os.write
                    calls = {"n": 0}

                    def failing_write(fd, data):
                        calls["n"] += 1
                        if calls["n"] == 1:
                            return real_write(fd, bytes(data)[:5])
                        raise OSError(errno.ENOSPC, "No space left on device")

                    patcher = mock.patch.object(os, "write", side_effect=failing_write)
                elif stage == "zero_write":
                    patcher = mock.patch.object(os, "write", return_value=0)
                elif stage == "fsync":
                    patcher = mock.patch.object(
                        os, "fsync", side_effect=OSError(errno.EIO, "fsync failed")
                    )
                else:
                    patcher = mock.patch.object(
                        os, "replace", side_effect=OSError(errno.EACCES, "replace denied")
                    )

                with patcher:
                    with self.assertRaises(SystemExit) as cm:
                        self.mod.patch_gated_delta(str(venv))
                self.assertIn("cannot write", str(cm.exception))
                self.assertEqual(target.read_text(encoding="utf-8"), FRESH)
                self.assertEqual(os.lstat(target).st_ino, before_ino)
                self.assertEqual(os.listdir(models), ["gated_delta.py"])

    def test_atomic_write_non_oserror_not_masked_by_unlink_error(self):
        d = self.root / "nomask"
        d.mkdir()
        target = d / "file.py"
        target.write_text("orig\n", encoding="utf-8")
        dir_fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, dir_fd)

        with (
            mock.patch.object(os, "write", side_effect=RuntimeError("boom")),
            mock.patch.object(os, "unlink", side_effect=OSError(errno.EPERM, "nope")),
        ):
            with self.assertRaisesRegex(RuntimeError, "boom"):
                self.mod.write_atomic_utf8("file.py", "new\n", dir_fd=dir_fd)
        self.assertEqual(target.read_text(encoding="utf-8"), "orig\n")

    def test_atomic_write_refuses_non_regular_targets_and_tolerates_dir_fsync_einval(self):
        d = self.root / "writer_guards"
        d.mkdir()
        dir_fd = os.open(d, os.O_RDONLY | os.O_DIRECTORY)
        self.addCleanup(os.close, dir_fd)

        victim = self.root / "writer_victim.py"
        victim.write_text("safe\n", encoding="utf-8")
        (d / "sym.py").symlink_to(victim)
        (d / "subdir").mkdir()
        os.mkfifo(d / "pipe.py")

        for name, expected in (
            ("sym.py", "symlink"),
            ("subdir", "directory"),
            ("pipe.py", "non-regular"),
            ("../escape.py", "invalid target filename"),
        ):
            with self.subTest(name=name):
                with self.assertRaises(SystemExit) as cm:
                    self.mod.write_atomic_utf8(name, "x\n", dir_fd=dir_fd)
                self.assertIn(expected, str(cm.exception))

        self.assertEqual(victim.read_text(encoding="utf-8"), "safe\n")
        self.assertEqual(sorted(os.listdir(d)), ["pipe.py", "subdir", "sym.py"])

        # dir_fd fsync EINVAL after os.replace does not fail or drop the file.
        real_fsync = os.fsync

        def fsync_dir_einval(fd):
            if fd == dir_fd:
                raise OSError(errno.EINVAL, "not supported")
            return real_fsync(fd)

        with mock.patch.object(os, "fsync", side_effect=fsync_dir_einval):
            self.mod.write_atomic_utf8("ok.py", "hello\n", dir_fd=dir_fd)
        self.assertEqual((d / "ok.py").read_text(encoding="utf-8"), "hello\n")

    def test_patch_file_hardening_and_idempotence(self):
        p = self.root / "unit.py"
        p.write_text("alpha = 1\n", encoding="utf-8")
        os.chmod(p, 0o600)

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.mod.patch_file(str(p), "alpha = 1", "alpha = 2 # MARK", "# MARK")
            self.mod.patch_file(str(p), "alpha = 1", "alpha = 2 # MARK", "# MARK")
        self.assertIn("patched:", out.getvalue())
        self.assertIn("already patched:", out.getvalue())
        self.assertEqual(p.read_text(encoding="utf-8"), "alpha = 2 # MARK\n")
        self.assertEqual(stat.S_IMODE(os.lstat(p).st_mode), 0o600)

        # Unrecognized content refused cleanly.
        with self.assertRaises(SystemExit) as cm:
            self.mod.patch_file(str(p), "missing", "new", "# OTHER")
        self.assertIn("refusing to patch", str(cm.exception))

        # Symlink and FIFO refused without modifying or blocking.
        sym = self.root / "unit_sym.py"
        sym.symlink_to(p)
        with self.assertRaises(SystemExit) as cm:
            self.mod.patch_file(str(sym), "alpha = 2", "alpha = 3", "# OTHER")
        self.assertIn("symlink", str(cm.exception))

        fifo = self.root / "unit_fifo.py"
        os.mkfifo(fifo)
        with self.assertRaises(SystemExit) as cm:
            self.mod.patch_file(str(fifo), "a", "b", "c")
        self.assertIn("not a regular file", str(cm.exception))

    def test_migration_default_cwd_extra_args_and_zero_fd_leaks(self):
        venv = self.root / "migrate_cwd"
        target = make_models_dir(venv) / "gated_delta.py"
        target.write_text(OLD_DEFAULT_ON, encoding="utf-8")

        # No CLI args uses cwd (".").
        first = run_cli(cwd=venv)
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("migrated to the opt-in default:", first.stdout)
        self.assertEqual(first.stderr, "")

        second = run_cli(cwd=venv)
        self.assertEqual(second.returncode, 0, second.stderr)
        self.assertIn("already patched:", second.stdout)
        self.assertEqual(second.stderr, "")

        # Extra CLI args exit cleanly with usage.
        extra = run_cli(str(venv), "extra")
        self.assertNotEqual(extra.returncode, 0)
        self.assertIn("usage:", extra.stderr)

        # Zero fd leaks across repeated in-process happy and error runs.
        before_fds = open_fd_count()
        if before_fds is not None:
            buf = io.StringIO()
            for _ in range(5):
                with contextlib.redirect_stdout(buf):
                    self.mod.patch_gated_delta(str(venv))
                with self.assertRaises(SystemExit):
                    self.mod.patch_gated_delta(str(self.root / "nope"))
            self.assertEqual(open_fd_count(), before_fds)


if __name__ == "__main__":
    unittest.main()
