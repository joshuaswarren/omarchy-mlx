# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for scripts/patch-mlx-lm-kv-host-offset.py."""

from __future__ import annotations

import ast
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

REPO = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "patch-mlx-lm-kv-host-offset.py"


def _load_module():
    spec = importlib.util.spec_from_file_location(
        "patch_mlx_lm_kv_host_offset", SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module()


def _as_old_tree(patched: str, flag: str, comment: str) -> str:
    """Rebuild the tree shape an earlier patcher release wrote: the mirror
    behind the flag line with a gated store and that release's comment."""
    old = patched.replace(MOD._STORE_NEW, MOD._STORE_OLD, 1)
    old = old.replace(MOD._COMMENT_NEW, comment, 1)
    return old.replace(MOD.FLAG_OLD, MOD.FLAG_OLD + flag, 1)


def _make_cache_source(
    *,
    prefix: str = "import os\n",
    flag_line: str | None = None,
    include_trailing_class: bool = True,
    blank_before_trailing_class: bool = True,
    trailing_text: str = "",
    newline: str = "\n",
) -> str:
    flag = MOD.FLAG_OLD if flag_line is None else flag_line
    s = MOD.SITES
    body = (
        f"{prefix}"
        f"{flag}"
        "\n"
        "class BatchKVCache(_BaseCache):\n"
        "    @property\n"
        "    def left_padding(self):\n"
        "        return self._left_padding\n"
        "\n"
        f"{MOD.PROP_OLD}"
        "\n"
        "    def __init__(self, left_padding):\n"
        f"{s[0][0]}"
        "\n"
        "    def update_and_fetch(self, keys, values):\n"
        f"{s[1][0]}"
        "\n"
        "    def prepare(self, left_padding, added):\n"
        "        if left_padding:\n"
        f"{s[2][0]}"
        "\n"
        "    def finalize(self, padding):\n"
        "        if padding:\n"
        f"{s[3][0]}"
        "\n"
        "    def trim(self, n):\n"
        f"{s[4][0]}"
        "\n"
        "    def filter(self, batch_indices):\n"
        f"{s[5][0]}"
        "\n"
        "    def extend(self, other):\n"
        "        if other:\n"
        f"{s[6][0]}"
        f"{s[7][0]}"
        "            mirror = self.left_padding_list + other.left_padding_list\n"
        f"{s[8][0]}"
        "\n"
        "    @classmethod\n"
        "    def merge(cls, caches, keys):\n"
        "        cache = cls([0])\n"
        f"{s[9][0]}"
    )
    if include_trailing_class:
        sep = "\n" if blank_before_trailing_class else ""
        body += f"{sep}class BatchRotatingKVCache(_BaseCache):\n    pass\n"
    body += trailing_text
    if newline != "\n":
        body = body.replace("\n", newline)
    return body


def _make_venv(
    root: pathlib.Path,
    *,
    venv_name: str = "venv",
    py_dir: str = "python3.14",
    source: str | None = None,
) -> tuple[pathlib.Path, pathlib.Path]:
    venv = root / venv_name
    models = venv / "lib" / py_dir / "site-packages" / "mlx_lm" / "models"
    models.mkdir(parents=True, exist_ok=True)
    cache_py = models / "cache.py"
    if source is not None:
        cache_py.write_text(source, encoding="utf-8")
    return venv, cache_py


class PatchCacheSourceTests(unittest.TestCase):
    def _upgrade_returns_patched(self, flag, comment):
        _, patched = MOD.patch_cache_source(_make_cache_source(), "cache.py")
        assert patched is not None
        old_tree = _as_old_tree(patched, flag, comment)
        self.assertIn(comment, old_tree)
        status, upgraded = MOD.patch_cache_source(old_tree, "cache.py")
        self.assertEqual(status, "upgraded")
        assert upgraded is not None
        self.assertEqual(upgraded, patched)
        ast.parse(upgraded)
        self.assertIn(MOD._COMMENT_NEW, upgraded)
        self.assertNotIn(comment, upgraded)

    def test_valid_patch_with_trailing_class_and_idempotence(self):
        src = _make_cache_source(include_trailing_class=True)
        status, patched = MOD.patch_cache_source(src, "cache.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        ast.parse(patched)
        self.assertIn(MOD.MARKER, patched)
        self.assertNotIn(MOD._FLAG_DEFAULT_ON, patched)
        self.assertNotIn(MOD._FLAG_OPT_IN, patched)
        self.assertIn(MOD.PROP_NEW, patched)
        for _, new in MOD.SITES:
            self.assertIn(new, patched)
        self.assertIn("\nclass BatchRotatingKVCache(_BaseCache):\n    pass\n", patched)

        # Second pass reports already_patched and returns None.
        status2, patched2 = MOD.patch_cache_source(patched, "cache.py")
        self.assertEqual(status2, "already_patched")
        self.assertIsNone(patched2)

    def test_last_class_at_eof_without_trailing_class(self):
        src = _make_cache_source(include_trailing_class=False)
        status, patched = MOD.patch_cache_source(src, "cache.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        ast.parse(patched)
        self.assertIn(MOD.MARKER, patched)
        self.assertTrue(patched.endswith(MOD.SITES[-1][1]))

    def test_last_class_followed_by_helper_function_and_tight_next_class(self):
        trailing = "\ndef trailing_helper(x):\n    return x + 1\n"
        src = _make_cache_source(
            include_trailing_class=False, trailing_text=trailing
        )
        status, patched = MOD.patch_cache_source(src, "cache.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        ast.parse(patched)
        self.assertTrue(patched.endswith(trailing))

        # No blank line before next top-level class still preserves last site's newline.
        tight = _make_cache_source(
            include_trailing_class=True, blank_before_trailing_class=False
        )
        status2, patched2 = MOD.patch_cache_source(tight, "cache.py")
        self.assertEqual(status2, "patched")
        assert patched2 is not None
        ast.parse(patched2)
        self.assertIn(
            MOD.SITES[-1][1] + "class BatchRotatingKVCache(_BaseCache):\n",
            patched2,
        )

    def test_opt_in_tree_upgrades_clean(self):
        """The first release's shape: opt-in flag line and its own comment."""
        self._upgrade_returns_patched(MOD._FLAG_OPT_IN, MOD._COMMENT_OPT_IN)

    def test_hybrid_tree_upgrades_clean(self):
        """The in-place default-on upgrade of 1a80bc79e swapped only the flag
        line and retained the opt-in-era comment."""
        self._upgrade_returns_patched(MOD._FLAG_DEFAULT_ON, MOD._COMMENT_OPT_IN)

    def test_default_on_tree_upgrades_clean(self):
        """A tree patched fresh by the default-on release carries its comment."""
        self._upgrade_returns_patched(MOD._FLAG_DEFAULT_ON, MOD._COMMENT_OLD)

    def test_flag_line_upgrade_and_refusals(self):
        _, patched = MOD.patch_cache_source(_make_cache_source(), "cache.py")
        assert patched is not None

        # Duplicate flag line refused.
        dup = _as_old_tree(patched, MOD._FLAG_DEFAULT_ON, MOD._COMMENT_OLD) + MOD._FLAG_DEFAULT_ON
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_cache_source(dup, "cache.py")
        self.assertIn("unrecognized kv-host-offset flag line", str(ctx.exception))

        # Indented flag line refused.
        indented = f"import os\ndef f():\n    {MOD._FLAG_OPT_IN}"
        with self.assertRaises(SystemExit) as ctx2:
            MOD.patch_cache_source(indented, "cache.py")
        self.assertIn("unrecognized kv-host-offset flag line", str(ctx2.exception))

        # Flag tree with a syntax error fails the upgrade syntax check cleanly.
        bad = _as_old_tree(patched, MOD._FLAG_DEFAULT_ON, MOD._COMMENT_OLD) + "def broken(:\n"
        with self.assertRaises(SystemExit) as ctx3:
            MOD.patch_cache_source(bad, "cache.py")
        self.assertIn("upgraded output failed syntax check", str(ctx3.exception))

        # A flag line without the gated store it belonged to is refused.
        storeless = _make_cache_source().replace(MOD.PROP_OLD, MOD.PROP_NEW, 1)
        storeless = storeless.replace(MOD.FLAG_OLD, MOD.FLAG_OLD + MOD._FLAG_OPT_IN, 1)
        with self.assertRaises(SystemExit) as ctx4:
            MOD.patch_cache_source(storeless, "cache.py")
        self.assertIn("unrecognized patched BatchKVCache store", str(ctx4.exception))

    def test_missing_kv_maskless_and_flag_refusals(self):
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_cache_source("class BatchKVCache(_BaseCache):\n    pass\n", "cache.py")
        self.assertIn("is not kv-maskless patched", str(ctx.exception))

        # Marker substring present without exact FLAG_OLD line.
        bad_flag = _make_cache_source(
            flag_line='# MLX_OMARCHY_KV_MASKLESS custom\n'
        )
        with self.assertRaises(SystemExit) as ctx2:
            MOD.patch_cache_source(bad_flag, "cache.py")
        self.assertIn("unrecognized kv-maskless flag line", str(ctx2.exception))

        # Duplicate FLAG_OLD refused.
        dup_flag = _make_cache_source(flag_line=MOD.FLAG_OLD + MOD.FLAG_OLD)
        with self.assertRaises(SystemExit) as ctx3:
            MOD.patch_cache_source(dup_flag, "cache.py")
        self.assertIn("unrecognized kv-maskless flag line", str(ctx3.exception))

        # Indented FLAG_OLD refused.
        indented_flag = _make_cache_source(
            prefix="import os\ndef _cfg():\n    ", flag_line=MOD.FLAG_OLD
        )
        with self.assertRaises(SystemExit) as ctx4:
            MOD.patch_cache_source(indented_flag, "cache.py")
        self.assertIn("unrecognized kv-maskless flag line", str(ctx4.exception))

    def test_missing_duplicate_indented_class_and_syntax_refusals(self):
        no_class = f"import os\n{MOD.FLAG_OLD}class Other:\n    pass\n"
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_cache_source(no_class, "cache.py")
        self.assertIn("BatchKVCache not found", str(ctx.exception))

        dup_class = (
            _make_cache_source() + "\nclass BatchKVCache(_BaseCache):\n    pass\n"
        )
        with self.assertRaises(SystemExit) as ctx2:
            MOD.patch_cache_source(dup_class, "cache.py")
        self.assertIn("ambiguous BatchKVCache", str(ctx2.exception))

        indented_class = (
            f"import os\n{MOD.FLAG_OLD}"
            "def wrap():\n"
            "    class BatchKVCache(_BaseCache):\n"
            "        pass\n"
        )
        with self.assertRaises(SystemExit) as ctx3:
            MOD.patch_cache_source(indented_class, "cache.py")
        self.assertIn("unrecognized BatchKVCache in ", str(ctx3.exception))

        bad_syntax = f"import os\n{MOD.FLAG_OLD}def broken(:\n"
        with self.assertRaises(SystemExit) as ctx4:
            MOD.patch_cache_source(bad_syntax, "cache.py")
        self.assertIn("invalid Python syntax", str(ctx4.exception))

        # Post-patch syntax error guard.
        src = _make_cache_source()
        real_parse = ast.parse
        calls = 0

        def fail_second_parse(code, *a, **k):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise SyntaxError("injected post-patch error")
            return real_parse(code, *a, **k)

        with mock.patch.object(ast, "parse", side_effect=fail_second_parse):
            with self.assertRaises(SystemExit) as ctx5:
                MOD.patch_cache_source(src, "cache.py")
        self.assertIn("patched output failed syntax check", str(ctx5.exception))

    def test_every_hunk_mismatch_and_duplicate_refused(self):
        base = _make_cache_source(include_trailing_class=False)
        for idx, (old, _) in enumerate([(MOD.PROP_OLD, MOD.PROP_NEW), *MOD.SITES]):
            with self.subTest(kind="missing", idx=idx):
                # Keep Python syntax valid while breaking the exact hunk match.
                mutated_old = old.replace("self", "self_x", 1)
                if mutated_old == old:
                    mutated_old = old.replace("cache", "cache_x", 1)
                broken = base.replace(old, mutated_old, 1)
                self.assertNotEqual(broken, base)
                ast.parse(broken)
                with self.assertRaises(SystemExit) as ctx:
                    MOD.patch_cache_source(broken, "cache.py")
                self.assertIn("unrecognized BatchKVCache content", str(ctx.exception))
            with self.subTest(kind="duplicate", idx=idx):
                extra = old + "            pass\n" if old.rstrip().endswith(":") else old
                if old.startswith("    @"):
                    dup = base + "\n" + extra
                elif old.startswith("            "):
                    dup = (
                        base
                        + "\n    def _dup_helper(self, other, keys, left_padding, padding, n, batch_indices, cache):\n"
                        + "        if True:\n"
                        + extra
                    )
                else:
                    dup = (
                        base
                        + "\n    def _dup_helper(self, other, keys, left_padding, padding, n, batch_indices, cache):\n"
                        + extra
                    )
                ast.parse(dup)
                with self.assertRaises(SystemExit) as ctx2:
                    MOD.patch_cache_source(dup, "cache.py")
                self.assertIn("unrecognized BatchKVCache content", str(ctx2.exception))


class VenvDiscoveryTests(unittest.TestCase):
    def test_normalize_venv_display_handles_root_and_trailing_slashes(self):
        self.assertEqual(MOD._normalize_venv_display("/"), "/")
        self.assertEqual(MOD._normalize_venv_display("///"), "/")
        self.assertEqual(MOD._normalize_venv_display("/tmp/venv///"), "/tmp/venv")
        self.assertEqual(MOD._normalize_venv_display("."), ".")
        self.assertEqual(MOD._normalize_venv_display("./"), ".")
        self.assertEqual(MOD._normalize_venv_display("venv[1]/"), "venv[1]")

    def test_glob_metacharacters_and_trailing_slashes_literal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _, decoy_cache = _make_venv(
                root, venv_name="venv1", source=_make_cache_source()
            )
            decoy_before = decoy_cache.read_text(encoding="utf-8")

            venv, cache_py = _make_venv(
                root,
                venv_name="venv[1]",
                source=_make_cache_source(include_trailing_class=False),
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([str(venv) + "///"])
            self.assertEqual(rc, 0)
            self.assertIn(f"patched: {cache_py}", buf.getvalue())
            self.assertNotIn("///", buf.getvalue())
            self.assertIn(MOD.MARKER, cache_py.read_text(encoding="utf-8"))
            self.assertEqual(decoy_cache.read_text(encoding="utf-8"), decoy_before)

            star_venv, star_cache = _make_venv(
                root, venv_name="venv*", source=_make_cache_source()
            )
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                self.assertEqual(MOD.main([str(star_venv)]), 0)
            self.assertIn(MOD.MARKER, star_cache.read_text(encoding="utf-8"))

            q_venv, q_cache = _make_venv(
                root, venv_name="venv?", source=_make_cache_source()
            )
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                self.assertEqual(MOD.main([str(q_venv)]), 0)
            self.assertIn(MOD.MARKER, q_cache.read_text(encoding="utf-8"))

            # Non-existent glob pattern must not match decoy venv1.
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(root / "venv[0-9]")])
            self.assertIn("mlx_lm/models not found under", str(ctx.exception))

    def test_deterministic_numeric_python3_ordering(self):
        names = [
            "python3.14",
            "python3.9",
            "python3.11",
            "python3.2",
            "python3.10.10",
            "python3.10.2",
            "python3.14t",
            "python3.\u0669",
            "python3",
        ]
        self.assertEqual(
            sorted(names, key=MOD._py_dir_sort_key),
            [
                "python3",
                "python3.2",
                "python3.9",
                "python3.10.2",
                "python3.10.10",
                "python3.11",
                "python3.14",
                "python3.14t",
                "python3.\u0669",
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            _, c14 = _make_venv(
                root, venv_name="v", py_dir="python3.14", source=_make_cache_source()
            )
            _, c9 = _make_venv(
                root, venv_name="v", py_dir="python3.9", source=_make_cache_source()
            )
            _, c11 = _make_venv(
                root, venv_name="v", py_dir="python3.11", source=_make_cache_source()
            )
            # Non-directory mlx_lm under python3.8 must be skipped.
            sp8 = root / "v" / "lib" / "python3.8" / "site-packages"
            sp8.mkdir(parents=True)
            (sp8 / "mlx_lm").write_text("file\n", encoding="utf-8")

            fd, display = MOD._open_models_dir(str(root / "v"))
            try:
                self.assertEqual(display, str(c9.parent))
            finally:
                os.close(fd)
            self.assertNotIn(MOD.MARKER, c11.read_text(encoding="utf-8"))
            self.assertNotIn(MOD.MARKER, c14.read_text(encoding="utf-8"))

    def test_symlink_fifo_and_nondir_refusals_at_every_hop(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            outside_models = root / "outside" / "models"
            outside_models.mkdir(parents=True)
            outside_cache = outside_models / "cache.py"
            outside_cache.write_text(_make_cache_source(), encoding="utf-8")
            outside_before = outside_cache.read_text(encoding="utf-8")

            # 1. venv is FIFO or regular file
            venv_fifo = root / "venv_fifo"
            os.mkfifo(venv_fifo)
            with self.assertRaises(SystemExit) as ctx:
                MOD._open_models_dir(str(venv_fifo))
            self.assertIn("mlx_lm/models not found under", str(ctx.exception))

            venv_file = root / "venv_file"
            venv_file.write_text("x\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                MOD._open_models_dir(str(venv_file))

            # 2. lib is symlink / FIFO
            v_lib_sym = root / "v_lib_sym"
            v_lib_sym.mkdir()
            (v_lib_sym / "lib").symlink_to(root / "outside")
            with self.assertRaises(SystemExit) as ctx_lib:
                MOD._open_models_dir(str(v_lib_sym))
            self.assertIn("refusing to traverse symlink", str(ctx_lib.exception))

            v_lib_fifo = root / "v_lib_fifo"
            v_lib_fifo.mkdir()
            os.mkfifo(v_lib_fifo / "lib")
            with self.assertRaises(SystemExit) as ctx_lib_f:
                MOD._open_models_dir(str(v_lib_fifo))
            self.assertIn("mlx_lm/models not found under", str(ctx_lib_f.exception))

            # 3. python3* is symlink (alone -> fail closed with symlink refusal)
            v_py_sym = root / "v_py_sym"
            (v_py_sym / "lib").mkdir(parents=True)
            (v_py_sym / "lib" / "python3.14").symlink_to(root / "outside")
            with self.assertRaises(SystemExit) as ctx_py:
                MOD._open_models_dir(str(v_py_sym))
            self.assertIn("refusing to traverse symlink", str(ctx_py.exception))

            # python3 symlink alongside real python3.14 -> skips symlink, uses real dir
            v_py_both, c_both = _make_venv(
                root, venv_name="v_py_both", py_dir="python3.14", source=_make_cache_source()
            )
            (v_py_both / "lib" / "python3").symlink_to("python3.14")
            os.mkfifo(v_py_both / "lib" / "python3.1")
            fd, display = MOD._open_models_dir(str(v_py_both))
            try:
                self.assertEqual(display, str(c_both.parent))
            finally:
                os.close(fd)

            # 4. site-packages is symlink / FIFO
            v_sp_sym = root / "v_sp_sym"
            (v_sp_sym / "lib" / "python3.14").mkdir(parents=True)
            (v_sp_sym / "lib" / "python3.14" / "site-packages").symlink_to(
                root / "outside"
            )
            with self.assertRaises(SystemExit) as ctx_sp:
                MOD._open_models_dir(str(v_sp_sym))
            self.assertIn("refusing to traverse symlink", str(ctx_sp.exception))

            v_sp_fifo = root / "v_sp_fifo"
            (v_sp_fifo / "lib" / "python3.14").mkdir(parents=True)
            os.mkfifo(v_sp_fifo / "lib" / "python3.14" / "site-packages")
            with self.assertRaises(SystemExit):
                MOD._open_models_dir(str(v_sp_fifo))

            # 5. mlx_lm escaping symlink, dot/dotdot symlink, chained symlink, loop, and FIFO refused
            outside_same = root / "outside" / "same_name" / "models"
            outside_same.mkdir(parents=True)
            for tag, target_fn in (
                ("escape_abs", lambda sp: root / "outside"),
                ("escape_same_basename", lambda sp: root / "outside" / "same_name"),
                ("escape_rel", lambda sp: pathlib.Path("../../../../outside")),
                ("dot_target", lambda sp: pathlib.Path(".")),
                ("dotdot_target", lambda sp: pathlib.Path("..")),
                ("self_loop", lambda sp: pathlib.Path("mlx_lm")),
                ("root_target", lambda sp: pathlib.Path("/")),
            ):
                with self.subTest(mlx_lm_symlink=tag):
                    v_m = root / f"v_mlx_{tag}"
                    sp = v_m / "lib" / "python3.14" / "site-packages"
                    sp.mkdir(parents=True)
                    if tag == "escape_same_basename":
                        # Decoy sibling with the same basename inside site-packages;
                        # parent (st_dev, st_ino) check must still refuse the escape.
                        (sp / "same_name" / "models").mkdir(parents=True)
                    if tag == "dot_target":
                        (sp / "models").mkdir(parents=True)
                    if tag == "dotdot_target":
                        (sp.parent / "models").mkdir(parents=True)
                    (sp / "mlx_lm").symlink_to(target_fn(sp))
                    with self.assertRaises(SystemExit) as ctx_m:
                        MOD._open_models_dir(str(v_m))
                    self.assertIn("refusing to traverse symlink", str(ctx_m.exception))

            v_chain = root / "v_mlx_chain"
            sp_chain = v_chain / "lib" / "python3.14" / "site-packages"
            sp_chain.mkdir(parents=True)
            (sp_chain / "hop").symlink_to(root / "outside")
            (sp_chain / "mlx_lm").symlink_to(sp_chain / "hop")
            with self.assertRaises(SystemExit) as ctx_chain:
                MOD._open_models_dir(str(v_chain))
            self.assertIn("refusing to traverse symlink", str(ctx_chain.exception))

            # Chained parent symlinks (relative alias, absolute inside venv,
            # and absolute outside venv pointing back to site-packages) must be refused.
            outside_to_sp = root / "outside_link_to_sp"
            for tag in ("rel_parent_alias", "abs_venv_parent_alias", "abs_outside_parent_alias"):
                with self.subTest(mlx_lm_chained_parent=tag):
                    v_cp = root / f"v_mlx_cp_{tag}"
                    sp_cp = v_cp / "lib" / "python3.14" / "site-packages"
                    (sp_cp / "kvo_mlx_lm" / "models").mkdir(parents=True)
                    (sp_cp / "kvo_mlx_lm" / "models" / "cache.py").write_text(
                        _make_cache_source(), encoding="utf-8"
                    )
                    (sp_cp / "alias").symlink_to(".")
                    if tag == "rel_parent_alias":
                        (sp_cp / "mlx_lm").symlink_to("alias/kvo_mlx_lm")
                    elif tag == "abs_venv_parent_alias":
                        (sp_cp / "mlx_lm").symlink_to(sp_cp / "alias" / "kvo_mlx_lm")
                    else:
                        if outside_to_sp.is_symlink():
                            outside_to_sp.unlink()
                        outside_to_sp.symlink_to(sp_cp)
                        (sp_cp / "mlx_lm").symlink_to(outside_to_sp / "kvo_mlx_lm")
                    with self.assertRaises(SystemExit) as ctx_cp:
                        MOD._open_models_dir(str(v_cp))
                    self.assertIn("refusing to traverse symlink", str(ctx_cp.exception))

            v_mlx_fifo = root / "v_mlx_fifo"
            sp_fifo = v_mlx_fifo / "lib" / "python3.14" / "site-packages"
            sp_fifo.mkdir(parents=True)
            os.mkfifo(sp_fifo / "mlx_lm")
            with self.assertRaises(SystemExit):
                MOD._open_models_dir(str(v_mlx_fifo))

            # 6. models is symlink / FIFO
            v_mod_sym = root / "v_mod_sym"
            pkg = v_mod_sym / "lib" / "python3.14" / "site-packages" / "mlx_lm"
            pkg.mkdir(parents=True)
            (pkg / "models").symlink_to(outside_models)
            with self.assertRaises(SystemExit) as ctx_mod:
                MOD._open_models_dir(str(v_mod_sym))
            self.assertIn("refusing to traverse symlink", str(ctx_mod.exception))

            v_mod_fifo = root / "v_mod_fifo"
            pkg_f = v_mod_fifo / "lib" / "python3.14" / "site-packages" / "mlx_lm"
            pkg_f.mkdir(parents=True)
            os.mkfifo(pkg_f / "models")
            with self.assertRaises(SystemExit):
                MOD._open_models_dir(str(v_mod_fifo))

            # Outside file was never modified by any symlink refusal case.
            self.assertEqual(outside_cache.read_text(encoding="utf-8"), outside_before)

    def test_same_site_packages_sibling_mlx_lm_symlink_matches_behavior_fixtures(self):
        # Mirrors tests/test_kv_host_offset_behavior.py:120-128 where
        # site-packages/mlx_lm symlinks to sibling site-packages/kvo_mlx_lm.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for tag, mode in (("abs", "abs"), ("rel", "rel"), ("dot_rel", "dot_rel"), ("symlinked_venv", "symlinked_venv")):
                with self.subTest(sibling_symlink=tag):
                    venv = root / f"kvo_{tag}"
                    site = venv / "lib" / "python3" / "site-packages"
                    sibling_models = site / "kvo_mlx_lm" / "models"
                    sibling_models.mkdir(parents=True)
                    cache_py = sibling_models / "cache.py"
                    cache_py.write_text(_make_cache_source(), encoding="utf-8")
                    arg_venv = venv
                    if mode == "rel":
                        (site / "mlx_lm").symlink_to("kvo_mlx_lm")
                    elif mode == "dot_rel":
                        (site / "mlx_lm").symlink_to("./kvo_mlx_lm")
                    elif mode == "symlinked_venv":
                        venv_link = root / f"kvo_{tag}_link"
                        venv_link.symlink_to(venv)
                        arg_venv = venv_link
                        (site / "mlx_lm").symlink_to(
                            venv_link / "lib" / "python3" / "site-packages" / "kvo_mlx_lm"
                        )
                    else:
                        (site / "mlx_lm").symlink_to(site / "kvo_mlx_lm")
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = MOD.main([str(arg_venv)])
                    self.assertEqual(rc, 0)
                    self.assertIn("patched:", buf.getvalue())
                    self.assertIn(MOD.MARKER, cache_py.read_text(encoding="utf-8"))
                    self.assertEqual(
                        [p.name for p in sibling_models.iterdir()], ["cache.py"]
                    )

    def test_invalid_venv_and_cli_arg_errors(self):
        with self.assertRaises(SystemExit) as ctx:
            MOD.main(["a", "b"])
        self.assertIn("usage:", str(ctx.exception))
        with self.assertRaises(SystemExit) as ctx2:
            MOD._open_models_dir("")
        self.assertIn("invalid venv path", str(ctx2.exception))
        with self.assertRaises(SystemExit) as ctx3:
            MOD._open_models_dir("bad\x00path")
        self.assertIn("invalid venv path", str(ctx3.exception))


class BoundedReadTests(unittest.TestCase):
    def test_missing_symlink_directory_fifo_invalid_utf8_and_blocking_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            with self.assertRaises(SystemExit):
                MOD._read_regular_text("")
            with self.assertRaises(SystemExit):
                MOD._read_regular_text("bad\x00path")
            with self.assertRaises(SystemExit):
                MOD._read_regular_text(str(root / "missing.py"))

            real = root / "real.py"
            real.write_text("x = 1\n", encoding="utf-8")
            link = root / "link.py"
            link.symlink_to(real)
            with self.assertRaises(SystemExit) as ctx:
                MOD._read_regular_text(str(link))
            self.assertIn("symlink", str(ctx.exception))

            sub = root / "adir"
            sub.mkdir()
            with self.assertRaises(SystemExit) as ctx2:
                MOD._read_regular_text(str(sub))
            self.assertIn("not a regular file", str(ctx2.exception))

            fifo = root / "pipe.py"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit) as ctx3:
                MOD._read_regular_text(str(fifo))
            self.assertIn("not a regular file", str(ctx3.exception))

            bad = root / "bad.py"
            bad.write_bytes(b"\xff\xfe\x80\n")
            with self.assertRaises(SystemExit) as ctx4:
                MOD._read_regular_text(str(bad))
            self.assertIn("invalid UTF-8", str(ctx4.exception))

            with mock.patch.object(
                os, "read", side_effect=BlockingIOError(errno.EAGAIN, "eagain")
            ):
                with self.assertRaises(SystemExit) as ctx5:
                    MOD._read_regular_text(str(real))
            self.assertIn("non-blocking read would block", str(ctx5.exception))

            with mock.patch.object(os, "read", side_effect=OSError(errno.EIO, "io err")):
                with self.assertRaises(SystemExit) as ctx6:
                    MOD._read_regular_text(str(real))
            self.assertIn("cannot read file", str(ctx6.exception))

    def test_size_cap_st_size_and_streamed_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            exact = root / "exact.py"
            exact.write_bytes(b"a" * 64)
            self.assertEqual(MOD._read_regular_text(str(exact), max_bytes=64), "a" * 64)

            big = root / "big.py"
            big.write_bytes(b"a" * 65)
            with self.assertRaises(SystemExit) as ctx:
                MOD._read_regular_text(str(big), max_bytes=64)
            self.assertIn("exceeds maximum size", str(ctx.exception))

            # Simulate virtual/growing file whose st_size reports 0.
            real_fstat = os.fstat

            def zero_size_fstat(fd):
                st = real_fstat(fd)
                return os.stat_result(
                    (
                        st.st_mode,
                        st.st_ino,
                        st.st_dev,
                        st.st_nlink,
                        st.st_uid,
                        st.st_gid,
                        0,
                        st.st_atime,
                        st.st_mtime,
                        st.st_ctime,
                    )
                )

            with mock.patch.object(os, "fstat", side_effect=zero_size_fstat):
                with self.assertRaises(SystemExit) as ctx2:
                    MOD._read_regular_text(str(big), max_bytes=64)
                self.assertIn("exceeds maximum size", str(ctx2.exception))

    def test_crlf_and_cr_normalized_and_patched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            for tag, nl in (("crlf", "\r\n"), ("cr", "\r")):
                with self.subTest(newline=tag):
                    venv, cache_py = _make_venv(root, venv_name=f"v_{tag}", source=None)
                    cache_py.write_bytes(
                        _make_cache_source(
                            include_trailing_class=False, newline=nl
                        ).encode("utf-8")
                    )
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = MOD.main([str(venv)])
                    self.assertEqual(rc, 0)
                    out_text = cache_py.read_text(encoding="utf-8")
                    self.assertNotIn("\r", out_text)
                    self.assertIn(MOD.MARKER, out_text)
                    ast.parse(out_text)


def _write_atomic_via_dir_fd(target: pathlib.Path, text: str) -> None:
    dir_fd = os.open(
        str(target.parent),
        os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0),
    )
    try:
        MOD._write_text_atomic_at(
            dir_fd, target.name, text, display_path=str(target)
        )
    finally:
        os.close(dir_fd)


class AtomicWriteTests(unittest.TestCase):
    def test_refuses_symlink_directory_fifo_missing_and_bad_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            real = root / "real.py"
            real.write_text("orig\n", encoding="utf-8")
            link = root / "link.py"
            link.symlink_to(real)
            with self.assertRaises(SystemExit):
                _write_atomic_via_dir_fd(link, "new\n")
            self.assertEqual(real.read_text(encoding="utf-8"), "orig\n")

            sub = root / "sub"
            sub.mkdir()
            with self.assertRaises(SystemExit):
                _write_atomic_via_dir_fd(sub, "new\n")

            fifo = root / "fifo"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit):
                _write_atomic_via_dir_fd(fifo, "new\n")

            with self.assertRaises(SystemExit):
                _write_atomic_via_dir_fd(root / "missing.py", "new\n")

            dir_fd = os.open(
                str(root),
                os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_CLOEXEC", 0),
            )
            try:
                for bad_name in ("", ".", "..", "a/b", "bad\x00name"):
                    with self.assertRaises(SystemExit):
                        MOD._write_text_atomic_at(
                            dir_fd, bad_name, "new\n", display_path=f"{root}/{bad_name}"
                        )
            finally:
                os.close(dir_fd)

            self.assertEqual(
                sorted(p.name for p in root.iterdir()),
                ["fifo", "link.py", "real.py", "sub"],
            )

    def test_preserves_mode_handles_short_writes_and_dir_fsync_einval(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "cache.py"
            target.write_text("before\n", encoding="utf-8")
            os.chmod(target, 0o640)

            real_write = os.write
            write_calls = 0

            def short_write(fd, data):
                nonlocal write_calls
                write_calls += 1
                chunk = bytes(data)[:7]
                return real_write(fd, chunk)

            real_fsync = os.fsync
            fsync_calls = 0

            def fsync_with_dir_einval(fd):
                nonlocal fsync_calls
                fsync_calls += 1
                if stat.S_ISDIR(os.fstat(fd).st_mode):
                    raise OSError(errno.EINVAL, "dir fsync unsupported")
                return real_fsync(fd)

            payload = "after content spanning multiple chunks\n" * 4
            with (
                mock.patch.object(os, "write", side_effect=short_write),
                mock.patch.object(os, "fsync", side_effect=fsync_with_dir_einval),
            ):
                _write_atomic_via_dir_fd(target, payload)

            self.assertGreater(write_calls, 5)
            self.assertEqual(fsync_calls, 2)
            self.assertEqual(target.read_text(encoding="utf-8"), payload)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
            self.assertEqual([p.name for p in root.iterdir()], ["cache.py"])

    def test_write_error_preserves_original_and_cleans_temp_without_masking(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "cache.py"
            target.write_text("original\n", encoding="utf-8")

            real_write = os.write
            calls = 0

            def failing_write(fd, data):
                nonlocal calls
                calls += 1
                if calls == 1:
                    return real_write(fd, bytes(data)[:4])
                raise OSError(errno.ENOSPC, "No space left on device")

            with mock.patch.object(os, "write", side_effect=failing_write):
                with self.assertRaises(SystemExit) as ctx:
                    _write_atomic_via_dir_fd(target, "replacement payload\n")
            self.assertIn("atomic write failed", str(ctx.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual([p.name for p in root.iterdir()], ["cache.py"])

            with mock.patch.object(os, "write", return_value=0):
                with self.assertRaises(SystemExit) as ctx_zero:
                    _write_atomic_via_dir_fd(target, "replacement\n")
            self.assertIn("short write returned zero bytes", str(ctx_zero.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual([p.name for p in root.iterdir()], ["cache.py"])

            with (
                mock.patch.object(os, "fsync", side_effect=RuntimeError("boom")),
                mock.patch.object(
                    os, "unlink", side_effect=OSError(errno.EPERM, "nope")
                ),
            ):
                with self.assertRaises(RuntimeError) as ctx2:
                    _write_atomic_via_dir_fd(target, "replacement\n")
            self.assertEqual(str(ctx2.exception), "boom")
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")

    def test_staging_0600_flags_collision_retry_and_close_before_replace(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "cache.py"
            target.write_text("before\n", encoding="utf-8")
            os.chmod(target, 0o644)

            real_open = os.open
            real_close = os.close
            real_replace = os.replace
            seen_modes: list[int] = []
            seen_flags: list[int] = []
            seen_names: list[str] = []
            events: list[str] = []
            staging_fd: list[int] = []
            attempts = 0

            def open_with_collision(path, flags, mode=0o777, *, dir_fd=None):
                nonlocal attempts
                if flags & os.O_CREAT:
                    attempts += 1
                    seen_modes.append(mode)
                    seen_flags.append(flags)
                    seen_names.append(path)
                    if attempts == 1:
                        raise FileExistsError("collision")
                    fd = real_open(path, flags, mode, dir_fd=dir_fd)
                    staging_fd.append(fd)
                    return fd
                return real_open(path, flags, mode, dir_fd=dir_fd)

            def track_close(fd):
                if staging_fd and fd == staging_fd[0]:
                    events.append("close_tmp")
                return real_close(fd)

            def track_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
                self.assertIsNotNone(src_dir_fd)
                self.assertEqual(src_dir_fd, dst_dir_fd)
                events.append("replace")
                return real_replace(
                    src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd
                )

            with (
                mock.patch.object(os, "open", side_effect=open_with_collision),
                mock.patch.object(os, "close", side_effect=track_close),
                mock.patch.object(os, "replace", side_effect=track_replace),
            ):
                _write_atomic_via_dir_fd(target, "after\n")

            self.assertEqual(attempts, 2)
            self.assertEqual(seen_modes, [0o600, 0o600])
            for name in seen_names:
                self.assertTrue(name.isascii())
            expected_bits = os.O_WRONLY | os.O_CREAT | os.O_EXCL
            for flag_name in ("O_NOFOLLOW", "O_CLOEXEC"):
                expected_bits |= getattr(os, flag_name, 0)
            for flags in seen_flags:
                self.assertEqual(flags & expected_bits, expected_bits)
            self.assertEqual(events, ["close_tmp", "replace"])
            self.assertEqual(target.read_text(encoding="utf-8"), "after\n")
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o644)

    def test_replace_error_and_exhausted_tmp_attempts_preserve_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "cache.py"
            target.write_text("original\n", encoding="utf-8")

            with mock.patch.object(
                os, "replace", side_effect=OSError(errno.EACCES, "denied")
            ):
                with self.assertRaises(SystemExit) as ctx:
                    _write_atomic_via_dir_fd(target, "new\n")
            self.assertIn("atomic write failed", str(ctx.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual([p.name for p in root.iterdir()], ["cache.py"])

            real_open = os.open

            def always_exists(path, flags, mode=0o777, *, dir_fd=None):
                if flags & os.O_CREAT:
                    raise FileExistsError("always collides")
                return real_open(path, flags, mode, dir_fd=dir_fd)

            with mock.patch.object(os, "open", side_effect=always_exists):
                with self.assertRaises(SystemExit) as ctx2:
                    _write_atomic_via_dir_fd(target, "new\n")
            self.assertIn("could not allocate unique staging file", str(ctx2.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")

    def test_search_only_models_dir_0300_end_to_end(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o300 directory permissions")
        if not (hasattr(os, "O_PATH") or hasattr(os, "O_SEARCH")):
            self.skipTest("platform lacks O_PATH and O_SEARCH")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, cache_py = _make_venv(root, source=_make_cache_source())
            models_dir = cache_py.parent
            os.chmod(models_dir, 0o300)
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = MOD.main([str(venv)])
                self.assertEqual(rc, 0)
                self.assertIn("patched:", buf.getvalue())
            finally:
                os.chmod(models_dir, 0o700)
            self.assertIn(MOD.MARKER, cache_py.read_text(encoding="utf-8"))

    def test_long_multibyte_filename_and_fchown_before_fchmod(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            long_name = ("é" * 120) + ".py"
            target = root / long_name
            target.write_text("before\n", encoding="utf-8")
            os.chmod(target, 0o640)
            st = target.stat()

            events: list[str] = []
            real_fchmod = os.fchmod

            def fake_fchown(fd, uid, gid):
                self.assertEqual((uid, gid), (st.st_uid, st.st_gid))
                events.append("fchown")

            def track_fchmod(fd, mode):
                events.append("fchmod")
                return real_fchmod(fd, mode)

            with (
                mock.patch.object(os, "fchown", side_effect=fake_fchown),
                mock.patch.object(os, "fchmod", side_effect=track_fchmod),
            ):
                _write_atomic_via_dir_fd(target, "after\n")

            self.assertEqual(events, ["fchown", "fchmod"])
            self.assertEqual(target.read_text(encoding="utf-8"), "after\n")
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)

            with mock.patch.object(
                os, "fchown", side_effect=OSError(errno.EPERM, "unsupported")
            ):
                _write_atomic_via_dir_fd(target, "after2\n")
            self.assertEqual(target.read_text(encoding="utf-8"), "after2\n")


class CliFlowsAndResourceWarningTests(unittest.TestCase):
    def _run_cli(
        self, *args: str, cwd: pathlib.Path | None = None
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [sys.executable, "-W", "error::ResourceWarning", str(SCRIPT), *args],
            capture_output=True,
            text=True,
            cwd=cwd,
            timeout=30,
        )

    def test_patch_upgrade_idempotent_default_cwd_and_errors_zero_warnings(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, cache_py = _make_venv(
                root,
                venv_name="venv[test]",
                source=_make_cache_source(include_trailing_class=False),
            )
            first = self._run_cli(str(venv))
            self.assertEqual(first.returncode, 0, first.stderr)
            self.assertEqual(first.stderr, "")
            self.assertIn(f"patched: {cache_py}", first.stdout)

            # Second run is idempotent and does not rewrite the file.
            st_before = cache_py.stat()
            second = self._run_cli(str(venv))
            self.assertEqual(second.returncode, 0, second.stderr)
            self.assertEqual(second.stderr, "")
            self.assertIn(f"already patched: {cache_py}", second.stdout)
            self.assertEqual(cache_py.stat().st_ino, st_before.st_ino)

            # A flag-era tree upgrades atomically to the unconditional mirror.
            old_tree = _as_old_tree(
                cache_py.read_text(encoding="utf-8"),
                MOD._FLAG_DEFAULT_ON, MOD._COMMENT_OLD,
            )
            cache_py.write_text(old_tree, encoding="utf-8")
            upg = self._run_cli(str(venv))
            self.assertEqual(upg.returncode, 0, upg.stderr)
            self.assertEqual(upg.stderr, "")
            self.assertIn(f"upgraded (unconditional): {cache_py}", upg.stdout)
            after_text = cache_py.read_text(encoding="utf-8")
            self.assertNotIn(MOD._FLAG_DEFAULT_ON, after_text)
            self.assertNotIn(MOD._FLAG_OPT_IN, after_text)

            # Zero-arg invocation defaults to "." (cwd).
            cwd_venv, cwd_cache = _make_venv(
                root, venv_name="cwd_venv", source=_make_cache_source()
            )
            cwd_run = self._run_cli(cwd=cwd_venv)
            self.assertEqual(cwd_run.returncode, 0, cwd_run.stderr)
            self.assertIn("patched: ./lib/python3.14/site-packages/mlx_lm/models/cache.py", cwd_run.stdout)
            self.assertIn(MOD.MARKER, cwd_cache.read_text(encoding="utf-8"))

            # Extra CLI arg exits cleanly with usage error (no traceback).
            extra = self._run_cli("one", "two")
            self.assertNotEqual(extra.returncode, 0)
            self.assertIn("usage:", extra.stderr)
            self.assertNotIn("Traceback", extra.stderr)

            # Missing venv exits cleanly without traceback.
            miss = self._run_cli(str(root / "missing_venv"))
            self.assertNotEqual(miss.returncode, 0)
            self.assertIn("mlx_lm/models not found under", miss.stderr)
            self.assertNotIn("Traceback", miss.stderr)

            # Symlinked cache.py is refused cleanly via dir_fd O_NOFOLLOW.
            sym_venv, sym_cache = _make_venv(
                root, venv_name="sym_cache", source=None
            )
            victim = root / "victim.py"
            victim.write_text(_make_cache_source(), encoding="utf-8")
            sym_cache.symlink_to(victim)
            sym_run = self._run_cli(str(sym_venv))
            self.assertNotEqual(sym_run.returncode, 0)
            self.assertIn("refusing to read symlink", sym_run.stderr)
            self.assertNotIn("Traceback", sym_run.stderr)
            self.assertNotIn(MOD.MARKER, victim.read_text(encoding="utf-8"))

    def test_no_raw_fd_leaks_across_success_and_error_paths(self):
        fd_dir = "/proc/self/fd" if os.path.isdir("/proc/self/fd") else "/dev/fd"
        if not os.path.isdir(fd_dir):
            self.skipTest("platform lacks /proc/self/fd and /dev/fd")

        def open_fd_count() -> int:
            return len(os.listdir(fd_dir))

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, cache_py = _make_venv(
                root, venv_name="v_ok", source=_make_cache_source()
            )
            bad_utf8_venv, bad_utf8_cache = _make_venv(
                root, venv_name="v_utf8", source=None
            )
            bad_utf8_cache.write_bytes(b"\xff\xfe\n")
            sym_venv = root / "v_sym"
            (sym_venv / "lib" / "python3.14" / "site-packages").mkdir(parents=True)
            (sym_venv / "lib" / "python3.14" / "site-packages" / "mlx_lm").symlink_to(
                root
            )
            refuse_venv, _ = _make_venv(
                root, venv_name="v_refuse", source="class Other:\n    pass\n"
            )

            before = open_fd_count()
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(MOD.main([str(venv)]), 0)
                self.assertEqual(MOD.main([str(venv)]), 0)
                old_tree = _as_old_tree(
                    cache_py.read_text(encoding="utf-8"),
                    MOD._FLAG_OPT_IN, MOD._COMMENT_OPT_IN,
                )
                cache_py.write_text(old_tree, encoding="utf-8")
                self.assertEqual(MOD.main([str(venv)]), 0)
            for bad in (root / "missing", sym_venv, bad_utf8_venv, refuse_venv):
                with self.assertRaises(SystemExit):
                    MOD.main([str(bad)])
            after = open_fd_count()
            self.assertEqual(after, before)


if __name__ == "__main__":
    unittest.main()
