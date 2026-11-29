# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression and bounds tests for scripts/patch-mlx-lm-ssm-maskless.py."""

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
SCRIPT = REPO / "scripts" / "patch-mlx-lm-ssm-maskless.py"


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module("patch_mlx_lm_ssm_maskless", SCRIPT)


def _make_cache_source(
    *,
    version: str = "0.32",
    prefix: str | None = None,
    include_batch_kv: bool = True,
    blank_before_next_class: bool = True,
    batch_kv_guard: bool = True,
    trailing_text: str = "",
    newline: str = "\n",
) -> str:
    if prefix is None:
        prefix = (
            "import copy\n"
            "from collections import deque\n"
            "from typing import List, Optional\n\n"
            "class _BaseCache:\n"
            "    pass\n\n"
        )
    init_block = MOD.INIT_032_OLD if version == "0.32" else MOD.INIT_0313_OLD
    mask_block = (
        MOD.MAKE_MASK_032_OLD if version == "0.32" else MOD.MAKE_MASK_0313_OLD
    )
    state_block = f"\n{MOD.STATE_032_OLD}" if version == "0.32" else ""
    merge_block = (
        "    @classmethod\n"
        "    def merge(cls, caches):\n"
        f"{MOD.MERGE_OLD}"
    )
    body = (
        f"{prefix}"
        "class ArraysCache(_BaseCache):\n"
        f"{init_block}"
        f"{state_block}"
        "\n"
        "    def filter(self, batch_indices):\n"
        f"{MOD.FILTER_OLD}"
        "\n"
        "    def extend(self, other):\n"
        f"{MOD.EXTEND_OLD}"
        "\n"
        f"{merge_block}"
        "\n"
        f"{mask_block}"
        "\n"
        f"{MOD.FINALIZE_ADVANCE_OLD}"
    )
    if include_batch_kv:
        sep = "\n" if blank_before_next_class else ""
        guard_line = (
            "            and not any(self.left_padding_list)\n"
            if batch_kv_guard
            else "            and True\n"
        )
        body += (
            f"{sep}class BatchKVCache(_BaseCache):\n"
            "    def make_mask(self, N: int):\n"
            "        if (\n"
            "            self.left_padding_list is not None\n"
            f"{guard_line}"
            "        ):\n"
            "            return None\n"
            "        return N\n"
        )
    body += trailing_text
    if newline != "\n":
        body = body.replace("\n", newline)
    return body


def _make_old_patched_source(
    *,
    version: str = "0.32",
    old_guard: str = "            and not any(self.left_padding_list)\n",
    include_batch_kv: bool = True,
    blank_before_next_class: bool = True,
    trailing_text: str = "",
    drop_property: bool = True,
    strip_final_newline: bool = False,
) -> tuple[str, str]:
    fresh = _make_cache_source(
        version=version,
        include_batch_kv=include_batch_kv,
        blank_before_next_class=blank_before_next_class,
        trailing_text=trailing_text,
    )
    _, patched = MOD.patch_cache_source(fresh, "cache.py")
    assert patched is not None
    old = (
        patched.replace(MOD.GUARD_NEW, old_guard, 1)
        .replace(MOD.EXTEND_NEW, MOD.EXTEND_NEW_OLD, 1)
        .replace(MOD.FILTER_NEW, MOD.FILTER_NEW_PREV, 1)
        .replace(MOD.FINALIZE_ADVANCE_NEW, MOD.FINALIZE_ADVANCE_NEW_PREV, 1)
    )
    if drop_property:
        old = old.replace(MOD.PROPERTY_BLOCK, MOD.PROPERTY_ANCHOR, 1)
    if strip_final_newline:
        old = old.rstrip("\n")
        patched = patched.rstrip("\n")
    return old, patched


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


def _open_fd_set() -> set[int] | None:
    proc_fd = pathlib.Path("/proc/self/fd")
    if not proc_fd.is_dir():
        return None
    return {int(entry.name) for entry in proc_fd.iterdir() if entry.name.isdigit()}


def _write_atomic_via_dir_fd(target: pathlib.Path, text: str) -> None:
    dir_fd = os.open(target.parent, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
    try:
        MOD._write_text_atomic_at(
            dir_fd, target.name, text, display_path=str(target)
        )
    finally:
        os.close(dir_fd)


class PatchCacheSourceTests(unittest.TestCase):
    def test_fresh_patch_032_and_idempotence(self):
        src = _make_cache_source(version="0.32")
        status, patched = MOD.patch_cache_source(src, "cache.py")
        self.assertEqual(status, "patched_032")
        assert patched is not None
        ast.parse(patched)
        self.assertIn(MOD.MARKER, patched)
        self.assertIn(MOD.IMPORT_NEW, patched)
        self.assertIn(MOD.FLAG_BLOCK, patched)
        self.assertIn(MOD.INIT_032_NEW, patched)
        self.assertIn(MOD.STATE_032_NEW, patched)
        self.assertIn(MOD.FILTER_NEW, patched)
        self.assertIn(MOD.EXTEND_NEW, patched)
        self.assertIn(MOD.FINALIZE_ADVANCE_NEW, patched)
        self.assertIn(MOD.MERGE_NEW, patched)
        self.assertIn(MOD.GUARD_032, patched)
        self.assertIn("            and not any(self.left_padding_list)\n", patched)

        status2, patched2 = MOD.patch_cache_source(patched, "cache.py")
        self.assertEqual(status2, "already_patched")
        self.assertIsNone(patched2)

    def test_fresh_patch_0313_and_idempotence(self):
        src = _make_cache_source(version="0.31.3")
        status, patched = MOD.patch_cache_source(src, "cache.py")
        self.assertEqual(status, "patched_0313")
        assert patched is not None
        ast.parse(patched)
        self.assertIn(MOD.MARKER, patched)
        self.assertIn(MOD.INIT_0313_NEW, patched)
        self.assertIn(MOD.GUARD_0313, patched)
        self.assertNotIn(MOD.STATE_032_NEW, patched)

        status2, patched2 = MOD.patch_cache_source(patched, "cache.py")
        self.assertEqual(status2, "already_patched")
        self.assertIsNone(patched2)

    def test_upgrade_both_old_guards_preserves_batch_kv_guard(self):
        for old_guard in (
            "            and not any(self.left_padding_list)\n",
            "            and max(self.left_padding_list) <= 0\n",
        ):
            with self.subTest(old_guard=old_guard.strip()):
                old, expected = _make_old_patched_source(
                    version="0.32",
                    old_guard=old_guard,
                    include_batch_kv=True,
                )
                status, upgraded = MOD.patch_cache_source(old, "cache.py")
                self.assertEqual(status, "upgraded")
                self.assertEqual(upgraded, expected)
                assert upgraded is not None
                ast.parse(upgraded)
                # BatchKVCache guard line must remain intact.
                batch_idx = upgraded.index("class BatchKVCache(")
                self.assertIn(
                    "            and not any(self.left_padding_list)\n",
                    upgraded[batch_idx:],
                )
                self.assertNotIn(MOD.GUARD_NEW, upgraded[batch_idx:])

                # Re-running is idempotent.
                status2, again = MOD.patch_cache_source(upgraded, "cache.py")
                self.assertEqual(status2, "already_patched")
                self.assertIsNone(again)

    def test_upgrade_arrays_cache_as_last_class_at_eof(self):
        # Regression: old end = text.find("\nclass ", start + 1) returned -1 at
        # EOF, slicing text[start:-1] and dropping the final character so
        # FINALIZE_ADVANCE_NEW_PREV at EOF failed to upgrade or corrupted text.
        old, expected = _make_old_patched_source(
            version="0.32", include_batch_kv=False
        )
        self.assertTrue(old.endswith(MOD.FINALIZE_ADVANCE_NEW_PREV))
        status, upgraded = MOD.patch_cache_source(old, "cache.py")
        self.assertEqual(status, "upgraded")
        self.assertEqual(upgraded, expected)
        assert upgraded is not None
        self.assertTrue(upgraded.endswith(MOD.FINALIZE_ADVANCE_NEW))
        ast.parse(upgraded)

    def test_upgrade_eof_without_trailing_newline_does_not_drop_chars(self):
        old, expected = _make_old_patched_source(
            version="0.31.3",
            include_batch_kv=False,
            strip_final_newline=True,
        )
        # Replace only earlier hunks cleanly; final line has no trailing \n so
        # FINALIZE_ADVANCE_NEW_PREV (which ends with \n) stays intact without
        # dropping the last character of the file.
        status, upgraded = MOD.patch_cache_source(old, "cache.py")
        self.assertEqual(status, "upgraded")
        assert upgraded is not None
        ast.parse(upgraded)
        self.assertTrue(upgraded.endswith("for p in self.left_padding_list]"))
        self.assertIn(MOD.PROPERTY_BLOCK, upgraded)
        self.assertIn(MOD.GUARD_NEW, upgraded)
        self.assertIn(MOD.EXTEND_NEW, upgraded)
        self.assertIn(MOD.FILTER_NEW, upgraded)
        # Ensure original trailing character ']' was never lost.
        self.assertEqual(upgraded[-1], expected[-1])

    def test_upgrade_tight_next_class_boundary_and_leading_batch_kv(self):
        # Tight next class (zero blank lines between ArraysCache and BatchKVCache).
        old, expected = _make_old_patched_source(
            version="0.32",
            include_batch_kv=True,
            blank_before_next_class=False,
        )
        self.assertIn(MOD.FINALIZE_ADVANCE_NEW_PREV + "class BatchKVCache(", old)
        status, upgraded = MOD.patch_cache_source(old, "cache.py")
        self.assertEqual(status, "upgraded")
        self.assertEqual(upgraded, expected)
        assert upgraded is not None
        self.assertIn(
            MOD.FINALIZE_ADVANCE_NEW + "class BatchKVCache(_BaseCache):\n",
            upgraded,
        )
        batch_idx = upgraded.index("class BatchKVCache(")
        self.assertIn(
            "            and not any(self.left_padding_list)\n",
            upgraded[batch_idx:],
        )

        # BatchKVCache before ArraysCache plus trailing helper function.
        leading_kv = (
            "import copy\n"
            "import os\n"
            "from collections import deque\n\n"
            "class BatchKVCache(_BaseCache):\n"
            "    def make_mask(self, N: int):\n"
            "        if (\n"
            "            self.left_padding_list is not None\n"
            "            and not any(self.left_padding_list)\n"
            "        ):\n"
            "            return None\n\n"
        )
        trailing_helper = "\ndef trailing_helper(x):\n    return x + 1\n"
        old_tail, expected_tail = _make_old_patched_source(
            version="0.32",
            include_batch_kv=False,
            trailing_text=trailing_helper,
        )
        old_lead = leading_kv + old_tail.split("from typing import List, Optional\n\n", 1)[1]
        exp_lead = leading_kv + expected_tail.split("from typing import List, Optional\n\n", 1)[1]
        status2, upgraded2 = MOD.patch_cache_source(old_lead, "cache.py")
        self.assertEqual(status2, "upgraded")
        self.assertEqual(upgraded2, exp_lead)
        assert upgraded2 is not None
        self.assertTrue(upgraded2.endswith(trailing_helper))
        self.assertIn(
            "            and not any(self.left_padding_list)\n",
            upgraded2[: upgraded2.index("class ArraysCache(")],
        )

    def test_upgrade_line_splitting_ignores_unicode_line_separators(self):
        # \u2028 inside a string literal splits str.splitlines() into an extra
        # line while Python AST keeps it on a single line; _split_python_lines
        # must stay aligned with AST line numbers.
        old, expected = _make_old_patched_source(version="0.32")
        inject = 'NOTE = "a\u2028b\x0cc"\n'
        status, upgraded = MOD.patch_cache_source(inject + old, "cache.py")
        self.assertEqual(status, "upgraded")
        self.assertEqual(upgraded, inject + expected)

    def test_upgrade_refuses_missing_or_ambiguous_or_unrecognized_arrays_cache(self):
        missing = f"# {MOD.MARKER}\nclass BatchKVCache:\n    pass\n"
        with self.assertRaises(SystemExit) as ctx_miss:
            MOD.patch_cache_source(missing, "cache.py")
        self.assertIn("ArraysCache not found", str(ctx_miss.exception))

        duplicate = (
            f"# {MOD.MARKER}\n"
            "class ArraysCache:\n    pass\n"
            "class ArraysCache:\n    pass\n"
        )
        with self.assertRaises(SystemExit) as ctx_dup:
            MOD.patch_cache_source(duplicate, "cache.py")
        self.assertIn("ambiguous ArraysCache", str(ctx_dup.exception))

        wrong_header = (
            f"# {MOD.MARKER}\n"
            "class ArraysCache(OtherBase):\n"
            "    pass\n"
        )
        with self.assertRaises(SystemExit) as ctx_hdr:
            MOD.patch_cache_source(wrong_header, "cache.py")
        self.assertIn("unrecognized ArraysCache header", str(ctx_hdr.exception))

    def test_upgrade_with_comment_mentioning_left_padding_still_installs_property(self):
        old, expected = _make_old_patched_source(version="0.32")
        commented = old.replace(
            MOD.PROPERTY_ANCHOR,
            MOD.PROPERTY_ANCHOR + "    # def left_padding(self)\n",
            1,
        )
        status, upgraded = MOD.patch_cache_source(commented, "cache.py")
        self.assertEqual(status, "upgraded")
        assert upgraded is not None
        self.assertIn("@property\n    def left_padding(self):", upgraded)
        self.assertIn("# def left_padding(self)", upgraded)
        self.assertEqual(
            upgraded.replace("    # def left_padding(self)\n", "", 1), expected
        )

    def test_fresh_patch_refuses_missing_each_hunk(self):
        src032 = _make_cache_source(version="0.32")
        for tag, old, repl in (
            ("import", MOD.IMPORT_OLD, "import copy\n"),
            ("class_header", "class ArraysCache(_BaseCache):", "class ArraysCache(object):"),
            ("init_032", MOD.INIT_032_OLD, "    def __init__(self, size):\n        pass\n"),
            ("state_032", MOD.STATE_032_OLD, "    def _state(self, v):\n        pass\n"),
            ("filter", MOD.FILTER_OLD, "        pass\n"),
            ("extend", MOD.EXTEND_OLD, "        pass\n"),
            ("finalize_advance", MOD.FINALIZE_ADVANCE_OLD, "    def finalize(self):\n        pass\n"),
            ("merge", MOD.MERGE_OLD, "        return None\n"),
            ("make_mask_032", MOD.MAKE_MASK_032_OLD, "    def make_mask(self, N: int):\n        return None\n"),
        ):
            with self.subTest(missing=tag):
                mutated = src032.replace(old, repl, 1)
                with self.assertRaises(SystemExit) as ctx:
                    MOD.patch_cache_source(mutated, "cache.py")
                self.assertIn("unrecognized content", str(ctx.exception))

        src0313 = _make_cache_source(version="0.31.3")
        for tag, old, repl in (
            ("init_0313", MOD.INIT_0313_OLD, "    def __init__(self, size):\n        pass\n"),
            ("make_mask_0313", MOD.MAKE_MASK_0313_OLD, "    def make_mask(self, N: int):\n        return None\n"),
        ):
            with self.subTest(missing=tag):
                mutated = src0313.replace(old, repl, 1)
                with self.assertRaises(SystemExit) as ctx:
                    MOD.patch_cache_source(mutated, "cache.py")
                self.assertIn("unrecognized content", str(ctx.exception))

    def test_fresh_patch_refuses_duplicate_hunks_and_hybrid_versions(self):
        src = _make_cache_source(version="0.32")

        # Duplicate hunk inside ArraysCache.
        dup_filter = src.replace(MOD.FILTER_OLD, MOD.FILTER_OLD + MOD.FILTER_OLD, 1)
        with self.assertRaises(SystemExit) as ctx1:
            MOD.patch_cache_source(dup_filter, "cache.py")
        self.assertIn("unrecognized content", str(ctx1.exception))

        # Duplicate hunk outside ArraysCache (in BatchKVCache).
        dup_outside = src + "\nclass Other:\n    def filter(self, batch_indices):\n" + MOD.FILTER_OLD
        with self.assertRaises(SystemExit) as ctx2:
            MOD.patch_cache_source(dup_outside, "cache.py")
        self.assertIn("unrecognized content", str(ctx2.exception))

        # Hybrid file containing both 0.31.3 and 0.32 make_mask signatures.
        hybrid = src + "\nclass OtherMask:\n" + MOD.MAKE_MASK_0313_OLD
        with self.assertRaises(SystemExit) as ctx3:
            MOD.patch_cache_source(hybrid, "cache.py")
        self.assertIn("unrecognized content", str(ctx3.exception))

        # IMPORT_OLD appearing only after ArraysCache must be refused.
        late_import = src.replace(MOD.IMPORT_OLD + "\n", "", 1) + "\n" + MOD.IMPORT_OLD + "\n"
        with self.assertRaises(SystemExit) as ctx4:
            MOD.patch_cache_source(late_import, "cache.py")
        self.assertIn("unrecognized content", str(ctx4.exception))

        # Duplicate ArraysCache class definition must be refused.
        dup_cls = src + "\nclass ArraysCache:\n    pass\n"
        with self.assertRaises(SystemExit) as ctx5:
            MOD.patch_cache_source(dup_cls, "cache.py")
        self.assertIn("unrecognized content", str(ctx5.exception))

    def test_syntax_and_nul_refusals_and_output_ast_validation(self):
        for tag, bad in (
            ("syntax_fresh", "def broken(:\n    pass\n"),
            ("syntax_marked", f"# {MOD.MARKER}\ndef broken(:\n    pass\n"),
            ("nul_fresh", _make_cache_source() + "\x00"),
            ("nul_marked", f"# {MOD.MARKER}\nclass ArraysCache:\n    pass\n\x00"),
        ):
            with self.subTest(case=tag):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.patch_cache_source(bad, "cache.py")
                self.assertIn("invalid Python syntax", str(ctx.exception))

        # Verify output AST validation fires on both fresh and upgrade paths.
        real_parse = ast.parse

        def fail_second_parse(source, *args, **kwargs):
            if fail_second_parse.calls > 0:
                raise SyntaxError("injected output syntax error")
            fail_second_parse.calls += 1
            return real_parse(source, *args, **kwargs)

        fail_second_parse.calls = 0
        with mock.patch.object(ast, "parse", side_effect=fail_second_parse):
            with self.assertRaises(SystemExit) as ctx_fresh:
                MOD.patch_cache_source(_make_cache_source(), "cache.py")
        self.assertIn("patched output failed syntax check", str(ctx_fresh.exception))

        old, _ = _make_old_patched_source(version="0.32")
        fail_second_parse.calls = 0
        with mock.patch.object(ast, "parse", side_effect=fail_second_parse):
            with self.assertRaises(SystemExit) as ctx_upg:
                MOD.patch_cache_source(old, "cache.py")
        self.assertIn("upgraded output failed syntax check", str(ctx_upg.exception))

    def test_behavior_suite_ast_constant_extractor_contract(self):
        # Preserve tests/test_ssm_maskless_behavior.py's patcher_strings() contract.
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        strings = {
            node.targets[0].id: node.value.value
            for node in tree.body
            if isinstance(node, ast.Assign)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
            and isinstance(node.targets[0], ast.Name)
        }
        for key in (
            "MARKER",
            "FLAG_BLOCK",
            "PROPERTY_ANCHOR",
            "EXTEND_NEW",
            "EXTEND_NEW_OLD",
            "FILTER_NEW",
            "FILTER_NEW_PREV",
            "FINALIZE_ADVANCE_NEW",
            "FINALIZE_ADVANCE_NEW_PREV",
            "GUARD_NEW",
        ):
            self.assertIn(key, strings)
            self.assertEqual(strings[key], getattr(MOD, key))


class VenvDiscoveryAndSymlinkTests(unittest.TestCase):
    def test_glob_metacharacters_and_trailing_slashes_are_literal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # Decoy that glob would match if brackets/wildcards were expanded.
            _make_venv(root, venv_name="v1xy", source=_make_cache_source())
            venv, cache_py = _make_venv(
                root, venv_name="v[1]*?", source=_make_cache_source()
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([str(venv) + "///"])
            self.assertEqual(rc, 0)
            self.assertIn("(mlx-lm 0.32 line)", buf.getvalue())
            self.assertNotIn("///", buf.getvalue())
            self.assertIn(MOD.MARKER, cache_py.read_text(encoding="utf-8"))
            decoy_cache = (
                root / "v1xy" / "lib" / "python3.14" / "site-packages" / "mlx_lm" / "models" / "cache.py"
            )
            self.assertNotIn(MOD.MARKER, decoy_cache.read_text(encoding="utf-8"))

    def test_normalize_venv_display_handles_root_slash(self):
        self.assertEqual(MOD._normalize_venv_display("/"), "/")
        self.assertEqual(MOD._normalize_venv_display("///"), "/")
        self.assertEqual(MOD._normalize_venv_display("/tmp/venv///"), "/tmp/venv")
        self.assertEqual(MOD._normalize_venv_display("."), ".")

    def test_numeric_python_version_sorting(self):
        names = [
            "python3.14t",
            "python3.14",
            "python3.10",
            "python3.9",
            "python3",
            "python3.\u0661",
        ]
        ordered = sorted(names, key=MOD._py_dir_sort_key)
        self.assertEqual(
            ordered,
            [
                "python3",
                "python3.9",
                "python3.10",
                "python3.14",
                "python3.14t",
                "python3.\u0661",
            ],
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, cache_9 = _make_venv(
                root, py_dir="python3.9", source=_make_cache_source(version="0.31.3")
            )
            _, cache_10 = _make_venv(
                root, py_dir="python3.10", source=_make_cache_source(version="0.32")
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([str(venv)])
            self.assertEqual(rc, 0)
            self.assertIn("python3.9", buf.getvalue())
            self.assertIn("(mlx-lm 0.31.3)", buf.getvalue())
            self.assertIn(MOD.MARKER, cache_9.read_text(encoding="utf-8"))
            self.assertNotIn(MOD.MARKER, cache_10.read_text(encoding="utf-8"))

    def test_caller_venv_root_symlink_is_followed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            real_venv, cache_py = _make_venv(
                root, venv_name="real_venv", source=_make_cache_source()
            )
            link_venv = root / "link_venv"
            link_venv.symlink_to(real_venv)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([str(link_venv)])
            self.assertEqual(rc, 0)
            self.assertIn(str(link_venv), buf.getvalue())
            self.assertIn(MOD.MARKER, cache_py.read_text(encoding="utf-8"))

    def test_skips_symlink_and_untraversable_python3_candidates_then_fails_if_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, cache_14 = _make_venv(
                root, py_dir="python3.14", source=_make_cache_source()
            )
            outside = root / "outside_py"
            outside.mkdir()
            (venv / "lib" / "python3.9").symlink_to(outside)
            (venv / "lib" / "python3.10").write_text("not a dir\n", encoding="utf-8")

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([str(venv)])
            self.assertEqual(rc, 0)
            self.assertIn("python3.14", buf.getvalue())
            self.assertIn(MOD.MARKER, cache_14.read_text(encoding="utf-8"))

            # When ONLY a symlink candidate exists, fail loudly with symlink refusal.
            venv_only_sym = root / "only_sym"
            (venv_only_sym / "lib").mkdir(parents=True)
            (venv_only_sym / "lib" / "python3.9").symlink_to(outside)
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(venv_only_sym)])
            self.assertIn("refusing to traverse symlink", str(ctx.exception))

    def test_refuses_symlinks_at_lib_site_packages_models_and_cache_py(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            outside = root / "outside"
            outside.mkdir()

            # lib symlink
            v1 = root / "v1"
            v1.mkdir()
            (v1 / "lib").symlink_to(outside)
            with self.assertRaises(SystemExit) as c1:
                MOD.main([str(v1)])
            self.assertIn("refusing to traverse symlink", str(c1.exception))

            # site-packages symlink
            v2 = root / "v2"
            (v2 / "lib" / "python3.14").mkdir(parents=True)
            (v2 / "lib" / "python3.14" / "site-packages").symlink_to(outside)
            with self.assertRaises(SystemExit) as c2:
                MOD.main([str(v2)])
            self.assertIn("refusing to traverse symlink", str(c2.exception))

            # models symlink
            v3 = root / "v3"
            (v3 / "lib" / "python3.14" / "site-packages" / "mlx_lm").mkdir(parents=True)
            (v3 / "lib" / "python3.14" / "site-packages" / "mlx_lm" / "models").symlink_to(
                outside
            )
            with self.assertRaises(SystemExit) as c3:
                MOD.main([str(v3)])
            self.assertIn("refusing to traverse symlink", str(c3.exception))

            # cache.py symlink
            v4, _ = _make_venv(root, venv_name="v4", source=None)
            target_file = outside / "real_cache.py"
            target_file.write_text(_make_cache_source(), encoding="utf-8")
            (
                v4 / "lib" / "python3.14" / "site-packages" / "mlx_lm" / "models" / "cache.py"
            ).symlink_to(target_file)
            with self.assertRaises(SystemExit) as c4:
                MOD.main([str(v4)])
            self.assertIn("refusing to read symlink", str(c4.exception))
            self.assertNotIn(MOD.MARKER, target_file.read_text(encoding="utf-8"))

    def test_same_site_packages_sibling_mlx_lm_symlink_allowed(self):
        # Exact pattern used by tests/test_ssm_maskless_behavior.py (absolute
        # sibling target), plus relative sibling, ./sibling, and trailing slash.
        for tag, make_target in (
            ("abs_under_venv", lambda site, pkg: str(pkg)),
            ("rel_sibling", lambda site, pkg: pkg.name),
            ("dot_rel_sibling", lambda site, pkg: f"./{pkg.name}"),
            ("trailing_slash", lambda site, pkg: f"{pkg.name}/"),
        ):
            with self.subTest(link_style=tag):
                with tempfile.TemporaryDirectory() as tmp:
                    root = pathlib.Path(tmp)
                    venv = root / "venv"
                    site = venv / "lib" / "python3" / "site-packages"
                    pkg = site / "ssm_mlx_lm"
                    models = pkg / "models"
                    models.mkdir(parents=True)
                    cache_py = models / "cache.py"
                    cache_py.write_text(_make_cache_source(), encoding="utf-8")
                    (site / "mlx_lm").symlink_to(make_target(site, pkg))

                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = MOD.main([str(venv)])
                    self.assertEqual(rc, 0)
                    self.assertIn("patched:", buf.getvalue())
                    self.assertIn(MOD.MARKER, cache_py.read_text(encoding="utf-8"))

    def test_mlx_lm_symlink_refuses_escape_and_chained_symlinks(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            outside_pkg = root / "outside_pkg"
            (outside_pkg / "models").mkdir(parents=True)
            (outside_pkg / "models" / "cache.py").write_text(
                _make_cache_source(), encoding="utf-8"
            )

            # 1. Escape to outside absolute path.
            v_ext = root / "v_ext"
            site_ext = v_ext / "lib" / "python3.14" / "site-packages"
            site_ext.mkdir(parents=True)
            (site_ext / "mlx_lm").symlink_to(outside_pkg)
            with self.assertRaises(SystemExit) as c_ext:
                MOD.main([str(v_ext)])
            self.assertIn("refusing to traverse symlink", str(c_ext.exception))

            # 2. Escape via relative .. even when a same-named sibling exists in
            # site-packages (proves parent (st_dev, st_ino) identity is enforced).
            v_rel = root / "v_rel"
            site_rel = v_rel / "lib" / "python3.14" / "site-packages"
            site_rel.mkdir(parents=True)
            (site_rel / "other_pkg" / "models").mkdir(parents=True)
            (site_rel / "other_pkg" / "models" / "cache.py").write_text(
                _make_cache_source(), encoding="utf-8"
            )
            (v_rel / "lib" / "python3.14" / "other_pkg" / "models").mkdir(parents=True)
            (site_rel / "mlx_lm").symlink_to("../other_pkg")
            with self.assertRaises(SystemExit) as c_rel:
                MOD.main([str(v_rel)])
            self.assertIn("refusing to traverse symlink", str(c_rel.exception))

            # 3. Chained sibling symlink inside site-packages: mlx_lm -> alias -> real
            v_chain = root / "v_chain"
            site_chain = v_chain / "lib" / "python3.14" / "site-packages"
            real_pkg = site_chain / "ssm_mlx_lm"
            (real_pkg / "models").mkdir(parents=True)
            (real_pkg / "models" / "cache.py").write_text(
                _make_cache_source(), encoding="utf-8"
            )
            (site_chain / "alias_pkg").symlink_to(real_pkg)
            (site_chain / "mlx_lm").symlink_to(site_chain / "alias_pkg")
            with self.assertRaises(SystemExit) as c_chain:
                MOD.main([str(v_chain)])
            self.assertIn("refusing to traverse symlink", str(c_chain.exception))

            # 4. Symlink to "." or ".." or "/".
            for bad_target in (".", "..", "/"):
                v_bad = root / f"v_bad_{abs(hash(bad_target))}"
                site_bad = v_bad / "lib" / "python3.14" / "site-packages"
                site_bad.mkdir(parents=True)
                (site_bad / "mlx_lm").symlink_to(bad_target)
                with self.assertRaises(SystemExit) as c_bad:
                    MOD.main([str(v_bad)])
                self.assertIn("refusing to traverse symlink", str(c_bad.exception))

    def test_search_only_0300_and_non_searchable_0400_dir_handling(self):
        if os.geteuid() == 0:
            self.skipTest("root bypasses 0o300/0o400 directory permissions")
        if not (hasattr(os, "O_PATH") or hasattr(os, "O_SEARCH")):
            self.skipTest("platform lacks O_PATH and O_SEARCH")

        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            # 1. Non-listed hops with 0o300 (execute+write, no read) succeed end-to-end.
            venv, cache_py = _make_venv(root, venv_name="v300", source=_make_cache_source())
            models = cache_py.parent
            mlx_lm = models.parent
            site = mlx_lm.parent
            py = site.parent
            locked = [models, mlx_lm, site, py, venv]
            for d in locked:
                os.chmod(d, 0o300)
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = MOD.main([str(venv)])
                self.assertEqual(rc, 0)
                self.assertIn("patched:", buf.getvalue())
            finally:
                for d in reversed(locked):
                    os.chmod(d, 0o700)
            self.assertIn(MOD.MARKER, cache_py.read_text(encoding="utf-8"))

            # 2. 0o400 (readable, non-searchable) python3.10 candidate is skipped
            # when python3.14 is traversable; fails loudly if no candidate works.
            v_skip, cache_14 = _make_venv(
                root, venv_name="v_skip", py_dir="python3.14", source=_make_cache_source()
            )
            _, cache_10 = _make_venv(
                root, venv_name="v_skip", py_dir="python3.10", source=_make_cache_source()
            )
            models_10 = cache_10.parent
            os.chmod(models_10, 0o400)
            try:
                buf2 = io.StringIO()
                with contextlib.redirect_stdout(buf2):
                    rc2 = MOD.main([str(v_skip)])
                self.assertEqual(rc2, 0)
                self.assertIn("python3.14", buf2.getvalue())
            finally:
                os.chmod(models_10, 0o700)
            self.assertIn(MOD.MARKER, cache_14.read_text(encoding="utf-8"))
            self.assertNotIn(MOD.MARKER, cache_10.read_text(encoding="utf-8"))

            # 3. Only candidate has 0o400 models dir -> fails loudly at hop boundary.
            v_400, cache_400 = _make_venv(
                root, venv_name="v400", source=_make_cache_source()
            )
            models_400 = cache_400.parent
            os.chmod(models_400, 0o400)
            try:
                with self.assertRaises(SystemExit) as ctx_400:
                    MOD.main([str(v_400)])
                self.assertIn(f"cannot open {models_400}:", str(ctx_400.exception))
            finally:
                os.chmod(models_400, 0o700)

            # 4. 0o300 or 0o400 lib dir fails cleanly on open.
            for mode in (0o300, 0o400):
                with self.subTest(lib_mode=oct(mode)):
                    v_lib, _ = _make_venv(
                        root, venv_name=f"vlib_{mode:o}", source=_make_cache_source()
                    )
                    lib_dir = v_lib / "lib"
                    os.chmod(lib_dir, mode)
                    try:
                        with self.assertRaises(SystemExit) as ctx_lib:
                            MOD.main([str(v_lib)])
                        self.assertIn(f"cannot open {lib_dir}:", str(ctx_lib.exception))
                    finally:
                        os.chmod(lib_dir, 0o700)

    def test_open_dir_fd_at_retains_nofollow_on_search_fallback(self):
        search_bits = getattr(os, "O_SEARCH", 0) | getattr(os, "O_PATH", 0)
        if not search_bits:
            self.skipTest("platform lacks O_PATH and O_SEARCH")
        real_open = os.open
        seen_flags: list[int] = []

        def eacces_once(path, flags, *args, **kwargs):
            seen_flags.append(flags)
            if len(seen_flags) == 1:
                raise PermissionError(errno.EACCES, "search-only")
            return real_open(path, flags, *args, **kwargs)

        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(os, "open", side_effect=eacces_once):
                fd = MOD._open_dir_fd_at(
                    None, tmp, follow_symlinks=False, allow_search_only=True
                )
                os.close(fd)
            self.assertEqual(len(seen_flags), 2)
            required = (
                getattr(os, "O_NOFOLLOW", 0)
                | getattr(os, "O_DIRECTORY", 0)
                | getattr(os, "O_NONBLOCK", 0)
                | getattr(os, "O_CLOEXEC", 0)
            )
            self.assertEqual(seen_flags[0] & required, required)
            self.assertEqual(seen_flags[1] & required, required)
            self.assertTrue(seen_flags[1] & search_bits)


class BoundedReadTests(unittest.TestCase):
    def test_exact_limit_succeeds_and_oversize_st_size_and_streamed_refused(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "cache.py"
            p.write_bytes(b"a" * 32)
            self.assertEqual(MOD._read_regular_text(str(p), max_bytes=32), "a" * 32)

            # Fast path via st_size > max_bytes must refuse before any os.read().
            with mock.patch.object(
                os, "read", side_effect=AssertionError("os.read called past st_size cap")
            ):
                with self.assertRaises(SystemExit) as ctx_stat:
                    MOD._read_regular_text(str(p), max_bytes=31)
            self.assertIn("exceeds maximum size of 31 bytes", str(ctx_stat.exception))

            # Streamed limit + 1 path when st_size lies as 0 (e.g. growing file).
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
                with self.assertRaises(SystemExit) as ctx_stream:
                    MOD._read_regular_text(str(p), max_bytes=31)
            self.assertIn(
                "exceeds maximum size of 31 bytes", str(ctx_stream.exception)
            )

    def test_utf8_refusal_and_crlf_cr_normalization(self):
        with tempfile.TemporaryDirectory() as tmp:
            bad = pathlib.Path(tmp) / "bad.py"
            bad.write_bytes(b"\xff\xfeinvalid")
            with self.assertRaises(SystemExit) as ctx:
                MOD._read_regular_text(str(bad))
            self.assertIn("invalid UTF-8", str(ctx.exception))

            mixed = pathlib.Path(tmp) / "mixed.py"
            mixed.write_bytes(b"a = 1\r\nb = 2\rc = 3\n")
            self.assertEqual(MOD._read_regular_text(str(mixed)), "a = 1\nb = 2\nc = 3\n")

    def test_refuses_fifo_directory_symlink_and_invalid_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            fifo = root / "pipe"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit) as ctx_fifo:
                MOD._read_regular_text(str(fifo))
            self.assertIn("not a regular file", str(ctx_fifo.exception))

            subdir = root / "dir"
            subdir.mkdir()
            with self.assertRaises(SystemExit) as ctx_dir:
                MOD._read_regular_text(str(subdir))
            self.assertIn("not a regular file", str(ctx_dir.exception))

            real = root / "real.py"
            real.write_text("x = 1\n", encoding="utf-8")
            sym = root / "sym.py"
            sym.symlink_to(real)
            with self.assertRaises(SystemExit) as ctx_sym:
                MOD._read_regular_text(str(sym))
            self.assertIn("refusing to read symlink", str(ctx_sym.exception))

            for bad_path in ("", "a\x00b"):
                with self.assertRaises(SystemExit):
                    MOD._read_regular_text(bad_path)
            with self.assertRaises(SystemExit):
                MOD._read_regular_text(str(real) + "/")
            with self.assertRaises(SystemExit):
                MOD._read_regular_text(str(real), max_bytes=-1)

    def test_blocking_and_read_oserror_raise_system_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp) / "cache.py"
            p.write_text("x = 1\n", encoding="utf-8")
            with mock.patch.object(os, "read", side_effect=BlockingIOError()):
                with self.assertRaises(SystemExit) as ctx1:
                    MOD._read_regular_text(str(p))
            self.assertIn("non-blocking read would block", str(ctx1.exception))

            with mock.patch.object(os, "read", side_effect=OSError(errno.EIO, "io")):
                with self.assertRaises(SystemExit) as ctx2:
                    MOD._read_regular_text(str(p))
            self.assertIn("cannot read file", str(ctx2.exception))


class AtomicWriteTests(unittest.TestCase):
    def test_short_writes_preserve_mode_ownership_order_and_fsync(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = pathlib.Path(tmp) / "cache.py"
            target.write_text("original\n", encoding="utf-8")
            os.chmod(target, 0o640)
            payload = "patched content line\n" * 10

            events: list[str] = []
            real_write = os.write
            real_fchown = getattr(os, "fchown", None)
            real_fchmod = os.fchmod
            real_fsync = os.fsync
            real_close = os.close
            real_replace = os.replace

            def short_write(fd, buf):
                events.append("write")
                return real_write(fd, bytes(buf[:7]))

            def spy_fchown(fd, uid, gid):
                events.append("fchown")
                if real_fchown is not None:
                    raise PermissionError(errno.EPERM, "simulated non-root")

            def spy_fchmod(fd, mode):
                events.append("fchmod")
                return real_fchmod(fd, mode)

            def spy_fsync(fd):
                events.append("fsync")
                return real_fsync(fd)

            def spy_close(fd):
                events.append("close")
                return real_close(fd)

            def spy_replace(src, dst, **kwargs):
                events.append("replace")
                self.assertIn("src_dir_fd", kwargs)
                self.assertIn("dst_dir_fd", kwargs)
                return real_replace(src, dst, **kwargs)

            with (
                mock.patch.object(os, "write", side_effect=short_write),
                mock.patch.object(os, "fchown", side_effect=spy_fchown),
                mock.patch.object(os, "fchmod", side_effect=spy_fchmod),
                mock.patch.object(os, "fsync", side_effect=spy_fsync),
                mock.patch.object(os, "close", side_effect=spy_close),
                mock.patch.object(os, "replace", side_effect=spy_replace),
            ):
                _write_atomic_via_dir_fd(target, payload)

            self.assertEqual(target.read_text(encoding="utf-8"), payload)
            self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
            # fchown before fchmod before fsync before close before replace.
            self.assertLess(events.index("fchown"), events.index("fchmod"))
            self.assertLess(events.index("fchmod"), events.index("fsync"))
            self.assertLess(events.index("fsync"), events.index("close"))
            self.assertLess(events.index("close"), events.index("replace"))
            # No stray staging temp files remain.
            self.assertEqual([p.name for p in target.parent.iterdir()], ["cache.py"])

    def test_zero_byte_write_and_error_cleanup_preserve_original_and_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            target = root / "cache.py"
            target.write_text("original\n", encoding="utf-8")
            unrelated = root / ".unrelated.tmp"
            unrelated.write_text("keep\n", encoding="utf-8")

            with mock.patch.object(os, "write", return_value=0):
                with self.assertRaises(SystemExit) as ctx_zero:
                    _write_atomic_via_dir_fd(target, "new\n")
            self.assertIn("short write returned zero bytes", str(ctx_zero.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")
            self.assertEqual(
                sorted(p.name for p in root.iterdir()), [".unrelated.tmp", "cache.py"]
            )

            # Unlink failure during cleanup must not mask original replace error.
            with (
                mock.patch.object(
                    os, "replace", side_effect=OSError(errno.EXDEV, "replace boom")
                ),
                mock.patch.object(
                    os, "unlink", side_effect=OSError(errno.EPERM, "unlink boom")
                ),
            ):
                with self.assertRaises(SystemExit) as ctx_mask:
                    _write_atomic_via_dir_fd(target, "new\n")
            self.assertIn("replace boom", str(ctx_mask.exception))
            self.assertEqual(target.read_text(encoding="utf-8"), "original\n")

    def test_refuses_non_regular_targets_bad_names_and_staging_exhaustion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            real = root / "real.py"
            real.write_text("orig\n", encoding="utf-8")
            sym = root / "sym.py"
            sym.symlink_to(real)
            subdir = root / "subdir"
            subdir.mkdir()
            fifo = root / "fifo"
            os.mkfifo(fifo)

            with self.assertRaises(SystemExit) as c_sym:
                _write_atomic_via_dir_fd(sym, "x\n")
            self.assertIn("refusing to overwrite symlink", str(c_sym.exception))

            with self.assertRaises(SystemExit) as c_dir:
                _write_atomic_via_dir_fd(subdir, "x\n")
            self.assertIn("refusing to overwrite directory", str(c_dir.exception))

            with self.assertRaises(SystemExit) as c_fifo:
                _write_atomic_via_dir_fd(fifo, "x\n")
            self.assertIn("refusing to overwrite non-regular file", str(c_fifo.exception))

            with self.assertRaises(SystemExit) as c_miss:
                _write_atomic_via_dir_fd(root / "missing.py", "x\n")
            self.assertIn("target file does not exist", str(c_miss.exception))

            dir_fd = os.open(root, os.O_RDONLY | getattr(os, "O_DIRECTORY", 0))
            try:
                for bad_name in ("", ".", "..", "a/b", "a\x00b"):
                    with self.assertRaises(SystemExit):
                        MOD._write_text_atomic_at(
                            dir_fd, bad_name, "x\n", display_path=bad_name
                        )
                with self.assertRaises(SystemExit) as c_enc:
                    MOD._write_text_atomic_at(
                        dir_fd, "real.py", "\ud800", display_path=str(real)
                    )
                self.assertIn("cannot encode UTF-8", str(c_enc.exception))

                with mock.patch.object(os, "open", side_effect=FileExistsError()):
                    with self.assertRaises(SystemExit) as c_exh:
                        MOD._write_text_atomic_at(
                            dir_fd, "real.py", "x\n", display_path=str(real)
                        )
                self.assertIn(
                    "could not allocate unique staging file", str(c_exh.exception)
                )
            finally:
                os.close(dir_fd)


class CliAndFdLeakTests(unittest.TestCase):
    def test_cli_help_extra_args_default_cwd_and_upgrade_atomic_write(self):
        for flag in ("-h", "--help"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([flag])
            self.assertEqual(rc, 0)
            self.assertIn("usage: patch-mlx-lm-ssm-maskless.py [venv]", buf.getvalue())

        with self.assertRaises(SystemExit) as ctx_extra:
            MOD.main(["a", "b"])
        self.assertIn("usage:", str(ctx_extra.exception))

        # 0 args defaults to "." in current working directory.
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, cache_py = _make_venv(root, source=_make_cache_source())
            proc = subprocess.run(
                [sys.executable, "-W", "error::ResourceWarning", str(SCRIPT)],
                cwd=str(venv),
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("patched:", proc.stdout)
            self.assertIn("(mlx-lm 0.32 line)", proc.stdout)
            self.assertIn(MOD.MARKER, cache_py.read_text(encoding="utf-8"))

            # Re-run on already patched leaves inode untouched.
            ino_before = cache_py.stat().st_ino
            proc2 = subprocess.run(
                [sys.executable, "-W", "error::ResourceWarning", str(SCRIPT), str(venv)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            self.assertEqual(proc2.returncode, 0, proc2.stderr)
            self.assertIn("already patched:", proc2.stdout)
            self.assertEqual(cache_py.stat().st_ino, ino_before)

            # Upgrade path uses atomic replacement (new inode, upgraded stdout).
            old, expected = _make_old_patched_source(version="0.32")
            cache_py.write_text(old, encoding="utf-8")
            ino_old = cache_py.stat().st_ino
            with mock.patch.object(
                MOD, "_write_text_atomic_at", wraps=MOD._write_text_atomic_at
            ) as spy_atomic:
                buf3 = io.StringIO()
                with contextlib.redirect_stdout(buf3):
                    rc3 = MOD.main([str(venv)])
            self.assertEqual(rc3, 0)
            self.assertEqual(spy_atomic.call_count, 1)
            self.assertIn("upgraded:", buf3.getvalue())
            self.assertEqual(cache_py.read_text(encoding="utf-8"), expected)
            self.assertNotEqual(cache_py.stat().st_ino, ino_old)

    def test_no_fd_leaks_on_success_and_error_paths(self):
        before = _open_fd_set()
        if before is None:
            self.skipTest("/proc/self/fd unavailable")
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            venv, cache_py = _make_venv(root, source=_make_cache_source())
            with contextlib.redirect_stdout(io.StringIO()):
                MOD.main([str(venv)])
                MOD.main([str(venv)])
            old, _ = _make_old_patched_source(version="0.32")
            cache_py.write_text(old, encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                MOD.main([str(venv)])

            # Error paths: missing venv, bad syntax, oversize, symlink.
            for bad_args in (
                [str(root / "does_not_exist")],
                [""],
            ):
                with self.assertRaises(SystemExit):
                    MOD.main(bad_args)
            cache_py.write_text("def broken(:\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                MOD.main([str(venv)])
        after = _open_fd_set()
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
