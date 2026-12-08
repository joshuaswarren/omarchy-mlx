# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Regression tests for scripts/patch-mlx-lm-qwen3-eager-swiglu.py."""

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
from types import CodeType, FunctionType, SimpleNamespace
from unittest import mock

REPO = pathlib.Path(__file__).resolve().parent.parent
SCRIPT = REPO / "scripts" / "patch-mlx-lm-qwen3-eager-swiglu.py"


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


MOD = _load_module("patch_mlx_lm_qwen3_eager_swiglu", SCRIPT)


def _make_qwen3_source(
    *,
    header: str = (
        "from typing import Any, Dict, Optional, Union\n\n"
        "import mlx.core as mx\n"
        "import mlx.nn as nn\n\n"
        "from .activations import swiglu\n\n\n"
    ),
    class_line: str | None = None,
    call_body: str | None = None,
    trailing: str = "",
    newline: str = "\n",
) -> str:
    cls = MOD.FLAG_ANCHOR if class_line is None else class_line
    body = MOD.OLD if call_body is None else call_body
    text = (
        f"{header}"
        f"{cls}"
        "    def __init__(self, dim, hidden_dim):\n"
        "        super().__init__()\n"
        "        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)\n"
        "        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)\n"
        "        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)\n\n"
        f"{body}"
        f"{trailing}"
    )
    if newline != "\n":
        text = text.replace("\n", newline)
    return text


def _make_prev_patched_source(
    prev_body: str,
    *,
    include_os_alias: bool = True,
    include_rows_line: bool = False,
    flag_line: str | None = None,
) -> str:
    prefix = "import os as _os_eager_swiglu\n" if include_os_alias else ""
    fl = MOD.FLAG_LINE if flag_line is None else flag_line
    rl = MOD.ROWS_LINE if include_rows_line else ""
    return _make_qwen3_source(
        class_line=f"{prefix}{fl}{rl}\n\n{MOD.FLAG_ANCHOR}",
        call_body=prev_body,
    )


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
    qwen3_py = models / "qwen3.py"
    if source is not None:
        qwen3_py.write_text(source, encoding="utf-8")
    return venv, qwen3_py


def _open_fd_count() -> int:
    return len(os.listdir("/proc/self/fd"))


class PatchQwen3SourceTests(unittest.TestCase):
    def test_script_has_no_unhardened_open_or_glob_import(self):
        tree = ast.parse(SCRIPT.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertNotEqual(alias.name, "glob")
            if isinstance(node, ast.ImportFrom):
                self.assertNotEqual(node.module, "glob")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                self.assertNotEqual(node.func.id, "open")

    def test_module_constants_preserved(self):
        self.assertEqual(MOD.TARGET_FILENAME, "qwen3.py")
        self.assertEqual(MOD.MAX_SOURCE_BYTES, 16 * 1024 * 1024)
        self.assertEqual(MOD.MARKER, "_EAGER_SWIGLU")
        self.assertEqual(MOD.FLAG_ANCHOR, "class MLP(nn.Module):\n")
        self.assertIn("MLX_OMARCHY_EAGER_SWIGLU", MOD.FLAG_LINE)
        self.assertIn("MLX_OMARCHY_EAGER_SWIGLU_ROWS", MOD.ROWS_LINE)
        self.assertTrue(MOD.FLAG_NEW.startswith("import os as _os_eager_swiglu\n"))
        self.assertIn("x.shape[-2] <= _EAGER_SWIGLU_ROWS", MOD.NEW)
        self.assertIn("x.shape[-2] <= 8", MOD.PREV8_NEW)
        self.assertIn("x.shape[-2] == 1", MOD.PREV_NEW)
        self.assertIn("swiglu(self.gate_proj(x), self.up_proj(x))", MOD.OLD)

    def test_fresh_patch_and_idempotence(self):
        src = _make_qwen3_source()
        status, patched = MOD.patch_qwen3_source(src, "qwen3.py")
        self.assertEqual(status, "patched")
        assert patched is not None
        tree = ast.parse(patched)
        self.assertTrue(MOD._has_top_level_os_alias(tree))
        self.assertIn(MOD.FLAG_NEW, patched)
        self.assertIn(MOD.NEW, patched)
        self.assertNotIn(MOD.OLD, patched)
        self.assertEqual(
            patched.count("return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))"),
            1,
        )

        status2, patched2 = MOD.patch_qwen3_source(patched, "qwen3.py")
        self.assertEqual(status2, "already_patched")
        self.assertIsNone(patched2)

    def test_prefill_exposes_only_eligible_swiglu(self):
        _, patched = MOD.patch_qwen3_source(_make_qwen3_source(), "qwen3.py")
        assert patched is not None
        tree = ast.parse(patched)
        mlp = next(node for node in tree.body if isinstance(node, ast.ClassDef))
        call = next(
            node for node in mlp.body
            if isinstance(node, ast.FunctionDef) and node.name == "__call__"
        )
        routes = []

        def compiled(gate, up):
            routes.append("compiled")
            return gate * up

        def sigmoid(value):
            routes.append("eager")
            return value / 2

        namespace = {
            "mx": SimpleNamespace(array=object, sigmoid=sigmoid, device_info=mock.Mock()),
            "swiglu": compiled,
            "_os_eager_swiglu": os,
            "_EAGER_SWIGLU": True,
            "_EAGER_SWIGLU_ROWS": 1,
        }
        compiled_call = compile(ast.Module(body=[call], type_ignores=[]), "qwen3.py", "exec")
        call_code = next(
            constant for constant in compiled_call.co_consts
            if isinstance(constant, CodeType) and constant.co_name == "__call__"
        )
        call_route = FunctionType(call_code, namespace)
        def mlp(weight_shape, bits=4, group_size=64):
            def proj(value):
                return mock.Mock(return_value=value, bits=bits, group_size=group_size,
                                 weight=SimpleNamespace(shape=weight_shape))
            return SimpleNamespace(gate_proj=proj(2), up_proj=proj(3), down_proj=lambda value: value)

        models = {"4b": mlp((9728, 320)), "2b": mlp((6144, 256)), "2b-q8": mlp((6144, 256), bits=8),
                  "k2016": mlp((6144, 252))}
        cases = (
            (None, "G14C", (1, 2048, 2560), "eager"),
            (None, "G14C", (1, 4096, 2560), "eager"),
            (None, "G14C", (1, 1024, 2560), "compiled"),
            (None, "G13G", (1, 2048, 2560), "eager"),
            (None, "G13G", (1, 1023, 2560), "eager"),
            (None, "G13G", (1, 128, 2560), "eager"),
            (None, "G13G", (1, 127, 2560), "compiled"),
            ("1", "G13G", (1, 2048, 2560), "eager"),
            ("0", "G13G", (1, 2048, 2560), "compiled"),
            (None, "G13C", (1, 2048, 2560), "compiled"),
            ("1", "G13C", (1, 2048, 2560), "compiled"),
            ("1", "G14C", (1, 1024, 2560), "eager"),
            ("0", "G14C", (1, 2048, 2560), "compiled"),
            ("1", "G14C", (1, 2049, 2560), "eager"),
            ("1", "G14C", (1, 2047, 2560), "eager"),
            (None, "G14C", (1, 2047, 2560), "compiled"),
            ("1", "G14C", (1, 1023, 2560), "eager"),
            ("1", "G14C", (1, 128, 2560), "eager"),
            ("1", "G14C", (1, 127, 2560), "compiled"),
            ("1", "G14C", (2, 2048, 2560), "compiled"),
            ("1", "G14C", (1, 2048, 2048), "compiled"),
            ("0", "G13G", (1, 1, 2560), "eager"),
            # Other shapes: the M1 default and the forced fold take any Q4 group-64 shape with whole
            # 32-column and 64-deep tiles; the M2 Max default stays on the Qwen3-4B FFN.
            (None, "G13G", (1, 2047, 2048), "eager", "2b"),
            (None, "G14C", (1, 2048, 2048), "compiled", "2b"),
            ("1", "G14C", (1, 2048, 2048), "eager", "2b"),
            (None, "G13G", (1, 2047, 2048), "compiled", "2b-q8"),
            ("1", "G13G", (1, 2047, 2016), "compiled", "k2016"),
        )
        flag_name = "MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU"
        for flag, gpu, shape, route, *model_key in cases:
            model = models[model_key[0] if model_key else "4b"]
            with self.subTest(flag=flag, gpu=gpu, shape=shape, model=model_key), mock.patch.dict(os.environ):
                if flag is None:
                    os.environ.pop(flag_name, None)
                else:
                    os.environ[flag_name] = flag
                namespace["mx"].device_info.return_value = {
                    "device_name": {"G14C": "Apple M2 Max (G14C B1)", "G13G": "Apple M1 (G13G B1)",
                                    "G13C": "Apple M1 Max (G13C C0)"}[gpu]
                }
                routes.clear()
                call_route(model, SimpleNamespace(shape=shape, ndim=len(shape)))
                self.assertEqual(routes, [route])

    def test_repatch_from_previous_routes(self):
        for prev_body in (MOD.PREV_NEW, MOD.PREV8_NEW, MOD.PREV_BOUNDED_NEW, MOD.PREV_PREFILL512_NEW,
                          MOD.PREV_M2MAX_NEW, MOD.PREV_M1_NEW):
            name = prev_body.splitlines()[1]
            for has_rows in (False, True):
                with self.subTest(prev=name, has_rows=has_rows):
                    src = _make_prev_patched_source(
                        prev_body, include_rows_line=has_rows
                    )
                    status, upgraded = MOD.patch_qwen3_source(src, "qwen3.py")
                    self.assertEqual(status, "repatched")
                    assert upgraded is not None
                    tree = ast.parse(upgraded)
                    self.assertTrue(MOD._has_top_level_os_alias(tree))
                    self.assertIn(MOD.NEW, upgraded)
                    self.assertNotIn(prev_body, upgraded)
                    self.assertEqual(upgraded.count(MOD.FLAG_LINE), 1)
                    self.assertEqual(upgraded.count(MOD.ROWS_LINE), 1)

                    status2, upgraded2 = MOD.patch_qwen3_source(upgraded, "qwen3.py")
                    self.assertEqual(status2, "already_patched")
                    self.assertIsNone(upgraded2)

    def test_already_patched_refusals(self):
        _, fresh = MOD.patch_qwen3_source(_make_qwen3_source(), "qwen3.py")
        assert fresh is not None

        # Missing top-level os alias on already-patched file.
        no_alias = fresh.replace("import os as _os_eager_swiglu\n", "", 1)
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_source(no_alias, "qwen3.py")
        self.assertIn("missing top-level import os as _os_eager_swiglu", str(ctx.exception))

        # Non-top-level os alias (inside function) is rejected.
        indented_alias = fresh.replace(
            "import os as _os_eager_swiglu\n",
            "def _f():\n    import os as _os_eager_swiglu\n",
            1,
        )
        with self.assertRaises(SystemExit) as ctx2:
            MOD.patch_qwen3_source(indented_alias, "qwen3.py")
        self.assertIn("missing top-level import os as _os_eager_swiglu", str(ctx2.exception))

        # Wrong alias name is rejected.
        wrong_alias = fresh.replace(
            "import os as _os_eager_swiglu\n", "import os as _other\n", 1
        )
        with self.assertRaises(SystemExit) as ctx3:
            MOD.patch_qwen3_source(wrong_alias, "qwen3.py")
        self.assertIn("missing top-level import os as _os_eager_swiglu", str(ctx3.exception))

        # Ambiguous / corrupted combinations with MARKER present.
        ambiguous_cases = {
            "marker_only": f"# {MOD.MARKER}\nx = 1\n",
            "new_and_prev": fresh + f'\nDOC = """\n{MOD.PREV_NEW}"""\n',
            "new_and_prev8": fresh + f'\nDOC = """\n{MOD.PREV8_NEW}"""\n',
            "new_and_old": fresh + f'\nDOC = """\n{MOD.OLD}"""\n',
            "dup_new": fresh + f'\nDOC = """\n{MOD.NEW}"""\n',
            "dup_rows": fresh + f'\nDOC = """\n{MOD.ROWS_LINE}"""\n',
            "dup_flag": fresh + f'\nDOC = """\n{MOD.FLAG_LINE}"""\n',
            "missing_flag_line": fresh.replace(MOD.FLAG_LINE, "", 1),
            "midline_rows": fresh.replace(
                MOD.ROWS_LINE, "if True:\n    " + MOD.ROWS_LINE, 1
            ),
            "midline_new": fresh.replace(
                MOD.NEW,
                f'    DOC = """x{MOD.NEW}"""\n',
                1,
            ),
        }
        for label, bad_src in ambiguous_cases.items():
            with self.subTest(case=label):
                ast.parse(bad_src)
                with self.assertRaises(SystemExit) as ctx_amb:
                    MOD.patch_qwen3_source(bad_src, "qwen3.py")
                self.assertIn("patched content not recognized", str(ctx_amb.exception))

    def test_repatch_refusals(self):
        prev_src = _make_prev_patched_source(MOD.PREV_NEW)

        # Both PREV8_NEW and PREV_NEW present.
        both_prevs = prev_src + f'\nDOC = """\n{MOD.PREV8_NEW}"""\n'
        ast.parse(both_prevs)
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_source(both_prevs, "qwen3.py")
        self.assertIn("patched content not recognized", str(ctx.exception))

        # PREV_NEW alongside OLD.
        prev_and_old = prev_src + f'\nDOC = """\n{MOD.OLD}"""\n'
        ast.parse(prev_and_old)
        with self.assertRaises(SystemExit) as ctx2:
            MOD.patch_qwen3_source(prev_and_old, "qwen3.py")
        self.assertIn("patched content not recognized", str(ctx2.exception))

        # Duplicate PREV_NEW.
        dup_prev = prev_src + f'\nDOC = """\n{MOD.PREV_NEW}"""\n'
        ast.parse(dup_prev)
        with self.assertRaises(SystemExit) as ctx3:
            MOD.patch_qwen3_source(dup_prev, "qwen3.py")
        self.assertIn("patched content not recognized", str(ctx3.exception))

        # Mid-line PREV_NEW (count == 1, preceded by non-newline).
        midline_prev = prev_src.replace(
            MOD.PREV_NEW,
            f'    DOC = """x{MOD.PREV_NEW}"""\n',
            1,
        )
        ast.parse(midline_prev)
        self.assertEqual(midline_prev.count(MOD.PREV_NEW), 1)
        with self.assertRaises(SystemExit) as ctx4:
            MOD.patch_qwen3_source(midline_prev, "qwen3.py")
        self.assertIn("patched content not recognized", str(ctx4.exception))

        # Missing FLAG_LINE during repatch.
        missing_flag = _make_prev_patched_source(MOD.PREV_NEW, flag_line="")
        with self.assertRaises(SystemExit) as ctx5:
            MOD.patch_qwen3_source(missing_flag, "qwen3.py")
        self.assertIn("flag line not unique in qwen3.py; refusing to repatch", str(ctx5.exception))

        # Duplicate FLAG_LINE during repatch.
        dup_flag = prev_src + f'\nDOC = """\n{MOD.FLAG_LINE}"""\n'
        ast.parse(dup_flag)
        with self.assertRaises(SystemExit) as ctx6:
            MOD.patch_qwen3_source(dup_flag, "qwen3.py")
        self.assertIn("flag line not unique in qwen3.py; refusing to repatch", str(ctx6.exception))

        # Mid-line FLAG_LINE during repatch.
        midline_flag = prev_src.replace(
            MOD.FLAG_LINE, "if True:\n    " + MOD.FLAG_LINE, 1
        )
        ast.parse(midline_flag)
        with self.assertRaises(SystemExit) as ctx7:
            MOD.patch_qwen3_source(midline_flag, "qwen3.py")
        self.assertIn("flag line not unique in qwen3.py; refusing to repatch", str(ctx7.exception))

        # Duplicate ROWS_LINE when ROWS_LINE already present during repatch.
        prev_with_rows = _make_prev_patched_source(
            MOD.PREV8_NEW, include_rows_line=True
        )
        dup_rows = prev_with_rows + f'\nDOC = """\n{MOD.ROWS_LINE}"""\n'
        ast.parse(dup_rows)
        with self.assertRaises(SystemExit) as ctx8:
            MOD.patch_qwen3_source(dup_rows, "qwen3.py")
        self.assertIn("rows line not unique in qwen3.py; refusing to repatch", str(ctx8.exception))

        # Mid-line ROWS_LINE during repatch.
        midline_rows = prev_with_rows.replace(
            MOD.ROWS_LINE, "if True:\n    " + MOD.ROWS_LINE, 1
        )
        ast.parse(midline_rows)
        with self.assertRaises(SystemExit) as ctx9:
            MOD.patch_qwen3_source(midline_rows, "qwen3.py")
        self.assertIn("rows line not unique in qwen3.py; refusing to repatch", str(ctx9.exception))

        # Missing os alias during repatch.
        prev_no_alias = _make_prev_patched_source(
            MOD.PREV_NEW, include_os_alias=False
        )
        with self.assertRaises(SystemExit) as ctx10:
            MOD.patch_qwen3_source(prev_no_alias, "qwen3.py")
        self.assertIn(
            "repatched output missing top-level import os as _os_eager_swiglu",
            str(ctx10.exception),
        )

        # Repatched output fails ast.parse.
        real_parse = ast.parse
        call_count = 0

        def fail_second_parse(source, *args, **kwargs):
            nonlocal call_count
            call_count += 1
            if call_count == 2:
                raise SyntaxError("bad repatch")
            return real_parse(source, *args, **kwargs)

        with mock.patch.object(MOD.ast, "parse", side_effect=fail_second_parse):
            with self.assertRaises(SystemExit) as ctx11:
                MOD.patch_qwen3_source(prev_src, "qwen3.py")
        self.assertIn("repatched output failed syntax check", str(ctx11.exception))

    def test_fresh_patch_refusals(self):
        # Invalid Python syntax and embedded NUL byte.
        for bad in ("def broken(:\n    pass\n", "x = 1\n\x00y = 2\n"):
            with self.subTest(bad=bad):
                with self.assertRaises(SystemExit) as ctx:
                    MOD.patch_qwen3_source(bad, "qwen3.py")
                self.assertIn("invalid Python syntax", str(ctx.exception))

        # Missing, duplicate, and mid-line OLD.
        missing_old = _make_qwen3_source(call_body="    def __call__(self, x):\n        return x\n")
        with self.assertRaises(SystemExit) as ctx:
            MOD.patch_qwen3_source(missing_old, "qwen3.py")
        self.assertIn("MLP anchor not unique in qwen3.py; refusing to patch", str(ctx.exception))

        dup_old = _make_qwen3_source(trailing=f'\nDOC = """\n{MOD.OLD}"""\n')
        ast.parse(dup_old)
        with self.assertRaises(SystemExit) as ctx2:
            MOD.patch_qwen3_source(dup_old, "qwen3.py")
        self.assertIn("MLP anchor not unique in qwen3.py; refusing to patch", str(ctx2.exception))

        midline_old = _make_qwen3_source(
            call_body=f'    DOC = """x{MOD.OLD}"""\n'
        )
        ast.parse(midline_old)
        self.assertEqual(midline_old.count(MOD.OLD), 1)
        with self.assertRaises(SystemExit) as ctx3:
            MOD.patch_qwen3_source(midline_old, "qwen3.py")
        self.assertIn("MLP anchor not unique in qwen3.py; refusing to patch", str(ctx3.exception))

        # Missing, duplicate, and indented FLAG_ANCHOR.
        missing_cls = _make_qwen3_source(class_line="class OtherMLP(nn.Module):\n")
        with self.assertRaises(SystemExit) as ctx4:
            MOD.patch_qwen3_source(missing_cls, "qwen3.py")
        self.assertIn("class anchor not unique in qwen3.py; refusing to patch", str(ctx4.exception))

        dup_cls = _make_qwen3_source(trailing=f'\nDOC = """\n{MOD.FLAG_ANCHOR}"""\n')
        ast.parse(dup_cls)
        with self.assertRaises(SystemExit) as ctx5:
            MOD.patch_qwen3_source(dup_cls, "qwen3.py")
        self.assertIn("class anchor not unique in qwen3.py; refusing to patch", str(ctx5.exception))

        # Keep OLD at 4 spaces so OLD check passes and FLAG_ANCHOR check fires.
        indented_cls_valid = (
            "class Outer:\n"
            "    class MLP(nn.Module):\n"
            "        pass\n"
            "class Other:\n"
            + MOD.OLD
        )
        ast.parse(indented_cls_valid)
        with self.assertRaises(SystemExit) as ctx6:
            MOD.patch_qwen3_source(indented_cls_valid, "qwen3.py")
        self.assertIn("class anchor not unique in qwen3.py; refusing to patch", str(ctx6.exception))

        # Patched output fails ast.parse.
        real_parse = ast.parse
        calls = 0

        def fail_second(source, *args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                raise SyntaxError("bad patched")
            return real_parse(source, *args, **kwargs)

        with mock.patch.object(MOD.ast, "parse", side_effect=fail_second):
            with self.assertRaises(SystemExit) as ctx7:
                MOD.patch_qwen3_source(_make_qwen3_source(), "qwen3.py")
        self.assertIn("patched output failed syntax check", str(ctx7.exception))

        # Patched output missing os alias (guard check).
        with mock.patch.object(MOD, "_has_top_level_os_alias", return_value=False):
            with self.assertRaises(SystemExit) as ctx8:
                MOD.patch_qwen3_source(_make_qwen3_source(), "qwen3.py")
        self.assertIn(
            "patched output missing top-level import os as _os_eager_swiglu",
            str(ctx8.exception),
        )


class VenvDiscoveryTests(unittest.TestCase):
    def test_normalize_venv_prefix_and_py_dir_sort_key(self):
        self.assertEqual(MOD._normalize_venv_prefix("/"), "/")
        self.assertEqual(MOD._normalize_venv_prefix("///"), "/")
        self.assertEqual(MOD._normalize_venv_prefix("/tmp/venv///"), "/tmp/venv")
        self.assertEqual(MOD._normalize_venv_prefix("."), ".")

        names = [
            "python3foo",
            "python3.14",
            "python3.12.2",
            "python3.9",
            "python3.11.10",
            "python3.14.1",
            "python3.10",
            "python3",
            "python310",
            "python3.14t",
            "python3.١",  # non-ASCII digit must fall into bucket 1
        ]
        ordered = sorted(names, key=MOD._py_dir_sort_key)
        self.assertEqual(
            ordered,
            [
                "python3",
                "python3.9",
                "python3.10",
                "python3.11.10",
                "python3.12.2",
                "python3.14",
                "python3.14.1",
                "python3.14t",
                "python3.١",
                "python310",
                "python3foo",
            ],
        )

    def test_venv_root_symlink_followed_and_glob_metachars_and_trailing_slash(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            real_venv, q_py = _make_venv(
                root, venv_name="venv[1]*?", source=_make_qwen3_source()
            )
            link1 = root / "venv-link"
            link1.symlink_to(real_venv)
            link2 = root / "venv-link2"
            link2.symlink_to(link1)

            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([str(link2) + "///"])
            self.assertEqual(rc, 0)
            self.assertIn(
                f"patched: {link2}/lib/python3.14/site-packages/mlx_lm/models/qwen3.py",
                buf.getvalue(),
            )
            self.assertIn(MOD.NEW, q_py.read_text(encoding="utf-8"))

            # Direct literal glob metacharacters path also works.
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                rc2 = MOD.main([str(real_venv)])
            self.assertEqual(rc2, 0)
            self.assertIn("already patched:", buf2.getvalue())

    def test_numeric_version_order_picks_lowest_version_first(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv, q_39 = _make_venv(
                root, py_dir="python3.9", source=_make_qwen3_source()
            )
            _, q_314 = _make_venv(
                root, py_dir="python3.14", source=_make_qwen3_source()
            )
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([str(venv)])
            self.assertEqual(rc, 0)
            self.assertIn("python3.9", buf.getvalue())
            self.assertIn(MOD.NEW, q_39.read_text(encoding="utf-8"))
            self.assertIn(MOD.OLD, q_314.read_text(encoding="utf-8"))

    def test_invalid_venv_roots(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            for bad in ("", "bad\x00venv", 123):  # type: ignore[arg-type]
                with self.subTest(bad=bad):
                    with self.assertRaises(SystemExit) as ctx:
                        with MOD._open_qwen3_target(bad):
                            pass
                    self.assertIn("invalid venv path", str(ctx.exception))

            missing = root / "does-not-exist"
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(missing)])
            self.assertIn("mlx_lm/models not found under", str(ctx.exception))

            dangling = root / "dangling-venv"
            dangling.symlink_to(missing)
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(dangling)])
            self.assertIn("mlx_lm/models not found under", str(ctx.exception))

            reg = root / "file-venv"
            reg.write_text("hi", encoding="utf-8")
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(reg)])
            self.assertIn("mlx_lm/models not found under", str(ctx.exception))

            fifo = root / "fifo-venv"
            os.mkfifo(fifo)
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(fifo)])
            self.assertIn("mlx_lm/models not found under", str(ctx.exception))

            # Symlink loop at venv root.
            loop_a = root / "loop-a"
            loop_b = root / "loop-b"
            loop_a.symlink_to(loop_b)
            loop_b.symlink_to(loop_a)
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(loop_a)])
            self.assertIn("cannot open directory", str(ctx.exception))

            # Missing lib under valid venv.
            empty_venv = root / "empty-venv"
            empty_venv.mkdir()
            with self.assertRaises(SystemExit) as ctx:
                MOD.main([str(empty_venv)])
            self.assertIn("mlx_lm/models not found under", str(ctx.exception))

    def test_symlink_refused_at_every_hop_beneath_venv(self):
        hops = ("lib", "python3.14", "site-packages", "mlx_lm", "models", "qwen3.py")
        for hop in hops:
            with self.subTest(hop=hop), tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                outside = root / "outside"
                outside_models = outside / "lib" / "python3.14" / "site-packages" / "mlx_lm" / "models"
                outside_models.mkdir(parents=True)
                outside_q = outside_models / "qwen3.py"
                orig = _make_qwen3_source()
                outside_q.write_text(orig, encoding="utf-8")

                venv = root / "venv"
                chain = [
                    ("lib", outside / "lib"),
                    ("python3.14", outside / "lib" / "python3.14"),
                    ("site-packages", outside / "lib" / "python3.14" / "site-packages"),
                    ("mlx_lm", outside / "lib" / "python3.14" / "site-packages" / "mlx_lm"),
                    ("models", outside_models),
                    ("qwen3.py", outside_q),
                ]
                cur = venv
                cur.mkdir()
                for part, outside_target in chain:
                    nxt = cur / part
                    if part == hop:
                        nxt.symlink_to(outside_target)
                        break
                    nxt.mkdir()
                    cur = nxt

                with self.assertRaises(SystemExit) as ctx:
                    MOD.main([str(venv)])
                msg = str(ctx.exception)
                self.assertIn("refusing to", msg)
                self.assertIn("symlink", msg)
                self.assertEqual(outside_q.read_text(encoding="utf-8"), orig)

    def test_non_directory_and_fifo_refused_at_every_hop_beneath_venv(self):
        hops = ("lib", "python3.14", "site-packages", "mlx_lm", "models")
        for kind in ("file", "fifo"):
            for hop in hops:
                with self.subTest(kind=kind, hop=hop), tempfile.TemporaryDirectory() as td:
                    root = pathlib.Path(td)
                    venv = root / "venv"
                    cur = venv
                    cur.mkdir()
                    for part in hops:
                        nxt = cur / part
                        if part == hop:
                            if kind == "file":
                                nxt.write_text("not a dir", encoding="utf-8")
                            else:
                                os.mkfifo(nxt)
                            break
                        nxt.mkdir()
                        cur = nxt

                    with self.assertRaises(SystemExit) as ctx:
                        MOD.main([str(venv)])
                    self.assertIn("not a directory", str(ctx.exception))

    def test_per_candidate_skip_on_failure_and_deferred_refusals(self):
        # First candidate fails for each failure class; second candidate succeeds.
        for failure_kind in (
            "symlink_py",
            "symlink_site",
            "symlink_mlx_lm",
            "symlink_models",
            "file_py",
            "fifo_py",
            "eacces_py",
            "no_exec_py",
            "missing_site",
            "empty_models",
        ):
            with self.subTest(failure_kind=failure_kind), tempfile.TemporaryDirectory() as td:
                root = pathlib.Path(td)
                venv, q_good = _make_venv(
                    root, py_dir="python3.14", source=_make_qwen3_source()
                )
                lib = venv / "lib"
                bad_py = lib / "python3.9"
                outside = root / "outside"
                outside.mkdir()
                chmod_targets: list[pathlib.Path] = []
                try:
                    if failure_kind == "symlink_py":
                        bad_py.symlink_to(outside)
                    elif failure_kind == "symlink_site":
                        bad_py.mkdir()
                        (bad_py / "site-packages").symlink_to(outside)
                    elif failure_kind == "symlink_mlx_lm":
                        sp = bad_py / "site-packages"
                        sp.mkdir(parents=True)
                        (sp / "mlx_lm").symlink_to(outside)
                    elif failure_kind == "symlink_models":
                        ml = bad_py / "site-packages" / "mlx_lm"
                        ml.mkdir(parents=True)
                        (ml / "models").symlink_to(outside)
                    elif failure_kind == "file_py":
                        bad_py.write_text("file", encoding="utf-8")
                    elif failure_kind == "fifo_py":
                        os.mkfifo(bad_py)
                    elif failure_kind == "eacces_py":
                        bad_py.mkdir()
                        os.chmod(bad_py, 0o000)
                        chmod_targets.append(bad_py)
                    elif failure_kind == "no_exec_py":
                        bad_py.mkdir()
                        os.chmod(bad_py, 0o400)
                        chmod_targets.append(bad_py)
                    elif failure_kind == "missing_site":
                        bad_py.mkdir()
                    elif failure_kind == "empty_models":
                        (bad_py / "site-packages" / "mlx_lm" / "models").mkdir(
                            parents=True
                        )

                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = MOD.main([str(venv)])
                    self.assertEqual(rc, 0)
                    self.assertIn("python3.14", buf.getvalue())
                    self.assertIn(MOD.NEW, q_good.read_text(encoding="utf-8"))
                finally:
                    for p in chmod_targets:
                        os.chmod(p, 0o700)

    def test_no_candidate_resolves_refusal_priority(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)

            # 1) Empty models dir with no qwen3.py -> reports qwen3.py not found.
            venv1, _ = _make_venv(root, venv_name="v1", source=None)
            with self.assertRaises(SystemExit) as ctx1:
                MOD.main([str(venv1)])
            self.assertIn("qwen3.py not found under", str(ctx1.exception))

            # 2) File candidate + symlink candidate -> symlink refusal wins.
            venv2 = root / "v2"
            lib2 = venv2 / "lib"
            lib2.mkdir(parents=True)
            (lib2 / "python3.9").write_text("file", encoding="utf-8")
            (lib2 / "python3.14").symlink_to(root)
            with self.assertRaises(SystemExit) as ctx2:
                MOD.main([str(venv2)])
            self.assertIn("refusing to traverse symlink", str(ctx2.exception))

            # 3) Missing site-packages only -> mlx_lm/models not found.
            venv3 = root / "v3"
            (venv3 / "lib" / "python3.14").mkdir(parents=True)
            with self.assertRaises(SystemExit) as ctx3:
                MOD.main([str(venv3)])
            self.assertIn("mlx_lm/models not found under", str(ctx3.exception))

            # 4) Poisoned qwen3.py (symlink) in first candidate fails immediately,
            #    even if a second candidate has a valid qwen3.py.
            venv4, q_good = _make_venv(
                root, venv_name="v4", py_dir="python3.14", source=_make_qwen3_source()
            )
            bad_models = venv4 / "lib" / "python3.9" / "site-packages" / "mlx_lm" / "models"
            bad_models.mkdir(parents=True)
            (bad_models / "qwen3.py").symlink_to(q_good)
            with self.assertRaises(SystemExit) as ctx4:
                MOD.main([str(venv4)])
            self.assertIn("refusing to read symlink", str(ctx4.exception))
            self.assertIn(MOD.OLD, q_good.read_text(encoding="utf-8"))

    @unittest.skipIf(os.geteuid() == 0, "permission mode tests require non-root")
    def test_search_only_and_unsearchable_directories(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv, q_py = _make_venv(root, source=_make_qwen3_source())
            py_dir = venv / "lib" / "python3.14"
            site_dir = py_dir / "site-packages"
            mlx_dir = site_dir / "mlx_lm"
            models_dir = mlx_dir / "models"

            # Search-only intermediate hops (0o100) and write+search models (0o300)
            # require kernel/CPython O_PATH or O_SEARCH support.
            if hasattr(os, "O_PATH") or hasattr(os, "O_SEARCH"):
                os.chmod(models_dir, 0o300)
                os.chmod(mlx_dir, 0o100)
                os.chmod(site_dir, 0o100)
                os.chmod(py_dir, 0o100)
                os.chmod(venv, 0o100)
                try:
                    buf = io.StringIO()
                    with contextlib.redirect_stdout(buf):
                        rc = MOD.main([str(venv)])
                    self.assertEqual(rc, 0)
                    self.assertIn("patched:", buf.getvalue())
                finally:
                    os.chmod(venv, 0o700)
                    os.chmod(py_dir, 0o700)
                    os.chmod(site_dir, 0o700)
                    os.chmod(mlx_dir, 0o700)
                    os.chmod(models_dir, 0o700)
                self.assertIn(MOD.NEW, q_py.read_text(encoding="utf-8"))

            # lib 0o100 (search-only, not readable) fails because lib needs O_RDONLY.
            lib_dir = venv / "lib"
            os.chmod(lib_dir, 0o100)
            try:
                with self.assertRaises(SystemExit) as ctx:
                    MOD.main([str(venv)])
                self.assertIn("cannot open directory", str(ctx.exception))
            finally:
                os.chmod(lib_dir, 0o700)

            # lib 0o400 (readable, not searchable) fails via '.' probe.
            os.chmod(lib_dir, 0o400)
            try:
                with self.assertRaises(SystemExit) as ctx2:
                    MOD.main([str(venv)])
                self.assertIn("cannot open directory", str(ctx2.exception))
            finally:
                os.chmod(lib_dir, 0o700)

            # venv 0o000 fails cleanly.
            os.chmod(venv, 0o000)
            try:
                with self.assertRaises(SystemExit) as ctx3:
                    MOD.main([str(venv)])
                self.assertIn("cannot open directory", str(ctx3.exception))
            finally:
                os.chmod(venv, 0o700)

            # models 0o000 fails cleanly (O_PATH + lstat('.') catches it).
            os.chmod(models_dir, 0o000)
            try:
                with self.assertRaises(SystemExit) as ctx4:
                    MOD.main([str(venv)])
                self.assertIn("cannot open directory", str(ctx4.exception))
            finally:
                os.chmod(models_dir, 0o700)

    def test_try_open_dir_fd_o_search_toctou_and_dot_probe_enoent(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            parent_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                # Simulate EACCES on O_RDONLY, then verify O_SEARCH fallback flags retain
                # O_DIRECTORY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW (when nofollow).
                fake_o_search = 1 << 29
                required_base = (
                    getattr(os, "O_DIRECTORY", 0)
                    | getattr(os, "O_NONBLOCK", 0)
                    | getattr(os, "O_CLOEXEC", 0)
                )
                nofollow_flag = getattr(os, "O_NOFOLLOW", 0)
                seen_flags: list[int] = []

                def record_and_fail(path, flags, *args, **kwargs):
                    seen_flags.append(flags)
                    if len(seen_flags) == 1:
                        raise OSError(errno.EACCES, "denied")
                    raise OSError(errno.ELOOP, "symlink")

                with (
                    mock.patch.object(
                        MOD.os, "O_SEARCH", fake_o_search, create=True
                    ),
                    mock.patch.object(MOD.os, "open", side_effect=record_and_fail),
                ):
                    fd, refusal, is_sym = MOD._try_open_dir_fd(
                        parent_fd,
                        "sub",
                        str(root / "sub"),
                        follow_symlinks=False,
                        allow_search_only=True,
                    )
                self.assertIsNone(fd)
                self.assertTrue(is_sym)
                assert refusal is not None
                self.assertIn("refusing to traverse symlink", refusal)
                self.assertGreaterEqual(len(seen_flags), 2)
                self.assertEqual(seen_flags[1] & fake_o_search, fake_o_search)
                for fl in seen_flags:
                    self.assertEqual(fl & required_base, required_base)
                    self.assertEqual(fl & nofollow_flag, nofollow_flag)

                # Simulate EACCES on O_RDONLY, then ENOENT/ELOOP/ENOTDIR on O_SEARCH retry.
                for alt_errno, expect_msg, expect_sym in (
                    (errno.ENOENT, None, False),
                    (errno.ELOOP, "refusing to traverse symlink", True),
                    (errno.ENOTDIR, "not a directory", False),
                ):
                    with self.subTest(alt_errno=alt_errno):
                        side_effects = [
                            OSError(errno.EACCES, "denied"),
                            OSError(alt_errno, "changed"),
                        ]
                        with (
                            mock.patch.object(
                                MOD.os, "O_SEARCH", fake_o_search, create=True
                            ),
                            mock.patch.object(
                                MOD.os, "open", side_effect=side_effects
                            ),
                        ):
                            fd, refusal, is_sym = MOD._try_open_dir_fd(
                                parent_fd,
                                "sub",
                                str(root / "sub"),
                                follow_symlinks=False,
                                allow_search_only=True,
                            )
                        self.assertIsNone(fd)
                        self.assertEqual(is_sym, expect_sym)
                        if expect_msg is None:
                            self.assertIsNone(refusal)
                        else:
                            assert refusal is not None
                            self.assertIn(expect_msg, refusal)

                # Simulate concurrent directory unlink during lstat(".") and
                # non-OSError BaseException fd cleanup in _try_open_dir_fd.
                sub = root / "vanished"
                sub.mkdir()
                with mock.patch.object(
                    MOD.os, "lstat", side_effect=OSError(errno.ENOENT, "gone")
                ):
                    fd, refusal, is_sym = MOD._try_open_dir_fd(
                        parent_fd,
                        "vanished",
                        str(sub),
                        follow_symlinks=False,
                        allow_search_only=True,
                    )
                self.assertIsNone(fd)
                self.assertIsNone(refusal)
                self.assertFalse(is_sym)

                before_fds = _open_fd_count() if os.path.isdir("/proc/self/fd") else None
                with mock.patch.object(
                    MOD.os, "lstat", side_effect=KeyboardInterrupt("abort")
                ):
                    with self.assertRaises(KeyboardInterrupt):
                        MOD._try_open_dir_fd(
                            parent_fd,
                            "vanished",
                            str(sub),
                            follow_symlinks=False,
                            allow_search_only=True,
                        )
                if before_fds is not None:
                    self.assertEqual(_open_fd_count(), before_fds)

                # Simulate macOS O_SEARCH fallback on venv root (parent_fd=None).
                real_open = os.open
                root_flags: list[int] = []

                def fake_open(path, flags, *args, **kwargs):
                    root_flags.append(flags)
                    if len(root_flags) == 1:
                        raise OSError(errno.EACCES, "denied")
                    return real_open(path, os.O_RDONLY | os.O_DIRECTORY)

                with (
                    mock.patch.object(
                        MOD.os, "O_SEARCH", fake_o_search, create=True
                    ),
                    mock.patch.object(MOD.os, "open", side_effect=fake_open),
                ):
                    fd, refusal, is_sym = MOD._try_open_dir_fd(
                        None,
                        str(sub),
                        str(sub),
                        follow_symlinks=True,
                        allow_search_only=True,
                    )
                self.assertIsNotNone(fd)
                assert fd is not None
                MOD._close_fd(fd)
                self.assertIsNone(refusal)
                self.assertFalse(is_sym)
                self.assertEqual(len(root_flags), 2)
                self.assertEqual(root_flags[1] & fake_o_search, fake_o_search)
                self.assertEqual(root_flags[1] & nofollow_flag, 0)

                # Simulate os.listdir failure on lib_fd.
                venv, _ = _make_venv(root, source=_make_qwen3_source())
                with mock.patch.object(
                    MOD.os, "listdir", side_effect=OSError(errno.EIO, "io err")
                ):
                    with self.assertRaises(SystemExit) as ctx_ls:
                        MOD.main([str(venv)])
                self.assertIn("cannot list directory", str(ctx_ls.exception))
            finally:
                MOD._close_fd(parent_fd)


class BoundedReadTests(unittest.TestCase):
    def test_read_rejects_invalid_names_and_negative_max_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            dir_fd = os.open(td, os.O_RDONLY | os.O_DIRECTORY)
            try:
                for bad in ("", "bad\x00name", 42):  # type: ignore[arg-type]
                    with self.subTest(bad=bad):
                        with self.assertRaises(SystemExit) as ctx:
                            MOD._read_regular_text(
                                bad, dir_fd=dir_fd, display_path="x"
                            )
                        self.assertIn("invalid path", str(ctx.exception))

                for bad_rel in (".", "..", "a/b", "qwen3.py/"):
                    with self.subTest(bad_rel=bad_rel):
                        with self.assertRaises(SystemExit) as ctx:
                            MOD._read_regular_text(
                                bad_rel, dir_fd=dir_fd, display_path=bad_rel
                            )
                        self.assertIn("not a regular file", str(ctx.exception))

                with self.assertRaises(SystemExit) as ctx:
                    MOD._read_regular_text(
                        "qwen3.py",
                        dir_fd=dir_fd,
                        display_path="qwen3.py",
                        max_bytes=-1,
                    )
                self.assertIn("invalid max_bytes", str(ctx.exception))
            finally:
                MOD._close_fd(dir_fd)

    def test_read_rejects_symlink_directory_fifo_and_missing(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            real_f = root / "real.py"
            real_f.write_text("x = 1\n", encoding="utf-8")
            sym = root / "sym.py"
            sym.symlink_to(real_f)
            subdir = root / "sub.py"
            subdir.mkdir()
            fifo = root / "fifo.py"
            os.mkfifo(fifo)

            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                with self.assertRaises(SystemExit) as ctx_sym:
                    MOD._read_regular_text(
                        "sym.py", dir_fd=dir_fd, display_path=str(sym)
                    )
                self.assertIn("refusing to read symlink", str(ctx_sym.exception))

                with self.assertRaises(SystemExit) as ctx_dir:
                    MOD._read_regular_text(
                        "sub.py", dir_fd=dir_fd, display_path=str(subdir)
                    )
                self.assertIn("not a regular file", str(ctx_dir.exception))

                with self.assertRaises(SystemExit) as ctx_fifo:
                    MOD._read_regular_text(
                        "fifo.py", dir_fd=dir_fd, display_path=str(fifo)
                    )
                self.assertIn("not a regular file", str(ctx_fifo.exception))

                # missing_ok=True returns None, missing_ok=False raises SystemExit.
                self.assertIsNone(
                    MOD._read_regular_text(
                        "absent.py",
                        dir_fd=dir_fd,
                        display_path="absent.py",
                        missing_ok=True,
                    )
                )
                with self.assertRaises(SystemExit) as ctx_miss:
                    MOD._read_regular_text(
                        "absent.py",
                        dir_fd=dir_fd,
                        display_path="absent.py",
                        missing_ok=False,
                    )
                self.assertIn("cannot open file", str(ctx_miss.exception))

                # ENXIO maps to not a regular file.
                with mock.patch.object(
                    MOD.os, "open", side_effect=OSError(errno.ENXIO, "no device")
                ):
                    with self.assertRaises(SystemExit) as ctx_enxio:
                        MOD._read_regular_text(
                            "real.py", dir_fd=dir_fd, display_path="real.py"
                        )
                self.assertIn("not a regular file", str(ctx_enxio.exception))
            finally:
                MOD._close_fd(dir_fd)

    def test_read_enforces_size_caps_strict_utf8_and_crlf(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                exact = root / "exact.py"
                exact.write_bytes(b"a" * 16)
                self.assertEqual(
                    MOD._read_regular_text(
                        "exact.py", dir_fd=dir_fd, display_path="exact.py", max_bytes=16
                    ),
                    "a" * 16,
                )

                over = root / "over.py"
                over.write_bytes(b"a" * 17)
                # st_size check rejects immediately before calling os.read().
                with mock.patch.object(
                    MOD.os,
                    "read",
                    side_effect=AssertionError("os.read must not run when st_size > max_bytes"),
                ):
                    with self.assertRaises(SystemExit) as ctx_stat:
                        MOD._read_regular_text(
                            "over.py", dir_fd=dir_fd, display_path="over.py", max_bytes=16
                        )
                self.assertIn("exceeds maximum size of 16 bytes", str(ctx_stat.exception))

                # Streamed cap when st_size underreports (e.g. growing file / proc-like).
                real_fstat = os.fstat

                def fake_small_fstat(fd):
                    st = real_fstat(fd)
                    return os.stat_result(
                        (
                            st.st_mode,
                            st.st_ino,
                            st.st_dev,
                            st.st_nlink,
                            st.st_uid,
                            st.st_gid,
                            0,  # st_size lies as 0
                            st.st_atime,
                            st.st_mtime,
                            st.st_ctime,
                        )
                    )

                with mock.patch.object(MOD.os, "fstat", side_effect=fake_small_fstat):
                    with self.assertRaises(SystemExit) as ctx_stream:
                        MOD._read_regular_text(
                            "over.py",
                            dir_fd=dir_fd,
                            display_path="over.py",
                            max_bytes=16,
                        )
                self.assertIn(
                    "exceeds maximum size of 16 bytes", str(ctx_stream.exception)
                )

                # Strict UTF-8 rejects invalid byte sequence.
                bad_utf8 = root / "bad.py"
                bad_utf8.write_bytes(b"# \xff\xfe\n")
                with self.assertRaises(SystemExit) as ctx_utf8:
                    MOD._read_regular_text(
                        "bad.py", dir_fd=dir_fd, display_path="bad.py"
                    )
                self.assertIn("invalid UTF-8", str(ctx_utf8.exception))

                # CRLF and bare CR normalization.
                crlf = root / "crlf.py"
                crlf.write_bytes(b"a = 1\r\nb = 2\rc = 3\n")
                self.assertEqual(
                    MOD._read_regular_text(
                        "crlf.py", dir_fd=dir_fd, display_path="crlf.py"
                    ),
                    "a = 1\nb = 2\nc = 3\n",
                )

                # fstat / BlockingIOError / OSError on read.
                with mock.patch.object(
                    MOD.os, "fstat", side_effect=OSError(errno.EIO, "stat err")
                ):
                    with self.assertRaises(SystemExit) as ctx_fs:
                        MOD._read_regular_text(
                            "exact.py", dir_fd=dir_fd, display_path="exact.py"
                        )
                self.assertIn("cannot stat file", str(ctx_fs.exception))

                with mock.patch.object(
                    MOD.os, "read", side_effect=BlockingIOError(errno.EAGAIN, "block")
                ):
                    with self.assertRaises(SystemExit) as ctx_blk:
                        MOD._read_regular_text(
                            "exact.py", dir_fd=dir_fd, display_path="exact.py"
                        )
                self.assertIn("non-blocking read would block", str(ctx_blk.exception))

                with mock.patch.object(
                    MOD.os, "read", side_effect=OSError(errno.EIO, "read err")
                ):
                    with self.assertRaises(SystemExit) as ctx_rd:
                        MOD._read_regular_text(
                            "exact.py", dir_fd=dir_fd, display_path="exact.py"
                        )
                self.assertIn("cannot read file", str(ctx_rd.exception))
            finally:
                MOD._close_fd(dir_fd)


class AtomicWriteTests(unittest.TestCase):
    def test_atomic_write_order_mode_short_writes_and_dir_fsync(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            target = root / "qwen3.py"
            target.write_text("old\n", encoding="utf-8")
            os.chmod(target, 0o640)
            unrelated = root / ".unrelated.tmp"
            unrelated.write_text("keep\n", encoding="utf-8")

            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            events: list[str] = []
            real_write = os.write
            real_fchown = os.fchown
            real_fchmod = os.fchmod
            real_fsync = os.fsync
            real_close = os.close
            real_replace = os.replace

            def tracked_write(fd, data):
                events.append("write")
                return real_write(fd, bytes(data[:7]))

            def tracked_fchown(fd, uid, gid):
                events.append("fchown")
                return real_fchown(fd, uid, gid)

            def tracked_fchmod(fd, mode):
                events.append(f"fchmod:{oct(mode)}")
                return real_fchmod(fd, mode)

            def tracked_fsync(fd):
                events.append("fsync_dir" if fd == dir_fd else "fsync_tmp")
                return real_fsync(fd)

            def tracked_close(fd):
                events.append("close_tmp")
                return real_close(fd)

            def tracked_replace(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
                events.append(f"replace:{src_dir_fd == dir_fd}:{dst_dir_fd == dir_fd}")
                return real_replace(
                    src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd
                )

            try:
                payload = "hello world from atomic short-write test\n"
                with (
                    mock.patch.object(MOD.os, "write", side_effect=tracked_write),
                    mock.patch.object(MOD.os, "fchown", side_effect=tracked_fchown),
                    mock.patch.object(MOD.os, "fchmod", side_effect=tracked_fchmod),
                    mock.patch.object(MOD.os, "fsync", side_effect=tracked_fsync),
                    mock.patch.object(MOD.os, "close", side_effect=tracked_close),
                    mock.patch.object(MOD.os, "replace", side_effect=tracked_replace),
                ):
                    MOD._write_text_atomic_at(
                        dir_fd, "qwen3.py", payload, display_path=str(target)
                    )

                self.assertEqual(target.read_text(encoding="utf-8"), payload)
                self.assertEqual(stat.S_IMODE(target.stat().st_mode), 0o640)
                self.assertEqual(sorted(p.name for p in root.iterdir()), [".unrelated.tmp", "qwen3.py"])
                # Verify strict ordering: writes -> fchown -> fchmod -> fsync_tmp -> close_tmp -> replace -> fsync_dir.
                self.assertGreater(events.count("write"), 1)
                idx_last_write = len(events) - 1 - events[::-1].index("write")
                self.assertEqual(
                    events[idx_last_write + 1 :],
                    [
                        "fchown",
                        "fchmod:0o640",
                        "fsync_tmp",
                        "close_tmp",
                        "replace:True:True",
                        "fsync_dir",
                    ],
                )
            finally:
                MOD._close_fd(dir_fd)

    def test_atomic_write_validation_and_target_refusals(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            real = root / "real.py"
            real.write_text("ok\n", encoding="utf-8")
            sym = root / "sym.py"
            sym.symlink_to(real)
            subdir = root / "dir.py"
            subdir.mkdir()
            fifo = root / "fifo.py"
            os.mkfifo(fifo)

            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                for bad_name in ("", ".", "..", "a/b", "a\x00b"):
                    with self.subTest(bad_name=bad_name):
                        with self.assertRaises(SystemExit) as ctx:
                            MOD._write_text_atomic_at(
                                dir_fd, bad_name, "x\n", display_path="bad"
                            )
                        self.assertIn("target path must name a file", str(ctx.exception))

                with self.assertRaises(SystemExit) as ctx_enc:
                    MOD._write_text_atomic_at(
                        dir_fd, "real.py", "\ud800", display_path="real.py"
                    )
                self.assertIn("cannot encode UTF-8", str(ctx_enc.exception))

                with self.assertRaises(SystemExit) as ctx_miss:
                    MOD._write_text_atomic_at(
                        dir_fd, "missing.py", "x\n", display_path="missing.py"
                    )
                self.assertIn("target file does not exist", str(ctx_miss.exception))

                with self.assertRaises(SystemExit) as ctx_sym:
                    MOD._write_text_atomic_at(
                        dir_fd, "sym.py", "x\n", display_path="sym.py"
                    )
                self.assertIn("refusing to overwrite symlink", str(ctx_sym.exception))

                with self.assertRaises(SystemExit) as ctx_dir:
                    MOD._write_text_atomic_at(
                        dir_fd, "dir.py", "x\n", display_path="dir.py"
                    )
                self.assertIn("refusing to overwrite directory", str(ctx_dir.exception))

                with self.assertRaises(SystemExit) as ctx_fifo:
                    MOD._write_text_atomic_at(
                        dir_fd, "fifo.py", "x\n", display_path="fifo.py"
                    )
                self.assertIn("refusing to overwrite non-regular file", str(ctx_fifo.exception))

                with mock.patch.object(
                    MOD.os, "lstat", side_effect=OSError(errno.EIO, "lstat err")
                ):
                    with self.assertRaises(SystemExit) as ctx_lstat:
                        MOD._write_text_atomic_at(
                            dir_fd, "real.py", "x\n", display_path="real.py"
                        )
                self.assertIn("cannot stat target", str(ctx_lstat.exception))
            finally:
                MOD._close_fd(dir_fd)

    def test_atomic_write_staging_collision_retry_and_cleanup_on_errors(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            target = root / "qwen3.py"
            target.write_text("orig\n", encoding="utf-8")
            unrelated = root / ".unrelated.tmp"
            unrelated.write_text("keep\n", encoding="utf-8")

            dir_fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
            try:
                # Retry on FileExistsError, then succeed.
                real_open = os.open
                attempts = 0

                def collide_twice(path, flags, mode=0o777, *, dir_fd=None):
                    nonlocal attempts
                    attempts += 1
                    if attempts <= 2:
                        raise FileExistsError(errno.EEXIST, "exists")
                    return real_open(path, flags, mode, dir_fd=dir_fd)

                with mock.patch.object(MOD.os, "open", side_effect=collide_twice):
                    MOD._write_text_atomic_at(
                        dir_fd, "qwen3.py", "updated\n", display_path=str(target)
                    )
                self.assertEqual(attempts, 3)
                self.assertEqual(target.read_text(encoding="utf-8"), "updated\n")

                # Exhaust all _TMP_ATTEMPTS -> fails cleanly.
                with mock.patch.object(
                    MOD.os,
                    "open",
                    side_effect=FileExistsError(errno.EEXIST, "exists"),
                ):
                    with self.assertRaises(SystemExit) as ctx_ex:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3.py", "x\n", display_path=str(target)
                        )
                self.assertIn("could not allocate unique staging file", str(ctx_ex.exception))

                # Non-EEXIST open failure.
                with mock.patch.object(
                    MOD.os, "open", side_effect=OSError(errno.ENOSPC, "no space")
                ):
                    with self.assertRaises(SystemExit) as ctx_sp:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3.py", "x\n", display_path=str(target)
                        )
                self.assertIn("cannot create staging file", str(ctx_sp.exception))

                # Zero-byte short write fails, cleans staging file, preserves target & unrelated.
                with mock.patch.object(MOD.os, "write", return_value=0):
                    with self.assertRaises(SystemExit) as ctx_zero:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3.py", "new\n", display_path=str(target)
                        )
                self.assertIn("short write returned zero bytes", str(ctx_zero.exception))
                self.assertEqual(target.read_text(encoding="utf-8"), "updated\n")
                self.assertEqual(
                    sorted(p.name for p in root.iterdir()),
                    [".unrelated.tmp", "qwen3.py"],
                )

                # Failure in os.replace cleans up staging file, preserves error even if unlink fails.
                with (
                    mock.patch.object(
                        MOD.os, "replace", side_effect=OSError(errno.EIO, "replace err")
                    ),
                    mock.patch.object(
                        MOD.os, "unlink", side_effect=OSError(errno.EPERM, "unlink err")
                    ),
                ):
                    with self.assertRaises(SystemExit) as ctx_rep:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3.py", "new\n", display_path=str(target)
                        )
                self.assertIn("replace err", str(ctx_rep.exception))
                # Clean up the leftover staging file whose unlink we mocked out.
                for p in root.iterdir():
                    if p.name.startswith(".qwen3-eager-swiglu."):
                        p.unlink()

                # Failure in os.replace with real unlink removes staging file cleanly.
                with mock.patch.object(
                    MOD.os, "replace", side_effect=OSError(errno.EIO, "replace err2")
                ):
                    with self.assertRaises(SystemExit) as ctx_rep2:
                        MOD._write_text_atomic_at(
                            dir_fd, "qwen3.py", "new\n", display_path=str(target)
                        )
                self.assertIn("replace err2", str(ctx_rep2.exception))
                self.assertEqual(
                    sorted(p.name for p in root.iterdir()),
                    [".unrelated.tmp", "qwen3.py"],
                )
            finally:
                MOD._close_fd(dir_fd)

    @unittest.skipIf(os.geteuid() == 0, "permission mode tests require non-root")
    def test_already_patched_skips_write_on_readonly_models_dir(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            _, patched = MOD.patch_qwen3_source(_make_qwen3_source(), "qwen3.py")
            assert patched is not None
            venv, q_py = _make_venv(root, source=patched)
            models_dir = q_py.parent
            before_st = q_py.stat()
            os.chmod(models_dir, 0o500)
            try:
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = MOD.main([str(venv)])
                self.assertEqual(rc, 0)
                self.assertIn("already patched:", buf.getvalue())
            finally:
                os.chmod(models_dir, 0o700)
            after_st = q_py.stat()
            self.assertEqual(before_st.st_ino, after_st.st_ino)
            self.assertEqual(before_st.st_mtime_ns, after_st.st_mtime_ns)


class CliAndFdLeakTests(unittest.TestCase):
    def test_cli_help_default_cwd_and_extra_args(self):
        for flag in ("-h", "--help"):
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = MOD.main([flag])
            self.assertEqual(rc, 0)
            self.assertIn("usage: patch-mlx-lm-qwen3-eager-swiglu.py [venv]", buf.getvalue())

        with self.assertRaises(SystemExit) as ctx:
            MOD.main(["venv1", "venv2"])
        self.assertIn("usage: patch-mlx-lm-qwen3-eager-swiglu.py [venv]", str(ctx.exception))

        # Default cwd "." when no args given.
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv, q_py = _make_venv(root, source=_make_qwen3_source())
            old_cwd = os.getcwd()
            try:
                os.chdir(venv)
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    rc = MOD.main([])
            finally:
                os.chdir(old_cwd)
            self.assertEqual(rc, 0)
            self.assertIn(
                "patched: ./lib/python3.14/site-packages/mlx_lm/models/qwen3.py",
                buf.getvalue(),
            )
            self.assertIn(MOD.NEW, q_py.read_text(encoding="utf-8"))

    def test_subprocess_cli_clean_under_resource_warning_and_crlf(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            venv, q_py = _make_venv(root)
            q_py.write_bytes(_make_qwen3_source(newline="\r\n").encode("utf-8"))

            res1 = subprocess.run(
                [sys.executable, "-W", "error::ResourceWarning", str(SCRIPT), str(venv)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res1.returncode, 0, res1.stderr)
            self.assertIn("patched:", res1.stdout)
            self.assertEqual(res1.stderr, "")
            self.assertNotIn("\r", q_py.read_text(encoding="utf-8"))

            res2 = subprocess.run(
                [sys.executable, "-W", "error::ResourceWarning", str(SCRIPT), str(venv)],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res2.returncode, 0, res2.stderr)
            self.assertIn("already patched:", res2.stdout)
            self.assertEqual(res2.stderr, "")

    @unittest.skipUnless(os.path.isdir("/proc/self/fd"), "requires /proc/self/fd")
    def test_zero_fd_leaks_across_success_and_failure_paths(self):
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            baseline = _open_fd_count()

            # 1) Fresh patch -> repatch -> already patched.
            venv, q_py = _make_venv(
                root,
                venv_name="v_ok",
                source=_make_prev_patched_source(MOD.PREV_NEW),
            )
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(MOD.main([str(venv)]), 0)
            self.assertEqual(_open_fd_count(), baseline)

            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(MOD.main([str(venv)]), 0)
            self.assertEqual(_open_fd_count(), baseline)

            # 2) Failure paths: missing venv, symlink, invalid UTF-8, bad syntax, atomic write error.
            with self.assertRaises(SystemExit):
                MOD.main([str(root / "nope")])
            self.assertEqual(_open_fd_count(), baseline)

            q_py.write_bytes(b"\xff\xfe")
            with self.assertRaises(SystemExit):
                MOD.main([str(venv)])
            self.assertEqual(_open_fd_count(), baseline)

            q_py.write_text("def broken(:\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                MOD.main([str(venv)])
            self.assertEqual(_open_fd_count(), baseline)

            q_py.write_text(_make_qwen3_source(), encoding="utf-8")
            with mock.patch.object(
                MOD.os, "replace", side_effect=OSError(errno.EIO, "boom")
            ):
                with self.assertRaises(SystemExit):
                    MOD.main([str(venv)])
            self.assertEqual(_open_fd_count(), baseline)


if __name__ == "__main__":
    unittest.main()
