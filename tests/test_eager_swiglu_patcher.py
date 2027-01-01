"""scripts/patch-mlx-lm-qwen3-next-eager-swiglu.py: anchor, idempotence, refusal and the decode-only guard."""
import ast
import os
import py_compile
import subprocess
import sys
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest

PATCHER = Path(__file__).resolve().parents[1] / "scripts" / "patch-mlx-lm-qwen3-next-eager-swiglu.py"

STUB = textwrap.dedent(
    '''\
    from __future__ import annotations
    import os

    import mlx.core as mx
    import mlx.nn as nn

    from .activations import swiglu


    class Qwen3NextMLP(nn.Module):
        def __init__(self, dim, hidden_dim):
            super().__init__()
            self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
            self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
            self.up_proj = nn.Linear(dim, hidden_dim, bias=False)

        def __call__(self, x) -> mx.array:
            return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
    '''
)


def make_venv(tmp_path, text):
    models = tmp_path / "lib" / "python3.14" / "site-packages" / "mlx_lm" / "models"
    models.mkdir(parents=True)
    target = models / "qwen3_next.py"
    target.write_text(text)
    return tmp_path, target


def run(venv):
    return subprocess.run([sys.executable, str(PATCHER), str(venv)], capture_output=True, text=True, check=False)


NEXT_COND = "if (_EAGER_SWIGLU and rows <= _EAGER_SWIGLU_ROWS) or prefill_fold:"


def test_patches_once(tmp_path):
    venv, target = make_venv(tmp_path, STUB)
    first = run(venv)
    assert first.returncode == 0 and "patched:" in first.stdout
    text = target.read_text()
    assert '_EAGER_SWIGLU = os.environ.get("MLX_OMARCHY_EAGER_SWIGLU", "1") != "0"' in text
    assert 'os.environ.get("MLX_OMARCHY_EAGER_SWIGLU_ROWS", "1")' in text
    # Single-token rows stay the default; multi-token decode rows need the env opt-in.
    assert NEXT_COND in text
    assert "gate * mx.sigmoid(gate) * self.up_proj(x)" in text
    # Rows outside both gates keep the compiled swiglu, unchanged.
    assert text.count("return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))") == 1
    py_compile.compile(str(target), doraise=True)
    before = text
    second = run(venv)
    assert second.returncode == 0 and "already patched" in second.stdout
    assert target.read_text() == before


def test_refuses_unrecognized_content(tmp_path):
    venv, target = make_venv(tmp_path, STUB.replace("swiglu(self.gate_proj(x), self.up_proj(x))", "other(self.gate_proj(x))"))
    before = target.read_text()
    result = run(venv)
    assert result.returncode != 0 and "refusing" in (result.stdout + result.stderr)
    assert target.read_text() == before


def test_refuses_without_os_import(tmp_path):
    venv, target = make_venv(tmp_path, STUB.replace("import os\n", ""))
    before = target.read_text()
    result = run(venv)
    assert result.returncode != 0 and "refusing" in (result.stdout + result.stderr)
    assert target.read_text() == before


QWEN3_PATCHER = PATCHER.with_name("patch-mlx-lm-qwen3-eager-swiglu.py")

QWEN3_STUB = textwrap.dedent(
    '''\
    from typing import Any, Dict, Optional, Union

    import mlx.core as mx
    import mlx.nn as nn

    from .activations import swiglu


    class MLP(nn.Module):
        def __init__(self, dim, hidden_dim):
            super().__init__()
            self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
            self.down_proj = nn.Linear(hidden_dim, dim, bias=False)
            self.up_proj = nn.Linear(dim, hidden_dim, bias=False)

        def __call__(self, x) -> mx.array:
            return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
    '''
)


def make_qwen3_venv(tmp_path, text):
    models = tmp_path / "lib" / "python3.14" / "site-packages" / "mlx_lm" / "models"
    models.mkdir(parents=True)
    target = models / "qwen3.py"
    target.write_text(text)
    return tmp_path, target


def run_qwen3(venv):
    return subprocess.run([sys.executable, str(QWEN3_PATCHER), str(venv)], capture_output=True, text=True, check=False)


def test_qwen3_patches_once_without_needing_import_os(tmp_path):
    venv, target = make_qwen3_venv(tmp_path, QWEN3_STUB)
    first = run_qwen3(venv)
    assert first.returncode == 0 and "patched:" in first.stdout
    text = target.read_text()
    assert "import os as _os_eager_swiglu" in text
    assert '_EAGER_SWIGLU = _os_eager_swiglu.environ.get("MLX_OMARCHY_EAGER_SWIGLU", "1") != "0"' in text
    assert '_os_eager_swiglu.environ.get("MLX_OMARCHY_EAGER_SWIGLU_ROWS", "1")' in text
    assert "gate * mx.sigmoid(gate) * self.up_proj(x)" in text
    assert text.count("return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))") == 1
    py_compile.compile(str(target), doraise=True)
    before = text
    second = run_qwen3(venv)
    assert second.returncode == 0 and "already patched" in second.stdout
    assert target.read_text() == before


def test_qwen3_refuses_unrecognized_content(tmp_path):
    venv, target = make_qwen3_venv(tmp_path, QWEN3_STUB.replace("swiglu(self.gate_proj(x), self.up_proj(x))", "other(self.gate_proj(x))"))
    before = target.read_text()
    result = run_qwen3(venv)
    assert result.returncode != 0 and "refusing" in (result.stdout + result.stderr)
    assert target.read_text() == before


def _prepatch_with_row1_gate(text, class_name, flag_line):
    """Simulate a venv patched by the previous revision (single-row gate)."""
    old_block = """    def __call__(self, x) -> mx.array:
        # mlx-omarchy: single-token rows write silu(gate) * up as raw ops so the
        # backend can fold it into the gate/up GEMV dispatch (the compiled
        # swiglu is one opaque node the fold cannot match). Same operands and
        # rounding as swiglu(); prefill keeps the compiled function.
        # Kill switch: MLX_OMARCHY_EAGER_SWIGLU=0.
        if _EAGER_SWIGLU and x.shape[-2] == 1:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""
    old = """    def __call__(self, x) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""
    anchor = "class " + class_name + "(nn.Module):\n"
    return text.replace(old, old_block).replace(anchor, flag_line + anchor)


def _prepatch_with_row8_gate(text, class_name, flag_line):
    """Simulate a venv patched by the <= 8 revision (no env opt-in)."""
    old_block = """    def __call__(self, x) -> mx.array:
        # mlx-omarchy: decode rows (up to 8 tokens) write silu(gate) * up as
        # raw ops so the backend can fold them into the gate/up dispatch (the
        # compiled swiglu is one opaque node the fold cannot match). Same
        # operands and rounding as swiglu(); wider batches keep the compiled
        # function. Kill switch: MLX_OMARCHY_EAGER_SWIGLU=0.
        if _EAGER_SWIGLU and x.shape[-2] <= 8:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""
    old = """    def __call__(self, x) -> mx.array:
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""
    anchor = "class " + class_name + "(nn.Module):\n"
    return text.replace(old, old_block).replace(anchor, flag_line + anchor)


def test_qwen3_upgrades_row1_gate(tmp_path):
    venv, target = make_qwen3_venv(
        tmp_path,
        _prepatch_with_row1_gate(
            QWEN3_STUB,
            "MLP",
            'import os as _os_eager_swiglu\n_EAGER_SWIGLU = _os_eager_swiglu.environ.get("MLX_OMARCHY_EAGER_SWIGLU", "1") != "0"\n\n\n',
        ),
    )
    result = run_qwen3(venv)
    assert result.returncode == 0 and "repatched" in result.stdout
    text = target.read_text()
    assert "x.shape[-2] == 1" not in text
    # The repatch adds the rows flag to a flag block that predates it.
    assert '_EAGER_SWIGLU_ROWS = min(8, max(1, int(_os_eager_swiglu.environ.get("MLX_OMARCHY_EAGER_SWIGLU_ROWS", "1"))))' in text
    py_compile.compile(str(target), doraise=True)
    again = run_qwen3(venv)
    assert again.returncode == 0 and "already patched" in again.stdout


def test_qwen3_upgrades_row8_gate(tmp_path):
    venv, target = make_qwen3_venv(
        tmp_path,
        _prepatch_with_row8_gate(
            QWEN3_STUB,
            "MLP",
            'import os as _os_eager_swiglu\n_EAGER_SWIGLU = _os_eager_swiglu.environ.get("MLX_OMARCHY_EAGER_SWIGLU", "1") != "0"\n\n\n',
        ),
    )
    result = run_qwen3(venv)
    assert result.returncode == 0 and "repatched" in result.stdout
    text = target.read_text()
    assert "x.shape[-2] <= 8" not in text
    assert '_EAGER_SWIGLU_ROWS = min(8, max(1, int(_os_eager_swiglu.environ.get("MLX_OMARCHY_EAGER_SWIGLU_ROWS", "1"))))' in text
    py_compile.compile(str(target), doraise=True)
    again = run_qwen3(venv)
    assert again.returncode == 0 and "already patched" in again.stdout


def test_next_upgrades_row1_gate(tmp_path):
    venv, target = make_venv(
        tmp_path,
        _prepatch_with_row1_gate(
            STUB,
            "Qwen3NextMLP",
            '_EAGER_SWIGLU = os.environ.get("MLX_OMARCHY_EAGER_SWIGLU", "1") != "0"\n\n\n',
        ),
    )
    result = run(venv)
    assert result.returncode == 0 and "repatched" in result.stdout
    text = target.read_text()
    assert NEXT_COND in text
    assert '_EAGER_SWIGLU_ROWS = min(8, max(1, int(os.environ.get("MLX_OMARCHY_EAGER_SWIGLU_ROWS", "1"))))' in text
    py_compile.compile(str(target), doraise=True)


def test_next_upgrades_row8_gate(tmp_path):
    venv, target = make_venv(
        tmp_path,
        _prepatch_with_row8_gate(
            STUB,
            "Qwen3NextMLP",
            '_EAGER_SWIGLU = os.environ.get("MLX_OMARCHY_EAGER_SWIGLU", "1") != "0"\n\n\n',
        ),
    )
    result = run(venv)
    assert result.returncode == 0 and "repatched" in result.stdout
    text = target.read_text()
    assert NEXT_COND in text
    assert "x.shape[-2] <= 8" not in text
    assert '_EAGER_SWIGLU_ROWS = min(8, max(1, int(os.environ.get("MLX_OMARCHY_EAGER_SWIGLU_ROWS", "1"))))' in text
    py_compile.compile(str(target), doraise=True)
    again = run(venv)
    assert again.returncode == 0 and "already patched" in again.stdout


def test_next_upgrades_rows_gate(tmp_path):
    rows_block = """    def __call__(self, x) -> mx.array:
        # mlx-omarchy: single-token rows write silu(gate) * up as raw ops so the
        # backend can fold it into the gate/up GEMV dispatch (the compiled
        # swiglu is one opaque node the fold cannot match). Same operands and
        # rounding as swiglu(); wider rows keep the compiled function.
        # Kill switch: MLX_OMARCHY_EAGER_SWIGLU=0. Multi-token decode rows
        # opt in with MLX_OMARCHY_EAGER_SWIGLU_ROWS=N (1..8).
        if _EAGER_SWIGLU and x.shape[-2] <= _EAGER_SWIGLU_ROWS:
            gate = self.gate_proj(x)
            return self.down_proj(gate * mx.sigmoid(gate) * self.up_proj(x))
        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))
"""
    flags = ('_EAGER_SWIGLU = os.environ.get("MLX_OMARCHY_EAGER_SWIGLU", "1") != "0"\n'
             '_EAGER_SWIGLU_ROWS = min(8, max(1, int(os.environ.get("MLX_OMARCHY_EAGER_SWIGLU_ROWS", "1"))))\n\n\n')
    anchor = "class Qwen3NextMLP(nn.Module):\n"
    old = "    def __call__(self, x) -> mx.array:\n        return self.down_proj(swiglu(self.gate_proj(x), self.up_proj(x)))\n"
    venv, target = make_venv(tmp_path, STUB.replace(old, rows_block).replace(anchor, flags + anchor))
    result = run(venv)
    assert result.returncode == 0 and "repatched" in result.stdout
    text = target.read_text()
    assert NEXT_COND in text and rows_block not in text
    py_compile.compile(str(target), doraise=True)
    again = run(venv)
    assert again.returncode == 0 and "already patched" in again.stdout


def _patched_call(text):
    """(__call__ of the patched MLP, routes it took, device info it sees)."""
    tree = ast.parse(text)
    mlp = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    call = next(node for node in mlp.body if isinstance(node, ast.FunctionDef) and node.name == "__call__")
    routes = []
    device = {}
    namespace = {
        "mx": SimpleNamespace(array=object, sigmoid=lambda value: routes.append("eager") or value,
                              device_info=lambda: dict(device)),
        "swiglu": lambda gate, up: routes.append("compiled") or gate,
        "os": os, "_os_eager_swiglu": os, "_EAGER_SWIGLU": True, "_EAGER_SWIGLU_ROWS": 1,
    }
    # exec, not types.FunctionType: on Python 3.14 a FunctionType built from an annotated def raises in __annotate__.
    exec(compile(ast.Module(body=[call], type_ignores=[]), "mlp.py", "exec"), namespace)
    return namespace["__call__"], routes, device


FAMILIES = pytest.mark.parametrize(
    "patcher,make,stub",
    [(QWEN3_PATCHER, make_qwen3_venv, QWEN3_STUB), (PATCHER, make_venv, STUB)],
    ids=["qwen3", "qwen3_next"],
)


@FAMILIES
@pytest.mark.parametrize("adapted", [("gate_proj",), ("up_proj",), ("gate_proj", "up_proj")])
def test_lora_wrapped_projections_run_and_never_take_the_fold(tmp_path, monkeypatch, patcher, make, stub, adapted):
    """A LoRA wrapper has no weight or bits of its own; the fold must not look past it."""
    venv, target = make(tmp_path, stub)
    subprocess.run([sys.executable, str(patcher), str(venv)], check=True, capture_output=True)
    call, routes, device = _patched_call(target.read_text())
    device["device_name"] = "Apple M1 (G13G B1)"
    monkeypatch.setenv("MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU", "1")

    def quantized():
        return mock.Mock(return_value=2, bits=4, group_size=64, weight=SimpleNamespace(shape=(6144, 256)))

    projections = {name: quantized() for name in ("gate_proj", "up_proj")}
    projections.update({name: mock.Mock(return_value=2, spec=["linear"]) for name in adapted})
    mlp = SimpleNamespace(down_proj=lambda value: value, **projections)
    for rows, want in ((1, "eager"), (8, "compiled"), (2048, "compiled")):
        routes.clear()
        call(mlp, SimpleNamespace(shape=(1, rows, 2048), ndim=3))
        assert routes == [want], rows


@FAMILIES
def test_stq4_up_projection_skips_affine_prefill_fold(tmp_path, patcher, make, stub):
    """An STQ-4 projection has bits=4 but no affine weight matrix."""
    venv, target = make(tmp_path, stub)
    cmd = [sys.executable, str(patcher), str(venv)]
    subprocess.run(cmd, check=True, capture_output=True)
    current = target.read_text()
    call, routes, device = _patched_call(current)
    device["device_name"] = "Apple M1 (G13G B1)"
    mlp = SimpleNamespace(
        gate_proj=mock.Mock(return_value=2, bits=4, group_size=64, weight=SimpleNamespace(shape=(6144, 256))),
        up_proj=mock.Mock(return_value=3, spec=["bits", "mode", "trellis"], bits=4, mode="pair1-w16-v1"),
        down_proj=lambda value: value,
    )
    call(mlp, SimpleNamespace(shape=(1, 128, 2048), ndim=3))
    assert routes == ["compiled"]
    mlp.up_proj.assert_called_once()

    # Upgrading an existing installation must add the guard too.
    previous = current.replace('            and getattr(self.up_proj, "group_size", None) == 64\n', "")
    assert previous != current
    target.write_text(previous)
    subprocess.run(cmd, check=True, capture_output=True)
    assert target.read_text() == current


@FAMILIES
def test_upgrades_the_block_that_read_gate_weight_on_every_call(tmp_path, patcher, make, stub):
    venv, target = make(tmp_path, stub)
    subprocess.run([sys.executable, str(patcher), str(venv)], check=True, capture_output=True)
    current = target.read_text()
    guarded = current[current.index("        k = x.shape[-1]\n"):current.index("            and self.gate_proj.weight.shape == (n")]
    target.write_text(current.replace(guarded, """        n, k = self.gate_proj.weight.shape[0], x.shape[-1]
        prefill_fold = (
            rows >= 128 and n % 32 == 0 and k % 64 == 0
            and (x.ndim == 2 or (x.ndim == 3 and x.shape[0] == 1))
            and getattr(self.gate_proj, "bits", None) == 4
            and getattr(self.gate_proj, "group_size", None) == 64
"""))
    upgraded = subprocess.run([sys.executable, str(patcher), str(venv)], check=True, capture_output=True, text=True)
    assert "repatched" in upgraded.stdout
    assert target.read_text() == current


def test_next_prefill_routes(tmp_path, monkeypatch):
    """The patched Qwen3NextMLP.__call__ takes the raw ops exactly where the SG8 tile folds."""
    venv, target = make_venv(tmp_path, STUB)
    assert run(venv).returncode == 0
    route, routes, device = _patched_call(target.read_text())

    def mlp_with(weight_shape, bits=4):
        def proj():
            return mock.Mock(return_value=2, bits=bits, group_size=64, weight=SimpleNamespace(shape=weight_shape))
        return SimpleNamespace(gate_proj=proj(), up_proj=proj(), down_proj=lambda value: value)

    m1, m2_max = "Apple M1 (G13G B1)", "Apple M2 Max (G14C B1)"
    cases = (  # flag, device, x shape, weight shape, bits, route
        (None, m1, (1, 2047, 2048), (6144, 256), 4, "eager"),
        (None, m1, (1, 1, 2048), (6144, 256), 4, "eager"),
        (None, m1, (1, 8, 2048), (6144, 256), 4, "compiled"),
        ("0", m1, (1, 2047, 2048), (6144, 256), 4, "compiled"),
        (None, m1, (1, 2047, 2048), (6144, 256), 8, "compiled"),
        (None, m2_max, (1, 2048, 2048), (6144, 256), 4, "compiled"),
        (None, m2_max, (1, 2048, 2560), (9728, 320), 4, "eager"),
        ("1", m2_max, (1, 2047, 2048), (6144, 256), 4, "eager"),
        ("1", "Apple M1 Max (G13C C0)", (1, 2047, 2048), (6144, 256), 4, "compiled"),
    )
    for flag, name, shape, weight_shape, bits, want in cases:
        if flag is None:
            monkeypatch.delenv("MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU", raising=False)
        else:
            monkeypatch.setenv("MLX_OMARCHY_FUSED_QMM_PREFILL_SWIGLU", flag)
        device["device_name"] = name
        routes.clear()
        route(mlp_with(weight_shape, bits), SimpleNamespace(shape=shape, ndim=len(shape)))
        assert routes == [want], (flag, name, shape, weight_shape, bits)
