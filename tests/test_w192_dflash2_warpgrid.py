"""Contract tests for the Workbook #192 warpgrid DFlash2 ports.

Covers the four ported fixes: raw block-readout last tap (no spurious
RMSNorm), the batch_size == 1 guard in dflash2_generate_step, the bounded
per-shard selector Top-K, and the safe_tanh clamp on every tanh the backend
can feed +/-inf.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path
import types
import unittest

REPO = Path(__file__).resolve().parents[1]
PATCH_031 = REPO / "patches" / "mlx-lm-inkling2-dflash2.patch"
PATCH_032 = REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-inkling2-dflash2.patch"
LOOP_031 = REPO / "patches" / "mlx-lm-inkling2-loopahead.patch"
LOOP_032 = REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-inkling2-loopahead.patch"
METAL_TANH = REPO / "patches" / "mlx-metal-safe-tanh.patch"
PREPARE_SH = REPO / "scripts" / "prepare-mlx.sh"
SHADERS = REPO / "overlay" / "mlx" / "backend" / "omarchy" / "shaders"
CBQ = REPO / "overlay" / "mlx" / "backend" / "omarchy" / "custom_kernel_cbq.h"


def _extract_added_file(patch_path: Path) -> str:
    lines: list[str] = []
    in_hunk = False
    for raw in patch_path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("@@ "):
            in_hunk = True
            continue
        if in_hunk and raw.startswith("+"):
            lines.append(raw[1:])
    return "\n".join(lines) + "\n"


def _final_states_body(src: str) -> str:
    m = re.search(r"^    def _final_states.*?(?=^    def |\Z)", src, re.S | re.M)
    assert m is not None, "_final_states not found in added lines"
    return m.group(0)


class TestRawBlockReadoutTap(unittest.TestCase):
    def test_capture_arms_tap_through_final_input_sink(self) -> None:
        for path in (LOOP_031, LOOP_032):
            src = _extract_added_file(path)
            self.assertIn(
                "raw_capture: dict | None = None",
                src,
                f"{path.name}: final_input must accept the raw_capture sink",
            )
            self.assertIn(
                'raw_capture["out_raw"] = _depth_attention(',
                src,
                f"{path.name}: fused path must stash the unfused raw read",
            )
            self.assertIn(
                'raw_capture["out_raw"] = out[..., 0, :]',
                src,
                f"{path.name}: unfused path must stash out_raw",
            )
            body = _final_states_body(src)
            self.assertEqual(body.count("raw_capture=capture"), 2,
                             f"{path.name}: both capture call sites must arm the sink")

    def test_bf16_capture_returns_the_fused_result(self) -> None:
        """w7P parity finding: armed capture must not force the unfused
        self.norm(raw) path for bf16. The returned states have to come from
        the same fused final_input(norm_weight, norm_eps) call the
        non-capture path makes, so captured verify logits stay bit-identical
        to plain generate_step on fused-kernel builds.
        """
        for path in (LOOP_031, LOOP_032):
            body = _final_states_body(_extract_added_file(path))
            capture_idx = body.index("if capture is not None:")
            bf16_idx = body.index("if dtype == mx.bfloat16:", capture_idx)
            fused_block = body[bf16_idx:body.index("raw = self.final_input(", bf16_idx)]
            self.assertIn("return self.final_input(", fused_block)
            self.assertIn("norm_weight=self.norm.weight,", fused_block)
            self.assertIn("raw_capture=capture,", fused_block)
            self.assertIn("norm_eps=self.norm.eps,", fused_block)
            # The non-bf16 capture path keeps the unfused raw + self.norm form
            # (identical to what the non-capture path computes for f32).
            self.assertIn("return self.norm(raw).astype(dtype)", body)
            # The non-capture bf16 branch is the same fused call minus the sink.
            noncap = body[body.rindex("if dtype == mx.bfloat16:"):]
            self.assertIn("norm_weight=self.norm.weight,", noncap)
            self.assertIn("norm_eps=self.norm.eps,", noncap)
            self.assertNotIn("raw_capture", noncap)

    def test_dflash2_consumes_raw_tap(self) -> None:
        src = _extract_added_file(PATCH_031)
        reads = src.count('capture.get("out_raw", capture["out"])')
        self.assertEqual(reads, 2, "both _run and _plain must prefer out_raw")

    def test_loopahead_series_in_sync(self) -> None:
        self.assertEqual(
            LOOP_031.read_text(encoding="utf-8"),
            LOOP_032.read_text(encoding="utf-8"),
            "0.31.3 and 0.32 loopahead patches must stay in sync",
        )


class TestSingleSequenceGuard(unittest.TestCase):
    def test_batched_prompt_rejected(self) -> None:
        src = _extract_added_file(PATCH_031)
        tree = ast.parse(src)
        fn = next(
            n for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "dflash2_generate_step"
        )
        guard = ast.dump(fn)
        self.assertIn("batch_size == 1", src)
        self.assertIn("prompt.reshape(-1)", src)
        self.assertIn("Raise(exc=Call(func=Name(id='ValueError'", guard)

    def test_guard_runs_before_generation(self) -> None:
        """A 2-D prompt with batch > 1 must raise before touching the model."""
        class FakePrompt:
            def __init__(self, ndim, shape):
                self.ndim = ndim
                self.shape = shape

            def reshape(self, *_):
                return self

        for src_file in (PATCH_031, PATCH_032):
            src = _extract_added_file(src_file)
            # Execute only the function prologue: enough of the module to get
            # dflash2_generate_step defined, then drive its guard directly.
            tree = ast.parse(src)
            fn = next(
                n for n in ast.walk(tree)
                if isinstance(n, ast.FunctionDef)
                and n.name == "dflash2_generate_step"
            )
            mod = types.ModuleType("dflash2_fn")
            mod.__dict__["mx"] = types.SimpleNamespace(uint32=None)
            code = compile(ast.Module(body=[fn], type_ignores=[]), "dflash2.py", "exec")
            exec(code, mod.__dict__)
            step = mod.__dict__["dflash2_generate_step"]
            with self.assertRaises(ValueError, msg=src_file.name):
                gen = step(FakePrompt(2, (2, 4)), None, None)
                next(gen)
            with self.assertRaises(ValueError, msg=f"{src_file.name} 3-D"):
                gen = step(FakePrompt(3, (1, 2, 4)), None, None)
                next(gen)


class TestBoundedSelectorTopK(unittest.TestCase):
    def test_fallback_caps_candidates_at_64(self) -> None:
        for path in (PATCH_031, PATCH_032):
            src = _extract_added_file(path)
            self.assertIn(
                "k = max(1, min(self.top_k, 64, V))",
                src,
                f"{path.name}: per-row candidate bound missing",
            )
            self.assertNotIn("k = min(self.top_k, V)", src)


class TestSafeTanhGuard(unittest.TestCase):
    def test_metal_patch_registered_and_guards_tanh(self) -> None:
        self.assertTrue(METAL_TANH.is_file())
        script = PREPARE_SH.read_text(encoding="utf-8")
        self.assertIn("mlx-metal-safe-tanh.patch", script)
        body = METAL_TANH.read_text(encoding="utf-8")
        self.assertIn("metal::precise::tanh", body)
        self.assertIn("T(20.0)", body)

    def test_shader_sites_guarded_and_defined_first(self) -> None:
        checked = 0
        for path in sorted(SHADERS.glob("*.comp")):
            text = path.read_text(encoding="utf-8")
            code = re.sub(r"//[^\n]*", "", text)
            if "safe_tanh(" not in code:
                continue
            checked += 1
            def_at = text.find("float safe_tanh(float x)")
            self.assertGreater(def_at, -1, f"{path.name}: missing helper")
            code_def = code.find("float safe_tanh(float x)")
            for m in re.finditer(r"\bsafe_tanh\(", code):
                self.assertGreater(m.start(), code_def,
                                   f"{path.name}: use before definition")
            # NaN-preserving form: comparison, not clamp (GLSL min/max have
            # implementation-defined NaN handling).
            self.assertIn("abs(x) > 20.0 ? sign(x) : tanh(x)", text,
                          f"{path.name}: helper must propagate NaN")
            self.assertNotRegex(code, r"\btanh\(clamp\(")
        self.assertGreaterEqual(checked, 20)

    def test_cbq_embedded_shader_guarded(self) -> None:
        text = CBQ.read_text(encoding="utf-8")
        self.assertIn("float safe_tanh(float x)", text)
        self.assertNotRegex(text, r"\btanh\(g / 4\.0\)")
        self.assertNotRegex(text, r"\btanh\(u / 25\.0\)")


if __name__ == "__main__":
    unittest.main()
