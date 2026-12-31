"""Unit tests for fused Q4 GatherQMM + weighted expert sum (GatherQmmWsumFold)."""

from __future__ import annotations

import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import unittest

try:
    import mlx.core as mx
    import numpy as np
except ImportError:
    mx = None
    np = None


def _run_case(code: str, env_overrides: dict[str, str] | None = None) -> tuple[int, str, str]:
    env = os.environ.copy()
    if env_overrides:
        env.update(env_overrides)
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    return proc.returncode, proc.stdout, proc.stderr


@unittest.skipIf(mx is None or np is None, "mlx/numpy not installed")
class TestGatherQ4Wsum(unittest.TestCase):
    def _assert_bit_exact_and_fewer_dispatches(
        self,
        *,
        form: str,
        m_tokens: int,
        top_k: int,
        n_dim: int,
        k_dim: int,
        num_experts: int = 16,
        lhs_mode: str = "ident",
        keepdims: bool = False,
        expect_fused: bool = True,
        dtype: str = "bfloat16",
        rows4: bool = False,
    ) -> None:
        code = f"""
import mlx.core as mx
import numpy as np

mx.random.seed(1234)
E, N, K = {num_experts}, {n_dim}, {k_dim}
M, TK = {m_tokens}, {top_k}
dt = getattr(mx, "{dtype}")
w_f = mx.random.normal((E, N, K)).astype(dt) * 0.25
w, s, b = mx.quantize(w_f, group_size=64, bits=4, mode="affine")

if "{lhs_mode}" == "zero":
    x = mx.random.normal((1, 1, 1, 1, K)).astype(dt)
else:
    x = mx.random.normal((1, M, TK, 1, K)).astype(dt)

rhs = mx.random.randint(0, E, (1, M, TK), dtype=mx.uint32)
if "{form}" == "f32":
    scores = mx.softmax(mx.random.normal((1, M, TK)).astype(mx.float32), axis=-1)
else:
    scores = mx.softmax(mx.random.normal((1, M, TK)).astype(mx.float32), axis=-1).astype(dt)
if "{lhs_mode}" == "perm":
    lhs_ext = mx.array(list(reversed(range(M * TK))), dtype=mx.uint32).reshape(1, M, TK)
elif "{lhs_mode}" == "perm_noncontig":
    lhs_ext = (mx.arange(M * TK, dtype=mx.uint32)[::-1]).reshape(1, M, TK)
else:
    lhs_ext = None
mx.eval(x, w, s, b, rhs, scores)
if lhs_ext is not None:
    mx.eval(lhs_ext)

def run_once():
    if "{lhs_mode}" == "zero":
        lhs_expr = lambda: mx.broadcast_to(mx.arange(1, dtype=mx.uint32).reshape(1, 1, 1), (1, M, TK))
    elif "{lhs_mode}" == "ident":
        lhs_expr = lambda: mx.arange(M * TK, dtype=mx.uint32).reshape(1, M, TK)
    else:
        lhs_expr = lambda: lhs_ext
    if "{form}" == "f32":
        out = (
            mx.gather_qmm(
                x, w, s, b,
                lhs_indices=lhs_expr(), rhs_indices=rhs,
                transpose=True, group_size=64, bits=4, mode="affine",
            ).squeeze(-2)
            * scores[..., None]
        ).sum(axis=-2, keepdims={keepdims}).astype(dt)
    else:
        out = (
            mx.gather_qmm(
                x, w, s, b,
                lhs_indices=lhs_expr(), rhs_indices=rhs,
                transpose=True, group_size=64, bits=4, mode="affine",
            ).squeeze(-2)
            * scores[..., None]
        ).sum(axis=-2, keepdims={keepdims})
    mx.eval(out)
    return out

# Run twice to exercise FoldPlanCache hit path as well.
out1 = run_once()
out2 = run_once()
u1 = np.array(out1.view(mx.uint16)).ravel()
u2 = np.array(out2.view(mx.uint16)).ravel()
assert np.array_equal(u1, u2), "repeat eval mismatch"
print("SHAPE", tuple(out1.shape), "HEX", u1.tobytes().hex())
"""
        rc_off, out_off, err_off = _run_case(
            code,
            {"MLX_OMARCHY_GATHER_Q4_WSUM": "0", "MLX_OMARCHY_TRACE_DISPATCH": "1"},
        )
        self.assertEqual(rc_off, 0, msg=f"OFF failed:\n{err_off}")
        rc_on, out_on, err_on = _run_case(
            code,
            {
                "MLX_OMARCHY_GATHER_Q4_WSUM": "1",
                "MLX_OMARCHY_MOE_Q4_ROWS4": str(int(rows4)),
                "MLX_OMARCHY_TRACE_DISPATCH": "1",
            },
        )
        self.assertEqual(rc_on, 0, msg=f"ON failed:\n{err_on}")
        line_off = [l for l in out_off.splitlines() if l.startswith("SHAPE ")][-1]
        line_on = [l for l in out_on.splitlines() if l.startswith("SHAPE ")][-1]
        self.assertEqual(line_on, line_off, msg="0-ULP raw uint16 mismatch between OFF and ON")
        disps_off = sum(1 for l in err_off.splitlines() if "kernel=" in l)
        disps_on = sum(1 for l in err_on.splitlines() if "kernel=" in l)
        if expect_fused:
            self.assertLess(
                disps_on,
                disps_off,
                msg=f"expected fewer dispatches when fused (on={disps_on}, off={disps_off})",
            )

    def test_form_a_f32_qwen4_decode(self) -> None:
        self._assert_bit_exact_and_fewer_dispatches(
            form="f32", m_tokens=1, top_k=8, n_dim=2048, k_dim=512, lhs_mode="ident"
        )

    def test_form_a_f32_odd_topk_and_batch(self) -> None:
        self._assert_bit_exact_and_fewer_dispatches(
            form="f32", m_tokens=3, top_k=5, n_dim=264, k_dim=256, lhs_mode="ident"
        )

    def test_form_b_bf16_moe_decode(self) -> None:
        self._assert_bit_exact_and_fewer_dispatches(
            form="bf16", m_tokens=1, top_k=8, n_dim=1024, k_dim=512, lhs_mode="ident"
        )

    def test_form_b_bf16_odd_topk_keepdims(self) -> None:
        self._assert_bit_exact_and_fewer_dispatches(
            form="bf16", m_tokens=2, top_k=3, n_dim=136, k_dim=128, lhs_mode="ident", keepdims=True
        )

    def test_lhs_const_zero_and_explicit_perm(self) -> None:
        self._assert_bit_exact_and_fewer_dispatches(
            form="f32", m_tokens=1, top_k=4, n_dim=128, k_dim=128, lhs_mode="zero"
        )
        self._assert_bit_exact_and_fewer_dispatches(
            form="bf16", m_tokens=2, top_k=4, n_dim=128, k_dim=128, lhs_mode="perm"
        )
        # Non-contiguous lhs triggers replay fallback cleanly with 0-ULP parity.
        self._assert_bit_exact_and_fewer_dispatches(
            form="bf16",
            m_tokens=2,
            top_k=4,
            n_dim=128,
            k_dim=128,
            lhs_mode="perm_noncontig",
            expect_fused=False,
        )

    def test_multi_consumer_guard_preserves_intermediate(self) -> None:
        code = """
import mlx.core as mx
import numpy as np

mx.random.seed(99)
w_f = mx.random.normal((8, 128, 128)).astype(mx.bfloat16) * 0.25
w, s, b = mx.quantize(w_f, group_size=64, bits=4, mode="affine")
x = mx.random.normal((1, 1, 4, 1, 128)).astype(mx.bfloat16)
rhs = mx.array([[[0, 2, 5, 7]]], dtype=mx.uint32)
scores = mx.softmax(mx.random.normal((1, 1, 4)).astype(mx.float32), axis=-1)
mx.eval(x, w, s, b, rhs, scores)
lhs = mx.arange(4, dtype=mx.uint32).reshape(1, 1, 4)
y = mx.gather_qmm(
    x, w, s, b, lhs_indices=lhs, rhs_indices=rhs,
    transpose=True, group_size=64, bits=4, mode="affine",
).squeeze(-2)
out = (y * scores[..., None]).sum(axis=-2).astype(mx.bfloat16)
aux = y.sum(axis=-1)
mx.eval(out, aux)
print("OUT", np.array(out.view(mx.uint16)).ravel().tobytes().hex())
print("AUX", np.array(aux.view(mx.uint16)).ravel().tobytes().hex())
"""
        rc0, o0, e0 = _run_case(code, {"MLX_OMARCHY_GATHER_Q4_WSUM": "0"})
        rc1, o1, e1 = _run_case(code, {"MLX_OMARCHY_GATHER_Q4_WSUM": "1"})
        self.assertEqual(rc0, 0, msg=e0)
        self.assertEqual(rc1, 0, msg=e1)
        self.assertEqual(o0, o1)

    def test_form_b_f16_qwen15_moe_decode(self) -> None:
        self._assert_bit_exact_and_fewer_dispatches(
            form="f16", m_tokens=1, top_k=4, n_dim=2048, k_dim=1408, lhs_mode="ident", dtype="float16"
        )

    def test_form_a_f32_to_f16_decode(self) -> None:
        self._assert_bit_exact_and_fewer_dispatches(
            form="f32", m_tokens=1, top_k=8, n_dim=1024, k_dim=512, lhs_mode="ident", dtype="float16"
        )

    def test_form_b_f16_odd_topk_keepdims(self) -> None:
        self._assert_bit_exact_and_fewer_dispatches(
            form="f16", m_tokens=2, top_k=3, n_dim=136, k_dim=128, lhs_mode="ident", keepdims=True, dtype="float16"
        )

    def test_rows4_bit_exact_with_partial_tile(self) -> None:
        for dtype, form in (("bfloat16", "f32"), ("float16", "f16")):
            with self.subTest(dtype=dtype):
                self._assert_bit_exact_and_fewer_dispatches(
                    form=form,
                    m_tokens=2,
                    top_k=5,
                    n_dim=136,
                    k_dim=576,
                    lhs_mode="ident",
                    dtype=dtype,
                    rows4=True,
                )


class TestGatherQ4WsumShaderContract(unittest.TestCase):
    def test_q4_moe_epilogue_shader_compiles(self) -> None:
        shader = (
            pathlib.Path(__file__).resolve().parents[1]
            / "overlay/mlx/backend/omarchy/shaders/gather_qmm_q4_w2_moe_epi.comp"
        )
        compilers = [
            [path, "--target-env=vulkan1.3", "-O"]
            for path in [shutil.which("glslc")] if path
        ] + [
            [path, "-V", "--target-env", "vulkan1.3", "-Os"]
            for path in [shutil.which("glslangValidator")] if path
        ]
        if not compilers:
            self.skipTest("glslc/glslangValidator not installed")
        with tempfile.TemporaryDirectory() as td:
            for compiler in compilers:
                subprocess.run(
                    [*compiler, str(shader), "-o", str(pathlib.Path(td) / "moe_epi.spv")],
                    check=True, capture_output=True, text=True, timeout=60,
                )

    def test_wsum_only_shaders_compile_bf16_and_f16(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        repo = pathlib.Path(__file__).resolve().parents[1]
        shader = repo / "overlay/mlx/backend/omarchy/shaders/gather_qmm_q4_w2.comp"
        with tempfile.TemporaryDirectory() as td:
            for name, extra in (
                ("wsum_bf16", ["-DROWS_PER_SG=2", "-DSUBGROUPS=8", "-DGATHER_Q4_WSUM_ONLY=1"]),
                ("wsum_f16", ["-DROWS_PER_SG=2", "-DSUBGROUPS=8", "-DUSE_FP16=1", "-DGATHER_Q4_WSUM_ONLY=1"]),
                ("r4s8_bf16", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8"]),
                ("r4s8_f16", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8", "-DUSE_FP16=1"]),
            ):
                out = pathlib.Path(td) / f"{name}.spv"
                if glslc:
                    subprocess.run(
                        [glslc, "--target-env=vulkan1.1", "-O", f"-I{shader.parent}", *extra, str(shader), "-o", str(out)],
                        check=True, capture_output=True, text=True, timeout=60,
                    )
                if glslang:
                    subprocess.run(
                        [glslang, "-V", "--target-env", "vulkan1.1", f"-I{shader.parent}", *extra, str(shader), "-o", str(out)],
                        check=True, capture_output=True, text=True, timeout=60,
                    )


if __name__ == "__main__":
    unittest.main()
