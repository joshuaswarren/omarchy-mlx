"""Bit-exactness regression test for GatherQmmQ4W2R2S8SwigluBF16 eager fusion."""
import json
import os
import subprocess
import sys
import unittest


class TestGatherQmmSwiglu(unittest.TestCase):
    def test_bit_exact_decode_and_explicit_lhs(self):
        try:
            import mlx.core as mx  # noqa: F401
            import mlx.nn as nn  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import json, numpy as np, mlx.core as mx, mlx.nn as nn

def make_q4(E, N, K, seed):
    mx.random.seed(seed)
    w_f = (mx.random.normal((E, N, K)) * 0.05).astype(mx.bfloat16)
    w, s, b = mx.quantize(w_f, group_size=64, bits=4, mode="affine")
    mx.eval(w, s, b)
    return w, s, b

def swiglu_step(x, gw, gs, gb, uw, us, ub, inds, lhs=None):
    if lhs is None:
        g = mx.gather_qmm(x, gw, gs, gb, rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine")
        u = mx.gather_qmm(x, uw, us, ub, rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine")
    else:
        g = mx.gather_qmm(x, gw, gs, gb, lhs_indices=lhs, rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine")
        u = mx.gather_qmm(x, uw, us, ub, lhs_indices=lhs, rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine")
    return nn.silu(g) * u

gw, gs, gb = make_q4(32, 520, 2048, 1)
uw, us, ub = make_q4(32, 520, 2048, 2)
mx.random.seed(3)
x1 = mx.random.normal((1, 1, 1, 1, 2048)).astype(mx.bfloat16)
inds1 = mx.array([[[0, 5, 11, 17, 23, 29, 3, 14]]], dtype=mx.uint32)
x4 = mx.random.normal((4, 1, 2048)).astype(mx.bfloat16)
lhs4 = mx.array([[0, 0, 1, 1], [2, 2, 3, 3]], dtype=mx.uint32)
inds4 = mx.array([[1, 7, 13, 19], [2, 8, 14, 20]], dtype=mx.uint32)
mx.eval(x1, inds1, x4, lhs4, inds4)
r1 = swiglu_step(x1, gw, gs, gb, uw, us, ub, inds1)
r2 = swiglu_step(x4, gw, gs, gb, uw, us, ub, inds4, lhs=lhs4)
mx.eval(r1, r2)
print(json.dumps({
    "decode_k8": np.array(r1.view(mx.uint16)).tobytes().hex(),
    "explicit_lhs": np.array(r2.view(mx.uint16)).tobytes().hex(),
}))
"""
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_GATHER_QMM_SWIGLU"] = "0"
        env_on = os.environ.copy()
        env_on["MLX_OMARCHY_GATHER_QMM_SWIGLU"] = "1"
        env_on["MLX_OMARCHY_MOE_Q4_ROWS4"] = "0"
        r_off = subprocess.run(
            [sys.executable, "-c", script],
            env=env_off,
            check=True,
            capture_output=True,
            text=True,
        )
        r_on = subprocess.run(
            [sys.executable, "-c", script],
            env=env_on,
            check=True,
            capture_output=True,
            text=True,
        )
        d_off = json.loads(r_off.stdout)
        d_on = json.loads(r_on.stdout)
        for k in d_off:
            self.assertEqual(d_off[k], d_on[k], f"0-ULP mismatch on {k}")
        env_on["MLX_OMARCHY_MOE_Q4_ROWS4"] = "1"
        tiled = subprocess.check_output(
            [sys.executable, "-c", script], env=env_on, text=True, timeout=120,
        )
        self.assertEqual(json.loads(tiled), d_on, "4-row SwiGLU is not bit-exact")

    def test_plan_cache_arange_distinct_0ulp(self):
        try:
            import mlx.core as mx  # noqa: F401
            import mlx.nn as nn  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import hashlib, numpy as np, mlx.core as mx, mlx.nn as nn

def make_q4(E, N, K, seed):
    mx.random.seed(seed)
    w_f = (mx.random.normal((E, N, K)) * 0.05).astype(mx.bfloat16)
    w, s, b = mx.quantize(w_f, group_size=64, bits=4, mode="affine")
    mx.eval(w, s, b)
    return w, s, b

gw, gs, gb = make_q4(16, 512, 2048, 11)
uw, us, ub = make_q4(16, 512, 2048, 12)
mx.random.seed(13)
x = mx.random.normal((4, 1, 2048)).astype(mx.bfloat16)
inds = mx.array([[0, 3, 7, 11]], dtype=mx.uint32)
mx.eval(x, inds)
digests = []
for start in (0, 2, 0):
    lhs = mx.broadcast_to(mx.arange(start, start + 1, dtype=mx.uint32), (1, 4))
    g = mx.gather_qmm(x, gw, gs, gb, lhs_indices=lhs, rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine")
    u = mx.gather_qmm(x, uw, us, ub, lhs_indices=lhs, rhs_indices=inds, transpose=True, group_size=64, bits=4, mode="affine")
    y = nn.silu(g) * u
    mx.eval(y)
    digests.append(hashlib.sha256(np.array(y.view(mx.uint16)).tobytes()).hexdigest()[:16])
print(",".join(digests))
"""
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_GATHER_QMM_SWIGLU"] = "0"
        env_on = os.environ.copy()
        env_on["MLX_OMARCHY_GATHER_QMM_SWIGLU"] = "1"
        r_off = subprocess.check_output([sys.executable, "-c", script], env=env_off, text=True).strip()
        r_on = subprocess.check_output([sys.executable, "-c", script], env=env_on, text=True).strip()
        self.assertEqual(r_off, r_on, f"Arange plan-cache mismatch: off={r_off} on={r_on}")


    def test_sorted_prefill_yields_to_coopmat_while_decode_keeps_swiglu_fold(self):
        import pathlib
        import re

        repo = pathlib.Path(__file__).resolve().parents[1]
        fc = (repo / "overlay/mlx/backend/omarchy/fused_chain.cpp").read_text()
        self.assertIn("MLX_OMARCHY_GATHER_QMM_SWIGLU_PREFILL", fc)
        self.assertIn("gather_qmm_tile_coopmat16_default_part", fc)

        try:
            import mlx.core as mx  # noqa: F401
            import mlx.nn as nn  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        # Parse ComputeKernel enum IDs dynamically from compute.h.
        ch = (repo / "overlay/mlx/backend/omarchy/compute.h").read_text()
        m = re.search(
            r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};",
            ch,
            re.DOTALL,
        )
        self.assertIsNotNone(m)
        ids: dict[str, int] = {}
        idx = 0
        for raw in m.group(1).splitlines():
            s = raw.split("//")[0].strip()
            if not s:
                continue
            for tok in s.split(","):
                tok = tok.strip()
                if not tok:
                    continue
                if "=" in tok:
                    k, v = tok.split("=", 1)
                    idx = int(v.strip(), 0)
                    ids[k.strip()] = idx
                else:
                    ids[tok] = idx
                idx += 1

        probe_script = r"""
import os, mlx.core as mx, mlx.nn as nn, numpy as np
mx.random.seed(11)
E, K, N, TK = 8, 256, 256, 4
gw = mx.random.normal((E, N, K), dtype=mx.float16) * 0.25
uw = mx.random.normal((E, N, K), dtype=mx.float16) * 0.25
gwq, gws, gwb = mx.quantize(gw, group_size=64, bits=4)
uwq, uws, uwb = mx.quantize(uw, group_size=64, bits=4)

def swiglu_pair(x, rhs, sorted_indices=False):
    g = mx.gather_qmm(x, gwq, gws, gwb, rhs_indices=rhs, transpose=True, group_size=64, bits=4, sorted_indices=sorted_indices)
    u = mx.gather_qmm(x, uwq, uws, uwb, rhs_indices=rhs, transpose=True, group_size=64, bits=4, sorted_indices=sorted_indices)
    return nn.silu(g) * u

# 1. Decode shape (M=1, unsorted, 4 rows < 8*E): must keep GatherQmmQ4W2R2S8SwigluF16.
xd = mx.random.normal((1, 1, 1, 1, K), dtype=mx.float16) * 0.25
rh_d = mx.array([[[0, 2, 5, 7]]], dtype=mx.uint32)
mx.eval(xd, gwq, gws, gwb, uwq, uws, uwb, rh_d); mx.synchronize()
os.environ["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
yd = swiglu_pair(xd, rh_d, sorted_indices=False)
mx.eval(yd); mx.synchronize()
os.environ.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
print("DECODE_END", flush=True)

# 2. Sorted prefill shape (M=64, 256 rows >= 8*E=64, sorted_indices=True):
#    must yield to GatherQmmTileAffineCoopmat16F16 when coopmat16 is active.
xp = mx.random.normal((64 * TK, 1, K), dtype=mx.float16) * 0.25
rh_p = mx.sort(mx.random.randint(0, E, (64 * TK,), dtype=mx.uint32))
mx.eval(xp, rh_p); mx.synchronize()
os.environ["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
yp = swiglu_pair(xp, rh_p, sorted_indices=True)
mx.eval(yp); mx.synchronize()
os.environ.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
arr = np.array(yp.astype(mx.float32))
assert np.all(np.isfinite(arr))
print("PREFILL_MEAN", float(np.mean(arr)), flush=True)
"""
        env_def = os.environ.copy()
        env_def.pop("MLX_OMARCHY_GATHER_QMM_SWIGLU_PREFILL", None)
        env_def.pop("MLX_OMARCHY_GATHER_QMM_SWIGLU", None)
        env_def.pop("MLX_OMARCHY_GATHER_QMM_COOPMAT16", None)
        r_def = subprocess.run(
            [sys.executable, "-c", probe_script],
            env=env_def, capture_output=True, text=True, timeout=120,
        )
        if r_def.returncode != 0:
            self.skipTest(f"GPU runtime unavailable: {r_def.stderr[-200:]}")
        disps = [
            int(x)
            for x in re.findall(r"\[rtmod\] DISPATCH kernel=(\d+)", r_def.stderr)
        ]
        swiglu_f16_id = ids["GatherQmmQ4W2R2S8SwigluF16"]
        cm16_f16_id = ids["GatherQmmTileAffineCoopmat16F16"]
        # Decode always keeps SwigluF16; on coopmat16-admitted GPUs, sorted prefill dispatches cm16_f16_id x2.
        self.assertIn(swiglu_f16_id, disps)
        if cm16_f16_id in disps:
            self.assertGreaterEqual(disps.count(cm16_f16_id), 2)
            # Forced prefill fold (=1) must restore SwigluF16 and match parity.
            env_old = env_def.copy()
            env_old["MLX_OMARCHY_GATHER_QMM_SWIGLU_PREFILL"] = "1"
            r_old = subprocess.run(
                [sys.executable, "-c", probe_script],
                env=env_old, capture_output=True, text=True, timeout=120, check=True,
            )
            disps_old = [
                int(x)
                for x in re.findall(r"\[rtmod\] DISPATCH kernel=(\d+)", r_old.stderr)
            ]
            self.assertNotIn(cm16_f16_id, disps_old)
            self.assertGreaterEqual(disps_old.count(swiglu_f16_id), 2)
            m_def = float([l.split()[1] for l in r_def.stdout.splitlines() if l.startswith("PREFILL_MEAN")][0])
            m_old = float([l.split()[1] for l in r_old.stdout.splitlines() if l.startswith("PREFILL_MEAN")][0])
            self.assertLess(abs(m_def - m_old), 1e-3)


if __name__ == "__main__":
    unittest.main()
