"""Accuracy and routing tests for GatherQmmTileFpCoopmat8BF16 (nvfp4/mxfp4/mxfp8)."""

import os
import subprocess
import sys
import unittest

try:
    import numpy as np
    import mlx.core as mx
    HAS_MLX = True
except ImportError:
    np = None
    mx = None
    HAS_MLX = False


class TestGatherQmmTileFpCoopmat8(unittest.TestCase):
    def setUp(self):
        if not HAS_MLX:
            self.skipTest("mlx unavailable")

    def _run_with_env(self, env_val, script):
        env = os.environ.copy()
        env["MLX_OMARCHY_GATHER_QMM_FP_COOPMAT8"] = env_val
        out = subprocess.check_output([sys.executable, "-c", script], env=env, text=True)
        return out.strip()

    def test_expert_runs_crossing_tile_boundaries(self):
        script = r"""
import numpy as np, mlx.core as mx

counts = [1, 31, 0, 7, 33, 95, 8, 64, 65, 3]
mx.random.seed(42)
x = mx.random.normal((sum(counts), 1, 512)).astype(mx.bfloat16)
w = mx.random.normal((len(counts), 192, 512)).astype(mx.bfloat16)
q, s = mx.quantize(w, group_size=16, bits=4, mode="nvfp4")

def gather(a, ids):
    y = mx.gather_qmm(a, q, s, None, rhs_indices=mx.array(ids, dtype=mx.uint32),
                      transpose=True, group_size=16, bits=4, mode="nvfp4", sorted_indices=True)
    return np.asarray(y.astype(mx.float32))

rows = np.repeat(np.arange(len(counts)), counts)
actual = gather(x, rows)
offset = 0
parts = []
for expert, count in enumerate(counts):
    if count:
        segment = x[offset:offset + count]
        padded = mx.pad(segment, [(0, (-count) % 32), (0, 0), (0, 0)])
        parts.append(gather(padded, [expert] * len(padded))[:count])
        offset += count
expected = np.concatenate(parts)
assert np.isfinite(actual).all() and np.any(actual)
np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
"""
        self._run_with_env("1", script)

    def test_nvfp4_mxfp4_mxfp8_parity(self):
        script = r"""
import json, numpy as np, mlx.core as mx

def run_case(mode, bits, gs, E, M, K, N, gs_kind="none", seed=0):
    mx.random.seed(seed)
    x = (mx.random.normal((M, 1, K)) * 0.25).astype(mx.bfloat16)
    wf = (mx.random.normal((E, N, K)) * 0.25).astype(mx.bfloat16)
    if gs_kind == "per_expert":
        gscales = mx.max(mx.abs(wf), axis=(-2, -1)).astype(mx.float32)
        qs = [mx.quantize(wf[e], gs, bits, mode=mode, global_scale=gscales[e]) for e in range(E)]
        w = mx.stack([q for q, _ in qs])
        s = mx.stack([sc for _, sc in qs])
    elif gs_kind == "single_expert":
        gscales = mx.max(mx.abs(wf), axis=(-2, -1)).astype(mx.float32)
        w, s = mx.quantize(wf[0], gs, bits, mode=mode, global_scale=gscales[0])
        w = w[None]
        s = s[None]
    else:
        gscales = None
        w, s = mx.quantize(wf, group_size=gs, bits=bits, mode=mode)
    # Build sorted expert assignments with varying run lengths (incl. >32 and <8 tails)
    rhs = mx.sort(mx.random.randint(0, E, shape=(M,)).astype(mx.uint32))
    mx.eval(x, w, s, rhs)
    if gscales is not None:
        mx.eval(gscales)
        y = mx.gather_qmm(
            x, w, s, None, rhs_indices=rhs,
            transpose=True, group_size=gs, bits=bits, mode=mode,
            sorted_indices=True, global_scale=gscales,
        )
    else:
        y = mx.gather_qmm(
            x, w, s, None, rhs_indices=rhs,
            transpose=True, group_size=gs, bits=bits, mode=mode,
            sorted_indices=True,
        )
    mx.eval(y)
    return np.asarray(y.astype(mx.float32)).reshape(-1)

cases = [
    ("nvfp4_gs_up", "nvfp4", 4, 16, 8, 125, 2304, 2304, "per_expert", 1),
    ("nvfp4_gs_dn", "nvfp4", 4, 16, 8, 99, 1152, 2304, "per_expert", 2),
    ("nvfp4_gs_long", "nvfp4", 4, 16, 2, 137, 512, 256, "per_expert", 6),
    ("nvfp4_single_gs", "nvfp4", 4, 16, 1, 75, 512, 256, "single_expert", 7),
    ("nvfp4_nogs", "nvfp4", 4, 16, 4, 73, 512, 256, "none", 3),
    ("mxfp4", "mxfp4", 4, 32, 4, 81, 512, 256, "none", 4),
    ("mxfp8", "mxfp8", 8, 32, 4, 77, 1152, 512, "none", 5),
    ("nvfp4_n192", "nvfp4", 4, 16, 4, 73, 512, 192, "per_expert", 8),
    ("mxfp8_n64", "mxfp8", 8, 32, 4, 73, 512, 64, "none", 9),
]
out = {}
for name, *args in cases:
    arr = run_case(*args)
    out[name] = arr.tolist()
print(json.dumps(out))
"""
        import json
        ref = json.loads(self._run_with_env("0", script))
        got = json.loads(self._run_with_env("1", script))
        for name in ref:
            a = np.asarray(ref[name], dtype=np.float32)
            b = np.asarray(got[name], dtype=np.float32)
            self.assertTrue(np.all(np.isfinite(b)), f"{name}: non-finite output")
            max_abs = float(np.max(np.abs(a - b)))
            rel = float(np.linalg.norm(a - b) / (np.linalg.norm(a) + 1e-8))
            # bf16 output rounding + coopmat f32 accumulation order: tight parity
            self.assertLess(rel, 1e-2, f"{name}: rel={rel:.4e} max_abs={max_abs:.4e}")


if __name__ == "__main__":
    unittest.main()
