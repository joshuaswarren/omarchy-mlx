"""0-ULP regression test for MoeRegTopkRenormBF16 (register-resident router).

Runs the MoE router fold twice — once forced onto the 256-thread
moe_softmax_topk_renorm_bf16 kernel (MLX_OMARCHY_MOE_ROUTER_REG=0) and
once on the default 32-lane register-resident kernel — and requires
byte-identical inds and scores for every shape, including tie inputs
and f32 top-K-then-softmax routers.
"""
import json
import os
import re
import subprocess
import sys
import unittest


def _kernel_id(name):
    """Ordinal of a ComputeKernel enumerator, matching the trace id."""
    header = os.path.join(
        os.path.dirname(__file__),
        "..",
        "overlay",
        "mlx",
        "backend",
        "omarchy",
        "compute.h",
    )
    members = []
    in_enum = False
    for line in open(header):
        if "enum class ComputeKernel" in line:
            in_enum = True
            continue
        if not in_enum:
            continue
        if line.startswith("};"):
            break
        token = line.split("//")[0].strip().rstrip(",")
        if token and token[0].isupper() and " " not in token:
            members.append(token)
    return members.index(name)


def _dispatched(stderr):
    return {int(m.group(1)) for m in re.finditer(r"DISPATCH kernel=(\d+)", stderr)}



def _run(test, script, env):
    result = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        err = result.stderr
        if "ICD" in err or "no usable GPU" in err or "failed to find a suitable GPU" in err:
            test.skipTest(
                "no Omarchy GPU on this host; the dispatch check cannot run: "
                + err.strip().splitlines()[-1]
            )
        test.fail(err[-800:])
    return result

def _require_routes(test, on_stderr, off_stderr):
    """The default arm must dispatch the register kernel, or skip loudly.

    A host that never dispatches it cannot prove the byte compare. Once the
    register kernel ran, the REG=0 arm must dispatch the 256-thread kernel
    and not the register kernel.
    """
    reg = _kernel_id("MoeRegTopkRenormBF16")
    old = _kernel_id("MoeSoftmaxTopkRenormBF16")
    on_seen = _dispatched(on_stderr)
    if reg not in on_seen:
        test.skipTest(
            f"MoeRegTopkRenormBF16 (kernel {reg}) was not dispatched; "
            f"seen {sorted(on_seen)}. Skipping so a host that cannot admit "
            "the 32-lane kernel does not pass the byte compare vacuously."
        )
    off_seen = _dispatched(off_stderr)
    test.assertIn(old, off_seen, f"REG=0 did not dispatch kernel {old}; seen {sorted(off_seen)}")
    test.assertNotIn(reg, off_seen, f"REG=0 still dispatched the register kernel {reg}")
    test.assertNotIn(old, on_seen, f"default arm still dispatched the 256-thread kernel {old}")


class TestMoeRouterReg(unittest.TestCase):
    def test_bit_exact_bf16(self):
        try:
            import mlx.core as mx  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import json, numpy as np, mlx.core as mx

def router(x, k, renorm):
    g = mx.softmax(x, axis=-1, precise=True)
    i = mx.argpartition(g, kth=-k, axis=-1)[..., -k:]
    s = mx.take_along_axis(g, i, axis=-1)
    if renorm:
        s = s / s.sum(axis=-1, keepdims=True)
    return i, s

mx.random.seed(77)
out = {}
for name, sh, k, mode in [
    ("qwen36_t1_renorm", (1, 1, 256), 8, True),
    ("qwen36_t64_renorm", (1, 64, 256), 8, True),
    ("qwen3_e128_k8_noren", (2, 16, 128), 8, False),
    ("mixtral_e8_k2_ren", (1, 32, 8), 2, True),
    ("nonpow2_e60_k4_ren", (1, 16, 60), 4, True),
    ("nonpow2_e96_k5_ren", (1, 16, 96), 5, True),
    ("e33_k3_ren", (1, 16, 33), 3, True),
    ("k16_e256_ren", (1, 8, 256), 16, True),
    ("k15_e17_ren", (1, 8, 17), 15, True),
    ("ties_e256_k8_ren", (1, 4, 256), 8, "ties"),
    ("stress_e64_k8_n2000", (1, 2000, 64), 8, True),
    ("stress_e256_k8_n2000", (1, 2000, 256), 8, True),
    ("k1_e256_ren", (1, 16, 256), 1, True),
]:
    if mode == "ties":
        x = mx.array(np.round(np.random.default_rng(7).standard_normal(sh) * 2.0) / 2.0).astype(mx.bfloat16)
        renorm = True
    else:
        x = mx.random.normal(sh).astype(mx.bfloat16)
        renorm = mode
    mx.eval(x)
    inds, scores = router(x, k, renorm)
    mx.eval(inds, scores)
    out[name + "_inds"] = np.array(inds).tobytes().hex()
    out[name + "_scores"] = np.array(scores.view(mx.uint16)).tobytes().hex()
print(json.dumps(out))
"""
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_MOE_ROUTER_REG"] = "0"
        env_off["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        env_on = os.environ.copy()
        env_on.pop("MLX_OMARCHY_MOE_ROUTER_REG", None)
        env_on["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        r_off = _run(self, script, env_off)
        r_on = _run(self, script, env_on)
        d_off = json.loads(r_off.stdout)
        d_on = json.loads(r_on.stdout)
        _require_routes(self, r_on.stderr, r_off.stderr)
        for k in d_off:
            self.assertEqual(d_off[k], d_on[k], f"0-ULP mismatch on {k}")

    def test_bit_exact_f32_topk_softmax(self):
        try:
            import mlx.core as mx  # noqa: F401
            import numpy as np  # noqa: F401
        except ImportError:
            self.skipTest("mlx unavailable")

        script = r"""
import json, numpy as np, mlx.core as mx

def router_f32(logits, k, use_sg):
    idx = mx.argpartition(-logits, k - 1, axis=-1)[..., :k]
    if use_sg:
        idx = mx.stop_gradient(idx)
    w = mx.softmax(mx.take_along_axis(logits, idx, axis=-1), axis=-1)
    return idx, w

mx.random.seed(99)
out = {}
for name, sh, k, mode in [
    ("f32_t1_sg", (1, 1, 256), 8, "sg"),
    ("f32_t64_sg", (1, 64, 256), 8, "sg"),
    ("f32_t1_nosg", (1, 1, 256), 8, "nosg"),
    ("f32_e128_k8", (2, 16, 128), 8, "sg"),
    ("f32_e60_k4", (1, 16, 60), 4, "sg"),
    ("f32_k16_e256", (1, 8, 256), 16, "sg"),
    ("f32_ties_zeros", (1, 4, 256), 8, "ties"),
    ("f32_neg_logits", (1, 8, 256), 8, "neg"),
    ("f32_stress_e96_n1000", (1, 1000, 96), 8, "sg"),
]:
    if mode == "ties":
        arr = np.round(np.random.default_rng(11).standard_normal(sh).astype(np.float32) * 2.0) / 2.0
        arr[..., 0] = -0.0
        arr[..., 1] = 0.0
        x = mx.array(arr)
        use_sg = True
    elif mode == "neg":
        x = (-mx.abs(mx.random.normal(sh)) - 10.0).astype(mx.float32)
        use_sg = True
    else:
        x = mx.random.normal(sh).astype(mx.float32)
        use_sg = (mode == "sg")
    mx.eval(x)
    inds, scores = router_f32(x, k, use_sg)
    mx.eval(inds, scores)
    out[name + "_inds"] = np.array(inds).tobytes().hex()
    out[name + "_scores"] = np.array(scores.view(mx.uint32)).tobytes().hex()
print(json.dumps(out))
"""
        env_off = os.environ.copy()
        env_off["MLX_OMARCHY_MOE_ROUTER_REG"] = "0"
        env_off["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        env_on = os.environ.copy()
        env_on.pop("MLX_OMARCHY_MOE_ROUTER_REG", None)
        env_on["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        r_off = _run(self, script, env_off)
        r_on = _run(self, script, env_on)
        d_off = json.loads(r_off.stdout)
        d_on = json.loads(r_on.stdout)
        _require_routes(self, r_on.stderr, r_off.stderr)
        for k in d_off:
            self.assertEqual(d_off[k], d_on[k], f"0-ULP mismatch on {k}")


if __name__ == "__main__":
    unittest.main()
