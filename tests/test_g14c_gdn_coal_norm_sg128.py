import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEVICE_H = ROOT / "overlay/mlx/backend/omarchy/device.h"
PRIMITIVES = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"


def _parse_compute_kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", text, re.DOTALL)
    assert m is not None, "ComputeKernel enum not found"
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        line = re.sub(r"//.*", "", raw).strip()
        if not line:
            continue
        for tok in line.split(","):
            tok = tok.strip()
            if not tok:
                continue
            if "=" in tok:
                name, val = [x.strip() for x in tok.split("=", 1)]
                idx = int(val, 0)
            else:
                name = tok
            ids[name] = idx
            idx += 1
    return ids


class TestG14cGdnCoalAndNormSg128(unittest.TestCase):
    def test_contract_wiring(self) -> None:
        dh = DEVICE_H.read_text()
        self.assertIn("inline bool norm_gated_sg128_default(", dh)
        self.assertIn('if (device_name.find("G14C") != std::string::npos) {\n    return rows >= 2048u;', dh)
        self.assertIn('if (device_name.find("RADV GFX1201") != std::string::npos) {\n    return rows >= 4096u;', dh)
        self.assertIn('return device_name.find("G14C") != std::string::npos ||', dh)

        prim = PRIMITIVES.read_text()
        self.assertEqual(prim.count("omarchy::norm_gated_sg128_default("), 2)

    def test_runtime_dispatch_and_parity(self) -> None:
        try:
            import mlx.core as mx

            dev_name = str(mx.device_info().get("device_name", ""))
        except (ImportError, RuntimeError):
            self.skipTest("no hardware GPU available")
        if not dev_name or "llvmpipe" in dev_name.lower() or "cpu" in dev_name.lower():
            self.skipTest("no hardware GPU available")

        ids = _parse_compute_kernel_ids()
        probe = """
import hashlib, json, sys
import numpy as np
import mlx.core as mx

mx.random.seed(2026)
out = {"norm": {}, "gdn": {}}
w = mx.ones((128,), dtype=mx.bfloat16)
mx.eval(w)

for rows in (1024, 2048, 4096, 16384):
    x = (mx.random.normal((rows, 128)) * 0.25).astype(mx.bfloat16)
    g = (mx.random.normal((rows, 128)) * 0.25).astype(mx.bfloat16)
    mx.eval(x, g)
    mx.synchronize()
    print(f"NORM_BEGIN:{rows}", file=sys.stderr, flush=True)
    y = mx.fast.rms_norm_gated(x, g, w, 1e-6)
    mx.eval(y)
    mx.synchronize()
    print(f"NORM_END:{rows}", file=sys.stderr, flush=True)
    y_f32 = np.array(y.astype(mx.float32))
    assert np.all(np.isfinite(y_f32)), f"non-finite norm output {rows}"
    out["norm"][str(rows)] = hashlib.sha256(np.array(y.view(mx.uint16)).tobytes()).hexdigest()

# GDN T=1 native-GQA bf16 A_log (Hk=16, Hv=32)
Hk, Hv, Dk, Dv = 16, 32, 128, 128
key_dim = Hk * Dk
C = 2 * key_dim + Hv * Dv
conv_s = mx.zeros((1, 3, C), dtype=mx.bfloat16)
qkv = (mx.random.normal((1, 1, C)) * 0.1).astype(mx.bfloat16)
conv_w = (mx.random.normal((C, 4, 1)) * 0.1).astype(mx.bfloat16)
a = (mx.random.normal((1, 1, Hv)) * 0.1).astype(mx.bfloat16)
b = (mx.random.normal((1, 1, Hv)) * 0.1).astype(mx.bfloat16)
A_log = (mx.random.normal((Hv,)) * 0.1).astype(mx.bfloat16)
dt_bias = (mx.random.normal((Hv,)) * 0.1).astype(mx.bfloat16)
h0 = (mx.random.normal((1, Hv, Dv, Dk)) * 0.05).astype(mx.float32)
z = (mx.random.normal((1, 1, Hv, Dv)) * 0.1).astype(mx.bfloat16)
nw = mx.ones((Dv,), dtype=mx.bfloat16)
mx.eval(conv_s, qkv, conv_w, a, b, A_log, dt_bias, h0, z, nw)
mx.synchronize()
print("GDN_BEGIN", file=sys.stderr, flush=True)
yg, hg, cg = mx.fast.gdn_conv_delta_update(
    conv_s, qkv, conv_w, a, b, A_log, dt_bias, h0,
    key_dim, 1.0 / 11.3137, 1.0, 1e-6,
    norm_gate=z, norm_weight=nw, norm_eps=1e-6,
)
mx.eval(yg, hg, cg)
mx.synchronize()
print("GDN_END", file=sys.stderr, flush=True)
yg_f32 = np.array(yg.astype(mx.float32))
hg_f32 = np.array(hg)
assert np.all(np.isfinite(yg_f32)) and np.all(np.isfinite(hg_f32))
out["gdn"]["y_max"] = float(np.max(np.abs(yg_f32)))
out["gdn"]["h_max"] = float(np.max(np.abs(hg_f32)))
out["gdn"]["y_sum"] = float(np.sum(yg_f32, dtype=np.float64))
out["gdn"]["conv_sha"] = hashlib.sha256(np.array(cg.view(mx.uint16)).tobytes()).hexdigest()
print("OUT:" + json.dumps(out))
"""
        env_on = os.environ.copy()
        for k in ("MLX_OMARCHY_NORM_GATED_SG128", "MLX_OMARCHY_GDN_COALESCED", "MLX_OMARCHY_GDN_DVSPLIT"):
            env_on.pop(k, None)
        env_on["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        p_on = subprocess.run([sys.executable, "-c", probe], env=env_on, capture_output=True, text=True, timeout=120, check=False)
        self.assertEqual(p_on.returncode, 0, msg=f"default failed:\n{p_on.stderr}\n{p_on.stdout}")
        d_on = json.loads([l for l in p_on.stdout.splitlines() if l.startswith("OUT:")][-1].split("OUT:", 1)[1])

        env_off = env_on.copy()
        env_off["MLX_OMARCHY_NORM_GATED_SG128"] = "0"
        env_off["MLX_OMARCHY_GDN_COALESCED"] = "0"
        p_off = subprocess.run([sys.executable, "-c", probe], env=env_off, capture_output=True, text=True, timeout=120, check=False)
        self.assertEqual(p_off.returncode, 0, msg=f"off failed:\n{p_off.stderr}\n{p_off.stdout}")
        d_off = json.loads([l for l in p_off.stdout.splitlines() if l.startswith("OUT:")][-1].split("OUT:", 1)[1])

        # Strict 0-ULP bit-exactness for FastNormGatedOnlySg128BF16 across every row count
        self.assertEqual(d_on["norm"], d_off["norm"], msg="FastNormGatedOnlySg128BF16 must be 0-ULP identical")
        # Exact conv carry-out bit-identity & tight output agreement for GDN coalesced vs PfGqa
        self.assertEqual(d_on["gdn"]["conv_sha"], d_off["gdn"]["conv_sha"])
        self.assertAlmostEqual(d_on["gdn"]["y_sum"], d_off["gdn"]["y_sum"], delta=1e-1)

        # Verify exact threshold dispatch on G14C / RADV GFX1201
        is_g14c = "G14C" in dev_name
        is_radv = "RADV GFX1201" in dev_name
        sg128_id = ids["FastNormGatedOnlySg128BF16"]
        scalar_id = ids["FastNormGatedOnlyBF16"]
        for m in re.finditer(r"NORM_BEGIN:(\d+)\n(.*?)NORM_END:\1", p_on.stderr, re.DOTALL):
            rows = int(m.group(1))
            ks = [int(x) for x in re.findall(r"DISPATCH kernel=(\d+)", m.group(2))]
            if is_g14c:
                expected = sg128_id if rows >= 2048 else scalar_id
                self.assertEqual(ks, [expected], msg=f"G14C rows={rows} expected [{expected}], got {ks}")
            elif is_radv:
                expected = sg128_id if rows >= 4096 else scalar_id
                self.assertEqual(ks, [expected], msg=f"RADV rows={rows} expected [{expected}], got {ks}")

        gdn_seg = p_on.stderr.split("GDN_BEGIN", 1)[1].split("GDN_END", 1)[0]
        gdn_ks = [int(x) for x in re.findall(r"DISPATCH kernel=(\d+)", gdn_seg)]
        if is_g14c or is_radv:
            self.assertEqual(
                gdn_ks,
                [ids["GatedDeltaDecodeConvNormBF16Sg32Fast"]],
                msg=f"expected GatedDeltaDecodeConvNormBF16Sg32Fast, got {gdn_ks}",
            )


if __name__ == "__main__":
    unittest.main()
