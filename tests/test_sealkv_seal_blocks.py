#!/usr/bin/env python3
"""Contract, dual-compiler shader, and live-GPU bit-exact parity + ABBA tests
for SealKV Phase 3 (arXiv:2612.02036): fused Vulkan block sealing
(`mx.fast.sealkv_seal_blocks`, shader `sealkv_seal_blocks_bf16.comp`).

Offline tests always run (including on GPU-less Ubuntu CI; shader compilation
skips cleanly if neither glslc nor glslangValidator is installed on PATH).

Pass --require-runtime [--expected-rev SHA] [--expect-device SUBSTR] to verify:
  1. Wheel provenance (fail-closed against --expected-rev),
  2. Live Vulkan 0-bit exact parity of (q, scales, biases, mean) against the
     composed Python/MLX Phase 1 sealing chain across bits={2, 4, 8},
     group_size={32, 64}, D={64, 128, 256}, N={16, 64, 256, 2048}, batch B=2,
     non-contiguous tail-sliced views (x[..., :n_full, :]), and zero/constant
     inputs,
  3. Dispatch trace proving exact SealKvSealBlocksBF16 kernel ID executes when
     ON and does not execute when MLX_OMARCHY_SEALKV_SEAL_FUSED=0.

Pass --bench [--expected-rev SHA] [--expect-device SUBSTR] to run matched
4-pair interleaved ABBA comparing unfused Python sealing
(MLX_OMARCHY_SEALKV_SEAL_FUSED=0) vs fused Vulkan sealing (default ON) across
decode-step sealing (N=16) and prefill sealing (N=512, 2048, 8192).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADER = ROOT / "overlay/mlx/backend/omarchy/shaders/sealkv_seal_blocks_bf16.comp"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"


def parse_compute_kernel_ids() -> dict[str, int]:
    text = COMPUTE_H.read_text()
    m = re.search(
        r"enum\s+class\s+ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\n\}",
        text,
        re.DOTALL,
    )
    assert m is not None, "ComputeKernel enum not found"
    ids: dict[str, int] = {}
    idx = 0
    for raw in m.group(1).splitlines():
        line = raw.split("//")[0].strip().rstrip(",")
        if not line:
            continue
        if "=" in line:
            name, val = line.split("=", 1)
            idx = int(val.strip().rstrip("uU"))
            ids[name.strip()] = idx
        else:
            ids[line] = idx
        idx += 1
    return ids


class SealKvSealContractTests(unittest.TestCase):
    def test_shader_and_patch_wiring(self) -> None:
        self.assertTrue(SHADER.exists())
        patch = (ROOT / "patches/mlx-fast-sealkv-seal-blocks.patch").read_text()
        self.assertIn("sealkv_seal_blocks(", patch)
        self.assertIn('"sealkv_seal_blocks"', patch)
        self.assertIn("class SealKvSealBlocks", patch)

        prep = (ROOT / "scripts/prepare-mlx.sh").read_text()
        self.assertIn("patches/mlx-fast-sealkv-seal-blocks.patch", prep)

        sealkv_lm = (ROOT / "patches/mlx-lm-0.32/mlx-lm-sealkv.patch").read_text()
        self.assertIn("sealkv_seal_blocks", sealkv_lm)
        self.assertIn("MLX_OMARCHY_SEALKV_SEAL_FUSED", sealkv_lm)

        ids = parse_compute_kernel_ids()
        self.assertIn("SealKvSealBlocksBF16", ids)

    def test_shader_compiles_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        spirv_val = shutil.which("spirv-val")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")

        with tempfile.TemporaryDirectory(prefix="sealkv-seal-spv-") as td:
            if glslc:
                out = os.path.join(td, "seal.spv")
                res = subprocess.run(
                    [glslc, "--target-env=vulkan1.3", "-O", str(SHADER), "-o", out],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, f"glslc failed: {res.stderr}")
                if spirv_val:
                    vr = subprocess.run(
                        [spirv_val, "--target-env", "vulkan1.3", out],
                        capture_output=True,
                        text=True,
                        timeout=60,
                        check=False,
                    )
                    self.assertEqual(vr.returncode, 0, f"spirv-val failed: {vr.stderr}")
            if glslang:
                out = os.path.join(td, "seal_g.spv")
                res = subprocess.run(
                    [glslang, "-V", "--target-env", "vulkan1.3", str(SHADER), "-o", out],
                    capture_output=True,
                    text=True,
                    timeout=60,
                    check=False,
                )
                self.assertEqual(res.returncode, 0, f"glslang failed: {res.stderr}")


RUNTIME_PARITY_CHILD = r"""
import hashlib, json, sys
import numpy as np
import mlx.core as mx

sys.path.insert(0, sys.argv[1])
from mlx_provenance import require_match

expected_rev = sys.argv[2]
expect_device = sys.argv[3]
prov = require_match()
print("PROVENANCE=" + prov, flush=True)
if expected_rev and expected_rev not in prov:
    raise SystemExit(f"FAIL CLOSED: provenance {prov!r} lacks {expected_rev!r}")
info = mx.device_info(mx.gpu)
dev_name = str(info.get("device_name", ""))
print("DEVICE=" + json.dumps({
    "device_name": dev_name,
    "driver_info": str(info.get("driver_info", "")),
    "api_version": str(info.get("api_version", "")),
}), flush=True)
if expect_device and expect_device not in dev_name:
    raise SystemExit(f"FAIL CLOSED: device {dev_name!r} does not match {expect_device!r}")


def py_ref_seal(x, group_size, bits, block_size=16):
    B, H, N, D = x.shape
    nb = N // block_size
    fb = x.reshape(B, H, nb, block_size, D)
    mu0 = fb.mean(axis=-2)
    m = mx.abs(mu0).max(axis=-1, keepdims=True).astype(mx.bfloat16) / 7
    u = mx.clip(mx.round(mu0 / mx.maximum(m, 1e-30)) + 8, 0, 15)
    mu = (m * (u - 8)).astype(mu0.dtype)
    res = (fb - mu[..., None, :]).reshape(x.shape)
    q, sc, bi = mx.quantize(res, group_size=group_size, bits=bits)
    return q, sc, bi, mu


CASES = [
    # name, B, H, N, D, group_size, bits, tail_pad, special
    ("q4_g64_d128_n16",        1, 8,   16, 128, 64, 4, 0,  None),
    ("q4_g64_d128_n64_slice",  1, 8,   64, 128, 64, 4, 7,  None),
    ("q8_g64_d128_n256_slice", 1, 8,  256, 128, 64, 8, 11, None),
    ("q2_g64_d128_n256_slice", 1, 8,  256, 128, 64, 2, 5,  None),
    ("q4_g64_d256_n256_slice", 1, 4,  256, 256, 64, 4, 9,  None),
    ("q8_g64_d256_n2048",      1, 4, 2048, 256, 64, 8, 0,  None),
    ("q2_g64_d256_n64_slice",  1, 2,   64, 256, 64, 2, 3,  None),
    ("q4_g32_d128_n64",        1, 4,   64, 128, 32, 4, 0,  None),
    ("q4_g32_d64_b2_n32",      2, 4,   32,  64, 32, 4, 4,  None),
    ("q2_g32_d64_n32",         1, 4,   32,  64, 32, 2, 0,  None),
    ("q8_g64_d64_n32",         1, 4,   32,  64, 64, 8, 0,  None),
    ("q2_g32_d256_b2_n64",     2, 4,   64, 256, 32, 2, 7,  None),
    ("q4_g64_d128_zeros",      1, 4,   32, 128, 64, 4, 0,  "zeros"),
    ("q4_g64_d128_const",      1, 4,   32, 128, 64, 4, 0,  "const"),
]

for idx, (name, B, H, N, D, gs, bits, pad, special) in enumerate(CASES):
    rng = np.random.default_rng(3000 + idx)
    if special == "zeros":
        arr = np.zeros((B, H, N + pad, D), dtype=np.float32)
    elif special == "const":
        arr = np.full((B, H, N + pad, D), -2.25, dtype=np.float32)
    else:
        ramp = np.linspace(-3.0, 3.0, D, dtype=np.float32)
        arr = (rng.normal(0.0, 0.6, (B, H, N + pad, D)) + ramp).astype(np.float32)
    x_full = mx.array(arr).astype(mx.bfloat16)
    mx.eval(x_full)
    # Non-contiguous slice simulating x_tail[..., :n_full, :] when pad > 0
    x = x_full[..., :N, :] if pad > 0 else x_full

    qf, sf, bf, mf = mx.fast.sealkv_seal_blocks(x, group_size=gs, bits=bits, block_size=16)
    qr, sr, br, mr = py_ref_seal(x, gs, bits, 16)
    mx.eval(qf, sf, bf, mf, qr, sr, br, mr)

    m_f = np.array(mf.view(mx.uint16))
    m_r = np.array(mr.view(mx.uint16))
    s_f = np.array(sf.view(mx.uint16))
    s_r = np.array(sr.view(mx.uint16))
    b_f = np.array(bf.view(mx.uint16))
    b_r = np.array(br.view(mx.uint16))
    q_f = np.array(qf)
    q_r = np.array(qr)

    m_diff = int(np.count_nonzero(m_f != m_r))
    s_diff = int(np.count_nonzero(s_f != s_r))
    b_diff = int(np.count_nonzero(b_f != b_r))
    q_diff = int(np.count_nonzero(q_f != q_r))
    # Verify exact reconstruction equivalence (0-bit on all 4 outputs!)
    assert m_diff == 0 and s_diff == 0 and b_diff == 0 and q_diff == 0, (
        f"{name}: BIT MISMATCH mean={m_diff} scales={s_diff} biases={b_diff} q={q_diff}"
    )
    dig = hashlib.sha256(q_f.tobytes() + m_f.tobytes()).hexdigest()[:16]
    print(f"SEAL_PARITY {name}: 0-BIT EXACT (q/s/b/m=0/0/0/0) digest={dig}", flush=True)

print(f"SEAL_PARITY_ALL_OK: {len(CASES)}/{len(CASES)} cases 0-BIT EXACT", flush=True)
"""


BENCH_CHILD = r"""
import json, sys, time
import numpy as np
import mlx.core as mx

sys.path.insert(0, sys.argv[1])
from mlx_provenance import require_match

expected_rev = sys.argv[2]
expect_device = sys.argv[3]
prov = require_match()
if expected_rev and expected_rev not in prov:
    raise SystemExit(f"FAIL CLOSED: provenance {prov!r} lacks {expected_rev!r}")
info = mx.device_info(mx.gpu)
dev_name = str(info.get("device_name", ""))
if expect_device and expect_device not in dev_name:
    raise SystemExit(f"FAIL CLOSED: device {dev_name!r} does not match {expect_device!r}")

# Warm clocks
wa = mx.ones((2048, 2048), dtype=mx.bfloat16)
wb = mx.ones((2048, 2048), dtype=mx.bfloat16)
mx.eval(wa, wb)
t_end = time.perf_counter() + 0.25
while time.perf_counter() < t_end:
    mx.eval(wa @ wb)

SHAPES = [
    # Decode every-16th-token sealing (36 layers / 8 layers)
    ("dec16_hd128_q4",   8,   16, 128, 4, 8),
    ("dec16_hd128_q8",   8,   16, 128, 8, 8),
    ("dec16_hd128_q2",   8,   16, 128, 2, 8),
    ("dec16_hd256_q4",   4,   16, 256, 4, 8),
    # Prefill sealing (full prompt KV sealing)
    ("pf512_hd128_q4",   8,  512, 128, 4, 4),
    ("pf2048_hd128_q4",  8, 2048, 128, 4, 4),
    ("pf8192_hd128_q4",  8, 8192, 128, 4, 2),
    ("pf2048_hd256_q4",  4, 2048, 256, 4, 4),
    ("pf8192_hd256_q4",  4, 8192, 256, 4, 2),
    ("pf8192_hd256_q8",  4, 8192, 256, 8, 2),
]

out_us = {}
for name, H, N, D, bits, nlayers in SHAPES:
    rng = np.random.default_rng(77)
    ramp = np.linspace(-3.0, 3.0, D, dtype=np.float32)
    xs = []
    for _ in range(nlayers):
        a = mx.array((rng.normal(0.0, 0.5, (1, H, N, D)) + ramp).astype(np.float32)).astype(mx.bfloat16)
        mx.eval(a)
        xs.append(a)

    def run_once():
        outs = []
        for x in xs:
            outs.extend(mx.fast.sealkv_seal_blocks(x, group_size=64, bits=bits, block_size=16))
        return outs

    for _ in range(3):
        mx.eval(*run_once())
    ts = []
    for _ in range(16):
        t0 = time.perf_counter()
        mx.eval(*run_once())
        ts.append((time.perf_counter() - t0) * 1e6 / nlayers)
    out_us[name] = round(float(np.median(ts)), 2)

print("PROV=" + prov, flush=True)
print("DEV=" + json.dumps({
    "device_name": dev_name,
    "driver_info": str(info.get("driver_info", "")),
    "api_version": str(info.get("api_version", "")),
}), flush=True)
print("RESULT=" + json.dumps(out_us), flush=True)
"""


def _run_runtime(expected_rev: str | None, expect_device: str | None) -> int:
    r = subprocess.run(
        [sys.executable, "-c", RUNTIME_PARITY_CHILD, str(ROOT / "scripts"),
         expected_rev or "", expect_device or ""],
        capture_output=True,
        text=True,
        timeout=240,
        check=False,
    )
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        return r.returncode

    ids = parse_compute_kernel_ids()
    want_id = ids["SealKvSealBlocksBF16"]
    trace_snippet = r"""
import sys, mlx.core as mx
x = mx.ones((1, 8, 64, 128), dtype=mx.bfloat16)
mx.eval(x)
mx.synchronize()
print("SEAL_TRACE_BEGIN", file=sys.stderr, flush=True)
outs = mx.fast.sealkv_seal_blocks(x, group_size=64, bits=4, block_size=16)
mx.eval(*outs)
"""
    for mode, env_val in (("fused", None), ("killswitch", "0")):
        env = dict(os.environ)
        env["MLX_OMARCHY_TRACE_DISPATCH"] = "1"
        if env_val is None:
            env.pop("MLX_OMARCHY_SEALKV_SEAL_FUSED", None)
        else:
            env["MLX_OMARCHY_SEALKV_SEAL_FUSED"] = env_val
        tr = subprocess.run(
            [sys.executable, "-c", trace_snippet],
            env=env,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        if tr.returncode != 0:
            sys.stderr.write(tr.stderr[-1000:])
            return tr.returncode
        after = (tr.stderr + tr.stdout).split("SEAL_TRACE_BEGIN", 1)[-1]
        all_disps = [int(m) for m in re.findall(r"DISPATCH kernel=(\d+)", after)]
        seen = set(all_disps)
        print(
            f"TRACE ({mode}): total_disps={len(all_disps)} seal_id_present={want_id in seen} (want={want_id})",
            flush=True,
        )
        if mode == "fused":
            assert want_id in seen, f"missing SealKvSealBlocksBF16 ({want_id}) in {sorted(seen)}"
            assert len(all_disps) == 1, f"expected 1 fused dispatch, saw {len(all_disps)}: {all_disps}"
        else:
            assert want_id not in seen, f"kill switch leaked SealKvSealBlocksBF16 ({want_id})"
            assert len(all_disps) >= 10, f"expected composed fallback dispatches, saw {len(all_disps)}"
    print("TRACE_VERIFY_OK", flush=True)
    return 0


def _run_bench(expected_rev: str | None, expect_device: str | None, pairs: int) -> int:
    arms: dict[str, dict[str, list[float]]] = {"unfused": {}, "fused": {}}
    prov = dev = None
    for p in range(pairs):
        order = ("unfused", "fused") if (p % 2 == 0) else ("fused", "unfused")
        for arm in order:
            env = dict(os.environ)
            env.pop("MLX_OMARCHY_TRACE_DISPATCH", None)
            if arm == "unfused":
                env["MLX_OMARCHY_SEALKV_SEAL_FUSED"] = "0"
            else:
                env.pop("MLX_OMARCHY_SEALKV_SEAL_FUSED", None)
            r = subprocess.run(
                [sys.executable, "-c", BENCH_CHILD, str(ROOT / "scripts"),
                 expected_rev or "", expect_device or ""],
                env=env,
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
            if r.returncode != 0:
                sys.stderr.write(r.stderr[-1000:])
                return r.returncode
            for line in r.stdout.splitlines():
                if line.startswith("PROV="):
                    prov = line[5:]
                elif line.startswith("DEV="):
                    dev = line[4:]
                elif line.startswith("RESULT="):
                    data = json.loads(line[7:])
                    for k, v in data.items():
                        arms[arm].setdefault(k, []).append(v)

    print(f"BENCH_PROVENANCE={prov}", flush=True)
    print(f"BENCH_DEVICE={dev}", flush=True)
    print(f"{'Case':<18} {'Unfused(us)':>11} {'Fused(us)':>10} {'Speedup':>9} {'Pairs':>6}  Raw Unfused / Fused (us)", flush=True)
    wins = 0
    for k in arms["unfused"]:
        a = arms["unfused"][k]
        b = arms["fused"][k]
        ma = sorted(a)[len(a) // 2]
        mb = sorted(b)[len(b) // 2]
        sp = ma / mb if mb > 0 else 0.0
        pw = sum(1 for x, y in zip(a, b) if y < x)
        if mb < ma:
            wins += 1
        print(f"{k:<18} {ma:>11.2f} {mb:>10.2f} {sp:>8.2f}x {pw:>3}/{len(a):<2}  {a} / {b}", flush=True)
    print(f"BENCH_WINS: {wins}/{len(arms['unfused'])}", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--expected-rev", default=None)
    ap.add_argument("--expect-device", default=None)
    args, _ = ap.parse_known_args()

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(SealKvSealContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        raise SystemExit(1)
    if args.require_runtime:
        rc = _run_runtime(args.expected_rev, args.expect_device)
        if rc != 0:
            raise SystemExit(rc)
    if args.bench:
        raise SystemExit(_run_bench(args.expected_rev, args.expect_device, args.pairs))
