#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Contract, bit-exact algebraic proof, dual-compiler validation, live 0-ULP
parity, post-workload Vulkan reopen, and 2-wheel clock-anchored ABBA benchmark
for 8-bit carry FP4 unpack, carry FP8 scale decode, and zero-dynamic-shift
uint16_t scale loads across the hot FP4 gather shaders.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = pathlib.Path(__file__).resolve().parent.parent
SHADERS_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy" / "shaders"

UPDATED_SHADERS: list[tuple[str, list[str]]] = [
    ("gather_qmm_nvfp4_lanes.comp", ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8", "-DROWS_PER_LANE=1"]),
    ("gather_qmm_nvfp4_lanes.comp", ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8", "-DROWS_PER_LANE=2"]),
    ("gather_qmm_nvfp4_group4_lanes.comp", ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8", "-DROWS_PER_LANE=1"]),
    ("gather_qmm_nvfp4_group4_lanes.comp", ["-DLANES_PER_ROW=8", "-DSUBGROUPS=8", "-DROWS_PER_LANE=2"]),
    ("gather_qmm_fp4_w2.comp", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8", "-DIS_NVFP4=1"]),
    ("gather_qmm_fp4_w2.comp", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8", "-DIS_NVFP4=0"]),
    ("gather_qmm_fp4_w2.comp", ["-DROWS_PER_SG=2", "-DSUBGROUPS=8"]),
    ("gather_qmm_fp4_w2_group4.comp", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8", "-DIS_NVFP4=1"]),
    ("gather_qmm_fp4_w2_group4.comp", ["-DROWS_PER_SG=4", "-DSUBGROUPS=8", "-DIS_NVFP4=0"]),
    ("gather_qmm_mxfp4_lanes.comp", ["-DLANES_PER_ROW=16", "-DSUBGROUPS=8"]),
    ("gather_qmm_nvfp4_combine_lanes.comp", ["-DLANES_PER_ROW=16", "-DSUBGROUPS=8"]),
]


def _resolve_expected_rev(explicit: str | None) -> str:
    rev = explicit or os.environ.get("MLX_EXPECTED_REV", "").strip()
    if rev:
        return rev
    proc = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short=9", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        timeout=10,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise AssertionError("Cannot resolve expected git HEAD; pass --expected-rev")
    return proc.stdout.strip()


class Fp4CarryDecodeContractTests(unittest.TestCase):
    def test_exhaustive_bit_exact_identities(self) -> None:
        # Exhaustive proof over all 65,536 16-bit halfword patterns (covering all
        # 16^4 nibble combinations in both low and high 16-bit halves).
        for lo in range(65536):
            w = lo | ((lo ^ 0xA55A) << 16)
            ref_p37 = ((w & 0x80008000) + ((w & 0x70007000) >> 3)) & 0xFFFFFFFF
            ref_p26 = (((w & 0x08000800) << 4) + ((w & 0x07000700) << 1)) & 0xFFFFFFFF
            ref_p15 = (((w & 0x00800080) << 8) + ((w & 0x00700070) << 5)) & 0xFFFFFFFF
            ref_p04 = (((w & 0x00080008) << 12) + ((w & 0x00070007) << 9)) & 0xFFFFFFFF

            o = (((w >> 3) & 0x1E1E1E1E) + 0x70707070) & 0xFFFFFFFF
            e = (((w & 0x0F0F0F0F) << 1) + 0x70707070) & 0xFFFFFFFF
            new_p37 = o & 0x8E008E00
            new_p26 = e & 0x8E008E00
            new_p15 = (o << 8) & 0x8E008E00
            new_p04 = (e << 8) & 0x8E008E00

            self.assertEqual((new_p04, new_p15, new_p26, new_p37), (ref_p04, ref_p15, ref_p26, ref_p37))

        # Exhaustive proof over all 256 FP8 E4M3 scale byte values (including sign bit >= 0x80).
        for sb in range(256):
            ref_h = ((sb & 0x80) << 8) + ((sb & 0x7F) << 7)
            new_h = ((sb + (sb & 0x80)) << 7) & 0xFFFF
            self.assertEqual(new_h, ref_h, f"FP8 scale mismatch at byte {sb:#x}")

    def test_zero_dynamic_shift_and_carry_constants_present(self) -> None:
        seen = sorted({name for name, _ in UPDATED_SHADERS})
        for name in seen:
            text = (SHADERS_DIR / name).read_text(encoding="utf-8")
            self.assertIn("0x70707070u", text, f"{name} missing 8-bit carry constant")
            self.assertIn("0x8E008E00u", text, f"{name} missing 8-bit carry mask")
            self.assertIn("bool s_hi_byte", text, f"{name} missing constant-shift s_hi_byte")
            self.assertNotIn("s_shift", text, f"{name} still has dynamic s_shift")
            if "fp8_decode_scaled" in text:
                self.assertIn("(bits + (bits & 0x80u)) << 7u", text, f"{name} missing carry FP8 scale")

    def test_all_variants_compile_with_glslc_and_glslang(self) -> None:
        glslc = shutil.which("glslc")
        glslang = shutil.which("glslangValidator")
        if not glslc and not glslang:
            self.skipTest("glslc/glslangValidator not installed")
        spirv_val = shutil.which("spirv-val")
        with tempfile.TemporaryDirectory() as td:
            for idx, (name, defs) in enumerate(UPDATED_SHADERS):
                shader = SHADERS_DIR / name
                if glslc:
                    spv = pathlib.Path(td) / f"v{idx}_glslc.spv"
                    r = subprocess.run(
                        [glslc, "--target-env=vulkan1.3", "-O", *defs, str(shader), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(r.returncode, 0, f"glslc failed on {name} {defs}:\n{r.stderr}")
                    if spirv_val:
                        rv = subprocess.run(
                            [spirv_val, "--target-env", "vulkan1.3", str(spv)],
                            capture_output=True,
                            text=True,
                            check=False,
                            timeout=60,
                        )
                        self.assertEqual(rv.returncode, 0, f"spirv-val failed on {name} {defs}:\n{rv.stderr}")
                if glslang:
                    spv = pathlib.Path(td) / f"v{idx}_glslang.spv"
                    r = subprocess.run(
                        [glslang, "-V", "--target-env", "vulkan1.3", *defs, str(shader), "-o", str(spv)],
                        capture_output=True,
                        text=True,
                        check=False,
                        timeout=60,
                    )
                    self.assertEqual(r.returncode, 0, f"glslang failed on {name} {defs}:\n{r.stderr}")


CHILD_BENCH = r"""
import hashlib, json, sys, time
import numpy as np
import mlx.core as mx
sys.path.insert(0, sys.argv[3])
from mlx_provenance import require_match

expected_rev = sys.argv[1].strip().lower()
mode = sys.argv[2]
prov_line = require_match()
if expected_rev and expected_rev != "any":
    mx_ver = str(getattr(mx, "__version__", "")).lower()
    assert expected_rev in mx_ver or expected_rev in prov_line.lower(), (
        f"Wheel stamp mismatch: expected={expected_rev!r} mx={mx_ver!r} line={prov_line!r}"
    )
info = mx.device_info(mx.gpu)
print("PROVENANCE=" + prov_line, flush=True)
print("DEVICE=" + json.dumps({
    "device_name": str(info.get("device_name", "")),
    "driver_info": str(info.get("driver_info", "")),
    "api_version": str(info.get("api_version", "")),
}), flush=True)

rng = np.random.default_rng(20261210)
wa = mx.ones((2048, 2048), dtype=mx.bfloat16)
wb = mx.ones((2048, 2048), dtype=mx.bfloat16)
mx.eval(wa, wb)
if mode != "parity":
    t_end = time.perf_counter() + 0.35
    while time.perf_counter() < t_end:
        mx.eval(wa @ wb)

E, TK, NL = 64, 6, 4 if mode != "parity" else 1
ws_nv_gu, ws_nv_dn, ws_mx_gu, ws_mx_dn = [], [], [], []
for _ in range(NL):
    wf_gu = mx.array(rng.normal(0.0, 0.2, (E, 1536, 2304)).astype(np.float32)).astype(mx.bfloat16)
    wq_gu, sc_gu = mx.quantize(wf_gu, group_size=16, bits=4, mode="nvfp4")
    wf_dn = mx.array(rng.normal(0.0, 0.2, (E, 2304, 768)).astype(np.float32)).astype(mx.bfloat16)
    wq_dn, sc_dn = mx.quantize(wf_dn, group_size=16, bits=4, mode="nvfp4")
    wq_mgu, sc_mgu = mx.quantize(wf_gu, group_size=32, bits=4, mode="mxfp4")
    wq_mdn, sc_mdn = mx.quantize(wf_dn, group_size=32, bits=4, mode="mxfp4")
    mx.eval(wq_gu, sc_gu, wq_dn, sc_dn, wq_mgu, sc_mgu, wq_mdn, sc_mdn)
    ws_nv_gu.append((wq_gu, sc_gu))
    ws_nv_dn.append((wq_dn, sc_dn))
    ws_mx_gu.append((wq_mgu, sc_mgu))
    ws_mx_dn.append((wq_mdn, sc_mdn))

x1_g = [mx.array(rng.normal(0.0, 0.5, (1, 1, 2304)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
x1_d = [mx.array(rng.normal(0.0, 0.5, (TK, 1, 768)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
lhs1_g = mx.zeros((TK,), dtype=mx.uint32)
lhs1_d = mx.arange(TK, dtype=mx.uint32)
rhs1 = [mx.array(rng.choice(E, TK, replace=False).astype(np.uint32)) for _ in range(NL)]
mx.eval(*x1_g, *x1_d, lhs1_g, lhs1_d, *rhs1)

res, dig = {}, {}

def measure(label, fn, iters=16):
    outs = fn()
    mx.eval(*outs)
    f32 = np.array(outs[0].astype(mx.float32))
    assert np.all(np.isfinite(f32)), f"{label} non-finite"
    dig[label] = hashlib.sha256(np.array(outs[0].view(mx.uint16)).tobytes()).hexdigest()
    if mode == "parity":
        return
    for _ in range(3):
        mx.eval(*fn())
    ts = []
    for _ in range(iters):
        mx.eval(wa @ wb)
        t0 = time.perf_counter()
        mx.eval(*fn())
        ts.append((time.perf_counter() - t0) * 1e6 / NL)
    res[label] = round(float(np.median(ts)), 2)

# Exhaustive 256-byte FP8 scale sweep (exercises all sign-bit >= 0x80 bytes)
sc256 = mx.array((np.arange(16 * 1536 * (2304 // 16), dtype=np.uint32) % 256).astype(np.uint8).reshape(16, 1536, 2304 // 16))
mx.eval(sc256)
y256 = mx.gather_qmm(x1_g[0], ws_nv_gu[0][0][:16], sc256, None,
                     lhs_indices=lhs1_g, rhs_indices=mx.arange(TK, dtype=mx.uint32),
                     transpose=True, group_size=16, bits=4, mode="nvfp4")
mx.eval(y256)
dig["neg_scale_256"] = hashlib.sha256(np.array(y256.view(mx.uint16)).tobytes()).hexdigest()

if mode in ("default", "parity"):
    measure("nv_L1_gu_swiglu", lambda: [mx.fast.inkling_swiglu_interleaved(mx.gather_qmm(x1_g[i], ws_nv_gu[i][0], ws_nv_gu[i][1], None, lhs_indices=lhs1_g, rhs_indices=rhs1[i], transpose=True, group_size=16, bits=4, mode="nvfp4"), 7.0, 7.0) for i in range(NL)])
    measure("nv_L1_dn_plain",  lambda: [mx.gather_qmm(x1_d[i], ws_nv_dn[i][0], ws_nv_dn[i][1], None, lhs_indices=lhs1_d, rhs_indices=rhs1[i], transpose=True, group_size=16, bits=4, mode="nvfp4") for i in range(NL)])
    measure("mx_L1_gu_plain",  lambda: [mx.gather_qmm(x1_g[i], ws_mx_gu[i][0], ws_mx_gu[i][1], None, lhs_indices=lhs1_g, rhs_indices=rhs1[i], transpose=True, group_size=32, bits=4, mode="mxfp4") for i in range(NL)])
    measure("mx_L1_dn_plain",  lambda: [mx.gather_qmm(x1_d[i], ws_mx_dn[i][0], ws_mx_dn[i][1], None, lhs_indices=lhs1_d, rhs_indices=rhs1[i], transpose=True, group_size=32, bits=4, mode="mxfp4") for i in range(NL)])
    for L in (4, 6, 8):
        xg = [mx.array(rng.normal(0.0, 0.5, (L, 1, 2304)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
        xd = [mx.array(rng.normal(0.0, 0.5, (L * TK, 1, 768)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
        lhsg = mx.array(np.repeat(np.arange(L, dtype=np.uint32), TK))
        lhsd = mx.arange(L * TK, dtype=mx.uint32)
        rhss = [mx.array(np.concatenate([rng.choice(12, TK, replace=False).astype(np.uint32) for _ in range(L)])) for _ in range(NL)]
        mx.eval(*xg, *xd, lhsg, lhsd, *rhss)
        measure(f"nv_L{L}_gu_swiglu", lambda xg=xg, lhsg=lhsg, rhss=rhss: [mx.fast.inkling_swiglu_interleaved(mx.gather_qmm(xg[i], ws_nv_gu[i][0], ws_nv_gu[i][1], None, lhs_indices=lhsg, rhs_indices=rhss[i], transpose=True, group_size=16, bits=4, mode="nvfp4"), 7.0, 7.0) for i in range(NL)])
        measure(f"nv_L{L}_dn_plain",  lambda xd=xd, lhsd=lhsd, rhss=rhss: [mx.gather_qmm(xd[i], ws_nv_dn[i][0], ws_nv_dn[i][1], None, lhs_indices=lhsd, rhs_indices=rhss[i], transpose=True, group_size=16, bits=4, mode="nvfp4") for i in range(NL)])
else:
    measure("w2_nv_L1_gu",    lambda: [mx.gather_qmm(x1_g[i], ws_nv_gu[i][0], ws_nv_gu[i][1], None, lhs_indices=lhs1_g, rhs_indices=rhs1[i], transpose=True, group_size=16, bits=4, mode="nvfp4") for i in range(NL)])
    measure("w2_nv_L1_dn",    lambda: [mx.gather_qmm(x1_d[i], ws_nv_dn[i][0], ws_nv_dn[i][1], None, lhs_indices=lhs1_d, rhs_indices=rhs1[i], transpose=True, group_size=16, bits=4, mode="nvfp4") for i in range(NL)])
    measure("w2_mx_L1_gu",    lambda: [mx.gather_qmm(x1_g[i], ws_mx_gu[i][0], ws_mx_gu[i][1], None, lhs_indices=lhs1_g, rhs_indices=rhs1[i], transpose=True, group_size=32, bits=4, mode="mxfp4") for i in range(NL)])
    for L in (6, 8):
        xg = [mx.array(rng.normal(0.0, 0.5, (L, 1, 2304)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
        xd = [mx.array(rng.normal(0.0, 0.5, (L * TK, 1, 768)).astype(np.float32)).astype(mx.bfloat16) for _ in range(NL)]
        lhsg = mx.array(np.repeat(np.arange(L, dtype=np.uint32), TK))
        lhsd = mx.arange(L * TK, dtype=mx.uint32)
        rhss = [mx.array(np.concatenate([rng.choice(12, TK, replace=False).astype(np.uint32) for _ in range(L)])) for _ in range(NL)]
        mx.eval(*xg, *xd, lhsg, lhsd, *rhss)
        measure(f"w2_nv_L{L}_gu_sw", lambda xg=xg, lhsg=lhsg, rhss=rhss: [mx.fast.inkling_swiglu_interleaved(mx.gather_qmm(xg[i], ws_nv_gu[i][0], ws_nv_gu[i][1], None, lhs_indices=lhsg, rhs_indices=rhss[i], transpose=True, group_size=16, bits=4, mode="nvfp4"), 7.0, 7.0) for i in range(NL)])
        measure(f"w2_nv_L{L}_dn",    lambda xd=xd, lhsd=lhsd, rhss=rhss: [mx.gather_qmm(xd[i], ws_nv_dn[i][0], ws_nv_dn[i][1], None, lhs_indices=lhsd, rhs_indices=rhss[i], transpose=True, group_size=16, bits=4, mode="nvfp4") for i in range(NL)])

print("OUT:" + json.dumps({"t": res, "d": dig}), flush=True)
"""


def run_reopen_check(py_exe: str) -> None:
    code = (
        "import mlx.core as mx\n"
        "a = mx.ones((32,), dtype=mx.float32)\n"
        "mx.eval(a)\n"
        "info = mx.device_info(mx.gpu)\n"
        "print('REOPEN_OK:', {\n"
        "  'device_name': str(info.get('device_name', '')),\n"
        "  'driver_info': str(info.get('driver_info', '')),\n"
        "  'api_version': str(info.get('api_version', '')),\n"
        "  'sum': float(mx.sum(a).item()),\n"
        "}, flush=True)\n"
    )
    proc = subprocess.run([py_exe, "-c", code], capture_output=True, text=True, check=False, timeout=60)
    if proc.returncode != 0 or "REOPEN_OK:" not in proc.stdout:
        raise AssertionError(f"Vulkan reopen failed:\n{proc.stdout}\n{proc.stderr}")
    print(proc.stdout.strip(), flush=True)


def run_two_wheel_abba(base_py: str, new_py: str, expected_rev: str, mode: str) -> None:
    import numpy as np

    extra: dict[str, str] = {}
    if mode == "w2":
        extra = {
            "MLX_OMARCHY_GATHER_NVFP4_LANES": "32",
            "MLX_OMARCHY_GATHER_NVFP4_GROUP4_LANES": "32",
            "MLX_OMARCHY_GATHER_MXFP4_LANES": "32",
        }
    print(f"PLATFORM: {platform.system()} {platform.release()} {platform.machine()}", flush=True)
    seq = ["base", "new", "new", "base", "base", "new", "new", "base", "base", "new", "new", "base"]
    bs: dict[str, list[float]] = {}
    ns: dict[str, list[float]] = {}
    bd: dict[str, str] = {}
    nd: dict[str, str] = {}
    prov_base = prov_new = ""
    dev_str = ""
    for arm in seq:
        py = new_py if arm == "new" else base_py
        rev = expected_rev if arm == "new" else "any"
        env = os.environ.copy()
        env.update(extra)
        proc = subprocess.run(
            [py, "-c", CHILD_BENCH, rev, mode, str(ROOT / "scripts")],
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=240,
        )
        if proc.returncode != 0:
            raise AssertionError(f"ABBA child arm={arm} failed:\n{proc.stdout}\n{proc.stderr}")
        row = None
        for line in proc.stdout.splitlines():
            if line.startswith("PROVENANCE="):
                if arm == "new":
                    prov_new = line[len("PROVENANCE="):]
                else:
                    prov_base = line[len("PROVENANCE="):]
            elif line.startswith("DEVICE="):
                dev_str = line[len("DEVICE="):]
            elif line.startswith("OUT:"):
                row = json.loads(line[4:])
        assert row is not None
        bucket = ns if arm == "new" else bs
        for k, v in row["t"].items():
            bucket.setdefault(k, []).append(float(v))
        if arm == "new":
            nd = row["d"]
        else:
            bd = row["d"]

    assert bd == nd, f"0-ULP mismatch! {[(k, bd[k], nd[k]) for k in bd if bd[k] != nd[k]]}"
    print(f"DEVICE={dev_str}", flush=True)
    print(f"BASE_PROVENANCE={prov_base}", flush=True)
    print(f"NEW_PROVENANCE={prov_new}", flush=True)
    print(f"PARITY_OK (mode={mode}): {len(bd)}/{len(bd)} exact 0-ULP uint16 SHA-256 match (incl. neg_scale_256)", flush=True)
    print(
        f"{'Case':<18} {'Base(us)':>9} {'New(us)':>9} {'Delta(us)':>10} {'Speedup':>9} "
        f"{'48x_ms':>8} {'Pairs':>6}  Raw base / new legs (us)",
        flush=True,
    )
    wins = 0
    for k, nvals in ns.items():
        bm = float(np.median(bs[k]))
        nm = float(np.median(nvals))
        sp = bm / nm
        if sp > 1.0:
            wins += 1
        pw = sum(1 for a, b in zip(bs[k], nvals) if b < a)
        print(
            f"{k:<18} {bm:>9.1f} {nm:>9.1f} {bm - nm:>+10.1f} {sp:>8.3f}x "
            f"{(bm - nm) * 48.0 / 1000.0:>+8.2f} {pw:>2}/{len(nvals):<3}  "
            f"{bs[k]} / {nvals}",
            flush=True,
        )
    print(f"MEDIAN_WINS (mode={mode}): {wins}/{len(ns)}", flush=True)
    run_reopen_check(new_py)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--base-python", default=sys.executable)
    ap.add_argument("--new-python", default=sys.executable)
    ap.add_argument("--mode", choices=("default", "w2"), default="default")
    ap.add_argument("--expected-rev", default=None)
    args, _ = ap.parse_known_args()

    if args.bench:
        run_two_wheel_abba(args.base_python, args.new_python, _resolve_expected_rev(args.expected_rev), args.mode)
        return 0

    suite = unittest.defaultTestLoader.loadTestsFromTestCase(Fp4CarryDecodeContractTests)
    res = unittest.TextTestRunner(verbosity=2).run(suite)
    if not res.wasSuccessful():
        return 1
    if args.require_runtime:
        rev = _resolve_expected_rev(args.expected_rev)
        proc = subprocess.run(
            [sys.executable, "-c", CHILD_BENCH, rev, "parity", str(ROOT / "scripts")],
            capture_output=True,
            text=True,
            check=False,
            timeout=240,
        )
        if proc.returncode != 0:
            raise AssertionError(f"Runtime parity failed:\n{proc.stdout}\n{proc.stderr}")
        print(proc.stdout.strip(), flush=True)
        run_reopen_check(sys.executable)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
