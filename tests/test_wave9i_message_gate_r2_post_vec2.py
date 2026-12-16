#!/usr/bin/env python3
"""Wave 9I standalone wiring + runtime parity test.

Covers both Wave 9I MessageGate optimizations:
  1. InklingMessageGatePreDown{,Batch4}R2Vec4Sg32BF16: 2 output rows per WG
     (32 WGs at R=64, 0-ULP bit-identical to 1-row/WG Vec4Sg32, including odd R).
  2. InklingMessageGatePost{,Batch4}R64Vec2Sg32F32: zero-shmem, zero-barrier,
     8-byte coalesced vec2 R=64 MessageGate post for N=1..4 (parity vs
     MLX_OMARCHY_INKLING_MG_POST_VEC2=0 and float64 reference, including odd D
     and non-zero offsets).
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OMARCHY_DIR = ROOT / "overlay" / "mlx" / "backend" / "omarchy"


def check_wiring() -> None:
    compute_h = (OMARCHY_DIR / "compute.h").read_text()
    compute_cpp = (OMARCHY_DIR / "compute.cpp").read_text()
    cmake = (OMARCHY_DIR / "CMakeLists.txt").read_text()
    primitives = (OMARCHY_DIR / "primitives.cpp").read_text()
    device_h = (OMARCHY_DIR / "device.h").read_text()

    for sym in (
        "InklingMessageGatePreDownR2Vec4Sg32BF16",
        "InklingMessageGatePreDownR2Vec4HoistWSg32BF16",
        "InklingMessageGatePreDownBatch4R2Vec4Sg32BF16",
        "InklingMessageGatePostR64Vec2Sg32F32",
        "InklingMessageGatePostBatch4R64Vec2Sg32F32",
    ):
        assert sym in compute_h, f"missing {sym} in compute.h"
        assert sym in compute_cpp, f"missing {sym} in compute.cpp"
        assert sym in primitives, f"missing {sym} in primitives.cpp"

    for sh in (
        "inkling_message_gate_pre_down_r2_vec4_sg32_bf16",
        "inkling_message_gate_pre_down_r2_vec4_hoistw_sg32_bf16",
        "inkling_message_gate_pre_down_batch4_r2_vec4_sg32_bf16",
        "inkling_message_gate_post_r64_vec2_sg32_f32",
        "inkling_message_gate_post_batch4_r64_vec2_sg32_f32",
    ):
        assert sh in cmake, f"missing {sh} in CMakeLists.txt"

    assert (OMARCHY_DIR / "shaders" / "inkling_message_gate_post_r64_vec2_sg32.comp").is_file()
    assert "MLX_OMARCHY_INKLING_MG_PREDOWN_R2" in device_h  # moved to device.h by #2466
    assert "MLX_OMARCHY_MG_PREDOWN_HOIST_W" in primitives
    assert "MLX_OMARCHY_INKLING_MG_POST_VEC2" in primitives
    print("[wiring] Wave 9I MessageGate pre_down R2 + post R64 vec2 wiring OK")


RUNTIME_CHILD = r'''
import sys, numpy as np
import mlx.core as mx

mode = sys.argv[1]
out_dir = sys.argv[2]
rng = np.random.default_rng(9006)

if mode == "mg_predown":
    for N, D, R in [(1, 2304, 64), (1, 2304, 63), (2, 2304, 64),
                    (3, 2304, 64), (4, 2304, 64), (4, 2304, 65), (2, 1024, 16)]:
        h = mx.array(rng.standard_normal((N, D), dtype=np.float32) * 0.25)
        m = mx.array(rng.standard_normal((N, D), dtype=np.float32) * 0.25)
        w = mx.array(rng.standard_normal((R, 2 * D), dtype=np.float32) * 0.05).astype(mx.bfloat16)
        mx.eval(h, m, w)
        y = mx.fast.inkling_message_gate_pre_down(h, m, w, 1e-6)
        mx.eval(y)
        arr = np.array(y.astype(mx.float32))
        np.save(f"{out_dir}/mg_pre_{N}_{D}_{R}.npy", arr)
        hf = np.array(h).astype(np.float64)
        mf = np.array(m).astype(np.float64)
        wf = np.array(w.astype(mx.float32)).astype(np.float64)
        hn = hf / np.sqrt(np.mean(hf * hf, axis=-1, keepdims=True) + 1e-6)
        mn = mf / np.sqrt(np.mean(mf * mf, axis=-1, keepdims=True) + 1e-6)
        ref = np.concatenate([hn, mn], axis=-1) @ wf.T
        diff_f64 = float(np.max(np.abs(arr.astype(np.float64) - ref)))
        assert diff_f64 < 5e-2, f"mg_pre_{N}_{D}_{R} vs f64 diff {diff_f64}"

elif mode == "mg_post":
    for N, D, R in [(1, 2304, 64), (2, 2304, 64), (3, 2304, 64),
                    (4, 2304, 64), (1, 2311, 64), (3, 129, 64)]:
        st = mx.array(rng.standard_normal((N, R), dtype=np.float32) * 0.3).astype(mx.bfloat16)
        wf = mx.array(rng.standard_normal((D, R), dtype=np.float32) * 0.15)
        wm = mx.array(rng.standard_normal((D, R), dtype=np.float32) * 0.15)
        h = mx.array(rng.standard_normal((N, D), dtype=np.float32) * 0.4)
        m = mx.array(rng.standard_normal((N, D), dtype=np.float32) * 0.4)
        mx.eval(st, wf, wm, h, m)
        y = mx.fast.inkling_message_gate_post(st, wf, wm, h, m)
        mx.eval(y)
        arr = np.array(y)
        np.save(f"{out_dir}/mg_post_{N}_{D}_{R}.npy", arr)
        stf = np.array(st.astype(mx.float32)).astype(np.float64)
        wff = np.array(wf).astype(np.float64)
        wmf = np.array(wm).astype(np.float64)
        hf = np.array(h).astype(np.float64)
        mf = np.array(m).astype(np.float64)
        df = stf @ wff.T
        dm = stf @ wmf.T
        ref = (1.0 - np.tanh(df)) * hf + np.tanh(dm) * mf
        diff_f64 = float(np.max(np.abs(arr.astype(np.float64) - ref)))
        assert diff_f64 < 5e-6, f"mg_post_{N}_{D}_{R} vs f64 diff {diff_f64}"
'''


def run_runtime_parity() -> None:
    import tempfile
    import numpy as np

    with tempfile.TemporaryDirectory(prefix="wave9i_par_") as tmp:
        def run_child(mode: str, sub: str, env_over: dict) -> Path:
            out = Path(tmp) / sub
            out.mkdir(parents=True, exist_ok=True)
            env = os.environ.copy()
            env.update(env_over)
            subprocess.run(
                [sys.executable, "-c", RUNTIME_CHILD, mode, str(out)],
                env=env,
                timeout=120,
                check=True,
            )
            return out

        def compare_dirs(label: str, d_on: Path, d_off: Path, tol: float) -> None:
            files = sorted(p.name for p in d_on.glob("*.npy"))
            assert files, f"no outputs for {label}"
            for fn in files:
                a = np.load(d_on / fn)
                b = np.load(d_off / fn)
                diff = float(np.max(np.abs(a - b)))
                print(f"  [parity:{label}] {fn}: max_abs_diff={diff:.3e} (tol={tol:.1e})")
                assert diff <= tol, f"{label}/{fn}: diff {diff} > tol {tol}"

        d_on = run_child("mg_predown", "pre_on", {"MLX_OMARCHY_INKLING_MG_PREDOWN_R2": "1"})
        d_off = run_child("mg_predown", "pre_off", {"MLX_OMARCHY_INKLING_MG_PREDOWN_R2": "0"})
        compare_dirs("mg_predown_r2_vs_r1", d_on, d_off, tol=0.0)

        # Hoist-W twin (down_w loads prefetched above the first barrier)
        # must be bit-identical (0-ULP) to the in-place-load R2 build.
        d_hoist = run_child("mg_predown", "pre_hoist_on", {"MLX_OMARCHY_MG_PREDOWN_HOIST_W": "1"})
        d_plain = run_child("mg_predown", "pre_hoist_off", {"MLX_OMARCHY_MG_PREDOWN_HOIST_W": "0"})
        compare_dirs("mg_predown_hoistw_vs_r2", d_hoist, d_plain, tol=0.0)

        d_on = run_child("mg_post", "post_on", {"MLX_OMARCHY_INKLING_MG_POST_VEC2": "1"})
        d_off = run_child("mg_post", "post_off", {"MLX_OMARCHY_INKLING_MG_POST_VEC2": "0"})
        compare_dirs("mg_post_vec2_vs_sg32", d_on, d_off, tol=5e-6)

    print("[runtime] ALL Wave 9I parity checks PASSED")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args = ap.parse_args()
    check_wiring()
    if args.require_runtime:
        run_runtime_parity()


if __name__ == "__main__":
    main()
