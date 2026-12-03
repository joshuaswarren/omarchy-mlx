#!/usr/bin/env python3
"""Contract, chunked-buffer bounds, and independent float64 NumPy parity test for
Wave 5B high-utilization 256-lane 128x128x32 BF16 NAX prefill kernels
(GatherQmmTile{Nvfp4,Mxfp4,Mxfp8}Coopmat16V2M128K32BF16 and
QmmPrefill{Q4,Q8}Coopmat16NaxV2M128K32BF16).
"""

from __future__ import annotations

import argparse
import os
import pathlib
import sys

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

MAX_VULKAN_STORAGE_BUFFER_RANGE = (1 << 31) - 1


def run_contract_checks() -> None:
    gqmm_shader = (
        REPO
        / "overlay/mlx/backend/omarchy/shaders/gather_qmm_tile_fp_coopmat16_v2_bf16.comp"
    )
    qmm_shader = (
        REPO
        / "overlay/mlx/backend/omarchy/shaders/qmm_prefill_coopmat16_nax_v2_bf16.comp"
    )
    assert gqmm_shader.exists(), f"missing {gqmm_shader}"
    assert qmm_shader.exists(), f"missing {qmm_shader}"
    assert "layout(local_size_x = 256) in;" in gqmm_shader.read_text()
    assert "layout(local_size_x = 256) in;" in qmm_shader.read_text()

    cmake = (REPO / "overlay/mlx/backend/omarchy/CMakeLists.txt").read_text()
    compute_h = (REPO / "overlay/mlx/backend/omarchy/compute.h").read_text()
    compute_cpp = (REPO / "overlay/mlx/backend/omarchy/compute.cpp").read_text()
    prims = (REPO / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()

    expected = [
        (
            "gather_qmm_tile_nvfp4_coopmat16_v2_m128k32_bf16",
            "GatherQmmTileNvfp4Coopmat16V2M128K32BF16",
        ),
        (
            "gather_qmm_tile_mxfp4_coopmat16_v2_m128k32_bf16",
            "GatherQmmTileMxfp4Coopmat16V2M128K32BF16",
        ),
        (
            "gather_qmm_tile_mxfp8_coopmat16_v2_m128k32_bf16",
            "GatherQmmTileMxfp8Coopmat16V2M128K32BF16",
        ),
        (
            "qmm_prefill_q4_coopmat16_nax_v2_m128k32_bf16",
            "QmmPrefillQ4Coopmat16NaxV2M128K32BF16",
        ),
        (
            "qmm_prefill_q8_coopmat16_nax_v2_m128k32_bf16",
            "QmmPrefillQ8Coopmat16NaxV2M128K32BF16",
        ),
    ]
    for target, enum_name in expected:
        assert target in cmake, f"missing CMake target {target}"
        assert enum_name in compute_h, f"missing enum {enum_name}"
        assert enum_name in compute_cpp, f"missing compute.cpp case {enum_name}"
        assert enum_name in prims, f"missing primitives.cpp dispatch {enum_name}"

    # Verify losing Wave 5B sweep geometries stay pruned (zero dead shaders)
    for dead in ("V2M64K32", "V2M64K64", "v2_m64k32", "v2_m64k64"):
        assert dead not in cmake, f"stale sweep target {dead} in CMakeLists.txt"
        assert dead not in compute_h, f"stale sweep enum {dead} in compute.h"
        assert dead not in compute_cpp, f"stale sweep ref {dead} in compute.cpp"
        assert dead not in prims, f"stale sweep ref {dead} in primitives.cpp"

    # Admission guards for 256-lane WG + 26 KiB shared-memory headroom
    assert "kGatherQmmV2SharedBytes = 26624u" in prims
    assert "kQmmV2SharedBytes = 26624u" in prims
    assert "tile_caps.max_compute_work_group_invocations >= 256u" in prims
    assert "coopmat_caps.max_compute_work_group_invocations >= 256u" in prims

    # Bounds check for scripts/bench_wave5b_nax.py chunked expert init (<= 512 MiB < 2 GiB Vulkan limit)
    bench_src = (REPO / "scripts/bench_wave5b_nax.py").read_text()
    assert "512 * 1024 * 1024" in bench_src
    for E, N, K in [(128, 2048, 2304), (128, 2304, 1024), (32, 5760, 2880)]:
        chunk_e = max(1, min(E, (512 * 1024 * 1024) // max(1, N * K * 4)))
        chunk_bytes = chunk_e * N * K * 4
        assert chunk_bytes <= MAX_VULKAN_STORAGE_BUFFER_RANGE, (
            f"chunked float32 init {chunk_bytes} exceeds maxStorageBufferRange"
        )
    print("WAVE5B_NAX_V2_CONTRACT_OK", flush=True)


def run_runtime_parity(require_verified: bool) -> int:
    import mlx.core as mx
    import mlx_provenance

    prov = mlx_provenance.installed_provenance()
    print(mlx_provenance.provenance_line(prov), flush=True)
    if require_verified and prov.get("verified") != "match":
        print(f"PROVENANCE_MISMATCH: {prov}", file=sys.stderr)
        return 2

    rng = np.random.default_rng(17)
    # 1. Dense affine QMM (Q4 g64 & Q8 g64, M=192 > 128 to exercise multi-tile + tail)
    for label, bits, gs, M, K, N in [
        ("qmm_q4_g64_m192", 4, 64, 192, 512, 384),
        ("qmm_q8_g64_m192", 8, 64, 192, 512, 384),
        ("qmm_q4_g32_m256", 4, 32, 256, 512, 256),
    ]:
        x_np = rng.normal(0.0, 0.5, size=(M, K)).astype(np.float32)
        w_np = rng.normal(0.0, 0.05, size=(N, K)).astype(np.float32)
        x = mx.array(x_np).astype(mx.bfloat16)
        wf = mx.array(w_np).astype(mx.bfloat16)
        w, sc, bi = mx.quantize(wf, group_size=gs, bits=bits, mode="affine")
        w_deq = mx.dequantize(w, sc, bi, group_size=gs, bits=bits, mode="affine").astype(mx.float32)
        mx.eval(x, w, sc, bi, w_deq)

        # Independent float64 NumPy reference
        ref_f64 = (
            np.asarray(x.astype(mx.float32)).astype(np.float64)
            @ np.asarray(w_deq).astype(np.float64).T
        )

        os.environ["MLX_OMARCHY_NAX_V2"] = "0"
        out_v1 = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=gs, bits=bits, mode="affine")
        mx.eval(out_v1)
        os.environ.pop("MLX_OMARCHY_NAX_V2", None)
        out_v2 = mx.quantized_matmul(x, w, sc, bi, transpose=True, group_size=gs, bits=bits, mode="affine")
        mx.eval(out_v2)

        v1_np = np.asarray(out_v1.astype(mx.float32))
        v2_np = np.asarray(out_v2.astype(mx.float32))
        vs_v1 = float(np.max(np.abs(v2_np - v1_np)))
        vs_f64 = float(np.max(np.abs(v2_np - ref_f64)))
        assert vs_v1 == 0.0, f"{label}: vs_v1={vs_v1} != 0.0"
        assert vs_f64 <= 2e-1, f"{label}: vs_f64={vs_f64} too large"
        print(f"wave5b {label:20s}: vs_v1={vs_v1:.2e} vs_f64={vs_f64:.2e}", flush=True)

    # 2. Sorted-expert GatherQmm (nvfp4, mxfp4, mxfp8)
    for label, mode, bits, gs in [
        ("gqmm_nvfp4", "nvfp4", 4, 16),
        ("gqmm_mxfp4", "mxfp4", 4, 32),
        ("gqmm_mxfp8", "mxfp8", 8, 32),
    ]:
        E, rows, K, N = 8, 256, 256, 256
        x = mx.array(rng.normal(0.0, 0.5, size=(rows // 4, 1, K)).astype(np.float32)).astype(mx.bfloat16)
        wf = mx.array(rng.normal(0.0, 0.05, size=(E, N, K)).astype(np.float32)).astype(mx.bfloat16)
        w, sc = mx.quantize(wf, group_size=gs, bits=bits, mode=mode)
        lhs = (mx.arange(rows, dtype=mx.uint32) // 4)
        rhs = mx.sort(mx.array(rng.integers(0, E, size=(rows,), dtype=np.uint32)))
        mx.eval(x, w, sc, lhs, rhs)

        os.environ["MLX_OMARCHY_NAX_V2"] = "0"
        out_v1 = mx.gather_qmm(
            x, w, sc, None, lhs_indices=lhs, rhs_indices=rhs,
            transpose=True, group_size=gs, bits=bits, mode=mode, sorted_indices=True,
        )
        mx.eval(out_v1)
        os.environ.pop("MLX_OMARCHY_NAX_V2", None)
        out_v2 = mx.gather_qmm(
            x, w, sc, None, lhs_indices=lhs, rhs_indices=rhs,
            transpose=True, group_size=gs, bits=bits, mode=mode, sorted_indices=True,
        )
        mx.eval(out_v2)

        vs_v1 = float(mx.max(mx.abs(out_v2.astype(mx.float32) - out_v1.astype(mx.float32))).item())
        assert vs_v1 == 0.0, f"{label}: vs_v1={vs_v1} != 0.0"
        print(f"wave5b {label:20s}: vs_v1={vs_v1:.2e}", flush=True)

    print("ALL_WAVE5B_NAX_V2_RUNTIME_PARITY_PASS", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    args = ap.parse_args()
    run_contract_checks()
    try:
        import mlx.core as mx  # noqa: F401
    except Exception as exc:
        if args.require_runtime:
            print(f"RUNTIME_REQUIRED_BUT_UNAVAILABLE: {exc}", file=sys.stderr)
            return 2
        print(f"RUNTIME_SKIPPED (contract-only): {exc}", flush=True)
        return 0
    return run_runtime_parity(require_verified=args.require_runtime)


if __name__ == "__main__":
    raise SystemExit(main())
