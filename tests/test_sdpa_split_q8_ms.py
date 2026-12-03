#!/usr/bin/env python3
"""Contract, independent float64 NumPy parity, and microbench for Wave 6B
SdpaDecodeSplitQ8Ms (Split-K affine-q8 KV decode SDPA with GQA K/V sharing,
optional additive bf16 mask and per-head bf16 attention sinks).
"""

from __future__ import annotations

import argparse
import math
import os
import pathlib
import sys
import time

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))


def run_contract_checks() -> None:
    shader = REPO / "overlay/mlx/backend/omarchy/shaders/sdpa_decode_split_q8_ms_p1.comp"
    assert shader.exists(), f"missing shader {shader}"
    src = shader.read_text()
    assert "layout(local_size_x = 128" in src
    assert "SPLIT_R" in src

    cmake = (REPO / "overlay/mlx/backend/omarchy/CMakeLists.txt").read_text()
    compute_h = (REPO / "overlay/mlx/backend/omarchy/compute.h").read_text()
    compute_cpp = (REPO / "overlay/mlx/backend/omarchy/compute.cpp").read_text()
    prims = (REPO / "overlay/mlx/backend/omarchy/primitives.cpp").read_text()

    for r in (1, 2, 3, 4, 8):
        target = f"sdpa_decode_split_q8_ms_p1_r{r}_bf16_hd128"
        enum_name = f"SdpaDecodeSplitQ8MsP1R{r}BF16Hd128"
        assert target in cmake, f"missing CMake target {target}"
        assert enum_name in compute_h, f"missing enum {enum_name}"
        assert enum_name in compute_cpp, f"missing compute.cpp case {enum_name}"
        assert enum_name in prims, f"missing primitives.cpp dispatch {enum_name}"
        assert compute_cpp.count(f"ComputeKernel::{enum_name}") >= 2, (
            f"{enum_name} must be wired in both shader_bytes and kernel_subgroup32_workgroup"
        )

    assert "MLX_OMARCHY_SDPA_SPLIT_Q8" in prims
    assert "q8_caps.max_compute_work_group_invocations >= 128u" in prims
    assert "q8_caps.max_compute_work_group_size[0] >= 128u" in prims
    assert "q8_caps.max_compute_shared_memory_size >= 8192u" in prims
    print("SDPA_SPLIT_Q8_MS_CONTRACT_OK", flush=True)


def np_dequant_q8_f64(q_u32: np.ndarray, scales_f32: np.ndarray, biases_f32: np.ndarray, group_size: int) -> np.ndarray:
    """Independent float64 affine-q8 dequantization matching MLX packed uint32 layout."""
    b, h, s, words = q_u32.shape
    d = words * 4
    codes = np.frombuffer(np.ascontiguousarray(q_u32, dtype=np.uint32).tobytes(), dtype=np.uint8)
    codes = codes.reshape(b, h, s, d).astype(np.float64)
    sc = np.repeat(scales_f32.astype(np.float64), group_size, axis=-1)
    bi = np.repeat(biases_f32.astype(np.float64), group_size, axis=-1)
    return codes * sc + bi


def np_sdpa_q8_ref(
    q_f32: np.ndarray,
    kq_u32: np.ndarray,
    ks_f32: np.ndarray,
    kb_f32: np.ndarray,
    vq_u32: np.ndarray,
    vs_f32: np.ndarray,
    vb_f32: np.ndarray,
    scale: float,
    group_size: int,
    mask_f32: np.ndarray | None = None,
    sinks_f32: np.ndarray | None = None,
) -> np.ndarray:
    """Pure float64 NumPy reference for single-query affine-q8 decode SDPA."""
    q = q_f32.astype(np.float64)  # (1, Hq, 1, D)
    k = np_dequant_q8_f64(kq_u32, ks_f32, kb_f32, group_size)  # (1, Hkv, S, D)
    v = np_dequant_q8_f64(vq_u32, vs_f32, vb_f32, group_size)  # (1, Hkv, S, D)
    hq = q.shape[1]
    hkv = k.shape[1]
    rep = hq // hkv
    k_rep = np.repeat(k, rep, axis=1)
    v_rep = np.repeat(v, rep, axis=1)

    scores = np.einsum("bhqd,bhkd->bhqk", q, k_rep) * float(scale)  # (1, Hq, 1, S)
    if mask_f32 is not None:
        m = mask_f32.astype(np.float64)
        scores = scores + m

    out = np.zeros_like(q)
    for h in range(hq):
        sc = scores[0, h, 0]  # (S,)
        valid = np.isfinite(sc) | (sc > 0)
        gmax = np.max(sc[valid]) if np.any(valid) else -np.inf
        if sinks_f32 is not None:
            sink = float(sinks_f32[h])
            gmax = max(gmax, sink)
        if not np.isfinite(gmax):
            out[0, h, 0] = 0.0
            continue
        p = np.where(valid, np.exp(sc - gmax), 0.0)
        denom = float(np.sum(p))
        if sinks_f32 is not None:
            denom += math.exp(float(sinks_f32[h]) - gmax)
        if denom > 0.0:
            out[0, h, 0] = (p @ v_rep[0, h]) / denom
        else:
            out[0, h, 0] = 0.0
    return out.astype(np.float32)


def run_runtime_parity(bench: bool, require_verified: bool) -> int:
    import mlx.core as mx
    import mlx_provenance

    prov = mlx_provenance.installed_provenance()
    print(mlx_provenance.provenance_line(prov), flush=True)
    if require_verified and prov.get("verified") != "match":
        print(f"PROVENANCE_MISMATCH: {prov}", file=sys.stderr)
        return 2

    rng = np.random.default_rng(42)
    scale = 1.0 / math.sqrt(128.0)

    def make_inputs(hq: int, hkv: int, k_len: int, group_size: int, sliced: bool = False):
        alloc_k = k_len + 37 if sliced else k_len
        q_np = rng.normal(0.0, 0.5, size=(1, hq, 1, 128)).astype(np.float32)
        k_np = rng.normal(0.0, 0.5, size=(1, hkv, alloc_k, 128)).astype(np.float32)
        v_np = rng.normal(0.0, 0.5, size=(1, hkv, alloc_k, 128)).astype(np.float32)
        q = mx.array(q_np).astype(mx.bfloat16)
        k_bf16 = mx.array(k_np).astype(mx.bfloat16)
        v_bf16 = mx.array(v_np).astype(mx.bfloat16)
        kq, ks, kb = mx.quantize(k_bf16, group_size=group_size, bits=8)
        vq, vs, vb = mx.quantize(v_bf16, group_size=group_size, bits=8)
        if sliced:
            off = 19
            kq = kq[:, :, off : off + k_len, :]
            ks = ks[:, :, off : off + k_len, :]
            kb = kb[:, :, off : off + k_len, :]
            vq = vq[:, :, off : off + k_len, :]
            vs = vs[:, :, off : off + k_len, :]
            vb = vb[:, :, off : off + k_len, :]
        mx.eval(q, kq, ks, kb, vq, vs, vb)
        return q, kq, ks, kb, vq, vs, vb

    cases = [
        ("r1_gs64_k300_plain", 4, 4, 300, 64, None, False, False),
        ("r2_gs64_k513_bcast_mask", 6, 3, 513, 64, "bcast", False, False),
        ("r3_gs64_k257_perhead_mask_sinks", 6, 2, 257, 64, "perhead", True, False),
        ("r4_gs64_k1025_ergo_sinks", 32, 8, 1025, 64, "bcast", True, False),
        ("r8_gs64_k1025_inkling_mask_sinks", 24, 3, 1025, 64, "perhead", True, False),
        ("r8_gs64_k600_sliced_kv", 24, 3, 600, 64, "bcast", True, True),
        ("r8_gs64_k384_all_masked_chunk_with_sinks", 24, 3, 384, 64, "middle_chunk_masked", True, False),
        ("r4_gs64_k256_all_masked_no_sinks", 8, 2, 256, 64, "all_masked", False, False),
        ("r4_gs64_k256_all_masked_with_sinks", 8, 2, 256, 64, "all_masked", True, False),
        ("r8_gs64_k1_single_key", 8, 1, 1, 64, None, True, False),
    ]

    for name, hq, hkv, k_len, gs, mask_kind, use_sinks, sliced in cases:
        q, kq, ks, kb, vq, vs, vb = make_inputs(hq, hkv, k_len, gs, sliced=sliced)
        mask = None
        mask_np = None
        if mask_kind == "bcast":
            mask_np = rng.normal(0.0, 0.25, size=(1, 1, 1, k_len)).astype(np.float32)
            mask_np[:, :, :, ::17] = -np.inf
            mask = mx.array(mask_np).astype(mx.bfloat16)
        elif mask_kind == "perhead":
            mask_np = rng.normal(0.0, 0.25, size=(1, hq, 1, k_len)).astype(np.float32)
            for h in range(hq):
                mask_np[0, h, 0, (h * 7) % k_len :: 13] = -np.inf
            mask = mx.array(mask_np).astype(mx.bfloat16)
        elif mask_kind == "middle_chunk_masked":
            mask_np = np.zeros((1, 1, 1, k_len), dtype=np.float32)
            mask_np[:, :, :, 128:256] = -np.inf
            mask = mx.array(mask_np).astype(mx.bfloat16)
        elif mask_kind == "all_masked":
            mask_np = np.full((1, 1, 1, k_len), -np.inf, dtype=np.float32)
            mask = mx.array(mask_np).astype(mx.bfloat16)

        sinks = None
        sinks_np = None
        if use_sinks:
            sinks_np = rng.normal(0.5, 1.0, size=(hq,)).astype(np.float32)
            sinks = mx.array(sinks_np).astype(mx.bfloat16)

        if mask is not None:
            mx.eval(mask)
        if sinks is not None:
            mx.eval(sinks)

        os.environ["MLX_OMARCHY_SDPA_SPLIT_Q8"] = "0"
        out_old = mx.fast.quantized_sdpa_decode(
            q, kq, ks, kb, vq, vs, vb, scale=scale, group_size=gs, bits=8, mask=mask, sinks=sinks
        )
        mx.eval(out_old)

        os.environ["MLX_OMARCHY_SDPA_SPLIT_Q8"] = "1"
        out_new = mx.fast.quantized_sdpa_decode(
            q, kq, ks, kb, vq, vs, vb, scale=scale, group_size=gs, bits=8, mask=mask, sinks=sinks
        )
        out_det = mx.fast.quantized_sdpa_decode(
            q, kq, ks, kb, vq, vs, vb, scale=scale, group_size=gs, bits=8, mask=mask, sinks=sinks
        )
        mx.eval(out_new, out_det)
        os.environ.pop("MLX_OMARCHY_SDPA_SPLIT_Q8", None)

        det_diff = float(mx.max(mx.abs(out_new.astype(mx.float32) - out_det.astype(mx.float32))).item())
        assert det_diff == 0.0, f"{name}: non-deterministic diff={det_diff}"

        ref_f64 = np_sdpa_q8_ref(
            np.asarray(q.astype(mx.float32)),
            np.asarray(kq),
            np.asarray(ks.astype(mx.float32)),
            np.asarray(kb.astype(mx.float32)),
            np.asarray(vq),
            np.asarray(vs.astype(mx.float32)),
            np.asarray(vb.astype(mx.float32)),
            scale=scale,
            group_size=gs,
            mask_f32=np.asarray(mask.astype(mx.float32)) if mask is not None else None,
            sinks_f32=np.asarray(sinks.astype(mx.float32)) if sinks is not None else None,
        )
        new_np = np.asarray(out_new.astype(mx.float32))
        old_np = np.asarray(out_old.astype(mx.float32))
        assert np.all(np.isfinite(new_np)), f"{name}: non-finite output"
        vs_f64 = float(np.max(np.abs(new_np - ref_f64)))
        assert vs_f64 <= 1e-2, f"{name}: vs_f64={vs_f64} > 1e-2"

        if mask_kind == "all_masked" and not use_sinks:
            # Online kernel may produce NaN on all-masked without sinks; Split-K returns 0.0 matching ref_f64
            vs_online_str = "n/a(all-masked)"
        else:
            vs_online = float(np.max(np.abs(new_np - old_np)))
            assert vs_online <= 1e-2, f"{name}: vs_online={vs_online} > 1e-2"
            vs_online_str = f"{vs_online:.2e}"

        print(f"sdpa_split_q8 {name:42s}: vs_f64={vs_f64:.2e} vs_online={vs_online_str} det=0.0", flush=True)

    if bench:
        for label, hq, hkv, k_len in [
            ("Ink_24_3_K256", 24, 3, 256),
            ("Ink_24_3_K512", 24, 3, 512),
            ("Ink_24_3_K1024", 24, 3, 1024),
            ("Ink_24_3_K2048", 24, 3, 2048),
            ("Ink_24_3_K8192", 24, 3, 8192),
            ("Ink_24_3_K32768", 24, 3, 32768),
            ("Ergo_32_8_K8192", 32, 8, 8192),
            ("Ergo_32_8_K32768", 32, 8, 32768),
        ]:
            q, kq, ks, kb, vq, vs, vb = make_inputs(hq, hkv, k_len, 64)
            sinks = mx.array(rng.normal(0.5, 1.0, size=(hq,)).astype(np.float32)).astype(mx.bfloat16)
            mx.eval(sinks)

            def measure(flag: str, iters: int = 10) -> float:
                os.environ["MLX_OMARCHY_SDPA_SPLIT_Q8"] = flag
                for _ in range(3):
                    o = mx.fast.quantized_sdpa_decode(
                        q, kq, ks, kb, vq, vs, vb, scale=scale, group_size=64, bits=8, sinks=sinks
                    )
                    mx.eval(o)
                ts = []
                for _ in range(iters):
                    t0 = time.perf_counter()
                    o = mx.fast.quantized_sdpa_decode(
                        q, kq, ks, kb, vq, vs, vb, scale=scale, group_size=64, bits=8, sinks=sinks
                    )
                    mx.eval(o)
                    ts.append((time.perf_counter() - t0) * 1e3)
                return float(np.median(ts))

            ms_old = measure("0")
            ms_new = measure("1")
            os.environ.pop("MLX_OMARCHY_SDPA_SPLIT_Q8", None)
            print(
                f"BENCH {label:18s}: old={ms_old:.3f} ms -> new={ms_new:.3f} ms ({ms_old / ms_new:.2f}x)",
                flush=True,
            )

    print("ALL_SDPA_SPLIT_Q8_MS_RUNTIME_PARITY_PASS", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--require-runtime", action="store_true")
    ap.add_argument("--bench", action="store_true")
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
    return run_runtime_parity(bench=args.bench, require_verified=args.require_runtime)


if __name__ == "__main__":
    raise SystemExit(main())
