"""Contract and numerical parity tests for Ergo Wave 4B fused primitives:
  - mx.fast.ergo_moe_combine (2-pass multi-core expert RMSNorm + weighted combine)
  - mx.fast.ergo_post_res_norm (post-branch RMSNorm + gated residual + optional pre-norm+cast)
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SHADERS_DIR = ROOT / "overlay/mlx/backend/omarchy/shaders"
CMAKE = ROOT / "overlay/mlx/backend/omarchy/CMakeLists.txt"
COMPUTE_H = ROOT / "overlay/mlx/backend/omarchy/compute.h"
COMPUTE_CPP = ROOT / "overlay/mlx/backend/omarchy/compute.cpp"
PRIMITIVES_CPP = ROOT / "overlay/mlx/backend/omarchy/primitives.cpp"
PATCH = ROOT / "patches/mlx-fast-ergo-fusion.patch"
PREPARE = ROOT / "scripts/prepare-mlx.sh"
ERGO_PY = ROOT / "serve/mlx_omarchy_ergo/ergo.py"


def _print_provenance() -> None:
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    try:
        from mlx_provenance import native_provenance, provenance_line
    except Exception as exc:
        print(f"provenance: unavailable ({exc})", flush=True)
        return
    for kwargs in ({}, {"upstream_cpu": True}):
        try:
            print(provenance_line(native_provenance(**kwargs)), flush=True)
            return
        except Exception as exc:
            err = exc
    print(f"provenance: unresolved ({err})", flush=True)


def test_contracts():
    for name in ("ergo_moe_inv_rms.comp", "ergo_moe_combine.comp", "ergo_post_res_norm.comp"):
        assert (SHADERS_DIR / name).exists(), f"missing shader {name}"
    assert PATCH.exists(), "missing patches/mlx-fast-ergo-fusion.patch"
    assert "mlx-fast-ergo-fusion.patch" in PREPARE.read_text()

    # Guard against s_partial[0] reuse hazard across back-to-back reductions.
    prn = (SHADERS_DIR / "ergo_post_res_norm.comp").read_text()
    assert "float res = s_partial[0];\n  barrier();\n  return res;" in prn

    # Guard signed int32 negative-index wrapping support in ergo_moe_combine.comp.
    mc = (SHADERS_DIR / "ergo_moe_combine.comp").read_text()
    assert "(params.flags & 1u) != 0u" in mc

    cmake = CMAKE.read_text()
    for target in (
        "ergo_moe_inv_rms_bf16",
        "ergo_moe_inv_rms_f16",
        "ergo_moe_combine_bf16",
        "ergo_moe_combine_f16",
        "ergo_post_res_norm_bf16",
    ):
        assert f"omarchy_shader({target} " in cmake, f"missing cmake target {target}"

    ch = COMPUTE_H.read_text()
    m = re.search(r"enum class ComputeKernel\s*:\s*uint16_t\s*\{(.*?)\};", ch, re.S)
    assert m is not None
    entries = [
        line.split(",")[0].strip()
        for line in m.group(1).splitlines()
        if line.strip() and not line.strip().startswith("//")
    ]
    assert entries[-1] == "Count"
    kernels = (
        "ErgoMoeInvRmsBF16",
        "ErgoMoeInvRmsF16",
        "ErgoMoeCombineBF16",
        "ErgoMoeCombineF16",
        "ErgoPostResNormBF16",
    )
    cc = COMPUTE_CPP.read_text()
    for k in kernels:
        assert entries.index(k) < entries.index("Count")
        assert f"ComputeKernel::{k}" in cc

    pp = PRIMITIVES_CPP.read_text()
    assert "ErgoMoeCombine::eval_gpu" in pp
    assert "ErgoPostResNorm::eval_gpu" in pp
    assert '"ErgoMoeCombine"' in pp and '"ErgoPostResNorm"' in pp

    ep = ERGO_PY.read_text()
    assert "mx.fast.ergo_moe_combine" in ep
    assert "mx.fast.ergo_post_res_norm" in ep


def test_runtime_parity() -> bool:
    try:
        import mlx.core as mx
    except ImportError:
        return False
    if not hasattr(mx.fast, "ergo_moe_combine") or not hasattr(mx.fast, "ergo_post_res_norm"):
        return False

    _print_provenance()
    eps = 1e-12
    mx.random.seed(1234)

    # 1. ergo_moe_combine parity across bf16 & f16 inputs, uint32 & signed int32 (incl. negative indices)
    for in_dt in (mx.bfloat16, mx.float16):
        for shape_n, d in ((1, 128), (8, 256), (2, 8192)):
            e_num, k_top = 16, 8
            y = (mx.random.normal((1, shape_n, k_top, d)) * 0.5).astype(in_dt)
            en = mx.random.normal((e_num, d)).astype(mx.float32) * 0.5 + 1.0
            inds = mx.random.randint(0, e_num, (1, shape_n, k_top)).astype(mx.uint32)
            wts = mx.random.uniform(0.05, 0.5, (1, shape_n, k_top)).astype(mx.float32)
            mx.eval(y, en, inds, wts)

            ref_n = mx.fast.rms_norm(y.astype(mx.float32), None, eps) * en[inds]
            ref = (ref_n.astype(mx.bfloat16) * wts[..., None]).sum(axis=-2).astype(mx.bfloat16)
            got = mx.fast.ergo_moe_combine(y, en, inds, wts, eps)
            mx.eval(ref, got)
            assert got.dtype == mx.bfloat16 and got.shape == ref.shape
            max_abs = float(mx.max(mx.abs(got.astype(mx.float32) - ref.astype(mx.float32))).item())
            max_mag = max(1e-6, float(mx.max(mx.abs(ref.astype(mx.float32))).item()))
            assert max_abs <= 2e-2 * max_mag, f"moe_combine mismatch dt={in_dt} N={shape_n} D={d}: max_abs={max_abs}"

    # Signed int32 negative-index wrapping parity (matches mx.take semantics)
    e_num, k_top, d = 16, 4, 128
    y_neg = (mx.random.normal((1, 2, k_top, d)) * 0.5).astype(mx.bfloat16)
    en_neg = mx.random.normal((e_num, d)).astype(mx.float32) * 0.5 + 1.0
    inds_neg = mx.array([[[-1, -2, -16, 3], [0, -5, 7, -1]]], dtype=mx.int32)
    wts_neg = mx.random.uniform(0.1, 0.5, (1, 2, k_top)).astype(mx.float32)
    mx.eval(y_neg, en_neg, inds_neg, wts_neg)
    ref_neg_n = mx.fast.rms_norm(y_neg.astype(mx.float32), None, eps) * en_neg[inds_neg]
    ref_neg = (ref_neg_n.astype(mx.bfloat16) * wts_neg[..., None]).sum(axis=-2).astype(mx.bfloat16)
    got_neg = mx.fast.ergo_moe_combine(y_neg, en_neg, inds_neg, wts_neg, eps)
    mx.eval(ref_neg, got_neg)
    neg_diff = float(mx.max(mx.abs(got_neg.astype(mx.float32) - ref_neg.astype(mx.float32))).item())
    neg_mag = max(1e-6, float(mx.max(mx.abs(ref_neg.astype(mx.float32))).item()))
    assert neg_diff <= 2e-2 * neg_mag, f"moe_combine negative int32 mismatch: {neg_diff}"

    # 2. ergo_post_res_norm parity (both with pre_weight and without, D=128, 8192, 10240)
    for shape_n, d in ((1, 128), (4, 8192), (2, 10240)):
        h = (mx.random.normal((1, shape_n, d)) * 0.5).astype(mx.bfloat16)
        x = (mx.random.normal((1, shape_n, d)) * 0.5).astype(mx.float32)
        pw = (mx.random.normal((d,)) * 0.2 + 1.0).astype(mx.float32)
        rs = (mx.random.normal((d,)) * 0.2 + 0.8).astype(mx.float32)
        prew = (mx.random.normal((d,)) * 0.2 + 1.0).astype(mx.float32)
        mx.eval(h, x, pw, rs, prew)

        ref_x = mx.fast.rms_norm(h.astype(mx.float32), pw, eps) + rs * x
        ref_pre = mx.fast.rms_norm(ref_x, prew, eps).astype(mx.bfloat16)

        got_x, got_pre = mx.fast.ergo_post_res_norm(h, x, pw, rs, prew, eps)
        got_only = mx.fast.ergo_post_res_norm(h, x, pw, rs, None, eps)
        mx.eval(ref_x, ref_pre, got_x, got_pre, got_only[0])

        assert len(got_only) == 1
        assert got_x.dtype == mx.float32 and got_pre.dtype == mx.bfloat16
        dx = float(mx.max(mx.abs(got_x - ref_x)).item())
        dx2 = float(mx.max(mx.abs(got_only[0] - ref_x)).item())
        dp = float(mx.max(mx.abs(got_pre.astype(mx.float32) - ref_pre.astype(mx.float32))).item())
        assert dx <= 1e-4, f"post_res_norm x mismatch N={shape_n} D={d}: {dx}"
        assert dx2 <= 1e-4, f"post_res_norm x-only mismatch N={shape_n} D={d}: {dx2}"
        assert dp <= 2e-2, f"post_res_norm pre mismatch N={shape_n} D={d}: {dp}"

    # 3. Kill switch MLX_OMARCHY_ERGO_FUSE=0 exercises fallback cleanly
    prev = os.environ.get("MLX_OMARCHY_ERGO_FUSE")
    try:
        os.environ["MLX_OMARCHY_ERGO_FUSE"] = "0"
        h = mx.random.normal((1, 2, 128)).astype(mx.bfloat16)
        x = mx.random.normal((1, 2, 128)).astype(mx.float32)
        w = mx.ones((128,), dtype=mx.float32)
        out = mx.fast.ergo_post_res_norm(h, x, w, w, w, eps)
        mx.eval(*out)
        assert len(out) == 2 and out[0].shape == x.shape and out[1].dtype == mx.bfloat16
    finally:
        if prev is None:
            os.environ.pop("MLX_OMARCHY_ERGO_FUSE", None)
        else:
            os.environ["MLX_OMARCHY_ERGO_FUSE"] = prev
    return True


if __name__ == "__main__":
    test_contracts()
    ran_runtime = test_runtime_parity()
    if "--require-runtime" in sys.argv and not ran_runtime:
        raise SystemExit("ERROR: --require-runtime set but mx.fast.ergo_* primitives unavailable")
    if ran_runtime:
        print("ALL_ERGO_FUSION_RUNTIME_PARITY_PASS")
    else:
        print("ALL_ERGO_FUSION_CONTRACT_TESTS_PASS (runtime parity skipped: mlx/ergo primitives unavailable)")
