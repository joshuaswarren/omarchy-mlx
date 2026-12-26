# SPDX-License-Identifier: MIT
"""Before/after benchmark for chunked prefill attention (mlx-omarchy).

Measures wall time and peak MLX memory of the monolithic
mx.fast.scaled_dot_product_attention call against the chunked online-
softmax route in omarchy_prefill_sdpa at the same shapes, then reports
the parity gap between the two outputs. The dense route materializes a
B*H*L*S f32 score buffer (~64 GiB at 32Kx32K/16 heads) while the chunked
route holds B*H*Cq*Ckv (~128 MiB at the same shape), so at --seq 32768+
the "before" column may simply die at dispatch -- that IS the result the
patch fixes; use --skip-direct to measure only the chunked side.

    python3 scripts/bench_prefill_sdpa_tiles.py                 # 8K quick pass
    python3 scripts/bench_prefill_sdpa_tiles.py --seq 32768 --skip-direct
    python3 scripts/bench_prefill_sdpa_tiles.py --autotune --seq 8192

--autotune sweeps the (q_tile, kv_tile) grid and records the fastest pair
in the per-device tile cache (~/.cache/omarchy-mlx/prefill_tiles.json;
MLX_OMARCHY_PREFILL_TILE_CACHE overrides the path). resolve_tiles reads
it back, so a machine that ran --autotune once uses its measured best.
"""

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import mlx.core as mx  # noqa: E402

import omarchy_prefill_sdpa as ops  # noqa: E402


def _mem():
    out = {}
    for key, name in (("peak_bytes", "get_peak_memory"),
                      ("active_bytes", "get_active_memory")):
        fn = getattr(mx, name, None)
        try:
            out[key] = int(fn()) if fn is not None else None
        except Exception:
            out[key] = None
    return out


def _reset_peak():
    fn = getattr(mx, "reset_peak_memory", None)
    if fn is not None:
        fn()


def _timed(fn, reps):
    """Median-ish wall ms for reps eager-evaluated calls."""
    out = fn()
    mx.eval(out)
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        out = fn()
        mx.eval(out)
        times.append((time.perf_counter() - t0) * 1000)
    return sorted(times)[len(times) // 2], out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seq", type=int, default=8192, help="S (keys); L == S")
    ap.add_argument("--heads", type=int, default=16)
    ap.add_argument("--kv-heads", type=int, default=4)
    ap.add_argument("--dim", type=int, default=128)
    ap.add_argument("--dtype", choices=["float32", "float16", "bfloat16"],
                    default="bfloat16")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--sinks", action="store_true",
                    help="include a (1, Hq, L) attention-sink column")
    ap.add_argument("--q-tile", type=int, default=0,
                    help="override resolve_tiles' pick")
    ap.add_argument("--kv-tile", type=int, default=0)
    ap.add_argument("--skip-direct", action="store_true",
                    help="chunked only (for seq sizes the direct call cannot run)")
    ap.add_argument("--autotune", action="store_true",
                    help="sweep the tile grid and record the best in the cache")
    ap.add_argument("--json", action="store_true", help="machine-readable output")
    args = ap.parse_args()

    B, Hq, Hkv, L, S, D = 1, args.heads, args.kv_heads, args.seq, args.seq, args.dim
    dtype = getattr(mx, args.dtype)
    scale = D ** -0.5
    mx.random.seed(0)
    q = mx.random.normal((B, Hq, L, D)).astype(dtype)
    k = mx.random.normal((B, Hkv, S, D)).astype(dtype)
    v = mx.random.normal((B, Hkv, S, D)).astype(dtype)
    sinks = mx.random.normal((B, Hq, L)).astype(dtype) if args.sinks else None
    mx.eval(q, k, v)

    dense_mib = ops.estimate_score_bytes(B, Hq, L, S) / 2**20
    report = {"device": mx.device_info().get("device_name", "?"),
              "shape": [B, Hq, Hkv, L, S, D], "dtype": args.dtype,
              "dense_score_mib": dense_mib}

    if not args.skip_direct:
        _reset_peak()
        try:
            ms, ref = _timed(lambda: mx.fast.scaled_dot_product_attention(
                q, k, v, scale=scale, mask="causal", sinks=sinks), args.reps)
            report["direct"] = {"ms": round(ms, 3), **_mem()}
        except Exception as exc:  # OOM/dispatch failure is the result too
            ref = None
            report["direct"] = {"error": f"{type(exc).__name__}: {exc}"}
    else:
        ref = None

    if args.q_tile and args.kv_tile:
        q_tile, kv_tile = min(args.q_tile, L), min(args.kv_tile, S)
    else:
        q_tile, kv_tile = ops.resolve_tiles(
            B, Hq, D, L, S, args.dtype, device=ops._device_label())
    report["tiles"] = [q_tile, kv_tile]
    report["tile_score_mib"] = ops.estimate_tile_bytes(B, Hq, q_tile, kv_tile) / 2**20

    _reset_peak()
    ms, out = _timed(lambda: ops.chunked_attention(
        q, k, v, scale=scale, mask="causal", sinks=sinks,
        q_tile=q_tile, kv_tile=kv_tile), args.reps)
    report["chunked"] = {"ms": round(ms, 3), **_mem()}

    if ref is not None:
        diff = mx.max(mx.abs(out.astype(mx.float32) - ref.astype(mx.float32)))
        mx.eval(diff)
        report["max_abs_diff"] = float(diff.item())

    if args.autotune:
        report["autotune"] = ops.autotune(q, k, v, scale, mask="causal",
                                          sinks=sinks, reps=args.reps)

    if args.json:
        print(json.dumps(report, indent=1, sort_keys=True))
    else:
        print(f"device {report['device']}  {B}x{Hq}/{Hkv}h {L}x{S}x{D} {args.dtype}")
        print(f"dense score buffer (before): {dense_mib:,.0f} MiB")
        if "ms" in report.get("direct", {}):
            d = report["direct"]
            print(f"direct   {d['ms']:8.1f} ms  peak {d.get('peak_bytes', 0) / 2**20:,.0f} MiB")
        else:
            print(f"direct   {report.get('direct', {}).get('error', 'skipped')}")
        c = report["chunked"]
        print(f"chunked  {c['ms']:8.1f} ms  peak {c.get('peak_bytes', 0) / 2**20:,.0f} MiB"
              f"   tiles {q_tile}x{kv_tile} ({report['tile_score_mib']:,.0f} MiB)")
        if "max_abs_diff" in report:
            print(f"parity   max |out_chunked - out_direct| = {report['max_abs_diff']:.3e}")
        if "autotune" in report:
            a = report["autotune"]
            print(f"autotune best {a['best'][0]}x{a['best'][1]} -> {a['key']}")
            for tag, ms_ in sorted(a["entries"].items(), key=lambda kv: kv[1]):
                print(f"         {tag:>10}  {ms_:8.1f} ms")


if __name__ == "__main__":
    main()
