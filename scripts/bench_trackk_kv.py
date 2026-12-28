#!/usr/bin/env python3
# Copyright © 2026 Joshua Warren / mlx-omarchy contributors.
# SPDX-License-Identifier: MIT
"""Matched ABBA CPU benchmark for vectorized TrackKKVCache sealing and trim.

Extracts the baseline ``mlx_lm/models/trackk_kv.py`` from ``origin/main``
(arm A) and the candidate from the working tree (arm B), asserts bit-exact
parity across packed planes, affine headers, geometry metadata, value bounds,
and trimmed K/V outputs, and reports matched ABBA timings with provenance.
"""

from __future__ import annotations

import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))

import mlx.core as mx
from mlx_provenance import installed_provenance, provenance_line


def _extract_trackk_from_patch(patch_text: str) -> str:
    marker = "diff --git a/mlx_lm/models/trackk_kv.py"
    section = patch_text[patch_text.index(marker) :]
    lines = []
    in_hunk = False
    for line in section.splitlines(keepends=True):
        if line.startswith("@@ "):
            in_hunk = True
            continue
        if in_hunk and line.startswith("+"):
            lines.append(line[1:])
    return "".join(lines)


def _load_module(name: str, source: str, workdir: Path):
    path = workdir / f"{name}.py"
    path.write_text(source, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _abba(fn_a, fn_b, reps=3):
    fn_a()
    fn_b()
    a_times, b_times = [], []
    for _ in range(reps):
        for fn, out in ((fn_a, a_times), (fn_b, b_times), (fn_b, b_times), (fn_a, a_times)):
            t0 = time.perf_counter()
            fn()
            out.append((time.perf_counter() - t0) * 1e3)
    med_a = statistics.median(a_times)
    med_b = statistics.median(b_times)
    return {
        "a_median_ms": round(med_a, 3),
        "b_median_ms": round(med_b, 3),
        "speedup": round(med_a / med_b, 2) if med_b > 0 else float("inf"),
        "a_samples_ms": [round(x, 3) for x in a_times],
        "b_samples_ms": [round(x, 3) for x in b_times],
    }


def _provenance_line(prov) -> str:
    try:
        return provenance_line(prov)
    except subprocess.TimeoutExpired:
        sha = subprocess.check_output(
            ["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"], text=True, timeout=60
        ).strip()
        dirty = subprocess.check_output(
            ["git", "-C", str(REPO), "status", "--porcelain"], text=True, timeout=60
        ).strip()
        harness = f"{sha}-dirty" if dirty else sha
        files = " ".join(
            f"{Path(f['path']).name}=sha256:{f['sha256'][:16]}" for f in prov.get("files", [])
        ) or "files=unresolved"
        return (
            f"provenance: {prov.get('dist')} {prov.get('dist_version')} "
            f"mx={prov.get('mx_version')} verified={prov.get('verified')} "
            f"harness={harness} {files}"
        )


def main():
    mx.set_default_device(mx.cpu)
    prov = installed_provenance()
    print(_provenance_line(prov), flush=True)

    base_patch = subprocess.check_output(
        ["git", "-C", str(REPO), "show", "origin/main:patches/mlx-lm-0.32/mlx-lm-trackk-kv.patch"],
        text=True,
    )
    cand_patch = (REPO / "patches" / "mlx-lm-0.32" / "mlx-lm-trackk-kv.patch").read_text(encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix="trackk-abba-") as td:
        tmp = Path(td)
        mod_a = _load_module("trackk_a", _extract_trackk_from_patch(base_patch), tmp)
        mod_b = _load_module("trackk_b", _extract_trackk_from_patch(cand_patch), tmp)

        k16 = (mx.random.normal((1, 4, 16384, 128), key=mx.random.key(7)) * 0.4).astype(mx.bfloat16)
        v16 = (mx.random.normal((1, 4, 16384, 128), key=mx.random.key(8)) * 0.3).astype(mx.bfloat16)
        mx.eval(k16, v16)

        # Bit-exact parity gate before timing
        ca, cb = mod_a.TrackKKVCache(), mod_b.TrackKKVCache()
        for s in range(0, 4096, 2048):
            ca._ingest(k16[:, :, s : s + 2048, :], v16[:, :, s : s + 2048, :])
            cb._ingest(k16[:, :, s : s + 2048, :], v16[:, :, s : s + 2048, :])
        ka, va = ca.keys_and_values()
        kb, vb = cb.keys_and_values()
        ns = ca.sealed_tiles
        mx.eval(
            ka, va, kb, vb,
            ca._packed, cb._packed, ca._hdr, cb._hdr, ca._meta, cb._meta, ca._vbound, cb._vbound,
        )
        assert bool(mx.all(ca._packed[..., :ns, :, :, :] == cb._packed[..., :ns, :, :, :]).item())
        assert bool(mx.all(ca._hdr[..., :ns, :, :] == cb._hdr[..., :ns, :, :]).item())
        assert bool(mx.all(ca._meta[..., :ns, :, :] == cb._meta[..., :ns, :, :]).item())
        assert bool(mx.all(ca._vbound[..., :ns, :] == cb._vbound[..., :ns, :]).item())
        assert bool(mx.all(ka == kb).item()) and bool(mx.all(va == vb).item())

        ca.trim(3000)
        cb.trim(3000)
        kta, vta = ca.keys_and_values()
        ktb, vtb = cb.keys_and_values()
        mx.eval(kta, vta, ktb, vtb)
        assert ca.meta_state == cb.meta_state
        assert bool(mx.all(kta == ktb).item()) and bool(mx.all(vta == vtb).item())

        results = {}

        # 1. Chunked ingest at 8K and 16K (2048-token prefill steps)
        for total in (8192, 16384):
            def ingest_a(total=total):
                c = mod_a.TrackKKVCache()
                for s in range(0, total, 2048):
                    c._ingest(k16[:, :, s : s + 2048, :], v16[:, :, s : s + 2048, :])
                mx.eval(c._packed, c._hdr, c._meta, c._vbound, c._k_tail, c._v_tail)

            def ingest_b(total=total):
                c = mod_b.TrackKKVCache()
                for s in range(0, total, 2048):
                    c._ingest(k16[:, :, s : s + 2048, :], v16[:, :, s : s + 2048, :])
                mx.eval(c._packed, c._hdr, c._meta, c._vbound, c._k_tail, c._v_tail)

            results[f"ingest_{total // 1024}k_chunk2048"] = _abba(ingest_a, ingest_b, reps=3)

        # 2. Multi-tile trim (12K -> 3K, dropping 70 sealed tiles)
        src_a, src_b = mod_a.TrackKKVCache(), mod_b.TrackKKVCache()
        for s in range(0, 12288, 2048):
            src_a._ingest(k16[:, :, s : s + 2048, :], v16[:, :, s : s + 2048, :])
            src_b._ingest(k16[:, :, s : s + 2048, :], v16[:, :, s : s + 2048, :])
        mx.eval(src_a._packed, src_a._hdr, src_a._k_tail, src_a._v_tail,
                src_b._packed, src_b._hdr, src_b._k_tail, src_b._v_tail)

        def trim_a():
            c = mod_a.TrackKKVCache()
            c.state = src_a.state
            c.meta_state = src_a.meta_state
            c.trim(9000)
            mx.eval(c._k_tail, c._v_tail)

        def trim_b():
            c = mod_b.TrackKKVCache()
            c.state = src_b.state
            c.meta_state = src_b.meta_state
            c.trim(9000)
            mx.eval(c._k_tail, c._v_tail)

        results["trim_12k_drop_9000"] = _abba(trim_a, trim_b, reps=4)

        # 3. Aligned-tile keys_and_values fetch (4K, 10x)
        fa, fb = mod_a.TrackKKVCache(), mod_b.TrackKKVCache()
        fa._ingest(k16[:, :, :4096, :], v16[:, :, :4096, :])
        fb._ingest(k16[:, :, :4096, :], v16[:, :, :4096, :])
        mx.eval(fa._packed, fa._hdr, fa._k_tail, fa._v_tail,
                fb._packed, fb._hdr, fb._k_tail, fb._v_tail)

        def fetch_a():
            for _ in range(10):
                dk, dv = fa.keys_and_values()
                mx.eval(dk, dv)

        def fetch_b():
            for _ in range(10):
                dk, dv = fb.keys_and_values()
                mx.eval(dk, dv)

        results["keys_and_values_4k_aligned_10x"] = _abba(fetch_a, fetch_b, reps=4)

        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
