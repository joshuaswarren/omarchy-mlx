#!/usr/bin/env python3
"""ABBA microbench: InclusiveExpertCache fetch_experts, live anchor maps vs per-eviction rescan.

A = rescan: _protected_anchors_locked rebuilt per eviction — for each layer in
    the table a full-table scan picks the (freq, recency) anchor:
    O(layers x cache) per eviction, the algorithm this replaces.
B = live:   host/gpu anchor maps maintained incrementally on every
    membership/score change; eviction reads them for free.

Both arms run identical deterministic traffic on fresh caches; resident keys,
counters and fetch outputs must be identical every rep or the run fails.
"""
import argparse
import json
import random
import statistics as st
import struct
import sys
import tempfile
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from omarchy_mlx import lumi_expert_cache as lumi


def _write_safetensors(path: Path, tensors) -> None:
    header, blobs, offset = {}, [], 0
    for name, (st_dtype, arr) in tensors.items():
        raw = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": st_dtype, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
        blobs.append(raw)
        offset += len(raw)
    enc = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(enc)) + enc + b"".join(blobs))


def make_pack(root: Path, n_layers: int, n_experts: int):
    root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261226)
    tensors = {}
    for layer in range(n_layers):
        up_w = rng.integers(0, 256, size=(n_experts, 16, 16), dtype=np.uint8)
        up_s = rng.integers(1, 255, size=(n_experts, 16, 2), dtype=np.uint8)
        dn_w = rng.integers(0, 256, size=(n_experts, 16, 16), dtype=np.uint8)
        dn_s = rng.integers(1, 255, size=(n_experts, 16, 2), dtype=np.uint8)
        tensors[f"layers.{layer}.feed_forward.up_proj"] = ("U8", up_w)
        tensors[f"layers.{layer}.feed_forward.up_proj_scale"] = ("U8", up_s)
        tensors[f"layers.{layer}.feed_forward.down_proj"] = ("U8", dn_w)
        tensors[f"layers.{layer}.feed_forward.down_proj_scale"] = ("U8", dn_s)
    _write_safetensors(root / "shard-0.safetensors", tensors)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {k: "shard-0.safetensors" for k in tensors}})
    )
    return lumi.AlignedExpertPack.build_from_safetensors(
        root, root / "pack", lumi.discover_ergo_bindings(root, list(range(n_layers)))
    )


def _rescan_protected(self, table):
    """The replaced algorithm: per layer, scan the whole table for its anchor."""
    if self.anchor_per_layer <= 0:
        return set()
    return {
        a for layer in {k[0] for k in table}
        for a in (self._scan_layer_anchor_locked(layer, table),)
        if a is not None
    }


def traffic(rng, n_layers, n_experts, calls, per_call, drift):
    """Skewed expert picks per layer with a slowly rotating hot window."""
    hot = {layer: list(range(per_call * 2)) for layer in range(n_layers)}
    script = []
    for _ in range(calls):
        layer = rng.randrange(n_layers)
        if rng.random() < drift:
            hot[layer].pop(0)
            hot[layer].append(rng.randrange(n_experts))
        picked = [
            rng.choice(hot[layer]) if rng.random() < 0.7 else rng.randrange(n_experts)
            for _ in range(per_call)
        ]
        script.append((layer, picked))
    return script


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--experts", type=int, default=128)
    ap.add_argument("--gpu-slots", type=int, default=48)
    ap.add_argument("--host-slots", type=int, default=192)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--calls", type=int, default=300)
    ap.add_argument("--per-call", type=int, default=6)
    ap.add_argument("--drift", type=float, default=0.15)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    tmp = tempfile.TemporaryDirectory()
    pack = make_pack(Path(tmp.name) / "src", args.layers, args.experts)

    rng = random.Random(args.seed)
    warmup = traffic(rng, args.layers, args.experts, args.warmup, args.per_call, args.drift)
    script = traffic(rng, args.layers, args.experts, args.calls, args.per_call, args.drift)

    import time

    def leg(arm):
        c = lumi.InclusiveExpertCache(
            pack,
            gpu_slots=args.gpu_slots,
            host_slots=args.host_slots,
            anchor_per_layer=1,
            h2d_upload=lambda p: {k: np.array(v, copy=True) for k, v in p.banks.items()},
        )
        if arm == "rescan":
            c._protected_anchors_locked = types.MethodType(_rescan_protected, c)
        try:
            for layer, experts in warmup:
                c.fetch_experts(layer, experts)
            t0 = time.perf_counter()
            outs = [c.fetch_experts(layer, experts) for layer, experts in script]
            dt = time.perf_counter() - t0
            c.assert_invariants()
            fp = (
                c.resident_gpu_keys(),
                c.resident_host_keys(),
                c.stats.gpu_evictions,
                c.stats.host_evictions,
                c.stats.anchor_protections,
                sorted((layer, tuple(sorted(o))) for (layer, _), o in zip(script, outs)),
            )
            return dt, fp
        finally:
            c.close()

    times = {"rescan": [], "live": []}
    fp = {}
    for rep in range(args.reps):
        order = ("rescan", "live") if rep % 2 == 0 else ("live", "rescan")
        for arm in order:
            dt, f = leg(arm)
            times[arm].append(dt)
            fp.setdefault(arm, f)
            assert fp[arm] == f, f"{arm} fingerprint drifted between reps"
    assert fp["rescan"] == fp["live"], "arm outputs diverged"

    a, b = st.median(times["rescan"]), st.median(times["live"])
    print(
        f"layers={args.layers} experts={args.experts} gpu={args.gpu_slots} host={args.host_slots}, "
        f"{args.calls} calls x {args.per_call} wanted"
    )
    for arm in ("rescan", "live"):
        print(
            f"  {arm:6s} median {st.median(times[arm]) * 1e3:8.2f} ms  "
            f"min {min(times[arm]) * 1e3:8.2f} ms"
        )
    print(f"speedup {a / b:.2f}x")
    tmp.cleanup()


if __name__ == "__main__":
    main()
