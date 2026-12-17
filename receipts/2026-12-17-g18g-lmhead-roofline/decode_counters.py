#!/usr/bin/env python3
"""Per-token omarchy trace counters during greedy decode, and for one tiny eval.

Reads mlx_omarchy_trace_snapshot (C ABI in libmlx.so) at decode token 8 and token 24 of a
greedy stream_generate run and prints per-token deltas over those 16 tokens: submissions,
buffer copies/fills, compute dispatches, barriers emitted/skipped/compute-scoped (full
barriers = emitted - compute_scoped). Also prints the deltas for one tiny eval.
"""
import argparse
import ctypes
import json
import os

import mlx.core as mx

FIELDS = ("gpu_primitive_dispatches", "vk_submissions", "vk_buffer_copies", "vk_buffer_fills",
          "vk_compute_dispatches", "omarchy_finalize_calls", "commit_calls_with_work",
          "commit_calls_noop", "barriers_emitted", "barriers_skipped", "barriers_compute_scoped")


class Snap(ctypes.Structure):
    _fields_ = [(f, ctypes.c_uint64) for f in FIELDS]


def lib():
    path = os.path.join(os.path.dirname(mx.__file__), "lib", "libmlx.so")
    so = ctypes.CDLL(path)
    so.mlx_omarchy_trace_snapshot_abi_size.restype = ctypes.c_uint64
    assert so.mlx_omarchy_trace_snapshot_abi_size() == ctypes.sizeof(Snap), "snapshot ABI size mismatch"
    return so


def snap(so):
    s = Snap()
    so.mlx_omarchy_trace_snapshot(ctypes.byref(s))
    return {f: getattr(s, f) for f in FIELDS}


def delta(a, b, per=1):
    d = {f: (b[f] - a[f]) / per for f in FIELDS}
    d["barriers_full"] = d["barriers_emitted"] - d["barriers_compute_scoped"]
    return {k: round(v, 3) for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    so = lib()

    a = mx.ones((4,), dtype=mx.float32)
    mx.eval(a)
    for _ in range(5):
        mx.eval(a + 1)
    s0 = snap(so)
    mx.eval(a + 1)
    print(json.dumps({"label": "tiny1_eval", **delta(s0, snap(so))}), flush=True)

    from mlx_lm.generate import stream_generate
    from mlx_lm.sample_utils import make_sampler
    from mlx_lm.utils import load
    model, tok = load(args.model)
    prompt = tok.apply_chat_template(
        [{"role": "user", "content": "Explain how a hash table handles collisions, with one short example."}],
        add_generation_prompt=True)
    marks = {}
    for i, _ in enumerate(stream_generate(model, tok, prompt, max_tokens=32, sampler=make_sampler(temp=0.0))):
        if i in (8, 24):
            marks[i] = snap(so)
        if i >= 24:
            break
    print(json.dumps({"label": "decode_per_token", "tokens": 16, **delta(marks[8], marks[24], 16)}), flush=True)


if __name__ == "__main__":
    main()
