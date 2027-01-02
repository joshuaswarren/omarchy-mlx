"""One arm of the cast_vec.comp spec-evidence measurement.

usage: python w82-cast-measure.py N OUT.json
Dispatches an N-element bf16->f32 astype (N%4 != 0 exercises the ragged tail),
records the output floats, and computes the CPU reference (bf16 bits <<16 in
f32) for the same inputs. The caller sets MLX_OMARCHY_CAST_V4 to pick the arm;
MLX_OMARCHY_TRACE_DISPATCH on stderr proves which kernel ran.
"""
import hashlib
import json
import struct
import sys

import mlx.core as mx


def bf16_bits(v):
    return struct.unpack(">H", struct.pack(">f", v)[:2])[0]


def bf16_to_f32(v):
    return struct.unpack(">f", struct.pack(">I", bf16_bits(v) << 16))[0]


def main():
    n, out = int(sys.argv[1]), sys.argv[2]
    mx.random.seed(7)  # identical fixture in every arm
    src = mx.random.uniform(-64.0, 64.0, (n,), dtype=mx.float32).astype(mx.bfloat16)
    mx.eval(src)
    src_cpu = src.tolist()
    ref = [bf16_to_f32(v) for v in src_cpu]
    dst = src.astype(mx.float32)
    mx.eval(dst)
    got = dst.tolist()
    doc = {
        "n": n,
        "inputs_hex": [v.hex() for v in src_cpu],
        "outputs": got,
        "outputs_hex": [v.hex() for v in got],
        "reference": ref,
        "reference_hex": [v.hex() for v in ref],
        "output_sha256": hashlib.sha256(json.dumps([v.hex() for v in got]).encode()).hexdigest(),
    }
    with open(out, "w") as fh:
        json.dump(doc, fh)


if __name__ == "__main__":
    main()
