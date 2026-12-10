#!/usr/bin/env python3
"""Replay one captured Inkling decode-attention call: mx.fast.inkling_conv_sdpa_decode against the unfused chain.

usage: cs_repro.py CALL_NPZ

CALL_NPZ comes from cs_dbg4.py. Prints the heads whose output bits differ and the normed q of head 16, dim 1 from
the head norm kernel. Exit 0 when the outputs are bit-equal, 1 when they differ.
"""
import json
import math
import sys

import mlx.core as mx
import numpy as np


def main():
    z = np.load(sys.argv[1])
    s = json.loads(str(z["scal"]))
    c = {k: mx.array(z[k]).view(mx.bfloat16) for k in z.files if k != "scal"}
    n = s["offset"] + 1
    got = mx.fast.inkling_conv_sdpa_decode(
        c["q4"], c["q_scale"], c["k4"], c["v4"], c["r4"], c["r_scale"], c["k_state"], c["k_weight"], c["v_state"],
        c["v_weight"], c["past_k"], c["past_v"], c["proj"], c["sinks"], c["gate"], s["qk_t"], s["rel_t"], s["conv"],
        s["eps"], s["scale"], s["window"])
    qn, kn, vn, rn, _, _ = mx.fast.inkling_qkvr_conv_norm(
        c["q4"], c["q_scale"], c["k4"], c["v4"], c["r4"], c["r_scale"], c["k_state"], c["k_weight"], c["v_state"],
        c["v_weight"], s["qk_t"], s["rel_t"], 1.0 / math.sqrt(5.0), 1.0, s["eps"])
    keys = mx.concatenate([c["past_k"], kn.transpose(0, 2, 1, 3)], axis=2)
    values = mx.concatenate([c["past_v"], vn.transpose(0, 2, 1, 3)], axis=2)
    mask = mx.fast.inkling_rel_logits_mask(rn.squeeze(0), c["proj"], n - 1, n, n, n, s["window"], True)
    o = mx.fast.scaled_dot_product_attention(
        qn.transpose(0, 2, 1, 3), keys, values, scale=s["scale"], mask=mask, sinks=c["sinks"])
    o = o.transpose(0, 2, 1, 3)
    ref = mx.fast.inkling_gated_mul(o, c["gate"].reshape(o.shape)).reshape(1, 1, -1)
    mx.eval(got, ref, qn)
    g = np.array(got.view(mx.uint16)).reshape(24, 128)
    f = np.array(ref.view(mx.uint16)).reshape(24, 128)
    q16 = int(np.array(qn.view(mx.uint16)).reshape(24, 128)[16, 1])
    print(json.dumps({"heads_differ": {int(h): int(k) for h, k in enumerate((g != f).sum(1)) if k},
                      "captured_out_equal": bool(np.array_equal(g.reshape(-1), z["out"].reshape(-1))),
                      "captured_ref_equal": bool(np.array_equal(f.reshape(-1), z["ref"].reshape(-1))),
                      "qn_16_1": hex(q16)}), flush=True)
    return 0 if np.array_equal(g, f) else 1


if __name__ == "__main__":
    sys.exit(main())
