"""indexer_score.comp / indexer_expand.comp with fewer groups than elements need (the host's 65535 clamp in small).

usage: indexer_check.py <dir>   with <dir>/{score,expand}.{orig,fixed}.spv
"""
import sys

import numpy as np
from vjp_check import Gpu

root, gpu = sys.argv[1], Gpu()
S, NB, H, W, R = 2, 512, 4, 8, 4
rng = np.random.default_rng(5)
q = rng.uniform(-1, 1, (H, S, W)).astype(np.float32)
bk = rng.uniform(-1, 1, (NB, W)).astype(np.float32)
offset = NB * R - S
want = np.maximum(np.einsum("hsd,nd->hsn", q.astype(np.float64), bk), 0).sum(0)
want[np.arange(NB) >= ((offset + 1 + np.arange(S)) // R)[:, None]] = -np.inf


def params(**kw):
    names = ("count operation lhs_size rhs_size reduce_size output_size lhs_offset rhs_offset output_offset "
             "aux_size aux_offset matrix_m matrix_n matrix_k flags alpha beta dims").split()
    words = [0] * 30
    for k, v in kw.items():
        if k in names:
            words[names.index(k)] = v
        else:
            base = {"shape": 18, "in_strides": 22}[k]
            words[base:base + len(v)] = v
    return words


one = int(np.array([1.0], np.float32).view(np.uint32)[0])
pad = gpu.buffer(np.zeros(4, np.uint32))
full = {}
for groups in (4, 2):  # 4 groups cover the 1024 scores; 2 groups are the clamped case
    for name in ("orig", "fixed"):
        out = gpu.buffer(np.full(S * NB, 777.0, np.float32))
        gpu.run(f"{root}/score.{name}.spv", [gpu.buffer(q), gpu.buffer(bk), out] + [pad] * 13,
                params(count=S * NB, operation=offset, reduce_size=S, matrix_m=H, matrix_n=NB, matrix_k=W,
                       alpha=one, dims=R, shape=[H * S * W, S * W, W], in_strides=[NB * W, W]), (groups, 1, 1))
        got = np.frombuffer(bytes(out[1]), np.float32).reshape(S, NB)
        fin = np.isfinite(want) & (got != 777.0)
        print(f"score  groups={groups} {name:5s} unwritten={int((got == 777.0).sum())} "
              f"max abs err of written={np.abs(got - want)[fin].max():.1e}")
        full[("score", groups, name)] = got.tobytes()

K = 255  # (K + 1) * R * S = 2048 tokens = 512 threads = 2 groups
top = np.stack([rng.permutation(NB)[:K] for _ in range(S)]).astype(np.int32)
scores = want.astype(np.float32)
for groups in (2, 1):
    for name in ("orig", "fixed"):
        tok = gpu.buffer(np.full(S * (K + 1) * R, -7, np.int32))
        ok = gpu.buffer(np.full(S * (K + 1) * R // 4, 0xFFFFFFFF, np.uint32))
        gpu.run(f"{root}/expand.{name}.spv", [gpu.buffer(scores), gpu.buffer(top), tok, ok] + [pad] * 12,
                params(count=S * (K + 1) * R, operation=offset, matrix_m=K, matrix_n=NB, matrix_k=S, flags=R,
                       dims=NB * R), (groups, 1, 1))
        t = np.frombuffer(bytes(tok[1]), np.int32)
        print(f"expand groups={groups} {name:5s} unwritten={int((t == -7).sum())}")
        full[("expand", groups, name)] = t.tobytes() + bytes(ok[1])

for kind, all_groups, clamped in (("score", 4, 2), ("expand", 2, 1)):
    base = full[(kind, all_groups, "orig")]
    print(kind, "fixed == orig with every group dispatched:", full[(kind, all_groups, "fixed")] == base)
    print(kind, "fixed with clamped groups == full result:  ", full[(kind, clamped, "fixed")] == base)
    assert full[(kind, all_groups, "fixed")] == base == full[(kind, clamped, "fixed")]
