#!/usr/bin/env bash
# #2114 on the 13-inch M1 (venv-rpc, 8b17dcfc): replays the decode-attention call captured on the 16-inch M1 Max
# (cs-call.npz, cs_repro.py), then keeps the driver's compiled code of InklingQkvrNormSg32KvConvBF16 and
# SdpaDecodeSingleMsSelfNormBF16Hd128 (AGX_MESA_DEBUG=shaders, Mesa shader cache off) in cs-dump.txt, to compare how
# the two kernels sum the squares of the q head. Exit 1 when the dump run fails.
set -uo pipefail
RB=$HOME/scratch/work
V=$RB/venv-rpc
echo "host $(hostname) kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
cd "$RB" || exit 1
sha256sum cs_repro.py cs-call.npz
echo "== replay"
timeout 300 "$V/bin/python" -u cs_repro.py cs-call.npz 2>&1 | grep -vE '^\[omarchy\]'
echo "replay exit ${PIPESTATUS[0]}"
echo "== dump"
AGX_MESA_DEBUG=shaders MESA_SHADER_CACHE_DISABLE=true timeout 600 "$V/bin/python" -c '
import math
import mlx.core as mx
Hq, Hkv, D, Dr = 24, 8, 128, 16
b = lambda *s: mx.random.normal(s).astype(mx.bfloat16)
q, k, v, r = b(1, 1, Hq, D), b(1, 1, Hkv, D), b(1, 1, Hkv, D), b(1, 1, Hq, Dr)
qs, rs = b(Hq, D), b(Hq, Dr)
ks, kw, vs, vw = b(1, 3, Hkv * D), b(Hkv * D, 4, 1), b(1, 3, Hkv * D), b(Hkv * D, 4, 1)
out = mx.fast.inkling_qkvr_conv_norm(q, qs, k, v, r, rs, ks, kw, vs, vw, 22.6, 8.0, 1.0 / math.sqrt(5.0), 1.0, 1e-6)
mx.eval(out)
cache = b(1, Hkv, 256, D)
o = mx.fast.inkling_conv_sdpa_decode(q, qs, k, v, r, rs, ks, kw, vs, vw, cache[..., :32, :], cache[..., :32, :],
                                     b(Dr, 1024), b(Hq), b(1, 1, Hq * D), 22.6, 8.0, 1.0 / math.sqrt(5.0), 1e-6,
                                     D ** -0.5, 1024)
mx.eval(o)
print("RUN OK")
' > "$RB/cs-dump.txt" 2>&1
rc=$?
echo "dump exit $rc; $(wc -l < "$RB/cs-dump.txt") lines; $(grep -c 'RUN OK' "$RB/cs-dump.txt") RUN OK"
[ "$rc" = 0 ] || exit 1
echo "== done"
