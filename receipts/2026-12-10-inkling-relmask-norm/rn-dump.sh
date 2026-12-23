#!/usr/bin/env bash
# Compiled code of the two rel-head norms on the 13-inch M1, to find why InklingRelLogitsMask2DNormBF16 rounds one
# Inkling-2-Mini row differently from InklingQkvrNormSg32KvConvBF16: runs inkling_qkvr_conv_norm and
# inkling_rel_logits_mask_norm once in venv-rnh (aef885b2) with AGX_MESA_DEBUG=shaders and the Mesa shader cache off,
# and keeps the driver's NIR and AIR dump in rn-dump.txt. Exit 1 when the run fails.
set -uo pipefail
RB=$HOME/scratch/work
echo "host $(hostname) kernel $(uname -r) boot $(cat /proc/sys/kernel/random/boot_id)"
cd "$RB" || exit 1
AGX_MESA_DEBUG=shaders MESA_SHADER_CACHE_DISABLE=true timeout 600 "$RB/venv-rnh/bin/python" -c '
import math
import mlx.core as mx
Hq, Hkv, D, Dr = 24, 8, 128, 16
b = lambda *s: mx.random.normal(s).astype(mx.bfloat16)
q, k, v, r = b(1, 1, Hq, D), b(1, 1, Hkv, D), b(1, 1, Hkv, D), b(1, 1, Hq, Dr)
out = mx.fast.inkling_qkvr_conv_norm(q, b(Hq, D), k, v, r, b(Hq, Dr), b(1, 3, Hkv * D), b(Hkv * D, 4, 1),
                                     b(1, 3, Hkv * D), b(Hkv * D, 4, 1), 22.6, 8.0, 1.0 / math.sqrt(5.0), 1.0, 1e-6, False)
mx.eval(out)
m = mx.fast.inkling_rel_logits_mask_norm(r.squeeze(0), b(Hq, Dr), b(Dr, 1024), 8.0, 1.0, 47, 48, 48, 48, 1024, True)
mx.eval(m)
print("RUN OK")
' > "$RB/rn-dump.txt" 2>&1
rc=$?
echo "run exit $rc; $(wc -l < "$RB/rn-dump.txt") lines"
grep -c "RUN OK" "$RB/rn-dump.txt"
[ "$rc" = 0 ] || exit 1
echo "== done"
