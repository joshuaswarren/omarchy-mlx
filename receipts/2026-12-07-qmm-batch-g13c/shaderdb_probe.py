"""Run one 4-bit qmm per M so the driver compiles (and reports) each route's shader.

Run with MESA_SHADER_CACHE_DISABLE=true AGX_MESA_DEBUG=shaderdb; a MARK line on stderr
precedes each M's shader report.
"""
import sys

import mlx.core as mx

N, K = 3072, 2304
w = (mx.random.normal((N, K)) * 0.05).astype(mx.bfloat16)
q = mx.quantize(w, group_size=64, bits=4)
mx.eval(q)
for m in [int(a) for a in sys.argv[1:]] or [1, 2, 3, 4, 6, 8]:
    x = mx.random.normal((m, K)).astype(mx.bfloat16)
    mx.eval(x)
    print(f"MARK M={m}", file=sys.stderr, flush=True)
    y = mx.quantized_matmul(x, *q, transpose=True, group_size=64, bits=4)
    mx.eval(y)
